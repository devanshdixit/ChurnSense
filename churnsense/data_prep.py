from __future__ import annotations
import pandas as pd
import numpy as np

# ---------- Synthetic helpers ----------
def add_rolling_features(df: pd.DataFrame, windows=(1, 3, 6)) -> pd.DataFrame:
    """
    Compute rolling features per customer on monthly index.
    Input df columns: [customer_id, month, logins, transactions, services, churn, tenure_months]
    """
    df = df.copy()
    df = df.sort_values(["customer_id", "month"])
    for w in windows:
        for col in ["logins", "transactions", "services"]:
            df[f"{col}_rollmean_{w}m"] = (
                df.groupby("customer_id")[col]
                  .transform(lambda s: s.rolling(w, min_periods=1).mean())
            )
            df[f"{col}_chg_{w}m"] = df[col] - df.groupby("customer_id")[col].shift(w)
    # Fill NaNs from initial shifts
    df = df.fillna(0)
    return df

def label_future_churn(df: pd.DataFrame, horizon_months: int = 3) -> pd.DataFrame:
    """
    Create a label 'churn_h{h}' indicating if the customer churns within next h months.
    """
    df = df.sort_values(["customer_id", "month"]).copy()
    # For each row, look ahead in same customer window for any churn==1 within horizon
    df[f"churn_h{horizon_months}"] = (
        df.groupby("customer_id")["churn"]
          .transform(lambda s: s.shift(-1).rolling(horizon_months, min_periods=1).max())
          .fillna(0).astype(int)
    )
    return df

def make_survival_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build survival analysis frame:
      duration_col: 'tenure_months'
      event_col: 'churn'
      covariates: last obs per customer before event/end
    """
    # Take the last observed row per customer (right-censor at last month if not churned)
    idx = df.groupby("customer_id")["month"].idxmax()
    last = df.loc[idx].copy()
    # Keep engineered features as covariates
    covars = [c for c in last.columns if any(k in c for k in ["rollmean", "chg"])]

    surv = last[["customer_id", "tenure_months", "churn"] + covars].copy()
    surv = surv.rename(columns={"tenure_months": "duration"})
    return surv, covars

# ---------- Splits ----------
def temporal_split(df: pd.DataFrame, train_end: str, valid_end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by month boundaries (YYYY-MM).
    """
    df = df.copy()
    df["month"] = pd.to_datetime(df["month"])
    train = df[df["month"] <= pd.to_datetime(train_end)]
    valid = df[(df["month"] > pd.to_datetime(train_end)) & (df["month"] <= pd.to_datetime(valid_end))]
    test  = df[df["month"] > pd.to_datetime(valid_end)]
    return train, valid, test

# ---------- Reshapers ----------
def build_classifier_matrix(df: pd.DataFrame, horizon_months: int = 3) -> tuple[pd.DataFrame, list[str]]:
    """
    Build tabular matrix for classifier predicting churn within next h months.
    Returns Xy with columns: features + ['label']
    """
    feat_cols = [c for c in df.columns if any(k in c for k in ["rollmean", "chg"])]
    label_col = f"churn_h{horizon_months}"
    needed = ["customer_id", "month"] + feat_cols + [label_col]
    Xy = df[needed].copy()
    Xy = Xy.rename(columns={label_col: "label"})
    return Xy, feat_cols
