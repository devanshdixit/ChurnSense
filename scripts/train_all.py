from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
from joblib import dump
from churnsense.data_prep import (
    add_rolling_features, label_future_churn, temporal_split,
    build_classifier_matrix, make_survival_frame
)
from churnsense.models import (
    fit_sarima, forecast_sarima, fit_prophet, forecast_prophet,
    fit_coxph, fit_xgb_classifier, save_artifacts
)
from churnsense.evaluate import smape, auc_metrics, c_index

ART_DIR = Path("serving/artifacts")
ART_DIR.mkdir(parents=True, exist_ok=True)

DATA = Path("data/synthetic_events.csv")

# Configs
HORIZON = 3          # months-ahead churn window
TRAIN_END = "2024-03-01"
VALID_END = "2024-12-01"
TS_SAMPLE_CUSTOMERS = 20  # fewer customers for faster TS eval
TS_TARGET = "transactions"  # less zero-heavy than 'logins'

def main():
    # ---------- Load & feature engineering
    df = pd.read_csv(DATA, parse_dates=["month"])
    df = add_rolling_features(df, windows=(1,3,6))
    df = label_future_churn(df, horizon_months=HORIZON)

    train, valid, test = temporal_split(df, train_end=TRAIN_END, valid_end=VALID_END)

    # ---------- Classifier matrix (tabular) for AUC + SHAP
    Xy_train, feat_cols = build_classifier_matrix(train, horizon_months=HORIZON)
    Xy_valid, _ = build_classifier_matrix(valid, horizon_months=HORIZON)
    Xy_test,  _ = build_classifier_matrix(test,  horizon_months=HORIZON)

    X_tr, y_tr = Xy_train[feat_cols], Xy_train["label"]
    X_va, y_va = Xy_valid[feat_cols], Xy_valid["label"]
    X_te, y_te = Xy_test[feat_cols],  Xy_test["label"]

    clf = fit_xgb_classifier(pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]))
    test_scores = clf.predict_proba(X_te)[:,1]
    aucs = auc_metrics(y_te.values, test_scores)
    print("Classifier AUCs:", aucs)
    dump({"clf": clf, "feat_cols": feat_cols}, ART_DIR / "xgb_clf.joblib")

    # ---------- Survival (Cox PH) on latest covariates
    surv_df, covars = make_survival_frame(df)
    cph = fit_coxph(surv_df, covars=covars)
    risk_scores = cph.predict_partial_hazard(surv_df[covars])
    cidx = c_index(
        durations=surv_df["duration"].values,
        events=surv_df["churn"].values,
        scores=risk_scores.values.squeeze()
    )
    print("Survival C-index:", round(cidx, 4))
    save_artifacts({"coxph": cph, "covars": covars}, str(ART_DIR / "survival"))

    # ---------- Time-series (SARIMA & Prophet) on a sample of customers
    cust_ids = (
        df["customer_id"].drop_duplicates()
          .sample(n=min(TS_SAMPLE_CUSTOMERS, df["customer_id"].nunique()), random_state=42)
    )

    ts_smape_sarima, ts_smape_prophet = [], []

    for cid in cust_ids:
        sub = df[df["customer_id"] == cid].sort_values("month")
        y = sub.set_index("month")[TS_TARGET].asfreq("MS")  # enforce monthly freq

        if len(y) < (HORIZON + 12):  # ensure minimum history
            continue

        y_train = y.iloc[:-HORIZON]
        y_true  = y.iloc[-HORIZON:]

        # Skip pathological cases with all-zeros in holdout
        if (np.abs(y_true).sum() == 0) or (np.isnan(y_true).any()):
            continue

        # SARIMA (include yearly seasonality)
        try:
            sar_res = fit_sarima(y_train, order=(1,1,1), seasonal_order=(1,0,0,12))
            sar_pred = forecast_sarima(sar_res, steps=HORIZON)
            ts_smape_sarima.append(smape(y_true.values, sar_pred))
        except Exception as e:
            # keep going if some series fail
            pass

        # Prophet
        try:
            # Train Prophet on the same target (TS_TARGET) with explicit y_col
            hist_df = sub[["month", TS_TARGET]].iloc[:-HORIZON].copy()
            p = fit_prophet(hist_df, y_col=TS_TARGET)  # <— pass y_col explicitly
            p_fc = forecast_prophet(p, periods=HORIZON)
            ts_smape_prophet.append(smape(y_true.values, p_fc["yhat"].values))
        except Exception as e:
            # uncomment if you want to see failures:
            # print(f"Prophet failed for cid {cid}: {e}")
            pass

    # Aggregate TS metrics
    ts_sarima = float(np.mean(ts_smape_sarima)) if ts_smape_sarima else None
    ts_prophet = float(np.mean(ts_smape_prophet)) if ts_smape_prophet else None
    print(f"Time-series sMAPE — SARIMA: {ts_sarima} | Prophet: {ts_prophet}")

    # Save metrics
    metrics = {
        "classifier_auc_roc": aucs["auc_roc"],
        "classifier_auc_pr": aucs["auc_pr"],
        "survival_c_index": cidx,
        "ts_smape_sarima": ts_sarima,
        "ts_smape_prophet": ts_prophet,
        "horizon_months": HORIZON,
        "ts_target": TS_TARGET
    }
    dump(metrics, ART_DIR / "metrics.joblib")
    print("Saved artifacts to serving/artifacts/")

if __name__ == "__main__":
    main()
