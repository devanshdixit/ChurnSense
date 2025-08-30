from __future__ import annotations
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from lifelines import CoxPHFitter
from xgboost import XGBClassifier
from joblib import dump
from typing import Dict, Any

# ---------- Time series ----------
def fit_sarima(series: pd.Series, order=(1,1,1), seasonal_order=(0,0,0,12)):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res

def forecast_sarima(res, steps=3) -> np.ndarray:
    return res.forecast(steps=steps).values

def fit_prophet(df: pd.DataFrame, y_col="logins"):
    p = Prophet()
    tmp = df.rename(columns={"month": "ds", y_col: "y"})[["ds","y"]].copy()
    p.fit(tmp)
    return p

def forecast_prophet(model: Prophet, periods=3, freq="MS") -> pd.DataFrame:
    f = model.make_future_dataframe(periods=periods, freq=freq)
    fc = model.predict(f)
    return fc.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

# ---------- Survival ----------
def fit_coxph(surv_df: pd.DataFrame, duration_col="duration", event_col="churn", covars=None):
    cph = CoxPHFitter()
    cph.fit(surv_df[[duration_col, event_col] + covars], duration_col=duration_col, event_col=event_col)
    return cph

# ---------- Classifier (for SHAP + AUC) ----------
def fit_xgb_classifier(X: pd.DataFrame, y: pd.Series, params: Dict[str, Any] | None = None) -> XGBClassifier:
    if params is None:
        params = dict(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
    clf = XGBClassifier(**params)
    clf.fit(X, y)
    return clf

# ---------- Persistence ----------
def save_artifacts(artifacts: dict, path_prefix: str):
    """
    Save simple artifacts that are joblib-compatible. Prophet & lifelines are OK with joblib.
    """
    for name, obj in artifacts.items():
        dump(obj, f"{path_prefix}_{name}.joblib")
