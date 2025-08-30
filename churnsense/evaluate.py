from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from lifelines.utils import concordance_index

def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Symmetric MAPE: 2*|y - yhat| / (|y| + |yhat|)
    Robust when y_true is ~0.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom == 0, 1e-8, denom)
    return float(np.mean(2.0 * np.abs(y_true - y_pred) / denom))

def masked_mape(y_true: np.ndarray, y_pred: np.ndarray, min_den: float = 5.0) -> float:
    """
    Classic MAPE but with a floor on denominator to avoid huge % when actuals are tiny.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = np.maximum(np.abs(y_true), min_den)
    return float(np.mean(np.abs((y_true - y_pred) / den)))

def auc_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    return {
        "auc_roc": float(roc_auc_score(y_true, y_score)),
        "auc_pr": float(average_precision_score(y_true, y_score))
    }

def c_index(durations, events, scores) -> float:
    return float(concordance_index(durations, -scores, events))
