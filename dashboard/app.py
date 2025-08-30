# dashboard/app.py
import sys
from pathlib import Path

# Ensure project root (parent of /dashboard) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import numpy as np
from joblib import load
import shap

st.set_page_config(page_title="ChurnSense Dashboard", layout="wide")

ART = Path("serving/artifacts")
METR = ART / "metrics.joblib"
XGBJ = ART / "xgb_clf.joblib"
SURV_COX = ART / "survival_coxph.joblib"
SURV_COV = ART / "survival_covars.joblib"

st.title("📊 ChurnSense — Banking Churn Forecasting")

# ---------- Metrics ----------
metrics = None
if METR.exists():
    metrics = load(METR)
    col1, col2, col3 = st.columns(3)
    col1.metric("AUC-ROC (Classifier)", f"{metrics.get('classifier_auc_roc', np.nan):.3f}")
    col2.metric("C-index (Survival)", f"{metrics.get('survival_c_index', np.nan):.3f}")
    col3.metric("Horizon (months)", f"{metrics.get('horizon_months', 3)}")
    st.caption(
        f"TS sMAPE — SARIMA: {metrics.get('ts_smape_sarima')} | "
        f"Prophet: {metrics.get('ts_smape_prophet')}"
    )
else:
    st.warning("Train models first (`python -m scripts.train_all`) to see metrics.")

# ---------- SHAP summary for classifier ----------
if XGBJ.exists():
    payload = load(XGBJ)
    clf = payload["clf"]
    feat_cols = payload["feat_cols"]

    st.subheader("🔎 Top Churn Drivers (SHAP)")
    st.write("Higher absolute SHAP value ⇒ stronger driver of churn predictions.")

    try:
        # Rebuild features similarly to training on a small sample for plotting
        df = pd.read_csv("data/synthetic_events.csv", parse_dates=["month"]).tail(5000)

        from churnsense.data_prep import (
            add_rolling_features,
            label_future_churn,
            build_classifier_matrix,
        )

        df2 = add_rolling_features(df, windows=(1, 3, 6))
        horizon = int(metrics.get("horizon_months", 3)) if metrics else 3
        df2 = label_future_churn(df2, horizon_months=horizon)
        Xy, _ = build_classifier_matrix(df2, horizon_months=horizon)

        # Keep only the columns model expects; sample to keep it snappy
        X = Xy[feat_cols].sample(n=min(200, len(Xy)), random_state=42)

        # Compute SHAP values
        explainer = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent")
        shap_values = explainer.shap_values(X)

        # Plot (do NOT pass an axis to beeswarm; control size via matplotlib)
        plt.figure(figsize=(10, 6))
        shap.plots.beeswarm(
            shap.Explanation(
                values=shap_values,
                base_values=explainer.expected_value,
                data=X.values,
                feature_names=feat_cols,
            ),
            max_display=15,
            show=False,
            plot_size=None,  # let matplotlib figure size drive layout
        )

        st.pyplot(plt.gcf(), clear_figure=True, bbox_inches="tight")

    except Exception as e:
        st.error(f"SHAP rendering error: {e}")
else:
    st.info("No classifier artifact found yet. Run training to generate it.")

# ---------- Survival inspection ----------
if SURV_COX.exists() and SURV_COV.exists():
    cph = load(SURV_COX)
    covars = load(SURV_COV)

    st.subheader("📈 Survival Model Coefficients (Cox PH)")
    coef_df = cph.summary[["coef", "exp(coef)", "p"]].sort_values("coef", ascending=False)
    st.dataframe(coef_df, use_container_width=True)
    st.caption("exp(coef) > 1 raises hazard (higher churn risk).")
