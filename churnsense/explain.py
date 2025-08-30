from __future__ import annotations
import shap
import pandas as pd

def shap_summary(clf, X: pd.DataFrame):
    """
    Returns SHAP values and base values for summary plotting in the dashboard.
    """
    explainer = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent")
    shap_values = explainer.shap_values(X)
    base_values = explainer.expected_value
    return shap_values, base_values
