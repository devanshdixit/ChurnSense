# ChurnSense — Time Series–Based Customer Attrition Forecasting (Banking)

Predict customer churn **1–6 months ahead** using SARIMA, Prophet, and survival analysis, with SHAP-based driver insights and a Streamlit dashboard.

<p align="center">
  <img src="docs/images/dashboard.png" alt="ChurnSense Dashboard" width="900" />
</p>

## Quick Start

```bash
# 1) (optional) create & activate a venv
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) install deps
pip install -r requirements.txt

# 3) generate synthetic data
python scripts/generate_synth.py

# 4) train models and save artifacts
python -m scripts.train_all   # or: PYTHONPATH=. python scripts/train_all.py

# 5) launch dashboard
streamlit run dashboard/app.py
```

## Project Structure
```
ChurnSense/
├─ churnsense/                # reusable code (features, models, eval, explain)
├─ dashboard/app.py           # Streamlit UI
├─ scripts/                   # data generation + training entrypoints
├─ serving/artifacts/         # saved models & metrics (created by training)
├─ data/                      # synthetic csv (generated)
├─ docs/images/dashboard.png  # README screenshot
├─ requirements.txt
├─ README.md
└─ .gitignore
```

## Models & Metrics
- **Classifier:** XGBoost (AUC-ROC shown in dashboard)
- **Survival:** Cox Proportional Hazards (C-index shown)
- **Time Series:** SARIMA & Prophet (sMAPE shown)
- **Explainability:** SHAP beeswarm for top churn drivers

## Notes
- Prophet compiles on first run; Python 3.10–3.11 recommended.
- If `python scripts/train_all.py` can’t find the package, use:
  - `python -m scripts.train_all` (preferred), or
  - `PYTHONPATH=. python scripts/train_all.py`.

## License
MIT (or your preferred license)
