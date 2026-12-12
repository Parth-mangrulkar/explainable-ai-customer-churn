# Explainable AI for Customer Churn

Explains *why* a churn model makes its predictions, using SHAP and LIME on the IBM Telco dataset.

**Status: Phase 1 of 6 complete** (data, models, validated inference, tests). Explainers, comparison, fairness and the dashboard follow.

## Setup (PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

## Dataset

Download [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and save it as `data\WA_Fn-UseC_-Telco-Customer-Churn.csv`, or fetch IBM's copy:

```powershell
Invoke-WebRequest "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data\WA_Fn-UseC_-Telco-Customer-Churn.csv"
```

## Run

```powershell
python -m src.train        # train all three models (under a minute)
python -m src.predict      # score an example customer
python -m pytest -q        # run the tests

# Optional: reuse models from a local copy of Project 1 (linked below)
python -m src.train --reuse ..\telecom-customer-churn-prediction
```

Project 1: [telecom-customer-churn-prediction](https://github.com/Parth-mangrulkar/telecom-customer-churn-prediction). Only use `--reuse` on files you created: loading a joblib file can run arbitrary code.

## Models (held-out test set, n = 1,409, actual churn rate 0.265)

| Model | CV AP (train) | Test ROC-AUC | Test AP | Brier (lower is better) | Mean predicted |
|---|---|---|---|---|---|
| **XGBoost** (primary) | 0.672 | 0.847 | 0.666 | 0.135 | 0.266 |
| Random Forest | 0.663 | 0.844 | 0.654 | 0.157 | 0.394 |
| Logistic Regression | 0.662 | 0.842 | 0.634 | 0.138 | 0.268 |

The primary model is chosen by cross-validated average precision (AP), never by test score. Random Forest uses balanced class weights, so its scores overstate churn probability.

Study notes: [docs/study_guide.md](docs/study_guide.md). License: MIT.
