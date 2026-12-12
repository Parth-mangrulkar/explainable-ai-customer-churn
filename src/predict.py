"""Validated inference for single customers.

    python -m src.predict        # score the example customer
"""
import math
from functools import lru_cache

import joblib
import pandas as pd

from src.preprocessing import CATEGORICAL_COLS, RAW_FEATURES, RAW_NUMERIC
from src.train import MODEL_PATH

HIGH_RISK = 0.60  # presentation choice, not a learned value
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]

EXAMPLE_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.0, "TotalCharges": 150.0,
}


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model. Run: python -m src.train")
    return joblib.load(MODEL_PATH)


def allowed_categories(pipeline) -> dict:
    """Category values the encoder saw in training: the single source of truth."""
    encoder = pipeline["columns"].named_transformers_["cat"]
    return {c: list(v) for c, v in zip(CATEGORICAL_COLS, encoder.categories_)}


def validate_customer(customer: dict, pipeline) -> pd.DataFrame:
    """Return a one-row frame in training column order, or raise ValueError.

    This matters because the encoder ignores unknown categories: a typo such as
    "Fibre optic" would otherwise be scored, and explained, without any error.
    """
    missing, extra = set(RAW_FEATURES) - set(customer), set(customer) - set(RAW_FEATURES)
    if missing or extra:
        raise ValueError(f"Missing features: {sorted(missing)}; unknown features: {sorted(extra)}")

    errors = []
    for col in RAW_NUMERIC:
        value = customer[col]
        try:
            ok = math.isfinite(value) and value >= 0
        except TypeError:
            ok = False
        if not ok:
            errors.append(f"{col} must be a non-negative number, got {value!r}")
    if customer["SeniorCitizen"] not in (0, 1):
        errors.append("SeniorCitizen must be 0 or 1")
    for col, allowed in allowed_categories(pipeline).items():
        if customer[col] not in allowed:
            errors.append(f"{col} must be one of {allowed}, got {customer[col]!r}")

    # Fields that contradict each other describe a customer who cannot exist.
    if (customer["PhoneService"] == "No") != (customer["MultipleLines"] == "No phone service"):
        errors.append("MultipleLines is inconsistent with PhoneService")
    no_internet = customer["InternetService"] == "No"
    for col in INTERNET_ADDONS:
        if no_internet != (customer[col] == "No internet service"):
            errors.append(f"{col} is inconsistent with InternetService")
    if errors:
        raise ValueError("; ".join(errors))
    return pd.DataFrame([customer])[RAW_FEATURES]


def risk_category(proba: float, threshold: float) -> str:
    """Low below the decision threshold, High from HIGH_RISK up, Medium between."""
    if proba < threshold:
        return "Low"
    return "High" if proba >= HIGH_RISK else "Medium"


def predict_customer(customer: dict, model_name: str | None = None) -> dict:
    bundle = load_bundle()
    name = model_name or bundle["primary"]
    pipeline, threshold = bundle["models"][name], bundle["thresholds"][name]
    proba = float(pipeline.predict_proba(validate_customer(customer, pipeline))[0, 1])
    return {"model": name, "churn_probability": proba, "threshold": threshold,
            "churn_prediction": int(proba >= threshold),
            "risk_category": risk_category(proba, threshold)}


if __name__ == "__main__":
    print(predict_customer(EXAMPLE_CUSTOMER))
