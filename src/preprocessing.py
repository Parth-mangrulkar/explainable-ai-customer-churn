"""Data loading, cleaning, feature engineering and encoding.

Leakage rule: anything that *learns* from data (scaler, encoder) lives inside
the ColumnTransformer and is fitted on training rows only. Row-wise steps
(type fixes, num_services) learn nothing, so they are safe everywhere.

`add_features` must keep this name and module path: Project 1's saved
pipelines look up `src.preprocessing.add_features` when they are loaded.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TARGET = "Churn"

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
RAW_NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
NUMERIC_COLS = RAW_NUMERIC + ["num_services"]
CATEGORICAL_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                    "PaperlessBilling", "PaymentMethod"]
RAW_FEATURES = RAW_NUMERIC + CATEGORICAL_COLS  # the 19 columns a caller must supply


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV, drop the customer ID and encode the target (1 = churned)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See README -> Dataset.")
    df = pd.read_csv(path).drop(columns="customerID")
    if not df[TARGET].isin(["Yes", "No"]).all():
        raise ValueError("Churn must contain only 'Yes' / 'No'")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def split_data(df: pd.DataFrame, test_size=0.2):
    """Stratified hold-out split, identical to Project 1 (same seed and row order)."""
    return train_test_split(df[RAW_FEATURES], df[TARGET], test_size=test_size,
                            stratify=df[TARGET], random_state=RANDOM_STATE)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Fix TotalCharges and count subscribed services (row-wise, learns nothing).

    TotalCharges is blank for tenure-0 customers, meaning "not billed yet", so it
    becomes tenure * MonthlyCharges (= 0) rather than a statistical imputation.
    """
    X = X.copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    X["TotalCharges"] = X["TotalCharges"].fillna(X["tenure"] * X["MonthlyCharges"])
    X["num_services"] = (X[SERVICE_COLS] == "Yes").sum(axis=1)
    return X


def build_pipeline(model) -> Pipeline:
    """Raw customer columns -> cleaned -> scaled + one-hot -> model."""
    columns = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("columns", columns), ("model", model)])


def encode(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The exact matrix the model sees, with column names attached.

    SHAP's Tree/LinearExplainer work on this matrix, not on raw customers.
    """
    return pd.DataFrame(pipeline[:-1].transform(X), index=X.index,
                        columns=pipeline["columns"].get_feature_names_out())
