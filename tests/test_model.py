"""Phase 1 checks.  Run: python -m pytest -q   (after python -m src.train)"""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.predict import EXAMPLE_CUSTOMER, load_bundle, predict_customer, risk_category, validate_customer
from src.preprocessing import (DATA_PATH, RAW_FEATURES, add_features, build_pipeline, encode,
                               load_data, split_data)
from src.train import MODEL_PATH, load_project1, make_models

pytestmark = pytest.mark.skipif(not (DATA_PATH.exists() and MODEL_PATH.exists()),
                                reason="needs the dataset and `python -m src.train`")
MODELS = list(make_models())


@pytest.fixture(scope="module")
def split():
    return split_data(load_data())


# --- input validation ---
@pytest.mark.parametrize("change", [
    {"InternetService": "Fibre optic"},          # typo: the encoder alone would ignore it
    {"tenure": -1}, {"MonthlyCharges": float("nan")}, {"TotalCharges": "150"},
    {"SeniorCitizen": 2}, {"customerID": "x"},
    {"InternetService": "No"},                   # contradicts OnlineSecurity="No" etc.
    {"PhoneService": "No"},                      # contradicts MultipleLines="No"
])
def test_invalid_customer_rejected(change):
    with pytest.raises(ValueError):
        predict_customer({**EXAMPLE_CUSTOMER, **change})


def test_missing_feature_rejected():
    with pytest.raises(ValueError, match="tenure"):
        predict_customer({k: v for k, v in EXAMPLE_CUSTOMER.items() if k != "tenure"})


def test_every_real_customer_passes_validation(split):
    """The consistency rules must not reject anyone who actually exists."""
    pipe = load_bundle()["models"]["XGBoost"]
    for row in add_features(split[1])[RAW_FEATURES].to_dict("records"):
        validate_customer(row, pipe)


# --- preprocessing ---
def test_blank_total_charges_becomes_zero():
    out = add_features(pd.DataFrame([{**EXAMPLE_CUSTOMER, "tenure": 0, "TotalCharges": " "}]))
    assert out.loc[0, "TotalCharges"] == 0
    assert out.loc[0, "num_services"] == 1


def test_split_is_disjoint_and_stratified(split):
    X_train, X_test, y_train, y_test = split
    assert X_train.index.intersection(X_test.index).empty
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_scaler_learned_from_training_rows_only(split):
    expected = add_features(split[0])["tenure"].mean()
    for pipe in load_bundle()["models"].values():
        scaler = pipe["columns"].named_transformers_["num"]
        assert scaler.mean_[1] == pytest.approx(expected)


# --- models ---
@pytest.mark.parametrize("name", MODELS)
def test_encoded_matrix_is_what_the_model_sees(name, split):
    """SHAP explains model(encode(X)); it must equal pipeline(X)."""
    pipe, X = load_bundle()["models"][name], split[1]
    Z = encode(pipe, X)
    assert Z.shape == (len(X), 46) and np.isfinite(Z).all().all()
    np.testing.assert_allclose(pipe["model"].predict_proba(Z.to_numpy()), pipe.predict_proba(X))


@pytest.mark.parametrize("name", MODELS)
def test_probabilities_valid_and_class_1_is_churn(name, split):
    pipe, X, y = load_bundle()["models"][name], split[1], split[3]
    proba = pipe.predict_proba(X)
    assert list(pipe.classes_) == [0, 1]
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert proba[y == 1, 1].mean() > proba[y == 0, 1].mean()


@pytest.mark.parametrize("name", MODELS)
def test_column_order_does_not_change_predictions(name, split):
    pipe, X = load_bundle()["models"][name], split[1].head(50)
    np.testing.assert_allclose(pipe.predict_proba(X[RAW_FEATURES[::-1]]), pipe.predict_proba(X))


@pytest.mark.parametrize("name", MODELS)
def test_retraining_reproduces_saved_model(name, split):
    X_train, X_test, y_train, _ = split
    fresh = build_pipeline(make_models()[name]).fit(X_train, y_train)
    np.testing.assert_allclose(fresh.predict_proba(X_test),
                               load_bundle()["models"][name].predict_proba(X_test), atol=1e-6)


def test_reuse_guard_rejects_models_fitted_on_other_rows(split, tmp_path):
    """Reusing a model trained on different rows could leak our test set into it."""
    (tmp_path / "models").mkdir()
    joblib.dump(load_bundle()["models"], tmp_path / "models" / "all_models.joblib")
    assert list(load_project1(tmp_path, split[0])) == MODELS
    with pytest.raises(ValueError, match="different training data"):
        load_project1(tmp_path, split[1])


def test_risk_category():
    assert [risk_category(p, 0.34) for p in (0.10, 0.34, 0.59, 0.60)] == ["Low", "Medium", "Medium", "High"]
