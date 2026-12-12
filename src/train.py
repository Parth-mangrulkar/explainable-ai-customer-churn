"""Build the model bundle that every explainer in this project uses.

    python -m src.train                          # train from scratch
    python -m src.train --reuse ..\\path\\to\\project1   # reuse Project 1's models

Hyperparameters come from Project 1's 5-fold grid search, which ran on this
same training split, so no test row influenced them.

Only use --reuse on files you created yourself: loading a joblib file can run
arbitrary code.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from xgboost import XGBClassifier

from src.preprocessing import RANDOM_STATE, ROOT, build_pipeline, encode, load_data, split_data

MODEL_PATH = ROOT / "models" / "churn_bundle.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_models() -> dict:
    return {
        "LogisticRegression": LogisticRegression(C=1, max_iter=2000),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=10, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=2, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1),
    }


def load_project1(project_dir: Path, X_train) -> dict:
    """Load Project 1's pipelines, refusing any that don't match this project.

    Refitting our preprocessing on X_train and getting the same matrix shows that
    feature names, order and encoding agree, and that Project 1's scaler learned
    from the same training rows (so our test set is held out for its models too).
    """
    saved = joblib.load(Path(project_dir) / "models" / "all_models.joblib")
    models = {name: saved[name] for name in make_models()}
    ours = encode(build_pipeline("passthrough").fit(X_train), X_train)
    for name, pipe in models.items():
        theirs = encode(pipe, X_train)
        if list(theirs.columns) != list(ours.columns):
            raise ValueError(f"{name}: encoded feature names or order differ")
        if not np.allclose(theirs, ours):
            raise ValueError(f"{name}: preprocessing was fitted on different training data")
        if list(pipe.classes_) != [0, 1]:
            raise ValueError(f"{name}: expected classes [0, 1], got {pipe.classes_}")
    return models


def choose_threshold(y_true, proba) -> float:
    """Threshold maximising F1 on out-of-fold TRAINING predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])  # the last P/R point has no threshold


def evaluate(y, proba, threshold) -> dict:
    pred = proba >= threshold
    scores = {"roc_auc": roc_auc_score(y, proba),
              "average_precision": average_precision_score(y, proba),
              "brier": brier_score_loss(y, proba),
              "mean_predicted": proba.mean(),  # compare with the actual churn rate
              "threshold": threshold, "precision": precision_score(y, pred),
              "recall": recall_score(y, pred), "f1": f1_score(y, pred)}
    return {k: round(float(v), 4) for k, v in scores.items()}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", type=Path, metavar="PROJECT1_DIR")
    args = parser.parse_args(argv)

    X_train, X_test, y_train, y_test = split_data(load_data())
    if args.reuse:
        models = load_project1(args.reuse, X_train)
    else:
        models = {name: build_pipeline(m).fit(X_train, y_train)
                  for name, m in make_models().items()}

    metrics = {"source": "project1" if args.reuse else "trained",
               "n_train": len(X_train), "n_test": len(X_test),
               "test_churn_rate": round(float(y_test.mean()), 4), "models": {}}
    for name, pipe in models.items():  # CV and threshold use training rows only
        cv_ap = cross_val_score(pipe, X_train, y_train, cv=CV, scoring="average_precision")
        oof = cross_val_predict(pipe, X_train, y_train, cv=CV, method="predict_proba")[:, 1]
        metrics["models"][name] = {
            "cv_average_precision": round(float(cv_ap.mean()), 4),
            "cv_average_precision_std": round(float(cv_ap.std()), 4),
            **evaluate(y_test, pipe.predict_proba(X_test)[:, 1], choose_threshold(y_train, oof))}

    primary = max(models, key=lambda n: metrics["models"][n]["cv_average_precision"])
    metrics["primary_model"] = primary  # chosen by CV, never by test score
    joblib.dump({"models": models, "primary": primary,
                 "thresholds": {n: m["threshold"] for n, m in metrics["models"].items()}},
                MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
