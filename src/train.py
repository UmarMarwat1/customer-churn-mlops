"""Compare churn classifiers using shared, stratified training folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data import prepare_features_target
from src.features import make_preprocessor

SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
}


def make_model_pipeline(model: Any, preprocessing_type: str) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(preprocessing_type)),
            ("model", model),
        ]
    )


def _metric_record(
    name: str,
    scores: dict[str, Any],
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": name,
        "best_parameters": json.dumps(parameters or {}, sort_keys=True, default=str),
    }
    for metric in SCORING:
        values = pd.Series(scores[f"test_{metric}"])
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_std"] = float(values.std(ddof=0))
    return row


def build_model_candidates(
    seed: int, class_ratio: float
) -> list[tuple[str, Pipeline, dict[str, list[Any]]]]:
    """Return the configured classifier pipelines and their search spaces."""
    logistic = make_model_pipeline(LogisticRegression(max_iter=2000, random_state=seed), "logistic")
    forest = make_model_pipeline(RandomForestClassifier(random_state=seed, n_jobs=1), "tree")
    booster = make_model_pipeline(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        ),
        "tree",
    )
    return [
        (
            "logistic_regression",
            logistic,
            {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0], "model__class_weight": [None, "balanced"]},
        ),
        (
            "random_forest",
            forest,
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [None, 5, 10, 20],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.8],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
            },
        ),
        (
            "xgboost",
            booster,
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [2, 3, 4, 6],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__scale_pos_weight": [1.0, class_ratio],
            },
        ),
    ]


def compare_models(train_path: Path, output_path: Path, config_path: Path) -> pd.DataFrame:
    """Tune candidates on shared training folds and save a comparison table."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(config["reproducibility"]["random_seed"])
    folds = int(config["reproducibility"]["cv_splits"])
    search_config = config["model_training"]
    n_iter = int(search_config["search_iterations"])
    target_column = config["project"]["target_column"]
    selection_metric = config["evaluation"]["primary_metric"]
    if selection_metric not in SCORING:
        raise ValueError(f"Unsupported model-selection metric: {selection_metric!r}")

    training = pd.read_csv(train_path)
    if target_column not in training:
        raise ValueError(f"Training data is missing target {target_column!r}")
    X_train, y_train = prepare_features_target(training)
    if y_train.nunique() != 2:
        raise ValueError("Training data must contain both churn classes")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    shared_splits = list(splitter.split(X_train, y_train))
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    class_ratio = negatives / positives
    rows: list[dict[str, Any]] = []

    baseline = make_model_pipeline(DummyClassifier(strategy="prior"), "tree")
    baseline_scores = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=shared_splits,
        scoring=SCORING,
        n_jobs=int(search_config["n_jobs"]),
        error_score="raise",
    )
    rows.append(_metric_record("dummy_prior", baseline_scores))

    for name, estimator, parameter_space in build_model_candidates(seed, class_ratio):
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=parameter_space,
            n_iter=n_iter,
            scoring=SCORING,
            refit=selection_metric,
            cv=shared_splits,
            random_state=seed,
            n_jobs=int(search_config["n_jobs"]),
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        cv_scores = {
            f"test_{metric}": [
                search.cv_results_[f"split{fold}_test_{metric}"][search.best_index_]
                for fold in range(folds)
            ]
            for metric in SCORING
        }
        rows.append(_metric_record(name, cv_scores, search.best_params_))
        print(
            f"{name}: best mean {selection_metric}={search.best_score_:.4f}; {search.best_params_}"
        )

    results = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False, ignore_index=True)
    results.insert(1, "cv_folds", folds)
    results.insert(2, "training_rows", len(training))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print("\nCross-validation comparison (test partition was not read):")
    print(results.to_string(index=False))
    print(f"\nSaved comparison table: {output_path}")
    return results


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=root / "data/processed/train.csv")
    parser.add_argument(
        "--output", type=Path, default=root / "reports/generated/model_comparison.csv"
    )
    parser.add_argument("--config", type=Path, default=root / "configs/base.yaml")
    args = parser.parse_args()
    compare_models(args.train, args.output, args.config)


if __name__ == "__main__":
    main()
