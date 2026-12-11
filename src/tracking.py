"""Log Phase 6 model comparisons and fitted pipelines to local MLflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import sqlalchemy
import xgboost
import yaml
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import prepare_features_target
from src.train import build_model_candidates, make_model_pipeline

CLASSIFIERS = ("dummy_prior", "logistic_regression", "random_forest", "xgboost")
METRICS = (
    "roc_auc",
    "average_precision",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _oof_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    predicted = (probabilities >= 0.5).astype("int8")
    return {
        "oof_roc_auc": float(roc_auc_score(y_true, probabilities)),
        "oof_average_precision": float(average_precision_score(y_true, probabilities)),
        "oof_precision_at_0_5": float(precision_score(y_true, predicted, zero_division=0)),
        "oof_recall_at_0_5": float(recall_score(y_true, predicted, zero_division=0)),
        "oof_f1_at_0_5": float(f1_score(y_true, predicted, zero_division=0)),
        "oof_balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_true, predicted)),
    }


def _save_artifacts(
    directory: Path,
    model_name: str,
    y_true: pd.Series,
    probabilities: np.ndarray,
) -> None:
    labels = (probabilities >= 0.5).astype("int8")
    confusion = confusion_matrix(y_true, labels, labels=[0, 1])
    display = ConfusionMatrixDisplay(confusion, display_labels=["No churn", "Churn"])
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{model_name}: out-of-fold confusion matrix at threshold 0.5")
    plt.tight_layout()
    plt.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close()

    false_positive, true_positive, _ = roc_curve(y_true, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(
        false_positive,
        true_positive,
        label=f"OOF ROC-AUC={roc_auc_score(y_true, probabilities):.3f}",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"{model_name}: out-of-fold ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(directory / "roc_curve.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(
        recall, precision, label=f"OOF AP={average_precision_score(y_true, probabilities):.3f}"
    )
    plt.axhline(float(y_true.mean()), linestyle="--", color="gray", label="Churn prevalence")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name}: out-of-fold precision-recall curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(directory / "precision_recall_curve.png", dpi=150)
    plt.close()

    pd.DataFrame(
        {"actual_churn": y_true.to_numpy(), "oof_churn_probability": probabilities}
    ).to_csv(directory / "out_of_fold_predictions.csv", index=False)


def track_experiments(
    project_root: Path,
    train_path: Path,
    comparison_path: Path,
    config_path: Path,
) -> list[str]:
    """Log one MLflow run per baseline/model using training data only."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    comparison = pd.read_csv(comparison_path)
    missing_models = set(CLASSIFIERS) - set(comparison["model"])
    if missing_models:
        raise ValueError(f"Comparison table is missing models: {sorted(missing_models)}")

    training = pd.read_csv(train_path)
    X_train, y_train = prepare_features_target(training)
    seed = int(config["reproducibility"]["random_seed"])
    folds = int(config["reproducibility"]["cv_splits"])
    worker_count = int(config["model_training"]["n_jobs"])
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    shared_splits = list(splitter.split(X_train, y_train))
    class_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    tracking_uri = str(config["mlflow"]["tracking_uri"])
    if tracking_uri.startswith("sqlite:"):
        mlflow.set_tracking_uri(tracking_uri)
    else:
        tracking_path = Path(tracking_uri)
        if not tracking_path.is_absolute():
            tracking_path = project_root / tracking_path
        mlflow.set_tracking_uri(tracking_path.resolve().as_uri())
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    split_manifest_path = project_root / "reports/generated/split_manifest.json"
    source_dataset_hash = "unknown"
    if split_manifest_path.exists():
        manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        source_dataset_hash = str(manifest.get("input_sha256", "unknown"))
    train_hash = _sha256(train_path)
    candidates = {
        name: (estimator, space)
        for name, estimator, space in build_model_candidates(seed, class_ratio)
    }
    run_ids: list[str] = []

    for model_name in CLASSIFIERS:
        row = comparison.loc[comparison["model"].eq(model_name)].iloc[0]
        best_parameters: dict[str, Any] = json.loads(row["best_parameters"])
        if model_name == "dummy_prior":
            estimator = make_model_pipeline(DummyClassifier(strategy="prior"), "tree")
        else:
            estimator, _ = candidates[model_name]
            estimator.set_params(**best_parameters)

        # Out-of-fold outputs support honest CV plots and later threshold selection.
        oof_probabilities = cross_val_predict(
            estimator,
            X_train,
            y_train,
            cv=shared_splits,
            method="predict_proba",
            n_jobs=worker_count,
        )[:, 1]
        oof_metrics = _oof_metrics(y_train, oof_probabilities)

        # Fit the artifact on the entire training partition; the test split is not loaded.
        fitted_model = estimator.fit(X_train, y_train)
        input_example = X_train.head(5).copy()
        for column in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
            input_example[column] = pd.to_numeric(input_example[column]).astype("float64")
        signature = infer_signature(input_example, fitted_model.predict(input_example))

        with mlflow.start_run(run_name=model_name) as active_run:
            run_ids.append(active_run.info.run_id)
            params: dict[str, Any] = {
                "model_name": model_name,
                "selection_metric": config["evaluation"]["primary_metric"],
                "random_seed": seed,
                "cv_splits": folds,
                "search_iterations": int(config["model_training"]["search_iterations"]),
                "training_rows": len(training),
                "training_features": X_train.shape[1],
                "target_column": config["project"]["target_column"],
                "positive_rows": int((y_train == 1).sum()),
                "negative_rows": int((y_train == 0).sum()),
                "python_version": platform.python_version(),
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "scikit_learn_version": sklearn.__version__,
                "sqlalchemy_version": sqlalchemy.__version__,
                "xgboost_version": xgboost.__version__,
                "mlflow_version": mlflow.__version__,
            }
            params.update({f"best_{key}": value for key, value in best_parameters.items()})
            mlflow.log_params(params)
            mlflow.set_tags(
                {
                    "dataset.name": "IBM Telco Customer Churn",
                    "dataset.train_sha256": train_hash,
                    "dataset.source_sha256": source_dataset_hash,
                    "cv.threshold_for_plots": "0.5; Phase 8 selects threshold from OOF data",
                }
            )

            cv_metrics = {f"cv_{metric}_mean": float(row[f"{metric}_mean"]) for metric in METRICS}
            cv_metrics.update(
                {f"cv_{metric}_std": float(row[f"{metric}_std"]) for metric in METRICS}
            )
            mlflow.log_metrics({**cv_metrics, **oof_metrics})
            mlflow.log_artifact(str(config_path), artifact_path="configuration")
            mlflow.log_artifact(
                str(project_root / "requirements-train.txt"), artifact_path="environment"
            )
            mlflow.log_artifact(str(comparison_path), artifact_path="comparison")

            with tempfile.TemporaryDirectory(prefix="churn-mlflow-") as temp_dir:
                artifact_dir = Path(temp_dir)
                _save_artifacts(artifact_dir, model_name, y_train, oof_probabilities)
                for artifact in artifact_dir.iterdir():
                    mlflow.log_artifact(str(artifact), artifact_path="evaluation")

            mlflow.sklearn.log_model(
                sk_model=fitted_model,
                name="model",
                signature=signature,
                input_example=input_example,
                code_paths=[str(project_root / "src")],
                pip_requirements=str(project_root / "requirements-train.txt"),
            )
        print(f"Logged {model_name}: run_id={active_run.info.run_id}")

    print(f"MLflow experiment: {config['mlflow']['experiment_name']}")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    return run_ids


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=root / "data/processed/train.csv")
    parser.add_argument(
        "--comparison",
        type=Path,
        default=root / "reports/generated/model_comparison.csv",
    )
    parser.add_argument("--config", type=Path, default=root / "configs/base.yaml")
    args = parser.parse_args()
    track_experiments(root, args.train, args.comparison, args.config)


if __name__ == "__main__":
    main()
