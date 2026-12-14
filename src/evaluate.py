"""Select a churn threshold from OOF training predictions and evaluate once on test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data import prepare_features_target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _set_tracking_uri(project_root: Path, uri: str) -> None:
    if uri.startswith("sqlite:///"):
        database = Path(uri.removeprefix("sqlite:///"))
        if not database.is_absolute():
            database = project_root / database
        mlflow.set_tracking_uri(f"sqlite:///{database.resolve().as_posix()}")
        return
    if "://" not in uri:
        tracking_path = Path(uri)
        if not tracking_path.is_absolute():
            tracking_path = project_root / tracking_path
        uri = tracking_path.resolve().as_uri()
    mlflow.set_tracking_uri(uri)


def _select_threshold(
    actual: np.ndarray,
    probabilities: np.ndarray,
    strategy: str,
) -> tuple[float, dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(actual, probabilities)
    if len(thresholds) == 0:
        raise ValueError("OOF probabilities do not contain any usable thresholds")

    if strategy == "maximize_f1":
        scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    elif strategy == "maximize_recall":
        scores = recall[:-1]
    else:
        raise ValueError("threshold_strategy must be 'maximize_f1' or 'maximize_recall'")

    best_score = float(np.max(scores))
    # Thresholds are ascending; choosing the first tied optimum favors earlier detection.
    best_index = int(np.flatnonzero(np.isclose(scores, best_score))[0])
    threshold = float(thresholds[best_index])
    predictions = (probabilities >= threshold).astype("int8")
    selected_metrics = {
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
    }
    return threshold, selected_metrics


def _write_plots(
    output_dir: Path,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    threshold: float,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "final_confusion_matrix.png",
        output_dir / "final_roc_curve.png",
        output_dir / "final_precision_recall_curve.png",
    ]

    display = ConfusionMatrixDisplay(
        confusion_matrix(y_true, predictions, labels=[0, 1]),
        display_labels=["No churn", "Churn"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Final test confusion matrix (threshold={threshold:.4f})")
    plt.tight_layout()
    plt.savefig(paths[0], dpi=150)
    plt.close()

    false_positive, true_positive, _ = roc_curve(y_true, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(
        false_positive,
        true_positive,
        label=f"ROC-AUC={roc_auc_score(y_true, probabilities):.3f}",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Final test ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(paths[1], dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(
        recall,
        precision,
        label=f"Average precision={average_precision_score(y_true, probabilities):.3f}",
    )
    plt.axhline(float(np.mean(y_true)), linestyle="--", color="gray", label="Churn prevalence")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Final test precision-recall curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(paths[2], dpi=150)
    plt.close()
    return paths


def evaluate_final_model(
    project_root: Path,
    train_path: Path,
    test_path: Path,
    comparison_path: Path,
    config_path: Path,
    report_path: Path,
    metadata_path: Path,
) -> dict[str, Any]:
    """Freeze an OOF-selected threshold, then score the held-out test partition once."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    comparison = pd.read_csv(comparison_path)
    primary_metric = str(config["evaluation"]["primary_metric"])
    candidate_rows = comparison.loc[comparison["model"].ne("dummy_prior")]
    if candidate_rows.empty or f"{primary_metric}_mean" not in candidate_rows:
        raise ValueError("Model comparison has no learned model with the configured metric")
    best_row = candidate_rows.sort_values(f"{primary_metric}_mean", ascending=False).iloc[0]
    model_name = str(best_row["model"])

    train = pd.read_csv(train_path)
    X_train, y_train = prepare_features_target(train)
    _set_tracking_uri(project_root, str(config["mlflow"]["tracking_uri"]))
    client = MlflowClient()
    experiment = client.get_experiment_by_name(config["mlflow"]["experiment_name"])
    if experiment is None:
        raise ValueError("MLflow experiment not found; run Phase 7 tracking first")
    experiment_runs = client.search_runs(
        [experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=1000
    )
    already_evaluated = [
        run
        for run in experiment_runs
        if run.info.status == "FINISHED"
        and run.data.tags.get("evaluation.stage") == "final_holdout"
    ]
    if already_evaluated:
        raise ValueError(
            "A completed final holdout evaluation already exists in this MLflow experiment; "
            "the test set is reserved for a single final evaluation."
        )
    candidate_runs = [
        run
        for run in experiment_runs
        if run.info.run_name == model_name and run.info.status == "FINISHED"
    ]
    if not candidate_runs:
        raise ValueError(f"No finished MLflow run found for selected model {model_name!r}")
    model_run = candidate_runs[0]

    oof_path = client.download_artifacts(
        model_run.info.run_id, "evaluation/out_of_fold_predictions.csv"
    )
    oof = pd.read_csv(oof_path)
    actual_train = y_train.to_numpy(dtype="int8")
    if not np.array_equal(oof["actual_churn"].to_numpy(dtype="int8"), actual_train):
        raise ValueError("MLflow OOF labels do not match the current training partition")
    oof_probabilities = oof["oof_churn_probability"].to_numpy(dtype="float64")
    strategy = str(config["evaluation"].get("threshold_strategy", "maximize_f1"))
    threshold, threshold_metrics = _select_threshold(actual_train, oof_probabilities, strategy)
    threshold_metadata = {
        "model_name": model_name,
        "mlflow_run_id": model_run.info.run_id,
        "model_uri": f"runs:/{model_run.info.run_id}/model",
        "target_column": config["project"]["target_column"],
        "threshold": threshold,
        "threshold_strategy": strategy,
        "threshold_source": "training_out_of_fold_predictions",
        "threshold_selection_metrics": threshold_metrics,
        "training_sha256": _sha256(train_path),
        "test_set_policy": config["evaluation"]["test_set_policy"],
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(threshold_metadata, indent=2) + "\n", encoding="utf-8")

    # Threshold is now frozen. This is the only point where test.csv is opened.
    test = pd.read_csv(test_path)
    X_test, y_test = prepare_features_target(test)
    model = mlflow.sklearn.load_model(threshold_metadata["model_uri"])
    probabilities = model.predict_proba(X_test)[:, 1]
    actual_test = y_test.to_numpy(dtype="int8")
    predictions = (probabilities >= threshold).astype("int8")
    matrix = confusion_matrix(actual_test, predictions, labels=[0, 1])
    test_metrics = {
        "roc_auc": float(roc_auc_score(actual_test, probabilities)),
        "average_precision": float(average_precision_score(actual_test, probabilities)),
        "accuracy": float(accuracy_score(actual_test, predictions)),
        "precision": float(precision_score(actual_test, predictions, zero_division=0)),
        "recall": float(recall_score(actual_test, predictions, zero_division=0)),
        "f1": float(f1_score(actual_test, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual_test, predictions)),
    }
    final_report = {
        **threshold_metadata,
        "test_sha256": _sha256(test_path),
        "test_rows": len(test),
        "test_churn_rate": float(y_test.mean()),
        "test_metrics": test_metrics,
        "confusion_matrix_labels": ["No churn", "Churn"],
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_counts": {
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
        },
        "classification_report": classification_report(
            actual_test,
            predictions,
            labels=[0, 1],
            target_names=["No churn", "Churn"],
            output_dict=True,
            zero_division=0,
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    plot_paths = _write_plots(
        report_path.parent, actual_test, probabilities, predictions, threshold
    )

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="final_test_evaluation",
    ):
        mlflow.log_params(
            {
                "selected_model": model_name,
                "selected_model_run_id": model_run.info.run_id,
                "threshold_strategy": strategy,
                "selected_threshold": threshold,
                "threshold_source": "training_out_of_fold_predictions",
                "test_rows": len(test),
            }
        )
        mlflow.set_tags(
            {
                "evaluation.stage": "final_holdout",
                "evaluation.test_used_for_selection": "false",
                "dataset.test_sha256": final_report["test_sha256"],
            }
        )
        mlflow.log_metrics(
            {
                **{f"test_{name}": value for name, value in test_metrics.items()},
                **{f"threshold_oof_{name}": value for name, value in threshold_metrics.items()},
            }
        )
        mlflow.log_artifact(str(report_path), artifact_path="final_evaluation")
        mlflow.log_artifact(str(metadata_path), artifact_path="production_metadata")
        for plot_path in plot_paths:
            mlflow.log_artifact(str(plot_path), artifact_path="final_evaluation")

    print(f"Selected model: {model_name}")
    print(f"Threshold ({strategy}, training OOF only): {threshold:.6f}")
    print(f"Final test metrics: {json.dumps(test_metrics, sort_keys=True)}")
    print(f"Evaluation report: {report_path}")
    print(f"Production metadata: {metadata_path}")
    return final_report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=root / "data/processed/train.csv")
    parser.add_argument("--test", type=Path, default=root / "data/processed/test.csv")
    parser.add_argument(
        "--comparison", type=Path, default=root / "reports/generated/model_comparison.csv"
    )
    parser.add_argument("--config", type=Path, default=root / "configs/base.yaml")
    parser.add_argument(
        "--report", type=Path, default=root / "reports/generated/final_evaluation.json"
    )
    parser.add_argument("--metadata", type=Path, default=root / "models/production_metadata.json")
    args = parser.parse_args()
    evaluate_final_model(
        root,
        args.train,
        args.test,
        args.comparison,
        args.config,
        args.report,
        args.metadata,
    )


if __name__ == "__main__":
    main()
