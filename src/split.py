"""Create reproducible stratified train/test partitions from the raw sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data import load_and_clean_data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_data(
    cleaned: pd.DataFrame,
    *,
    test_size: float,
    random_seed: int,
    target_column: str,
    shuffle: bool = True,
    identifier_column: str = "customerID",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cleaned records with stratification and retained audit IDs."""
    required = {target_column, identifier_column}
    missing = required - set(cleaned.columns)
    if missing:
        raise ValueError(f"Cleaned data is missing required columns: {sorted(missing)}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if cleaned[identifier_column].isna().any() or not cleaned[identifier_column].is_unique:
        raise ValueError("Customer identifiers must be present and unique before splitting")

    train, test = train_test_split(
        cleaned,
        test_size=test_size,
        random_state=random_seed,
        shuffle=shuffle,
        stratify=cleaned[target_column],
    )
    train = train.sort_index().reset_index(drop=True)
    test = test.sort_index().reset_index(drop=True)

    train_ids = set(train[identifier_column])
    test_ids = set(test[identifier_column])
    if train_ids & test_ids:
        raise RuntimeError("Customer IDs overlap between training and test partitions")
    if len(train) + len(test) != len(cleaned):
        raise RuntimeError("Split row counts do not add up to the input row count")
    if train[target_column].nunique() != cleaned[target_column].nunique():
        raise RuntimeError("Training partition does not contain every target class")
    if test[target_column].nunique() != cleaned[target_column].nunique():
        raise RuntimeError("Test partition does not contain every target class")
    return train, test


def _counts(frame: pd.DataFrame, target_column: str) -> dict[str, int]:
    return {
        str(int(label)): int(count)
        for label, count in frame[target_column].value_counts().sort_index().items()
    }


def create_split(
    project_root: Path,
    *,
    input_path: Path | None = None,
    train_path: Path | None = None,
    test_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    config_path = project_root / "configs" / "base.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    split_config = config["reproducibility"]
    target_column = config["project"]["target_column"]

    input_path = input_path or project_root / "data/raw/Telco-Customer-Churn.csv"
    train_path = train_path or project_root / "data/processed/train.csv"
    test_path = test_path or project_root / "data/processed/test.csv"
    manifest_path = manifest_path or project_root / "reports/generated/split_manifest.json"

    cleaned, cleaning_report = load_and_clean_data(input_path)
    train, test = split_data(
        cleaned,
        test_size=float(split_config["test_size"]),
        random_seed=int(split_config["random_seed"]),
        target_column=target_column,
        shuffle=bool(split_config["shuffle"]),
        identifier_column=cleaning_report["identifier_column"],
    )

    for output_path in [train_path, test_path, manifest_path]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    manifest: dict[str, Any] = {
        "input_file": str(input_path),
        "input_sha256": sha256_file(input_path),
        "target_column": target_column,
        "identifier_column": cleaning_report["identifier_column"],
        "test_size": float(split_config["test_size"]),
        "random_seed": int(split_config["random_seed"]),
        "stratified": True,
        "shuffle": bool(split_config["shuffle"]),
        "input_rows": len(cleaned),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_target_counts": _counts(train, target_column),
        "test_target_counts": _counts(test, target_column),
        "train_file_sha256": sha256_file(train_path),
        "test_file_sha256": sha256_file(test_path),
        "test_set_policy": config["evaluation"]["test_set_policy"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--train-output", type=Path, default=None)
    parser.add_argument("--test-output", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()
    manifest = create_split(
        project_root,
        input_path=args.input,
        train_path=args.train_output,
        test_path=args.test_output,
        manifest_path=args.manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
