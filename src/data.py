"""Load, clean, and validate the raw IBM Telco churn sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a validated cleaned copy and an audit report; never mutate ``raw``."""
    if list(raw.columns) != EXPECTED_COLUMNS:
        missing = sorted(set(EXPECTED_COLUMNS) - set(raw.columns))
        extra = sorted(set(raw.columns) - set(EXPECTED_COLUMNS))
        raise ValueError(f"Unexpected input schema; missing={missing}, extra={extra}")

    df = raw.copy(deep=True)
    original_rows = len(df)
    exact_duplicate_rows = int(df.duplicated().sum())
    if exact_duplicate_rows:
        df = df.drop_duplicates().copy()

    if df["customerID"].isna().any() or not df["customerID"].is_unique:
        raise ValueError("customerID must be present and unique after duplicate removal")

    raw_total = df["TotalCharges"].astype("string").str.strip()
    blank_total = raw_total.eq("") | raw_total.isna()
    blank_count = int(blank_total.sum())
    invalid_blank_rows = blank_total & df["tenure"].ne(0)
    if invalid_blank_rows.any():
        ids = df.loc[invalid_blank_rows, "customerID"].astype(str).tolist()[:10]
        raise ValueError(
            "Blank TotalCharges values were found for customers with nonzero tenure; "
            f"sample customerIDs={ids}"
        )

    df["TotalCharges"] = pd.to_numeric(raw_total.mask(blank_total, "0"), errors="coerce")
    if df["TotalCharges"].isna().any():
        bad_rows = df.loc[df["TotalCharges"].isna(), "customerID"].astype(str).tolist()[:10]
        raise ValueError(f"TotalCharges contains nonnumeric values; sample customerIDs={bad_rows}")

    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            raise ValueError(f"Required numeric column {column!r} contains missing values")

    target_values = set(df["Churn"].dropna().unique())
    if target_values != {"Yes", "No"} or df["Churn"].isna().any():
        raise ValueError(f"Churn must contain only 'Yes' and 'No'; found={target_values}")
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1}).astype("int8")

    missing_by_column = df.isna().sum()
    if missing_by_column.any():
        remaining = missing_by_column[missing_by_column.gt(0)].to_dict()
        raise ValueError(f"Unexpected missing values remain: {remaining}")

    report: dict[str, Any] = {
        "input_rows": original_rows,
        "output_rows": len(df),
        "input_columns": len(raw.columns),
        "output_columns": len(df.columns),
        "exact_duplicate_rows_removed": exact_duplicate_rows,
        "blank_totalcharges_filled_with_zero": blank_count,
        "blank_totalcharges_all_zero_tenure": bool((df.loc[blank_total, "tenure"] == 0).all()),
        "target_mapping": {"No": 0, "Yes": 1},
        "identifier_column": "customerID",
        "target_column": "Churn",
        "missing_values_after_cleaning": {str(k): int(v) for k, v in missing_by_column.items()},
        "target_counts": {
            str(int(k)): int(v)
            for k, v in df["Churn"].value_counts().sort_index().items()
        },
        "numeric_dtypes": {
            name: str(df[name].dtype)
            for name in ["tenure", "MonthlyCharges", "TotalCharges"]
        },
    }
    return df, report


def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the raw CSV with TotalCharges preserved as text, then clean it."""
    raw = pd.read_csv(path, dtype={"TotalCharges": "string"})
    return clean_data(raw)


def prepare_features_target(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs and target, excluding the customer identifier."""
    if "Churn" not in cleaned or "customerID" not in cleaned:
        raise ValueError("Cleaned data must include customerID and Churn columns")
    y = cleaned["Churn"].copy()
    X = cleaned.drop(columns=["customerID", "Churn"]).copy()
    return X, y


def run_pipeline(raw_path: Path, output_path: Path, report_path: Path) -> dict[str, Any]:
    cleaned, report = load_and_clean_data(raw_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data/raw/Telco-Customer-Churn.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data/processed/telco_churn_clean.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=project_root / "reports/generated/data_validation.json",
    )
    args = parser.parse_args()
    report = run_pipeline(args.input, args.output, args.report)
    print(json.dumps(report, indent=2))
    print(f"Cleaned data written to: {args.output}")
    print(f"Validation report written to: {args.report}")


if __name__ == "__main__":
    main()
