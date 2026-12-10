"""Feature engineering and leakage-safe preprocessing for Telco churn models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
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
]
SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
ENGINEERED_NUMERIC_FEATURES = ["total_services"]
ENGINEERED_CATEGORICAL_FEATURES = [
    "tenure_group",
    "has_internet",
    "has_phone_service",
    "is_month_to_month",
]


class TelcoFeatureEngineer(TransformerMixin, BaseEstimator):
    """Add service-count and tenure/contract indicators without using the target."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> TelcoFeatureEngineer:
        required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Input is missing required customer features: {missing}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("TelcoFeatureEngineer must be fitted before transform")
        missing = sorted(set(self.feature_names_in_) - set(X.columns))
        if missing:
            raise ValueError(f"Input is missing fitted customer features: {missing}")

        result = X.loc[:, self.feature_names_in_].copy()
        result["total_services"] = (
            result[SERVICE_COLUMNS].eq("Yes").sum(axis=1)
            + result["InternetService"].ne("No").astype("int8")
        ).astype("int8")
        result["tenure_group"] = pd.cut(
            pd.to_numeric(result["tenure"], errors="coerce"),
            bins=[-1, 12, 24, 48, np.inf],
            labels=["0-12", "13-24", "25-48", "49+"],
        )
        result["has_internet"] = result["InternetService"].ne("No")
        result["has_phone_service"] = result["PhoneService"].eq("Yes")
        result["is_month_to_month"] = result["Contract"].eq("Month-to-month")
        return result

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("TelcoFeatureEngineer must be fitted before requesting names")
        return np.asarray(
            list(self.feature_names_in_)
            + ENGINEERED_NUMERIC_FEATURES
            + ENGINEERED_CATEGORICAL_FEATURES,
            dtype=object,
        )


def make_preprocessor(model_type: str = "logistic") -> Pipeline:
    """Build an unfitted transformer; fit it only on a training partition/fold."""
    model_type = model_type.lower()
    if model_type not in {"logistic", "tree"}:
        raise ValueError("model_type must be 'logistic' or 'tree'")

    numeric_features = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
    categorical_features = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if model_type == "logistic":
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        [
            ("feature_engineering", TelcoFeatureEngineer()),
            ("preprocessing", columns),
        ]
    )
