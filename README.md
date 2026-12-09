# Customer Churn Prediction with MLOps

Phase 1 establishes the reproducible project skeleton and local Python environment for the IBM Telco Customer Churn implementation plan.

## Planned capabilities

- Reproducible data cleaning and feature engineering.
- Stratified train/test split with an untouched test set.
- Dummy baseline, Logistic Regression, Random Forest, and XGBoost comparison using shared stratified folds.
- MLflow experiment tracking and saved production metadata.
- Threshold selection from training out-of-fold predictions only.
- SHAP explanations on transformed feature names.
- FastAPI serving, Docker packaging, pytest coverage, GitHub Actions, and documentation.

## Phase 1 status

The repository skeleton, configuration, dependency files, Git repository, and Python virtual environment are created. Later phases will add the implementation and data artifacts incrementally.

## Environment assumptions

- Windows with PowerShell.
- Python 3.14.x available through the `py` launcher.
- Git available on `PATH`.
- Docker available for a later container verification phase.

## Reproducibility defaults

The initial configuration is kept in `configs/base.yaml`. It records the random seed, split size, cross-validation fold count, target column, and the intended threshold-selection rule. These values will be consumed by later phases.

