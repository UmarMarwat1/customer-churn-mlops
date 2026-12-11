# Customer Churn Prediction with MLOps

Phases 1-6 establish the reproducible project skeleton, local Python environment, exploratory analysis, validated cleaning, stratified data partitions, model-specific preprocessing, and cross-validated model comparison for the IBM Telco Customer Churn implementation plan.

## Planned capabilities

- Reproducible data cleaning and feature engineering.
- Stratified train/test split with an untouched test set.
- Dummy baseline, Logistic Regression, Random Forest, and XGBoost comparison using shared stratified folds.
- MLflow experiment tracking and saved production metadata.
- Threshold selection from training out-of-fold predictions only.
- SHAP explanations on transformed feature names.
- FastAPI serving, Docker packaging, pytest coverage, GitHub Actions, and documentation.

## Progress

- Phase 1: repository skeleton, configuration, dependency files, Git repository, and Python virtual environment.
- Phase 2: IBM sample CSV saved under `data/raw/`, provenance and SHA-256 recorded in `data/README.md`, and EDA notebook completed in `notebooks/01_eda.ipynb`.
- Phase 3: reusable cleaning and validation implemented in `src/data.py`; processed data and a validation report are generated locally.
- Phase 4: reproducible stratified 80/20 train/test partitions are generated from the raw data using the seed and split size in `configs/base.yaml`; a split manifest records the configuration and file checksums.
- Phase 5: `src/features.py` adds customer service and tenure features and provides unfitted preprocessing pipelines for logistic regression and tree models. Fit each pipeline only within training data or a cross-validation fold.
- Phase 6: `src/train.py` compares a prior Dummy baseline, Logistic Regression, Random Forest, and XGBoost using shared shuffled stratified folds. Randomized search selects candidates by mean ROC-AUC; additional metrics and class-weight settings are compared on those folds. The script reads `train.csv` only and writes its comparison table under generated reports.
- The raw CSV is excluded from Git. The notebook keeps the source data unchanged.

## Environment assumptions

- Windows with PowerShell.
- Python 3.14.x available through the `py` launcher.
- Git available on `PATH`.
- Docker available for a later container verification phase.

## Reproducibility defaults

The initial configuration is kept in `configs/base.yaml`. It records the random seed, split size, cross-validation fold count, target column, and the intended threshold-selection rule. These values will be consumed by later phases.

## Phase 6 model comparison

Run `python -m src.train` from the repository root to compare the four classifiers. The search uses the configured seed, five shared stratified folds, eight randomized candidates per model, and one worker. It selects configurations by the configured ROC-AUC score and writes fold means, standard deviations, and selected parameters to `reports/generated/model_comparison.csv`. The script reads only the training partition; it does not inspect the held-out test partition.

## Data exploration

The source dataset has 7,043 rows and 21 columns, with 1,869 churn labels (`26.54%`). It has no duplicate records or customer IDs. Eleven whitespace-only `TotalCharges` entries occur at zero tenure and are represented as numeric zero in the processed data. The notebook includes churn distribution, contract, tenure, monthly-charge, and payment-method analyses. These rates describe the sample and do not imply causation.

