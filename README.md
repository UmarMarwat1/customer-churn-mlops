# Customer Churn Prediction with MLOps

Phases 1-8 establish the reproducible project skeleton, local Python environment, exploratory analysis, validated cleaning, stratified data partitions, model-specific preprocessing, cross-validated model comparison, MLflow tracking, and final threshold/test evaluation for the IBM Telco Customer Churn implementation plan.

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
- Phase 7: `src/tracking.py` records selected models and cross-validation/out-of-fold artifacts in MLflow.
- Phase 8: `src/evaluate.py` selects and freezes a threshold from training out-of-fold predictions, then evaluates the selected model on the held-out test set once.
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

## Phase 7 MLflow tracking

After running the Phase 6 comparison, run `python -m src.tracking` to create one MLflow run for the baseline and each selected classifier. Runs include cross-validation and out-of-fold metrics, selected parameters, dataset/configuration/environment provenance, confusion-matrix/ROC/precision-recall plots, out-of-fold predictions, and a fitted scikit-learn pipeline with an input example and signature. Local tracking metadata is stored in the ignored `mlflow.db`; artifacts go under the ignored `mlruns/` directory. Start the local UI with `mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`.

## Phase 8 final evaluation

Run `python -m src.evaluate` after Phases 6 and 7. The script selects the best learned model by the configured cross-validation metric, chooses the decision threshold from its stored training out-of-fold predictions, and freezes that threshold in `models/production_metadata.json` before opening `test.csv`. The default `maximize_f1` policy balances precision and recall as a practical proxy until business intervention costs are defined; `maximize_recall` is also supported. It then evaluates the selected MLflow model on the held-out test partition once and writes classification metrics, the classification report, confusion matrix, ROC/precision-recall plots, and test-data checksum to `reports/generated/`. The final holdout metrics and artifacts are logged as a separate MLflow run.

## Data exploration

The source dataset has 7,043 rows and 21 columns, with 1,869 churn labels (`26.54%`). It has no duplicate records or customer IDs. Eleven whitespace-only `TotalCharges` entries occur at zero tenure and are represented as numeric zero in the processed data. The notebook includes churn distribution, contract, tenure, monthly-charge, and payment-method analyses. These rates describe the sample and do not imply causation.

