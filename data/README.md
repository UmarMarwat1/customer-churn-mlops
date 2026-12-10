# Dataset provenance

- Dataset: IBM Telco Customer Churn sample (`Telco-Customer-Churn.csv`)
- Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Source file: `data/Telco-Customer-Churn.csv`
- Local file: `data/raw/Telco-Customer-Churn.csv`
- Retrieved: 2026-12-09
- Expected dimensions: 7,043 rows by 21 columns
- License and redistribution terms: verify the source repository's terms before redistribution.
- SHA-256: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`

## Phase 3 cleaning decisions

- Read `TotalCharges` as text first, trim whitespace, and convert to numeric.
- Fill blank `TotalCharges` with zero only when `tenure == 0`; raise an error for any such blank with nonzero tenure.
- Map `Churn` from `No`/`Yes` to `0`/`1`.
- Validate the expected 21-column schema, unique customer IDs, numeric fields, target labels, and absence of missing values after cleaning.
- Remove exact duplicate rows if any are encountered, and record the number removed.
- Keep `customerID` in the cleaned audit dataset, but exclude it from the returned model feature matrix.
- Write processed data to `data/processed/telco_churn_clean.csv` and the validation report to `reports/generated/data_validation.json`.

The raw CSV remains unchanged. Both generated outputs are excluded from Git; the cleaning code and decisions are version controlled.

## Phase 4 split

`src/split.py` creates a reproducible stratified 80/20 split. It takes `random_seed`, `test_size`, and `shuffle` from `configs/base.yaml`, retains `customerID` in the saved partitions for audit traceability, and checks that train/test customer IDs do not overlap. The generated manifest records the configuration, partition row and target counts, and SHA-256 checksums. Modeling features must continue to exclude `customerID`. The held-out test partition is reserved for the single final evaluation phase.

Generated local outputs: `data/processed/train.csv`, `data/processed/test.csv`, and `reports/generated/split_manifest.json`. These are excluded from Git.
