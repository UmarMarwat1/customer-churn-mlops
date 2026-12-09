# Dataset provenance

- Dataset: IBM Telco Customer Churn sample (`Telco-Customer-Churn.csv`)
- Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Source file: `data/Telco-Customer-Churn.csv`
- Local file: `data/raw/Telco-Customer-Churn.csv`
- Retrieved: 2026-12-09
- Expected dimensions: 7,043 rows by 21 columns
- License and redistribution terms: verify the source repository's terms before redistribution.

The raw CSV is preserved as downloaded. EDA identified 11 blank `TotalCharges` values represented as whitespace, despite pandas reporting no nulls when reading the raw strings. These are customers with zero tenure in the sample and will be investigated explicitly in the cleaning phase. No rows or values have been modified in the raw file.

The SHA-256 checksum is recorded in the Phase 2 completion notes and can be regenerated with `Get-FileHash data/raw/Telco-Customer-Churn.csv -Algorithm SHA256` in PowerShell.

SHA-256: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`

