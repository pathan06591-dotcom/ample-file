# Quality Test Failure Prediction

**Business question:** Which batches are at high risk of failing quality control?

**Method:** Random forest classification with permutation importance

**Data:** `data.csv`, 4,000 rows. Synthetic, generated for practice.

**Columns:** batch_id, test_date, line, shift, hardness_n, friability_pct, disintegration_min, assay_pct, humidity_pct, failed

## Run
    python analysis.py
Results are saved in `outputs/`.

## SQL
`queries.sql` creates the table, loads the data and runs two analysis queries (MySQL 8.0).

## Power BI dashboard (build in Power BI Desktop)
Card: failure/risk rate. Bar: rate by line or machine. Line: rate by month. Table: highest-risk records.
