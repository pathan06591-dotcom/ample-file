# Supplier Quality Scorecard

**Business question:** Which raw material suppliers carry the most quality and delivery risk?

**Method:** Weighted risk score

**Data:** `data.csv`, 2,500 rows. Synthetic, generated for practice.

**Columns:** lot_id, received_date, supplier, material, lead_time_days, purity_pct, moisture_pct, rejected

## Run
    python analysis.py
Results are saved in `outputs/`.

## SQL
`queries.sql` creates the table, loads the data and runs two analysis queries (MySQL 8.0).

## Power BI dashboard (build in Power BI Desktop)
Load outputs/supplier_scorecard.csv. Bar: risk score. Table: scorecard. Slicer: supplier.
