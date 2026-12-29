# Tablet Press Predictive Maintenance

**Business question:** Which machine readings warn of a breakdown in the next 7 days?

**Method:** Random forest classification with permutation importance

**Data:** `data.csv`, 6,000 rows. Synthetic, generated for practice.

**Columns:** reading_id, reading_date, machine_id, vibration_mm_s, motor_temp_c, current_amp, hours_since_service, failure_within_7d

## Run
    python analysis.py
Results are saved in `outputs/`.

## SQL
`queries.sql` creates the table, loads the data and runs two analysis queries (MySQL 8.0).

## Power BI dashboard (build in Power BI Desktop)
Card: failure/risk rate. Bar: rate by line or machine. Line: rate by month. Table: highest-risk records.
