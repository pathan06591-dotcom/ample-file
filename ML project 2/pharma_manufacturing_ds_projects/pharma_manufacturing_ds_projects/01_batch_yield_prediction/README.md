# Batch Yield Prediction

**Business question:** Which process settings lower batch yield, and can we predict yield before the batch ends?

**Method:** Random forest regression with permutation importance

**Data:** `data.csv`, 3,000 rows. Synthetic, generated for practice.

**Columns:** batch_id, mfg_date, product, granulation_temp_c, mixing_time_min, moisture_pct, compression_force_kn, press_speed_rpm, yield_pct

## Run
    python analysis.py
Results are saved in `outputs/`.

## SQL
`queries.sql` creates the table, loads the data and runs two analysis queries (MySQL 8.0).

## Power BI dashboard (build in Power BI Desktop)
Card: average yield. Line: yield by month. Bar: yield by product. Scatter: granulation temperature vs yield.
