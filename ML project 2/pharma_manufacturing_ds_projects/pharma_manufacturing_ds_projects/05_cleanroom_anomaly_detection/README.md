# Cleanroom Anomaly Detection

**Business question:** Which environmental readings are unusual and need investigation?

**Method:** Isolation Forest

**Data:** `data.csv`, 5,000 rows. Synthetic, generated for practice.

**Columns:** sample_id, sample_date, room, particle_count, temperature_c, humidity_pct, pressure_diff_pa

## Run
    python analysis.py
Results are saved in `outputs/`.

## SQL
`queries.sql` creates the table, loads the data and runs two analysis queries (MySQL 8.0).

## Power BI dashboard (build in Power BI Desktop)
Load outputs/anomalies.csv. Card: anomaly count. Bar: anomalies by room. Line: anomalies by month.
