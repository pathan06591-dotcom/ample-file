# Drug Demand Forecasting

**Business question:** How many units of each product should we plan to make?

**Method:** Linear trend plus monthly seasonality, tested on the last 12 months

**Data:** `data.csv`, 300 rows. Synthetic, generated for practice.

**Columns:** month, product, units_thousand

## Run
    python analysis.py
Results are saved in `outputs/`.

## SQL
`queries.sql` creates the table, loads the data and runs two analysis queries (MySQL 8.0).

## Power BI dashboard (build in Power BI Desktop)
Line: actual and forecast units (append outputs/forecast.csv). Slicer: product. Card: total units.
