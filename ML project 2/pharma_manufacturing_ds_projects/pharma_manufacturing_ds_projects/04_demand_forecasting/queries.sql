-- MySQL 8.0. Run from this folder: mysql --local-infile=1 -u root -p < queries.sql
CREATE DATABASE IF NOT EXISTS pharma_mfg;
USE pharma_mfg;
DROP TABLE IF EXISTS demand_forecasting;
CREATE TABLE demand_forecasting (
  `month` DATE,
  `product` VARCHAR(50),
  `units_thousand` INT
);
LOAD DATA LOCAL INFILE 'data.csv' INTO TABLE demand_forecasting
FIELDS TERMINATED BY ',' LINES TERMINATED BY '\n' IGNORE 1 LINES;

-- Query 1
SELECT product, YEAR(month) AS yr, SUM(units_thousand) AS total_units FROM demand_forecasting GROUP BY product, yr ORDER BY product, yr;

-- Query 2
SELECT product, month, units_thousand, ROUND(AVG(units_thousand) OVER (PARTITION BY product ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),1) AS rolling_3m FROM demand_forecasting;
