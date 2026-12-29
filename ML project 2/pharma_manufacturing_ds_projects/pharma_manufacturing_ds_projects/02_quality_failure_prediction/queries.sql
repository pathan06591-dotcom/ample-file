-- MySQL 8.0. Run from this folder: mysql --local-infile=1 -u root -p < queries.sql
CREATE DATABASE IF NOT EXISTS pharma_mfg;
USE pharma_mfg;
DROP TABLE IF EXISTS quality_failure_prediction;
CREATE TABLE quality_failure_prediction (
  `batch_id` VARCHAR(50),
  `test_date` DATE,
  `line` VARCHAR(50),
  `shift` VARCHAR(50),
  `hardness_n` DECIMAL(10,2),
  `friability_pct` DECIMAL(10,2),
  `disintegration_min` DECIMAL(10,2),
  `assay_pct` DECIMAL(10,2),
  `humidity_pct` DECIMAL(10,2),
  `failed` INT
);
LOAD DATA LOCAL INFILE 'data.csv' INTO TABLE quality_failure_prediction
FIELDS TERMINATED BY ',' LINES TERMINATED BY '\n' IGNORE 1 LINES;

-- Query 1
SELECT line, shift, COUNT(*) AS batches, ROUND(100*AVG(failed),2) AS failure_pct FROM quality_failure_prediction GROUP BY line, shift ORDER BY failure_pct DESC;

-- Query 2
SELECT CASE WHEN humidity_pct<40 THEN 'Low' WHEN humidity_pct<=50 THEN 'Normal' ELSE 'High' END AS humidity_band, ROUND(100*AVG(failed),2) AS failure_pct FROM quality_failure_prediction GROUP BY humidity_band;
