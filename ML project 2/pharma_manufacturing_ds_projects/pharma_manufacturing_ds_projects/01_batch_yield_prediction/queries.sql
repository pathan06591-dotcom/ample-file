-- MySQL 8.0. Run from this folder: mysql --local-infile=1 -u root -p < queries.sql
CREATE DATABASE IF NOT EXISTS pharma_mfg;
USE pharma_mfg;
DROP TABLE IF EXISTS batch_yield_prediction;
CREATE TABLE batch_yield_prediction (
  `batch_id` VARCHAR(50),
  `mfg_date` DATE,
  `product` VARCHAR(50),
  `granulation_temp_c` DECIMAL(10,2),
  `mixing_time_min` DECIMAL(10,2),
  `moisture_pct` DECIMAL(10,2),
  `compression_force_kn` DECIMAL(10,2),
  `press_speed_rpm` DECIMAL(10,2),
  `yield_pct` DECIMAL(10,2)
);
LOAD DATA LOCAL INFILE 'data.csv' INTO TABLE batch_yield_prediction
FIELDS TERMINATED BY ',' LINES TERMINATED BY '\n' IGNORE 1 LINES;

-- Query 1
SELECT product, COUNT(*) AS batches, ROUND(AVG(yield_pct),2) AS avg_yield FROM batch_yield_prediction GROUP BY product ORDER BY avg_yield;

-- Query 2
SELECT DATE_FORMAT(mfg_date,'%Y-%m') AS month, ROUND(AVG(yield_pct),2) AS avg_yield, SUM(yield_pct<90) AS low_yield_batches FROM batch_yield_prediction GROUP BY month ORDER BY month;
