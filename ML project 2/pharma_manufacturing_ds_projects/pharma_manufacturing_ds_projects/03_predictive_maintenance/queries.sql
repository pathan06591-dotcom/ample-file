-- MySQL 8.0. Run from this folder: mysql --local-infile=1 -u root -p < queries.sql
CREATE DATABASE IF NOT EXISTS pharma_mfg;
USE pharma_mfg;
DROP TABLE IF EXISTS predictive_maintenance;
CREATE TABLE predictive_maintenance (
  `reading_id` VARCHAR(50),
  `reading_date` DATE,
  `machine_id` VARCHAR(50),
  `vibration_mm_s` DECIMAL(10,2),
  `motor_temp_c` DECIMAL(10,2),
  `current_amp` DECIMAL(10,2),
  `hours_since_service` INT,
  `failure_within_7d` INT
);
LOAD DATA LOCAL INFILE 'data.csv' INTO TABLE predictive_maintenance
FIELDS TERMINATED BY ',' LINES TERMINATED BY '\n' IGNORE 1 LINES;

-- Query 1
SELECT machine_id, COUNT(*) AS readings, SUM(failure_within_7d) AS risk_events, ROUND(AVG(vibration_mm_s),2) AS avg_vibration FROM predictive_maintenance GROUP BY machine_id ORDER BY risk_events DESC;

-- Query 2
SELECT FLOOR(hours_since_service/200)*200 AS hours_band, ROUND(100*AVG(failure_within_7d),2) AS risk_pct FROM predictive_maintenance GROUP BY hours_band ORDER BY hours_band;
