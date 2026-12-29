-- MySQL 8.0. Run from this folder: mysql --local-infile=1 -u root -p < queries.sql
CREATE DATABASE IF NOT EXISTS pharma_mfg;
USE pharma_mfg;
DROP TABLE IF EXISTS cleanroom_anomaly_detection;
CREATE TABLE cleanroom_anomaly_detection (
  `sample_id` VARCHAR(50),
  `sample_date` DATE,
  `room` VARCHAR(50),
  `particle_count` INT,
  `temperature_c` DECIMAL(10,2),
  `humidity_pct` DECIMAL(10,2),
  `pressure_diff_pa` DECIMAL(10,2)
);
LOAD DATA LOCAL INFILE 'data.csv' INTO TABLE cleanroom_anomaly_detection
FIELDS TERMINATED BY ',' LINES TERMINATED BY '\n' IGNORE 1 LINES;

-- Query 1
SELECT room, COUNT(*) AS samples, ROUND(AVG(particle_count),0) AS avg_particles, MAX(particle_count) AS max_particles FROM cleanroom_anomaly_detection GROUP BY room;

-- Query 2
SELECT * FROM cleanroom_anomaly_detection WHERE particle_count>3500 OR pressure_diff_pa<10 ORDER BY sample_date;
