-- MySQL 8.0. Run from this folder: mysql --local-infile=1 -u root -p < queries.sql
CREATE DATABASE IF NOT EXISTS pharma_mfg;
USE pharma_mfg;
DROP TABLE IF EXISTS supplier_quality_scorecard;
CREATE TABLE supplier_quality_scorecard (
  `lot_id` VARCHAR(50),
  `received_date` DATE,
  `supplier` VARCHAR(50),
  `material` VARCHAR(50),
  `lead_time_days` INT,
  `purity_pct` DECIMAL(10,2),
  `moisture_pct` DECIMAL(10,2),
  `rejected` INT
);
LOAD DATA LOCAL INFILE 'data.csv' INTO TABLE supplier_quality_scorecard
FIELDS TERMINATED BY ',' LINES TERMINATED BY '\n' IGNORE 1 LINES;

-- Query 1
SELECT supplier, COUNT(*) AS lots, ROUND(100*AVG(rejected),2) AS rejection_pct, ROUND(AVG(lead_time_days),1) AS avg_lead_days FROM supplier_quality_scorecard GROUP BY supplier ORDER BY rejection_pct DESC;

-- Query 2
SELECT material, supplier, ROUND(AVG(purity_pct),2) AS avg_purity, RANK() OVER (PARTITION BY material ORDER BY AVG(purity_pct) DESC) AS purity_rank FROM supplier_quality_scorecard GROUP BY material, supplier;
