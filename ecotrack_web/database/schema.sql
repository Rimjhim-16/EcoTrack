-- EcoTrack database. Run: mysql -u root -p < database/schema.sql
-- WARNING: re-running this file drops and recreates all tables (fresh demo state).
CREATE DATABASE IF NOT EXISTS ecotrack_db CHARACTER SET utf8mb4;
USE ecotrack_db;

DROP TABLE IF EXISTS waste_records;
DROP TABLE IF EXISTS simulated_bins;
DROP TABLE IF EXISTS users;

CREATE TABLE users (
  user_id INT AUTO_INCREMENT PRIMARY KEY,
  username VARCHAR(100) NOT NULL,
  total_eco_points INT NOT NULL DEFAULT 0,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE waste_records (
  record_id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  image_filename VARCHAR(255) NOT NULL,
  predicted_category VARCHAR(50) NOT NULL,
  confidence_score FLOAT NOT NULL,
  recommended_bin VARCHAR(100) NOT NULL,
  points_awarded INT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE TABLE simulated_bins (
  bin_id INT AUTO_INCREMENT PRIMARY KEY,
  bin_name VARCHAR(100) NOT NULL UNIQUE,
  waste_categories_accepted VARCHAR(150) NOT NULL,
  fill_percentage INT NOT NULL DEFAULT 0,
  status VARCHAR(30) NOT NULL DEFAULT 'Normal',
  last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

INSERT INTO users (username, total_eco_points) VALUES
  ('demo_user', 40),
  ('aarav', 185),
  ('meera', 120),
  ('kabir', 65);

-- Baseline levels (must match BASELINE in backend/app.py)
INSERT INTO simulated_bins (bin_name, waste_categories_accepted, fill_percentage, status) VALUES
  ('Blue Recyclable Bin', 'Plastic, Paper', 30, 'Normal'),
  ('Yellow Metal/Glass Bin', 'Metal, Glass', 20, 'Normal'),
  ('Green Organic/Compost Bin', 'Organic', 45, 'Normal'),
  ('Red Hazardous/E-Waste Bin', 'E-waste', 10, 'Normal'),
  ('Black General Waste Bin', 'Trash', 25, 'Normal');
