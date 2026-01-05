CREATE DATABASE IF NOT EXISTS grievance_db;
USE grievance_db;

CREATE TABLE petitions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    petition TEXT NOT NULL,
    claims TEXT,
    guidance TEXT,
    assessment TEXT,
    status VARCHAR(50) DEFAULT 'Pending',
    officer_report TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    language VARCHAR(10) DEFAULT 'eng'
);