# 🛡️ Financial Fraud Detection System

> **AIML Project** — End-to-end machine learning pipeline for real-time financial fraud detection with an interactive Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📋 Project Overview

This project builds a **production-grade Financial Fraud Detection System** covering the complete ML lifecycle:

| Component | Description |
|---|---|
| **ETL Pipeline** | Extract-Transform-Load with SQLite persistence |
| **Feature Engineering** | Time features, categorical encoding, velocity features |
| **4 ML Models** | Logistic Regression, Random Forest, XGBoost, Isolation Forest |
| **Real-Time Monitor** | Streaming simulation with fraud alerting |
| **Streamlit Dashboard** | 9-tab interactive visualization app |
| **Submission Report** | Auto-generated comprehensive Markdown report |

---

## 🗂️ Project Structure

```
project/
├── app.py                    ← Streamlit dashboard (main entry point)
├── requirements.txt          ← Dependencies
├── README.md                 ← This file
│
├── src/
│   ├── data_generator.py     ← Synthetic dataset generator (50K+ records)
│   ├── etl_pipeline.py       ← ETL: Extract → Transform → Load (SQLite)
│   ├── feature_engineering.py← Feature creation + encoding + scaling
│   ├── model_trainer.py      ← 4-model trainer with SHAP importance
│   ├── real_time_monitor.py  ← Streaming simulator + alerting + adaptive learning
│   └── report_generator.py   ← Auto-generates submission report
│
├── models/                   ← Trained model files (created at runtime)
├── data/                     ← Data files (created at runtime)
└── report/                   ← Submission report (created at runtime)
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch Dashboard

```bash
streamlit run app.py
```

### 3. Run the Pipeline

Click **🚀 Run Full Pipeline** in the sidebar. This will:
1. Generate 30,000 synthetic transactions
2. Run ETL and save to SQLite
3. Engineer 13 features
4. Train all 4 models
5. Generate the submission report

---

## 🤖 Models

| Model | Type | Strength |
|---|---|---|
| Logistic Regression | Supervised | Interpretable baseline |
| Random Forest | Supervised Ensemble | Robust, handles imbalance |
| **XGBoost** ✅ | Supervised Gradient Boosting | **Best performer** |
| Isolation Forest | Unsupervised Anomaly | Detects novel fraud patterns |

---

## 📊 Dashboard Tabs

| Tab | Content |
|---|---|
| 📊 Overview | KPI cards, fraud distribution, amount histogram |
| 🗂️ Data Explorer | Filterable transaction table with CSV export |
| 🔍 EDA | Heatmaps, boxplots, correlation matrix, fraud by location/merchant |
| ⚙️ Features | SHAP feature importance + PySpark VectorAssembler code |
| 🤖 Models | ROC curves, PR curves, confusion matrices for all 4 models |
| 📡 Real-Time | Live streaming feed, gauge, alert log, adaptive retraining |
| 🎯 Anomaly Scores | Scatter plot, anomaly distribution, top-risk transactions |
| 🌍 Geo Heatmap | World map + city bar charts of fraud distribution |
| 📋 Report | Embedded full submission report with download |

---

## 📁 Dataset

**Synthetic Dataset (default)**
- 30,000–100,000 transactions generated on-the-fly
- Realistic fraud patterns (late-night, high-risk locations, merchants)
- ~6% fraud rate

**Kaggle Dataset (optional)**
- URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Upload `creditcard.csv` via the dashboard sidebar
- 284,807 real European credit card transactions

---

## 🏗️ Architecture

```
Raw Data ──→ ETL Pipeline ──→ Feature Engineering ──→ Model Training
                 │                    │                      │
                 ▼                    ▼                      ▼
            SQLite DB         Saved Artifacts           best_model.pkl
                                                              │
                                                             ▼
              Stream Simulator ──→ FraudPredictor ──→ AlertSystem
                                                              │
                                                             ▼
                                                    Streamlit Dashboard
```

**Production Architecture (PySpark + Kafka):**

```
Kafka Topic (transactions)
        │
        ▼
Spark Streaming (readStream)
        │
        ▼
Feature Pipeline (PipelineModel)
        │
        ▼
MLlib Model (RandomForestClassificationModel)
        │
        ├── Fraud → Kafka Topic (fraud-alerts) → Email/SMS/SIEM
        └── Legit → Pass through
```

---

## 📦 Dependencies

```
pandas, numpy, scikit-learn, xgboost, imbalanced-learn
streamlit, plotly, altair, seaborn
shap, joblib, faker, tqdm
```

Optional (production):
```
pyspark>=3.5.0   (requires Java 8+)
kafka-python     (for real Kafka integration)
```

---

## 📄 Report

The submission report is auto-generated at `report/fraud_detection_report.md` after running the pipeline. It covers:

- Introduction & Problem Statement
- Dataset Description & Source
- Methodology (ETL, Feature Engineering, Algorithms)
- Model Training & Evaluation Results
- Real-Time Monitoring Implementation
- Dashboard Features
- Results & Analysis
- Challenges & Limitations
- Future Enhancements
- Conclusion & Code References

---

## 🚀 Future Enhancements

- Graph Neural Networks for money mule detection
- Federated learning across institutions
- MLflow experiment tracking
- Real Kafka + Spark Streaming integration
- Drift detection (PSI/KS tests)
- LIME/SHAP per-alert explanations for analysts

---

*Financial Fraud Detection AIML Project — 2024*
