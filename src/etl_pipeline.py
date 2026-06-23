"""
etl_pipeline.py
───────────────
Extract-Transform-Load (ETL) pipeline for the Financial Fraud Detection project.

Steps:
  1. EXTRACT  — Load raw transaction data (CSV or synthetic generator)
  2. TRANSFORM — Clean, normalize, validate
  3. LOAD      — Persist to SQLite database (table: transactions)

Conceptual PySpark ETL is documented in comments and the project report.
Actual implementation uses pandas for portability.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────────
DB_PATH = Path("data/financial_fraud.db")
TABLE_NAME = "transactions"
RAW_CSV = Path("data/synthetic_transactions.csv")

# ── Extract ────────────────────────────────────────────────────────────────────

def extract(source_path: Optional[str | Path] = None, n_records: int = 50_000) -> pd.DataFrame:
    """
    EXTRACT step: load raw transaction data.

    Priority:
      1. If source_path is provided and exists → load CSV.
      2. If data/synthetic_transactions.csv exists → load it.
      3. Otherwise → generate synthetic data on-the-fly.

    Conceptual PySpark equivalent:
    ─────────────────────────────
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("FraudDetectionETL").getOrCreate()
    spark_df = spark.read.csv(source_path, header=True, inferSchema=True)
    """
    if source_path and Path(source_path).exists():
        df = pd.read_csv(source_path)
        print(f"[ETL:Extract] Loaded {len(df):,} rows from {source_path}")
        return df

    # Always regenerate synthetic data so the n_records slider is respected.
    # (Overwriting any previously cached CSV.)
    print(f"[ETL:Extract] Generating {n_records:,} synthetic records...")
    from src.data_generator import generate_synthetic_dataset
    df = generate_synthetic_dataset(n_records=n_records, save_path=RAW_CSV)
    return df


# ── Transform ──────────────────────────────────────────────────────────────────

def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    TRANSFORM step: clean, validate, normalize raw data.

    Operations:
      - Standardize column names
      - Parse timestamps
      - Drop duplicates
      - Handle missing values
      - Clip amount outliers
      - Add derived metadata columns

    Conceptual PySpark equivalent:
    ─────────────────────────────
    from pyspark.sql.functions import col, when, hour, to_timestamp
    spark_df = spark_df.dropDuplicates() \
                       .fillna({'amount': 0.0, 'location': 'Unknown'}) \
                       .withColumn('timestamp', to_timestamp(col('timestamp')))
    """
    df = df.copy()

    # ── 1. Standardize column names ────────────────────────────────────────────
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # ── 2. Parse timestamps ────────────────────────────────────────────────────
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        df["timestamp"] = pd.Timestamp.now()

    # ── 3. Ensure required columns exist ──────────────────────────────────────
    required_cols = {
        "transaction_id": lambda: [f"TXN-{i:08d}" for i in range(len(df))],
        "amount": lambda: np.zeros(len(df)),
        "user_id": lambda: ["UNKNOWN"] * len(df),
        "location": lambda: ["Unknown"] * len(df),
        "merchant": lambda: ["Unknown"] * len(df),
        "device_type": lambda: ["Unknown"] * len(df),
        "is_fraud": lambda: np.zeros(len(df), dtype=int),
    }
    for col_name, default_fn in required_cols.items():
        if col_name not in df.columns:
            df[col_name] = default_fn()
            print(f"[ETL:Transform] Added missing column: {col_name}")

    # ── 4. Drop duplicates ─────────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["transaction_id"])
    print(f"[ETL:Transform] Removed {before - len(df)} duplicate transaction_ids")

    # ── 5. Handle missing values ───────────────────────────────────────────────
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["amount"] = df["amount"].fillna(df["amount"].median())
    df["location"] = df["location"].fillna("Unknown")
    df["merchant"] = df["merchant"].fillna("Unknown")
    df["device_type"] = df["device_type"].fillna("Unknown")
    df["is_fraud"] = df["is_fraud"].fillna(0).astype(int)

    # Drop rows where timestamp could not be parsed
    null_ts = df["timestamp"].isna().sum()
    if null_ts > 0:
        df = df.dropna(subset=["timestamp"])
        print(f"[ETL:Transform] Dropped {null_ts} rows with invalid timestamps")

    # ── 6. Clip amount outliers (cap at 99.9th percentile) ─────────────────────
    p999 = df["amount"].quantile(0.999)
    df["amount"] = df["amount"].clip(upper=p999)

    # ── 7. Amount normalization (log1p scale) ──────────────────────────────────
    df["amount_log"] = np.log1p(df["amount"])

    # ── 8. Sort by timestamp ───────────────────────────────────────────────────
    df = df.sort_values("timestamp").reset_index(drop=True)

    print(f"[ETL:Transform] Cleaned dataset: {len(df):,} rows, {len(df.columns)} columns")
    print(f"[ETL:Transform] Fraud rate: {df['is_fraud'].mean()*100:.2f}%")
    return df


# ── Load ───────────────────────────────────────────────────────────────────────

def load(df: pd.DataFrame, db_path: str | Path = DB_PATH) -> None:
    """
    LOAD step: persist transformed data to SQLite.

    Creates/replaces the 'transactions' table.

    Conceptual PySpark equivalent:
    ─────────────────────────────
    spark_df.write.mode('overwrite').saveAsTable('transactions')
    # or to JDBC:
    spark_df.write.format('jdbc').option('url', jdbc_url) \
            .option('dbtable', 'transactions').mode('overwrite').save()
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    try:
        # Write full dataframe to transactions table
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
        conn.commit()

        # Verify
        count = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
        fraud_count = conn.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE is_fraud = 1"
        ).fetchone()[0]
        print(
            f"[ETL:Load] Wrote {count:,} rows to {db_path}::{TABLE_NAME} "
            f"| Fraud records: {fraud_count:,}"
        )
    finally:
        conn.close()


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def run_etl(
    source_path: Optional[str | Path] = None,
    n_records: int = 50_000,
    db_path: str | Path = DB_PATH,
) -> pd.DataFrame:
    """
    Run the full ETL pipeline: Extract → Transform → Load.

    Returns the transformed DataFrame.
    """
    print("=" * 60)
    print(" ETL PIPELINE — Financial Fraud Detection")
    print("=" * 60)

    raw_df = extract(source_path=source_path, n_records=n_records)
    clean_df = transform(raw_df)
    load(clean_df, db_path=db_path)

    print("=" * 60)
    print(" ETL COMPLETE")
    print("=" * 60)
    return clean_df


def load_from_db(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Load the transactions table from SQLite back into a DataFrame."""
    conn = sqlite3.connect(str(db_path))
    try:
        df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", conn)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    finally:
        conn.close()


if __name__ == "__main__":
    df = run_etl(n_records=5000)
    print(df.dtypes)
    print(df.head())
