"""
feature_engineering.py
──────────────────────
Feature engineering for the Financial Fraud Detection project.

Creates:
  - Time-based features (hour, day_of_week, is_night, is_weekend)
  - Categorical encodings (location, merchant, device_type)
  - Velocity/aggregation features (transaction count & amount per user)
  - Scaled numeric features

Also documents the PySpark / VectorAssembler approach used in production.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Constants ──────────────────────────────────────────────────────────────────
MODELS_DIR = Path("models")
FEATURE_COLS = [
    "amount", "amount_log",
    "hour", "day_of_week", "is_night", "is_weekend",
    "loc_idx", "merchant_idx", "dev_idx",
    "user_tx_count", "user_tx_amount_sum", "user_tx_amount_mean",
    "amount_vs_user_mean",
]


# ── Time Features ──────────────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract time-based features from the timestamp column.

    PySpark equivalent:
    ─────────────────
    from pyspark.sql.functions import hour, dayofweek
    df = df.withColumn('hour', hour('timestamp'))
         .withColumn('day_of_week', dayofweek('timestamp'))
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek  # 0=Monday, 6=Sunday
    df["is_night"] = df["hour"].apply(lambda h: 1 if (h >= 22 or h < 5) else 0)
    df["is_weekend"] = df["day_of_week"].apply(lambda d: 1 if d >= 5 else 0)
    return df


# ── Categorical Encoding ───────────────────────────────────────────────────────

def encode_categoricals(
    df: pd.DataFrame,
    fit: bool = True,
    encoders: dict = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.

    PySpark equivalent:
    ─────────────────
    from pyspark.ml.feature import StringIndexer
    location_indexer = StringIndexer(inputCol='location', outputCol='loc_idx')
    df = location_indexer.fit(df).transform(df)

    VectorAssembler (PySpark production assembly):
    ──────────────────────────────────────────────
    from pyspark.ml.feature import VectorAssembler
    assembler = VectorAssembler(
        inputCols=['amount', 'hour', 'loc_idx', 'merchant_idx', 'dev_idx'],
        outputCol='features'
    )
    feature_df = assembler.transform(df)
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    categorical_map = {
        "location": "loc_idx",
        "merchant": "merchant_idx",
        "device_type": "dev_idx",
    }

    for src_col, tgt_col in categorical_map.items():
        if src_col not in df.columns:
            df[tgt_col] = 0
            continue
        if fit:
            enc = LabelEncoder()
            df[tgt_col] = enc.fit_transform(df[src_col].astype(str))
            encoders[src_col] = enc
        else:
            enc = encoders.get(src_col)
            if enc is None:
                df[tgt_col] = 0
            else:
                known = set(enc.classes_)
                df[src_col] = df[src_col].astype(str).apply(
                    lambda v: v if v in known else enc.classes_[0]
                )
                df[tgt_col] = enc.transform(df[src_col])

    return df, encoders


# ── Velocity / Aggregation Features ───────────────────────────────────────────

def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    User-level aggregation features that capture spending behaviour.
    These are critical for catching velocity-based fraud.
    """
    df = df.copy()
    agg = df.groupby("user_id")["amount"].agg(
        user_tx_count="count",
        user_tx_amount_sum="sum",
        user_tx_amount_mean="mean",
    ).reset_index()

    df = df.merge(agg, on="user_id", how="left")

    # Ratio of current tx amount vs user historical mean
    df["amount_vs_user_mean"] = df["amount"] / (df["user_tx_amount_mean"] + 1e-6)

    return df


# ── Scaler ─────────────────────────────────────────────────────────────────────

def scale_features(
    X: np.ndarray,
    fit: bool = True,
    scaler: StandardScaler = None,
) -> Tuple[np.ndarray, StandardScaler]:
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def build_features(
    df: pd.DataFrame,
    test_size: float = 0.20,
    fit: bool = True,
    artifacts: dict = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], dict]:
    """
    Run the full feature engineering pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names, artifacts
    """
    artifacts = artifacts or {}

    # Step 1 — time features
    df = add_time_features(df)

    # Step 2 — categorical encoding
    df, encoders = encode_categoricals(df, fit=fit, encoders=artifacts.get("encoders"))
    artifacts["encoders"] = encoders

    # Step 3 — velocity features
    df = add_velocity_features(df)

    # Step 4 — ensure amount_log exists
    if "amount_log" not in df.columns:
        df["amount_log"] = np.log1p(df["amount"])

    # Step 5 — select feature matrix
    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available_cols].values.astype(np.float32)
    y = df["is_fraud"].values.astype(int)

    # Step 6 — train / test split (time-sorted to prevent leakage)
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Step 7 — scale
    X_train, scaler = scale_features(X_train, fit=fit, scaler=artifacts.get("scaler"))
    X_test, _ = scale_features(X_test, fit=False, scaler=scaler)
    artifacts["scaler"] = scaler

    print(
        f"[Features] X_train={X_train.shape} | X_test={X_test.shape} | "
        f"y_train fraud={y_train.sum()} | y_test fraud={y_test.sum()}"
    )
    return X_train, X_test, y_train, y_test, available_cols, artifacts


def save_artifacts(artifacts: dict, path: Path = MODELS_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, path / "feature_artifacts.pkl")
    print(f"[Features] Saved feature artifacts → {path / 'feature_artifacts.pkl'}")


def load_artifacts(path: Path = MODELS_DIR) -> dict:
    return joblib.load(path / "feature_artifacts.pkl")


if __name__ == "__main__":
    from src.etl_pipeline import run_etl
    df = run_etl(n_records=5000)
    X_train, X_test, y_train, y_test, feat_names, arts = build_features(df)
    print("Feature names:", feat_names)
    print("X_train dtype:", X_train.dtype, "shape:", X_train.shape)
