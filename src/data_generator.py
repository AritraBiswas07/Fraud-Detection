"""
data_generator.py
─────────────────
Synthetic financial transaction dataset generator for the
Financial Fraud Detection project.

Generates realistic transactional data with fraud patterns:
  - High-amount transactions late at night → higher fraud probability
  - Unusual/foreign locations → higher fraud probability
  - Velocity spikes (many transactions in short time) → higher fraud
  - Suspicious merchants → higher fraud

Also provides a loader for the Kaggle Credit Card Fraud dataset
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
"""

from __future__ import annotations

import random
import string
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker

# ── Reproducibility ────────────────────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker()
Faker.seed(RANDOM_SEED)

# ── Constants ──────────────────────────────────────────────────────────────────
LOCATIONS = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
    "London", "Paris", "Dubai", "Singapore", "Mumbai",
    "Lagos", "Bogota", "Manila", "Jakarta",
]
HIGH_RISK_LOCATIONS = {"Dubai", "Lagos", "Bogota", "Manila", "Jakarta"}

MERCHANTS = [
    "Amazon", "Walmart", "Target", "Best Buy", "Apple Store",
    "Netflix", "Uber", "Lyft", "Airbnb", "eBay",
    "Crypto Exchange", "Wire Transfer", "ATM Withdrawal",
    "International Wire", "PayPal Transfer",
    "Gas Station", "Grocery Store", "Restaurant", "Hotel", "Flight",
]
HIGH_RISK_MERCHANTS = {"Crypto Exchange", "Wire Transfer", "International Wire", "ATM Withdrawal"}

DEVICE_TYPES = ["mobile", "desktop", "tablet", "ATM", "POS Terminal"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _random_transaction_id(n: int = 10) -> str:
    return "TXN-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def _random_ip() -> str:
    return ".".join(str(random.randint(1, 254)) for _ in range(4))


def _compute_fraud_probability(
    amount: float,
    hour: int,
    location: str,
    merchant: str,
    device: str,
) -> float:
    """Heuristic fraud probability — used to inject realistic label noise."""
    prob = 0.02  # base fraud rate ~2%

    # Amount factor
    if amount > 5000:
        prob += 0.35
    elif amount > 2000:
        prob += 0.20
    elif amount > 800:
        prob += 0.08

    # Time factor
    if 0 <= hour < 5:
        prob += 0.25  # very late night
    elif 22 <= hour < 24:
        prob += 0.12

    # Location factor
    if location in HIGH_RISK_LOCATIONS:
        prob += 0.20

    # Merchant factor
    if merchant in HIGH_RISK_MERCHANTS:
        prob += 0.30

    # Device factor
    if device == "ATM":
        prob += 0.10

    return min(prob, 0.95)


# ── Main Generator ─────────────────────────────────────────────────────────────

def generate_synthetic_dataset(
    n_records: int = 50_000,
    fraud_injection_rate: float = None,  # None = heuristic-driven
    start_date: datetime = datetime(2023, 1, 1),
    end_date: datetime = datetime(2024, 1, 1),
    save_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Generate a synthetic financial transaction dataset.

    Parameters
    ----------
    n_records : int
        Total number of transaction records to generate.
    fraud_injection_rate : float | None
        If provided, override heuristics and inject exactly this fraction of
        fraudulent transactions (e.g., 0.05 for 5%).
    start_date / end_date : datetime
        Date range for transaction timestamps.
    save_path : str | Path | None
        If provided, save the resulting DataFrame as CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        transaction_id, timestamp, amount, user_id, location, merchant,
        device_type, ip_address, card_last4, is_fraud
    """
    delta_seconds = int((end_date - start_date).total_seconds())

    # Pre-generate user pool (simulate returning customers)
    n_users = max(500, n_records // 50)
    user_ids = [f"USR-{i:06d}" for i in range(n_users)]

    rows = []
    for _ in range(n_records):
        ts = start_date + timedelta(seconds=random.randint(0, delta_seconds))
        hour = ts.hour
        amount = float(np.round(np.random.lognormal(mean=4.5, sigma=1.4), 2))
        amount = max(0.50, min(amount, 25_000.0))
        location = random.choice(LOCATIONS)
        merchant = random.choice(MERCHANTS)
        device = random.choice(DEVICE_TYPES)
        user_id = random.choice(user_ids)

        fraud_prob = _compute_fraud_probability(amount, hour, location, merchant, device)
        if fraud_injection_rate is not None:
            is_fraud = int(random.random() < fraud_injection_rate)
        else:
            is_fraud = int(random.random() < fraud_prob)

        rows.append({
            "transaction_id": _random_transaction_id(),
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "amount": amount,
            "user_id": user_id,
            "location": location,
            "merchant": merchant,
            "device_type": device,
            "ip_address": _random_ip(),
            "card_last4": str(random.randint(1000, 9999)),
            "is_fraud": is_fraud,
        })

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"[DataGenerator] Saved {len(df):,} records → {save_path}")

    n_fraud = df["is_fraud"].sum()
    print(
        f"[DataGenerator] Generated {len(df):,} records | "
        f"Fraud: {n_fraud:,} ({n_fraud/len(df)*100:.2f}%)"
    )
    return df


def load_kaggle_dataset(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the Kaggle Credit Card Fraud Detection dataset.
    https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

    Maps Kaggle columns to our standard schema.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Kaggle dataset not found at {path}.\n"
            "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place creditcard.csv in the data/ folder."
        )

    df = pd.read_csv(path)
    print(f"[DataGenerator] Loaded Kaggle dataset: {len(df):,} rows, {len(df.columns)} cols")

    # Map to standard schema
    # Kaggle columns: Time (seconds from first tx), V1-V28, Amount, Class
    base_time = datetime(2023, 1, 1)
    df["timestamp"] = df["Time"].apply(
        lambda s: base_time + timedelta(seconds=float(s))
    )
    df["transaction_id"] = [_random_transaction_id() for _ in range(len(df))]
    df["user_id"] = [f"USR-{random.randint(0, 9999):05d}" for _ in range(len(df))]
    df["location"] = np.random.choice(LOCATIONS, size=len(df))
    df["merchant"] = np.random.choice(MERCHANTS, size=len(df))
    df["device_type"] = np.random.choice(DEVICE_TYPES, size=len(df))
    df["ip_address"] = [_random_ip() for _ in range(len(df))]
    df["card_last4"] = [str(random.randint(1000, 9999)) for _ in range(len(df))]
    df["amount"] = df["Amount"]
    df["is_fraud"] = df["Class"]

    n_fraud = df["is_fraud"].sum()
    print(
        f"[DataGenerator] Kaggle dataset: {n_fraud:,} fraud "
        f"({n_fraud/len(df)*100:.3f}%)"
    )
    return df


if __name__ == "__main__":
    # Quick smoke test
    df = generate_synthetic_dataset(
        n_records=1000,
        save_path="../data/synthetic_transactions.csv",
    )
    print(df.head())
    print(df["is_fraud"].value_counts())
