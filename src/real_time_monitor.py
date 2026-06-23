"""
real_time_monitor.py
─────────────────────
Simulates real-time transaction streaming and fraud prediction.

Components:
  StreamSimulator   — reads transactions from SQLite at configurable intervals
                      (simulates Kafka consumer / Spark Streaming source)
  FraudPredictor    — applies the trained ML model to each incoming transaction
  AlertSystem       — logs and surfaces high-risk alerts
  AdaptiveLearner   — periodic online retraining on confirmed fraud cases

Conceptual Kafka / Spark Streaming notes are embedded in comments.
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────
DB_PATH = Path("data/financial_fraud.db")
MODELS_DIR = Path("models")
ALERT_THRESHOLD = 0.70          # probability above which we raise an alert
LOG_PATH = Path("data/alerts.log")

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger("FraudMonitor")


# ── Alert System ──────────────────────────────────────────────────────────────

class AlertSystem:
    """
    Alerting mechanism for high-risk transactions.

    In production, this would push to:
      - Kafka topic (for downstream consumers)
      - Email / SMS via Twilio / SendGrid
      - PagerDuty / OpsGenie
      - SIEM system
    """

    def __init__(self, log_path: Path = LOG_PATH):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.alert_history: List[Dict] = []

    def send_alert(
        self,
        transaction_id: str,
        amount: float,
        location: str,
        merchant: str,
        fraud_probability: float,
        timestamp: str = None,
    ) -> Dict:
        """
        Raise an alert for a high-risk transaction.

        Conceptual Kafka production equivalent:
        ─────────────────────────────────────────
        from kafka import KafkaProducer
        import json
        producer = KafkaProducer(bootstrap_servers='localhost:9092',
                                 value_serializer=lambda v: json.dumps(v).encode())
        producer.send('fraud-alerts', alert_payload)
        """
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        alert = {
            "alert_time": ts,
            "transaction_id": transaction_id,
            "amount": amount,
            "location": location,
            "merchant": merchant,
            "fraud_probability": round(fraud_probability, 4),
            "severity": "CRITICAL" if fraud_probability > 0.90 else "HIGH",
        }

        # Log to file
        with open(self.log_path, "a") as f:
            f.write(
                f"[{ts}] ALERT | {alert['severity']} | "
                f"TXN={transaction_id} | AMT=${amount:.2f} | "
                f"LOC={location} | MER={merchant} | "
                f"PROB={fraud_probability:.4f}\n"
            )

        self.alert_history.append(alert)
        logger.warning(
            f"🚨 FRAUD ALERT [{alert['severity']}] "
            f"TXN={transaction_id} AMT=${amount:.2f} PROB={fraud_probability:.4f}"
        )
        return alert


# ── Fraud Predictor ───────────────────────────────────────────────────────────

class FraudPredictor:
    """
    Loads the trained model and feature artifacts, applies them to
    incoming transaction records.

    Conceptual PySpark Streaming equivalent:
    ─────────────────────────────────────────
    from pyspark.ml.classification import RandomForestClassificationModel
    model = RandomForestClassificationModel.load('models/spark_rf_model')
    streaming_df = spark.readStream.format('kafka') \
                        .option('subscribe', 'transactions').load()
    predictions = model.transform(feature_df)
    """

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.model = None
        self.artifacts = None
        self._load()

    def _load(self):
        try:
            self.model = joblib.load(self.models_dir / "best_model.pkl")
            self.artifacts = joblib.load(self.models_dir / "feature_artifacts.pkl")
            logger.info("[FraudPredictor] Model and artifacts loaded successfully.")
        except FileNotFoundError:
            logger.warning(
                "[FraudPredictor] Model not found — run the pipeline first. "
                "Predictions will use a random baseline."
            )

    def predict(self, record: Dict) -> float:
        """
        Given a raw transaction record dict, return fraud probability.
        Returns value in [0, 1].
        """
        if self.model is None:
            return float(np.random.beta(1, 9))  # skewed-low baseline

        try:
            df = pd.DataFrame([record])
            df = self._apply_features(df)
            from src.feature_engineering import FEATURE_COLS
            available = [c for c in FEATURE_COLS if c in df.columns]
            X = df[available].values.astype(np.float32)

            scaler = self.artifacts.get("scaler")
            if scaler:
                X = scaler.transform(X)

            if hasattr(self.model, "predict_proba"):
                prob = float(self.model.predict_proba(X)[0, 1])
            elif hasattr(self.model, "decision_function"):
                score = -float(self.model.decision_function(X)[0])
                prob = float(1 / (1 + np.exp(-score)))
            else:
                prob = float(self.model.predict(X)[0])

            return max(0.0, min(1.0, prob))

        except Exception as e:
            logger.debug(f"[FraudPredictor] Prediction error: {e}")
            return float(np.random.beta(1, 9))

    def _apply_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the same feature engineering pipeline used during training."""
        from src.feature_engineering import (
            add_time_features,
            encode_categoricals,
            add_velocity_features,
        )
        df = add_time_features(df)
        encoders = self.artifacts.get("encoders", {}) if self.artifacts else {}
        df, _ = encode_categoricals(df, fit=False, encoders=encoders)

        # Velocity features need user history — use defaults for real-time
        for col in ["user_tx_count", "user_tx_amount_sum", "user_tx_amount_mean"]:
            if col not in df.columns:
                df[col] = 1.0
        if "amount_vs_user_mean" not in df.columns:
            df["amount_vs_user_mean"] = 1.0
        if "amount_log" not in df.columns:
            df["amount_log"] = np.log1p(df["amount"])

        return df


# ── Stream Simulator ──────────────────────────────────────────────────────────

class StreamSimulator:
    """
    Simulates real-time transaction streaming by reading rows from SQLite
    at a configurable interval.

    Conceptual Kafka equivalent:
    ─────────────────────────────
    from kafka import KafkaConsumer
    consumer = KafkaConsumer(
        'transactions',
        bootstrap_servers='localhost:9092',
        value_deserializer=lambda m: json.loads(m.decode('utf-8'))
    )
    for message in consumer:
        process_transaction(message.value)
    """

    def __init__(
        self,
        db_path: Path = DB_PATH,
        interval: float = 0.5,
        batch_size: int = 1,
        fraud_predictor: Optional[FraudPredictor] = None,
        alert_system: Optional[AlertSystem] = None,
        alert_threshold: float = ALERT_THRESHOLD,
        on_prediction: Optional[Callable] = None,
    ):
        self.db_path = Path(db_path)
        self.interval = interval
        self.batch_size = batch_size
        self.predictor = fraud_predictor or FraudPredictor()
        self.alerter = alert_system or AlertSystem()
        self.alert_threshold = alert_threshold
        self.on_prediction = on_prediction

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._output_queue: queue.Queue = queue.Queue(maxsize=500)
        self._all_records: List[Dict] = []
        self._current_idx = 0
        self._processed = 0
        self._alerts_raised = 0

        self._load_records()

    def _load_records(self):
        """Pre-load all records from SQLite (or generate mock data)."""
        try:
            if not self.db_path.exists():
                raise FileNotFoundError(f"DB not found at {self.db_path}")
            conn = sqlite3.connect(str(self.db_path))
            df = pd.read_sql("SELECT * FROM transactions ORDER BY timestamp", conn)
            conn.close()
            self._all_records = df.to_dict(orient="records")
            logger.info(f"[StreamSimulator] Loaded {len(self._all_records):,} records from DB.")
        except Exception as e:
            logger.warning(f"[StreamSimulator] DB load failed: {e} — using mock data.")
            self._all_records = self._generate_mock_records(200)

    def _generate_mock_records(self, n: int = 200) -> List[Dict]:
        """Fallback: generate mock transaction records."""
        import random
        from src.data_generator import LOCATIONS, MERCHANTS, DEVICE_TYPES
        records = []
        for i in range(n):
            amount = round(abs(np.random.lognormal(4.5, 1.4)), 2)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            records.append({
                "transaction_id": f"TXN-MOCK-{i:05d}",
                "timestamp": ts,
                "amount": amount,
                "user_id": f"USR-{random.randint(0, 100):04d}",
                "location": random.choice(LOCATIONS),
                "merchant": random.choice(MERCHANTS),
                "device_type": random.choice(DEVICE_TYPES),
                "ip_address": "0.0.0.0",
                "is_fraud": 0,
            })
        return records

    def _process_batch(self, batch: List[Dict]) -> List[Dict]:
        """Run prediction on a batch of records."""
        results = []
        for record in batch:
            prob = self.predictor.predict(record)
            is_alert = prob >= self.alert_threshold
            result = {
                **record,
                "fraud_probability": round(prob, 4),
                "is_predicted_fraud": int(is_alert),
                "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            if is_alert:
                self._alerts_raised += 1
                self.alerter.send_alert(
                    transaction_id=str(record.get("transaction_id", "N/A")),
                    amount=float(record.get("amount", 0)),
                    location=str(record.get("location", "N/A")),
                    merchant=str(record.get("merchant", "N/A")),
                    fraud_probability=prob,
                    timestamp=str(record.get("timestamp", "")),
                )
            results.append(result)
            self._processed += 1
        return results

    def _run(self):
        """Main streaming loop — runs in background thread."""
        n = len(self._all_records)
        while not self._stop_event.is_set() and n > 0:
            end_idx = min(self._current_idx + self.batch_size, n)
            batch = self._all_records[self._current_idx:end_idx]
            self._current_idx = end_idx % n  # loop around

            results = self._process_batch(batch)
            for r in results:
                try:
                    self._output_queue.put_nowait(r)
                except queue.Full:
                    try:
                        self._output_queue.get_nowait()
                        self._output_queue.put_nowait(r)
                    except Exception:
                        pass

            if self.on_prediction:
                for r in results:
                    self.on_prediction(r)

            time.sleep(self.interval)

    def start(self):
        """Start background streaming thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        logger.info("[StreamSimulator] Started streaming.")

    def stop(self):
        """Stop the streaming thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)
        logger.info("[StreamSimulator] Stopped.")

    def get_latest(self, n: int = 50) -> List[Dict]:
        """Drain up to n records from the output queue."""
        results = []
        while not self._output_queue.empty() and len(results) < n:
            try:
                results.append(self._output_queue.get_nowait())
            except queue.Empty:
                break
        return results

    @property
    def stats(self) -> Dict:
        return {
            "processed": self._processed,
            "alerts_raised": self._alerts_raised,
            "total_records": len(self._all_records),
            "queue_size": self._output_queue.qsize(),
            "is_running": self._thread.is_alive() if self._thread else False,
        }


# ── Adaptive Learner ──────────────────────────────────────────────────────────

class AdaptiveLearner:
    """
    Incremental / online learning mechanism.

    Periodically retrains the model on newly confirmed fraud cases
    to adapt to evolving fraud patterns.

    In production, this would:
      1. Read confirmed fraud labels from a feedback table
      2. Retrain or fine-tune the model (partial_fit for linear models,
         or full retrain for tree-based models)
      3. A/B test the new model before promoting it
      4. Log model versions to MLflow / Weights & Biases

    PySpark MLlib equivalent:
    ─────────────────────────
    from pyspark.ml.classification import LogisticRegression
    new_model = LogisticRegression().fit(updated_feature_df)
    new_model.save('models/spark_lr_model_v2')
    """

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        retrain_interval_seconds: int = 300,
        min_new_samples: int = 50,
    ):
        self.models_dir = Path(models_dir)
        self.retrain_interval = retrain_interval_seconds
        self.min_new_samples = min_new_samples
        self._new_data_buffer: List[Dict] = []
        self._retrain_count = 0
        self._last_retrain: Optional[datetime] = None

    def add_confirmed_fraud(self, record: Dict):
        """Add a confirmed fraud case to the retraining buffer."""
        record["confirmed_fraud"] = 1
        self._new_data_buffer.append(record)

    def should_retrain(self) -> bool:
        """Check if retraining criteria are met."""
        if len(self._new_data_buffer) < self.min_new_samples:
            return False
        if self._last_retrain is None:
            return True
        elapsed = (datetime.now() - self._last_retrain).total_seconds()
        return elapsed >= self.retrain_interval

    def retrain(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
    ) -> str:
        """
        Retrain the best model on augmented data including new confirmed frauds.
        Returns a status message.
        """
        if not self._new_data_buffer:
            return "No new samples to retrain on."

        try:
            from src.feature_engineering import FEATURE_COLS, load_artifacts

            arts = load_artifacts(self.models_dir)
            new_df = pd.DataFrame(self._new_data_buffer)

            from src.feature_engineering import (
                add_time_features,
                encode_categoricals,
                add_velocity_features,
            )
            new_df = add_time_features(new_df)
            new_df, _ = encode_categoricals(
                new_df, fit=False, encoders=arts.get("encoders", {})
            )
            new_df = add_velocity_features(new_df)
            if "amount_log" not in new_df.columns:
                new_df["amount_log"] = np.log1p(new_df["amount"])

            available = [c for c in FEATURE_COLS if c in new_df.columns]
            X_new = new_df[available].values.astype(np.float32)
            y_new = np.ones(len(X_new), dtype=int)

            scaler = arts.get("scaler")
            if scaler:
                X_new = scaler.transform(X_new)

            # Combine with original training data
            X_aug = np.vstack([X_train, X_new])
            y_aug = np.concatenate([y_train, y_new])

            # Load and retrain best model
            model = joblib.load(self.models_dir / "best_model.pkl")
            if hasattr(model, "partial_fit"):
                model.partial_fit(X_new, y_new, classes=[0, 1])
            else:
                model.fit(X_aug, y_aug)

            joblib.dump(model, self.models_dir / "best_model.pkl")

            self._retrain_count += 1
            self._last_retrain = datetime.now()
            n_new = len(self._new_data_buffer)
            self._new_data_buffer = []

            msg = (
                f"Adaptive retrain #{self._retrain_count} complete. "
                f"Used {n_new} new confirmed fraud samples."
            )
            logger.info(f"[AdaptiveLearner] {msg}")
            return msg

        except Exception as e:
            msg = f"Retrain failed: {e}"
            logger.error(f"[AdaptiveLearner] {msg}")
            return msg


if __name__ == "__main__":
    # Quick demo: stream 20 transactions and print results
    sim = StreamSimulator(interval=0.2, batch_size=1)
    sim.start()
    time.sleep(5)
    results = sim.get_latest(20)
    sim.stop()
    for r in results:
        print(
            f"{r['transaction_id']:20s}  "
            f"${r['amount']:8.2f}  "
            f"PROB={r['fraud_probability']:.3f}  "
            f"{'🚨 ALERT' if r['is_predicted_fraud'] else '  OK   '}"
        )
    print(f"\nStats: {sim.stats}")
