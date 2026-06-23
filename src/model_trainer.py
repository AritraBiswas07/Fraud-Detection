"""
model_trainer.py
─────────────────
Trains and evaluates four fraud detection models:
  1. Logistic Regression   (interpretable baseline)
  2. Random Forest         (ensemble, handles imbalance well)
  3. XGBoost               (gradient boosting — best performer)
  4. Isolation Forest      (unsupervised anomaly detection)

Handles class imbalance via class_weight='balanced' and scale_pos_weight.
Saves the best model to models/best_model.pkl.
Generates SHAP feature importance.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Sklearn ────────────────────────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report,
)

# ── XGBoost ────────────────────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[ModelTrainer] XGBoost not installed — skipping XGBClassifier.")

# ── SHAP ───────────────────────────────────────────────────────────────────────
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

MODELS_DIR = Path("models")


# ── Evaluation Helper ─────────────────────────────────────────────────────────

def evaluate_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    is_anomaly: bool = False,
) -> Dict:
    """
    Evaluate a trained model and return a comprehensive metrics dict.
    Handles both supervised classifiers and unsupervised anomaly detectors.
    """
    if is_anomaly:
        # IsolationForest: decision_function returns anomaly scores
        scores = -model.decision_function(X_test)  # higher = more anomalous
        preds = (model.predict(X_test) == -1).astype(int)
    else:
        scores = model.predict_proba(X_test)[:, 1]
        preds = (scores >= 0.5).astype(int)

    auc_roc = roc_auc_score(y_test, scores) if len(np.unique(y_test)) > 1 else 0.5
    auc_pr = average_precision_score(y_test, scores) if len(np.unique(y_test)) > 1 else 0.0
    f1 = f1_score(y_test, preds, zero_division=0)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    # ROC curve points
    fpr, tpr, roc_thresholds = roc_curve(y_test, scores)
    prec_curve, rec_curve, pr_thresholds = precision_recall_curve(y_test, scores)

    metrics = {
        "name": name,
        "auc_roc": round(float(auc_roc), 4),
        "auc_pr": round(float(auc_pr), 4),
        "f1": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "confusion_matrix": cm.tolist(),
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "pr_precision": prec_curve.tolist(),
        "pr_recall": rec_curve.tolist(),
        "scores": scores.tolist(),
        "predictions": preds.tolist(),
    }

    print(f"\n{'─'*55}")
    print(f"  Model: {name}")
    print(f"  AUC-ROC : {auc_roc:.4f}")
    print(f"  AUC-PR  : {auc_pr:.4f}")
    print(f"  F1      : {f1:.4f}")
    print(f"  Prec    : {prec:.4f}")
    print(f"  Recall  : {rec:.4f}")
    print(f"  Confusion Matrix:\n{cm}")
    print(f"{'─'*55}")

    return metrics


# ── Model Definitions ──────────────────────────────────────────────────────────

def _build_models(class_ratio: float) -> List[Tuple[str, object, bool]]:
    """
    Return list of (name, model, is_anomaly_detector) tuples.
    class_ratio = n_negative / n_positive  (used for XGBoost scale_pos_weight)
    """
    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=0.1,
                solver="lbfgs",
                random_state=42,
            ),
            False,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                max_depth=12,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42,
            ),
            False,
        ),
        (
            "Isolation Forest",
            IsolationForest(
                n_estimators=200,
                contamination=0.05,
                random_state=42,
                n_jobs=-1,
            ),
            True,
        ),
    ]

    if HAS_XGB:
        models.insert(
            2,
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=class_ratio,
                    eval_metric="aucpr",
                    use_label_encoder=False,
                    random_state=42,
                    n_jobs=-1,
                    verbosity=0,
                ),
                False,
            ),
        )

    return models


# ── SHAP Feature Importance ────────────────────────────────────────────────────

def compute_shap_importance(
    model,
    X_train: np.ndarray,
    feature_names: List[str],
    model_name: str = "Model",
    max_samples: int = 500,
) -> pd.DataFrame:
    """Compute SHAP feature importance. Falls back to model.feature_importances_."""
    if not HAS_SHAP:
        # Fallback: use built-in feature importances
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            imp = np.abs(model.coef_[0])
        else:
            imp = np.ones(len(feature_names)) / len(feature_names)
        return pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values(
            "importance", ascending=False
        )

    sample = X_train[: min(max_samples, len(X_train))]
    try:
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(model, sample)
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        return pd.DataFrame({"feature": feature_names, "importance": mean_abs}).sort_values(
            "importance", ascending=False
        )
    except Exception as e:
        print(f"[SHAP] Failed for {model_name}: {e} — using fallback")
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            imp = np.abs(model.coef_[0])
        else:
            imp = np.ones(len(feature_names)) / len(feature_names)
        return pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values(
            "importance", ascending=False
        )


# ── Main Trainer ───────────────────────────────────────────────────────────────

def train_all_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    save_dir: Path = MODELS_DIR,
) -> Dict:
    """
    Train all models, evaluate, save best model, return results dict.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    class_ratio = n_neg / max(n_pos, 1)
    print(f"\n[ModelTrainer] Class ratio (neg/pos): {class_ratio:.1f}")

    model_defs = _build_models(class_ratio)
    results = {}
    trained_models = {}
    best_auc = -1.0
    best_model_name = None

    for name, model, is_anomaly in model_defs:
        print(f"\n[ModelTrainer] Training: {name} ...")
        try:
            if is_anomaly:
                model.fit(X_train)
            else:
                model.fit(X_train, y_train)

            metrics = evaluate_model(name, model, X_test, y_test, is_anomaly)
            results[name] = metrics
            trained_models[name] = model

            # Save individual model
            safe_name = name.lower().replace(" ", "_")
            model_path = save_dir / f"{safe_name}.pkl"
            joblib.dump(model, model_path)

            # Track best supervised model (by AUC-ROC)
            if not is_anomaly and metrics["auc_roc"] > best_auc:
                best_auc = metrics["auc_roc"]
                best_model_name = name

        except Exception as e:
            print(f"[ModelTrainer] ERROR training {name}: {e}")

    # Save best model separately
    if best_model_name:
        best_model = trained_models[best_model_name]
        joblib.dump(best_model, save_dir / "best_model.pkl")
        print(f"\n[ModelTrainer] Best model: {best_model_name} (AUC-ROC={best_auc:.4f})")
        print(f"[ModelTrainer] Saved → {save_dir / 'best_model.pkl'}")

    # SHAP feature importance for best model
    shap_df = None
    if best_model_name and best_model_name in trained_models:
        shap_df = compute_shap_importance(
            trained_models[best_model_name],
            X_train,
            feature_names,
            model_name=best_model_name,
        )
        shap_df.to_csv(save_dir / "feature_importance.csv", index=False)

    return {
        "results": results,
        "trained_models": trained_models,
        "best_model_name": best_model_name,
        "best_auc_roc": best_auc,
        "shap_importance": shap_df,
        "feature_names": feature_names,
    }


def load_best_model(save_dir: Path = MODELS_DIR):
    """Load the saved best model."""
    path = save_dir / "best_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. "
            "Run the pipeline first via the Streamlit dashboard."
        )
    return joblib.load(path)


if __name__ == "__main__":
    from src.etl_pipeline import run_etl
    from src.feature_engineering import build_features, save_artifacts

    df = run_etl(n_records=10_000)
    X_train, X_test, y_train, y_test, feat_names, arts = build_features(df)
    save_artifacts(arts)
    out = train_all_models(X_train, X_test, y_train, y_test, feat_names)
    print("\nAll model AUC-ROC scores:")
    for k, v in out["results"].items():
        print(f"  {k}: {v['auc_roc']}")
