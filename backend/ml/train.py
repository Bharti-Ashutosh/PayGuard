"""Synthetic UPI & Credit Card transaction generator and fraud model trainer."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
NUMERIC_FEATURES = [
    "amount_inr",
    "hour_of_day",
    "tx_velocity_1h",
    "distance_from_home_km",
    "device_age_days",
    "is_new_merchant",
    "is_international",
]
CATEGORICAL_FEATURES = ["channel", "merchant_category"]


def generate_synthetic_transactions(n_samples: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic UPI and Credit Card transactions with fraud patterns."""
    rng = np.random.default_rng(seed)

    channels = rng.choice(["UPI", "CREDIT_CARD"], size=n_samples, p=[0.65, 0.35])
    categories = rng.choice(
        ["FOOD", "COMMUTE", "RETAIL", "ELECTRONICS", "TRAVEL", "UTILITIES"],
        size=n_samples,
        p=[0.28, 0.20, 0.22, 0.10, 0.10, 0.10],
    )
    hours = rng.integers(0, 24, size=n_samples)
    base_amounts = rng.lognormal(mean=6.4, sigma=1.1, size=n_samples)
    amounts = np.clip(np.round(base_amounts, 2), 20.0, 250000.0)

    velocity = rng.poisson(lam=1.2, size=n_samples) + 1
    distance = np.round(rng.exponential(scale=12.0, size=n_samples), 2)
    device_age = rng.integers(1, 900, size=n_samples)
    is_new_merchant = rng.binomial(1, 0.25, size=n_samples)
    is_international = np.where(channels == "CREDIT_CARD", rng.binomial(1, 0.08, size=n_samples), 0)

    # Inject realistic multi-factor fraud rings (~10% of dataset) plus baseline noise
    fraud_mask = rng.random(n_samples) < 0.10
    n_fraud = int(fraud_mask.sum())

    # Fraudulent transactions exhibit elevated velocity, amount, distance, or late-night/new-device patterns
    pattern = rng.integers(0, 3, size=n_fraud)
    fraud_indices = np.where(fraud_mask)[0]
    for idx, p in zip(fraud_indices, pattern):
        if p == 0:  # High-velocity UPI/Card drain
            amounts[idx] = np.round(rng.uniform(18000, 140000), 2)
            velocity[idx] = int(rng.integers(5, 14))
            is_new_merchant[idx] = 1
        elif p == 1:  # Impossible travel + late-night high-value purchase
            amounts[idx] = np.round(rng.uniform(25000, 220000), 2)
            distance[idx] = np.round(rng.uniform(150, 1800), 2)
            hours[idx] = int(rng.choice([0, 1, 2, 3, 4, 23]))
            device_age[idx] = int(rng.integers(1, 10))
        else:  # International / high-risk electronics card spike
            channels[idx] = "CREDIT_CARD"
            is_international[idx] = 1
            categories[idx] = "ELECTRONICS"
            amounts[idx] = np.round(rng.uniform(30000, 240000), 2)
            is_new_merchant[idx] = 1

    # Add realistic label noise (~1.5%) so the classifier isn't trivially 100%
    noise = rng.random(n_samples) < 0.015
    is_fraud = np.where(noise, 1 - fraud_mask.astype(int), fraud_mask.astype(int))

    return pd.DataFrame(
        {
            "amount_inr": amounts,
            "hour_of_day": hours,
            "tx_velocity_1h": velocity,
            "distance_from_home_km": distance,
            "device_age_days": device_age,
            "is_new_merchant": is_new_merchant,
            "is_international": is_international,
            "channel": channels,
            "merchant_category": categories,
            "is_fraud": is_fraud,
        }
    )


def train_and_save() -> dict:
    """Train the fraud detection pipeline and persist model + evaluation metrics."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_transactions()

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "dataset_size": int(len(df)),
        "fraud_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    }

    joblib.dump(pipeline, ARTIFACTS_DIR / "model_bundle.joblib")
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = train_and_save()
    print(json.dumps(result, indent=2))
