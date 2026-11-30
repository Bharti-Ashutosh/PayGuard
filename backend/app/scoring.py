"""Hybrid ML + deterministic fintech risk scoring engine."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "ml" / "artifacts"


class FraudScoringEngine:
    """Loads trained scikit-learn pipeline and evaluates incoming transactions."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.model = joblib.load(artifacts_dir / "model_bundle.joblib")
        self.metrics: dict[str, Any] = json.loads(
            (artifacts_dir / "metrics.json").read_text(encoding="utf-8")
        )

    def score(self, tx: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()

        features_df = pd.DataFrame(
            [
                {
                    "amount_inr": tx["amount_inr"],
                    "hour_of_day": tx["hour_of_day"],
                    "tx_velocity_1h": tx["tx_velocity_1h"],
                    "distance_from_home_km": tx["distance_from_home_km"],
                    "device_age_days": tx["device_age_days"],
                    "is_new_merchant": int(tx["is_new_merchant"]),
                    "is_international": int(tx["is_international"]),
                    "channel": tx["channel"],
                    "merchant_category": tx["merchant_category"],
                }
            ]
        )

        ml_prob = float(self.model.predict_proba(features_df)[0][1])

        risk_factors: list[str] = []
        rule_boost = 0.0

        if tx["tx_velocity_1h"] >= 5:
            risk_factors.append(f"High 1h velocity ({tx['tx_velocity_1h']} tx/hr)")
            rule_boost += 0.15
        if tx["distance_from_home_km"] > 120:
            risk_factors.append(f"Impossible/distant travel ({tx['distance_from_home_km']} km)")
            rule_boost += 0.15
        if tx["amount_inr"] >= 25000 and (tx["hour_of_day"] <= 5 or tx["hour_of_day"] >= 23):
            risk_factors.append("Late-night high-value transaction")
            rule_boost += 0.12
        if tx["is_international"] and tx["channel"] == "CREDIT_CARD":
            risk_factors.append("International credit card spend")
            rule_boost += 0.12
        if tx["device_age_days"] < 7:
            risk_factors.append(f"Newly registered device ({tx['device_age_days']}d old)")
            rule_boost += 0.08
        if tx["is_new_merchant"] and tx["amount_inr"] >= 15000:
            risk_factors.append("High-value spend at first-time merchant")
            rule_boost += 0.08

        combined_prob = min(1.0, 0.75 * ml_prob + 0.25 * min(1.0, rule_boost * 2.0))
        risk_score = int(round(combined_prob * 100))

        if risk_score >= 70:
            decision = "BLOCK"
        elif risk_score >= 35:
            decision = "CHALLENGE"
        else:
            decision = "ALLOW"

        if not risk_factors:
            risk_factors.append("Normal behavioral & velocity profile")

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "ml_probability": round(ml_prob, 4),
            "risk_score": risk_score,
            "decision": decision,
            "risk_factors": risk_factors,
            "latency_ms": latency_ms,
        }
