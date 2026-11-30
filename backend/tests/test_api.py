"""API integration tests for PayGuard."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, rate_limiter  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def get_auth_headers() -> dict[str, str]:
    res = client.post(
        "/auth/token",
        json={"username": "analyst@fibe.in", "password": "fibe-risk-2026"},
    )
    assert res.status_code == 200
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_metrics():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    metrics = client.get("/api/v1/model/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["roc_auc"] >= 0.85


def test_requires_jwt_for_scoring():
    res = client.post(
        "/api/v1/transactions/score",
        json={
            "user_id": "usr_1",
            "channel": "UPI",
            "merchant_category": "FOOD",
            "amount_inr": 250,
            "hour_of_day": 14,
            "tx_velocity_1h": 1,
            "distance_from_home_km": 2.0,
            "device_age_days": 300,
            "is_new_merchant": False,
            "is_international": False,
        },
    )
    assert res.status_code == 401


def test_legit_vs_fraud_scoring_and_idempotency():
    headers = get_auth_headers()

    legit_res = client.post(
        "/api/v1/transactions/score",
        headers={**headers, "Idempotency-Key": "idem-legit-001"},
        json={
            "user_id": "usr_legit",
            "channel": "UPI",
            "merchant_category": "COMMUTE",
            "amount_inr": 180,
            "hour_of_day": 10,
            "tx_velocity_1h": 1,
            "distance_from_home_km": 3.5,
            "device_age_days": 420,
            "is_new_merchant": False,
            "is_international": False,
        },
    )
    assert legit_res.status_code == 200
    legit_data = legit_res.json()
    assert legit_data["decision"] == "ALLOW"
    assert legit_data["risk_score"] < 35
    assert legit_data["idempotent_replay"] is False

    # Replay same idempotency key
    replay_res = client.post(
        "/api/v1/transactions/score",
        headers={**headers, "Idempotency-Key": "idem-legit-001"},
        json={
            "user_id": "usr_legit",
            "channel": "UPI",
            "merchant_category": "COMMUTE",
            "amount_inr": 180,
            "hour_of_day": 10,
            "tx_velocity_1h": 1,
            "distance_from_home_km": 3.5,
            "device_age_days": 420,
            "is_new_merchant": False,
            "is_international": False,
        },
    )
    assert replay_res.status_code == 200
    assert replay_res.json()["idempotent_replay"] is True
    assert replay_res.json()["transaction_id"] == legit_data["transaction_id"]

    # High-risk fraudulent transaction
    fraud_res = client.post(
        "/api/v1/transactions/score",
        headers=headers,
        json={
            "user_id": "usr_fraud",
            "channel": "CREDIT_CARD",
            "merchant_category": "ELECTRONICS",
            "amount_inr": 95000,
            "hour_of_day": 2,
            "tx_velocity_1h": 9,
            "distance_from_home_km": 850.0,
            "device_age_days": 2,
            "is_new_merchant": True,
            "is_international": True,
        },
    )
    assert fraud_res.status_code == 200
    fraud_data = fraud_res.json()
    assert fraud_data["decision"] == "BLOCK"
    assert fraud_data["risk_score"] >= 70
    assert len(fraud_data["risk_factors"]) >= 3


def test_audit_log_and_stats():
    headers = get_auth_headers()
    stats_res = client.get("/api/v1/audit/stats", headers=headers)
    assert stats_res.status_code == 200
    assert stats_res.json()["total_scored"] >= 2

    log_res = client.get("/api/v1/audit/transactions?limit=10", headers=headers)
    assert log_res.status_code == 200
    assert len(log_res.json()["transactions"]) >= 2
