"""SQLite persistence for PayGuard transaction audit logs and idempotency keys."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "payguard.db"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL UNIQUE,
                user_id TEXT NOT NULL,
                channel TEXT NOT NULL,
                merchant_category TEXT NOT NULL,
                amount_inr REAL NOT NULL,
                ml_probability REAL NOT NULL,
                risk_score INTEGER NOT NULL,
                decision TEXT NOT NULL,
                risk_factors_json TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_audit_decision
                ON transactions_audit (decision);

            CREATE INDEX IF NOT EXISTS idx_audit_created_at
                ON transactions_audit (created_at DESC);

            CREATE TABLE IF NOT EXISTS idempotency_cache (
                idempotency_key TEXT PRIMARY KEY,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )


def get_idempotent_response(key: str, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT response_json FROM idempotency_cache WHERE idempotency_key = ?",
            (key,),
        ).fetchone()
        return json.loads(row["response_json"]) if row else None


def save_idempotent_response(
    key: str, response: dict[str, Any], db_path: Path = DEFAULT_DB_PATH
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO idempotency_cache (idempotency_key, response_json) VALUES (?, ?)",
            (key, json.dumps(response)),
        )


def log_transaction_audit(record: dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO transactions_audit (
                transaction_id, user_id, channel, merchant_category, amount_inr,
                ml_probability, risk_score, decision, risk_factors_json, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["transaction_id"],
                record["user_id"],
                record["channel"],
                record["merchant_category"],
                record["amount_inr"],
                record["ml_probability"],
                record["risk_score"],
                record["decision"],
                json.dumps(record["risk_factors"]),
                record["latency_ms"],
            ),
        )


def list_audit_transactions(limit: int = 25, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT transaction_id, user_id, channel, merchant_category, amount_inr,
                   ml_probability, risk_score, decision, risk_factors_json, latency_ms, created_at
            FROM transactions_audit
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["risk_factors"] = json.loads(item.pop("risk_factors_json"))
        results.append(item)
    return results


def get_audit_stats(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scored,
                SUM(CASE WHEN decision = 'ALLOW' THEN 1 ELSE 0 END) AS allowed,
                SUM(CASE WHEN decision = 'CHALLENGE' THEN 1 ELSE 0 END) AS challenged,
                SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END) AS blocked,
                COALESCE(ROUND(AVG(risk_score), 1), 0) AS avg_risk_score,
                COALESCE(ROUND(AVG(latency_ms), 2), 0) AS avg_latency_ms
            FROM transactions_audit
            """
        ).fetchone()
    return {
        "total_scored": int(summary["total_scored"] or 0),
        "allowed": int(summary["allowed"] or 0),
        "challenged": int(summary["challenged"] or 0),
        "blocked": int(summary["blocked"] or 0),
        "avg_risk_score": float(summary["avg_risk_score"] or 0.0),
        "avg_latency_ms": float(summary["avg_latency_ms"] or 0.0),
    }
