"""FastAPI application for PayGuard Real-Time UPI & Credit Card Fraud Detection."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.db import (
    DEFAULT_DB_PATH,
    get_audit_stats,
    get_idempotent_response,
    init_db,
    list_audit_transactions,
    log_transaction_audit,
    save_idempotent_response,
)
from app.scoring import FraudScoringEngine
from app.security import DEMO_USERS, SlidingWindowRateLimiter, create_access_token, verify_token

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"

app = FastAPI(
    title="PayGuard — Real-Time UPI & Credit Card Fraud Detection API",
    version="1.0.0",
    description="Hybrid ML + rule-based fintech fraud scoring API with JWT auth, rate limiting, and SQL audit logging.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rate_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60)
engine = FraudScoringEngine()
init_db(DEFAULT_DB_PATH)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = rate_limiter.check(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Try again shortly."},
                headers={"Retry-After": str(retry_after)},
            )
    return await call_next(request)


class TokenRequest(BaseModel):
    username: str = Field(..., examples=["analyst@fibe.in"])
    password: str = Field(..., examples=["fibe-risk-2026"])


class TransactionRequest(BaseModel):
    user_id: str = Field(default="usr_fibe_1042", min_length=2, max_length=64)
    channel: Literal["UPI", "CREDIT_CARD"] = "UPI"
    merchant_category: Literal[
        "FOOD", "COMMUTE", "RETAIL", "ELECTRONICS", "TRAVEL", "UTILITIES"
    ] = "FOOD"
    amount_inr: float = Field(..., gt=0, le=1_000_000)
    hour_of_day: int = Field(..., ge=0, le=23)
    tx_velocity_1h: int = Field(..., ge=1, le=100)
    distance_from_home_km: float = Field(..., ge=0, le=20_000)
    device_age_days: int = Field(..., ge=0, le=5000)
    is_new_merchant: bool = False
    is_international: bool = False


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "payguard", "model_loaded": True}


@app.post("/auth/token")
def login(payload: TokenRequest):
    expected_pw = DEMO_USERS.get(payload.username)
    if not expected_pw or expected_pw != payload.password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    token = create_access_token(subject=payload.username)
    return {"access_token": token, "token_type": "bearer", "expires_in": 3600}


@app.post("/api/v1/transactions/score")
def score_transaction(
    payload: TransactionRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    _claims: dict = Depends(verify_token),
):
    if idempotency_key:
        cached = get_idempotent_response(idempotency_key, DEFAULT_DB_PATH)
        if cached is not None:
            return {**cached, "idempotent_replay": True}

    result = engine.score(payload.model_dump())
    response = {
        "transaction_id": f"tx_{uuid.uuid4().hex[:12]}",
        "user_id": payload.user_id,
        "channel": payload.channel,
        "merchant_category": payload.merchant_category,
        "amount_inr": payload.amount_inr,
        **result,
        "idempotent_replay": False,
    }

    log_transaction_audit(response, DEFAULT_DB_PATH)
    if idempotency_key:
        save_idempotent_response(idempotency_key, response, DEFAULT_DB_PATH)

    return response


@app.get("/api/v1/audit/transactions")
def get_audit_log(limit: int = 25, _claims: dict = Depends(verify_token)):
    safe_limit = max(1, min(limit, 100))
    return {"transactions": list_audit_transactions(safe_limit, DEFAULT_DB_PATH)}


@app.get("/api/v1/audit/stats")
def audit_stats(_claims: dict = Depends(verify_token)):
    return get_audit_stats(DEFAULT_DB_PATH)


@app.get("/api/v1/model/metrics")
def model_metrics():
    return engine.metrics


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_dashboard():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "PayGuard API running. Visit /docs for Swagger UI."}
