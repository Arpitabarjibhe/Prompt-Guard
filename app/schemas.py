"""Pydantic request and response schemas for the Prompt Firewall API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CheckRequest(BaseModel):
    """Input payload for POST /check."""

    text: str = Field(..., min_length=1, description="Text to inspect before sending to an LLM.")
    source: Literal["user", "document"] = Field(
        default="user",
        description="Origin of the text: direct user message or external document.",
    )


class CheckResponse(BaseModel):
    """Firewall decision returned by POST /check."""

    decision: Literal["allow", "flag", "block"]
    score: float = Field(..., ge=0.0, le=1.0)
    layer: Literal["cache", "rules", "classifier", "judge"]
    reason: str
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Service readiness returned by GET /health."""

    status: str
    classifier_loaded: bool
    judge_configured: bool


class StatsResponse(BaseModel):
    """Aggregated telemetry returned by GET /stats."""

    total_checks: int
    decisions: dict[str, int]
    layers: dict[str, int]
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    judge_calls: int
    judge_call_rate_pct: float
    total_cost_usd: float
    cost_per_1k_usd: float
