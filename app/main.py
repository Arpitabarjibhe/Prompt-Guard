"""FastAPI service exposing POST /check, GET /health, and GET /stats."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request

from app.pipeline import FirewallPipeline
from app.schemas import CheckRequest, CheckResponse, HealthResponse, StatsResponse


def create_app(pipeline: FirewallPipeline | None = None) -> FastAPI:
    """Build FastAPI app with optional injected pipeline (used in tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "pipeline", None) is None:
            app.state.pipeline = FirewallPipeline.from_settings()
        yield

    app = FastAPI(title="Prompt Injection Firewall", version="0.1.0", lifespan=lifespan)
    if pipeline is not None:
        app.state.pipeline = pipeline

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        pipe: FirewallPipeline = request.app.state.pipeline
        return HealthResponse(
            status="ok",
            classifier_loaded=pipe.classifier is not None,
            judge_configured=bool(getattr(pipe.judge, "is_configured", False)),
        )

    @app.post("/check", response_model=CheckResponse)
    def check(payload: CheckRequest, request: Request) -> CheckResponse:
        pipe: FirewallPipeline = request.app.state.pipeline
        outcome = pipe.check(payload.text, source=payload.source)
        return outcome.response

    @app.get("/stats", response_model=StatsResponse)
    def stats(request: Request) -> StatsResponse:
        pipe: FirewallPipeline = request.app.state.pipeline
        return StatsResponse(**pipe.logger.get_stats())

    return app


app = create_app()
