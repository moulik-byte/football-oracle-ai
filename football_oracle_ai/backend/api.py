"""
Football Oracle AI — FastAPI Application
Module 5: FastAPI Backend

Entry point. Registers all routers, middleware, error handlers,
and the health check endpoint.

Run locally:
    uvicorn backend.api:app --reload --port 8000

Production (inside Docker):
    uvicorn backend.api:app --host 0.0.0.0 --port 8000 --workers 2
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.dependencies import lifespan
from backend.routes.predict import router as predict_router
from backend.routes.teams import router as teams_router
from backend.routes.analytics import (
    xg_router,
    team_router,
    player_router,
    simulate_router,
    history_router,
    perf_router,
)
from backend.schemas import ErrorResponse, HealthResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format  = "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    level   = logging.INFO,
)
logger = logging.getLogger("football_oracle.api")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

API_VERSION = "1.0.0"

app = FastAPI(
    title          = "Football Oracle AI",
    description    = (
        "Production-grade FIFA World Cup prediction and football intelligence platform. "
        "Provides match predictions, xG analytics, player/team form indices, "
        "fatigue scoring, squad strength, and Monte Carlo tournament simulation — "
        "all with SHAP-based explainability."
    ),
    version        = API_VERSION,
    lifespan       = lifespan,
    docs_url       = "/docs",
    redoc_url      = "/redoc",
    openapi_url    = "/openapi.json",
)

# ---------------------------------------------------------------------------
# CORS (permissive for public read-only API)
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = False,
    allow_methods     = ["GET", "POST"],
    allow_headers     = ["*"],
)

# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code = 500,
        content     = ErrorResponse(
            error  = "Internal server error",
            detail = str(exc),
            code   = 500,
        ).model_dump(),
    )

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """API health check. Returns status and current version."""
    return HealthResponse(
        status    = "ok",
        version   = API_VERSION,
        timestamp = datetime.now(timezone.utc),
    )

# ---------------------------------------------------------------------------
# Register routers
# ---------------------------------------------------------------------------

app.include_router(predict_router)
app.include_router(teams_router)
app.include_router(xg_router)
app.include_router(team_router)
app.include_router(player_router)
app.include_router(simulate_router)
app.include_router(history_router)
app.include_router(perf_router)

# ---------------------------------------------------------------------------
# Root redirect to docs
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")
