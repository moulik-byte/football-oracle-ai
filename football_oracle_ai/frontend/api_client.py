"""
Football Oracle AI — API Client
Module 6: Streamlit Frontend

Typed wrapper around the FastAPI backend.
All Streamlit pages import from this module — never call requests directly.

Caching:
  st.cache_data with short TTLs so the dashboard auto-refreshes
  without hammering the backend on every rerender.
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any, Optional

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")
TIMEOUT  = 30   # seconds


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _get(path: str, params: dict | None = None) -> dict | None:
    """GET request with error surfacing via st.error."""
    try:
        resp = requests.get(f"{API_BASE}{path}", params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"⚠️ Cannot connect to API at {API_BASE}. Is the backend running?")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text[:200]}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def _post(path: str, body: dict) -> dict | None:
    """POST request with error surfacing via st.error."""
    try:
        resp = requests.post(f"{API_BASE}{path}", json=body, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"⚠️ Cannot connect to API at {API_BASE}. Is the backend running?")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text[:200]}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


# ---------------------------------------------------------------------------
# Cached API calls
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)   # 5 min — team list rarely changes
def get_all_teams() -> list[dict]:
    """Return all teams from DB via a direct team list endpoint."""
    # We hit /team with a dummy request; instead use the history endpoint
    # which surfaces all teams indirectly. In practice teams come from
    # the DB directly — but we keep the frontend decoupled from DB.
    # For the team selector we use a lightweight teams list endpoint.
    resp = _get("/teams")
    if resp and isinstance(resp, list):
        return resp
    # Fallback: empty list (page will show a warning)
    return []


@st.cache_data(ttl=60)
def predict_match(
    home_team_id:  int,
    away_team_id:  int,
    match_date:    str,
    neutral_venue: bool = False,
) -> dict | None:
    return _post("/predict", {
        "home_team_id":  home_team_id,
        "away_team_id":  away_team_id,
        "match_date":    match_date,
        "neutral_venue": neutral_venue,
    })


@st.cache_data(ttl=300)
def get_team(team_id: int, as_of_date: str, window: int = 5) -> dict | None:
    return _get("/team", {"team_id": team_id, "as_of_date": as_of_date, "window": window})


@st.cache_data(ttl=300)
def get_player(player_id: int, as_of_date: str, window: int = 5) -> dict | None:
    return _get("/player", {"player_id": player_id, "as_of_date": as_of_date, "window": window})


@st.cache_data(ttl=120)
def get_xg(match_id: Optional[int] = None, team_id: Optional[int] = None, as_of_date: str = "") -> dict | None:
    params: dict = {}
    if match_id:
        params["match_id"] = match_id
    if team_id:
        params["team_id"] = team_id
    if as_of_date:
        params["as_of_date"] = as_of_date
    return _get("/xg", params)


@st.cache_data(ttl=60)
def simulate_tournament(
    tournament:   str = "FIFA World Cup 2026",
    n_iterations: int = 100_000,
    random_seed:  Optional[int] = None,
    team_ids:     Optional[list[int]] = None,
) -> dict | None:
    body: dict = {
        "tournament":   tournament,
        "n_iterations": n_iterations,
    }
    if random_seed is not None:
        body["random_seed"] = random_seed
    if team_ids:
        body["team_ids"] = team_ids
    return _post("/simulate", body)


@st.cache_data(ttl=120)
def get_history(
    team_id:   Optional[int]  = None,
    from_date: Optional[str]  = None,
    to_date:   Optional[str]  = None,
    page:      int            = 1,
    page_size: int            = 20,
) -> dict | None:
    params: dict = {"page": page, "page_size": page_size}
    if team_id:   params["team_id"]   = team_id
    if from_date: params["from_date"] = from_date
    if to_date:   params["to_date"]   = to_date
    return _get("/history", params)


@st.cache_data(ttl=300)
def get_model_performance() -> dict | None:
    return _get("/model-performance")


@st.cache_data(ttl=10)
def get_health() -> dict | None:
    return _get("/health")
