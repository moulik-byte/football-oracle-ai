"""
Football Oracle AI — API Schemas
Module 5: FastAPI Backend

All Pydantic v2 request/response models for every endpoint.
Schemas are the single source of truth for the API contract.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Shared / primitives
# ---------------------------------------------------------------------------

class TeamRef(BaseModel):
    team_id:      int
    name:         str
    country_code: str


class HealthResponse(BaseModel):
    status:    str = "ok"
    version:   str
    timestamp: datetime


# ---------------------------------------------------------------------------
# /predict  — match outcome prediction
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    home_team_id:  int   = Field(..., gt=0, description="DB team id for home side")
    away_team_id:  int   = Field(..., gt=0, description="DB team id for away side")
    match_date:    date  = Field(default_factory=date.today)
    neutral_venue: bool  = Field(False, description="True for neutral ground matches")

    @model_validator(mode="after")
    def different_teams(self) -> "PredictRequest":
        if self.home_team_id == self.away_team_id:
            raise ValueError("home_team_id and away_team_id must be different")
        return self


class SHAPFactor(BaseModel):
    feature:    str
    shap_value: float
    direction:  str   # 'positive' | 'negative'


class PredictResponse(BaseModel):
    home_team:          TeamRef
    away_team:          TeamRef
    match_date:         date
    neutral_venue:      bool

    # Probabilities
    home_win_prob:      float = Field(..., ge=0.0, le=1.0)
    draw_prob:          float = Field(..., ge=0.0, le=1.0)
    away_win_prob:      float = Field(..., ge=0.0, le=1.0)

    # Explainability
    nl_explanation:          str
    key_positive_factors:    list[SHAPFactor]
    key_negative_factors:    list[SHAPFactor]
    shap_values:             dict[str, float]

    # Meta
    model_version:      str
    predicted_at:       datetime
    prediction_id:      Optional[int] = None


# ---------------------------------------------------------------------------
# /xg  — expected goals
# ---------------------------------------------------------------------------

class XGRequest(BaseModel):
    match_id:   Optional[int]  = None
    team_id:    Optional[int]  = None
    as_of_date: date           = Field(default_factory=date.today)


class ShotXGDetail(BaseModel):
    shot_id:     int
    player_name: Optional[str]
    distance_m:  Optional[float]
    angle_deg:   Optional[float]
    body_part:   Optional[str]
    shot_type:   Optional[str]
    minute:      Optional[int]
    is_goal:     bool
    xg_value:    Optional[float]


class TeamXGSummary(BaseModel):
    team_id:      int
    team_name:    str
    xg_total:     float
    xga_total:    float
    shots:        int
    shots_on_target: Optional[int]
    xg_per_shot:  Optional[float]


class XGResponse(BaseModel):
    match_id:       Optional[int]
    as_of_date:     date
    home_team:      Optional[TeamXGSummary]
    away_team:      Optional[TeamXGSummary]
    shot_details:   list[ShotXGDetail]
    total_shots:    int


# ---------------------------------------------------------------------------
# /team  — team analytics
# ---------------------------------------------------------------------------

class TeamRequest(BaseModel):
    team_id:    int  = Field(..., gt=0)
    as_of_date: date = Field(default_factory=date.today)
    window:     int  = Field(5, ge=1, le=20, description="Rolling form window (matches)")


class EloHistory(BaseModel):
    date:       date
    elo:        float
    change:     float
    opponent:   Optional[str]
    result:     Optional[str]


class TeamResponse(BaseModel):
    team:           TeamRef
    as_of_date:     date

    # Elo
    current_elo:    float
    elo_index:      float          # 0-100 relative percentile
    elo_trend:      float          # positive = improving
    elo_history:    list[EloHistory]

    # Form
    form_score:     float          # 0-100
    wins:           int
    draws:          int
    losses:         int
    goals_scored:   int
    goals_conceded: int
    xg_for_avg:     Optional[float]
    xg_against_avg: Optional[float]
    possession_avg: Optional[float]
    window_matches: int

    # Squad
    squad_strength_score:   float
    available_players:      Optional[int]
    missing_players:        Optional[int]
    avg_squad_quality:      Optional[float]
    team_avg_fatigue:       Optional[float]


# ---------------------------------------------------------------------------
# /player  — player analytics
# ---------------------------------------------------------------------------

class PlayerRequest(BaseModel):
    player_id:  int  = Field(..., gt=0)
    as_of_date: date = Field(default_factory=date.today)
    window:     int  = Field(5, ge=1, le=20)


class PlayerResponse(BaseModel):
    player_id:      int
    name:           str
    team:           TeamRef
    position:       Optional[str]

    as_of_date:     date
    window_matches: int

    # Form
    form_index:     float          # 0-100
    goals:          int
    assists:        int
    xg:             Optional[float]
    xa:             Optional[float]
    minutes_played: int
    progressive_carries: Optional[int]
    progressive_passes:  Optional[int]

    # Per-90
    goal_contribution_per90: Optional[float]
    xg_per90:               Optional[float]

    # Fatigue
    fatigue_score:      float      # 0-100 (100=rested)
    fatigue_tier:       str
    minutes_last_7d:    int
    consecutive_starts: int
    recovery_days:      int


# ---------------------------------------------------------------------------
# /simulate  — World Cup tournament simulation
# ---------------------------------------------------------------------------

class SimulateRequest(BaseModel):
    tournament:   str  = Field("FIFA World Cup 2026", min_length=3)
    n_iterations: int  = Field(100_000, ge=1_000, description="Capped at 1,000,000")
    random_seed:  Optional[int] = None
    team_ids:     Optional[list[int]] = Field(
        None,
        description="Subset of teams to include. Defaults to all active teams."
    )

    @field_validator("n_iterations")
    @classmethod
    def cap_iterations(cls, v: int) -> int:
        return min(v, 1_000_000)


class TeamSimResult(BaseModel):
    team_id:        int
    team_name:      str
    group:          str
    current_elo:    Optional[float]

    group_qual_pct: float  = Field(..., ge=0, le=100)
    r16_pct:        float  = Field(..., ge=0, le=100)
    qf_pct:         float  = Field(..., ge=0, le=100)
    sf_pct:         float  = Field(..., ge=0, le=100)
    final_pct:      float  = Field(..., ge=0, le=100)
    champion_pct:   float  = Field(..., ge=0, le=100)


class SimulateResponse(BaseModel):
    tournament:     str
    n_iterations:   int
    simulated_at:   datetime
    elapsed_s:      float
    simulation_id:  Optional[int]
    team_results:   list[TeamSimResult]


# ---------------------------------------------------------------------------
# /history  — past predictions
# ---------------------------------------------------------------------------

class HistoryRequest(BaseModel):
    team_id:    Optional[int] = None
    from_date:  Optional[date] = None
    to_date:    Optional[date] = None
    page:       int = Field(1, ge=1)
    page_size:  int = Field(20, ge=1, le=100)


class PredictionRecord(BaseModel):
    prediction_id:  int
    match_id:       int
    match_date:     date
    home_team:      str
    away_team:      str
    home_win_prob:  float
    draw_prob:      float
    away_win_prob:  float
    actual_outcome: Optional[str]
    was_correct:    Optional[bool]
    model_version:  Optional[str]
    predicted_at:   datetime
    nl_explanation: Optional[str]


class HistoryResponse(BaseModel):
    predictions:    list[PredictionRecord]
    total:          int
    page:           int
    page_size:      int
    accuracy_rate:  Optional[float]   # fraction correct where outcome known


# ---------------------------------------------------------------------------
# /model-performance  — live model metrics
# ---------------------------------------------------------------------------

class ModelPerformanceRecord(BaseModel):
    model_name:        str
    model_version:     str
    evaluated_at:      datetime
    roc_auc:           Optional[float]
    brier_score:       Optional[float]
    log_loss:          Optional[float]
    accuracy:          Optional[float]
    calibration_error: Optional[float]
    vs_elo_baseline:   Optional[float]
    n_samples:         Optional[int]
    notes:             Optional[str]


class ModelPerformanceResponse(BaseModel):
    models:     list[ModelPerformanceRecord]
    updated_at: datetime


# ---------------------------------------------------------------------------
# Error responses
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    error:   str
    detail:  Optional[str] = None
    code:    int
