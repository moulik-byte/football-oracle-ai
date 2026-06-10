"""
Football Oracle AI — Remaining Routes
Module 5: FastAPI Backend

Routes:
  GET  /xg              — xG data for a match or team
  GET  /team            — team analytics and form
  GET  /player          — player analytics and form index
  POST /simulate        — World Cup Monte Carlo simulation
  GET  /history         — past prediction records
  GET  /model-performance — live model metrics
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.dependencies import (
    fetch_player,
    fetch_team,
    get_db,
    ModelState,
)
from backend.schemas import (
    EloHistory,
    HistoryResponse,
    ModelPerformanceRecord,
    ModelPerformanceResponse,
    PlayerRequest,
    PlayerResponse,
    PredictionRecord,
    SimulateRequest,
    SimulateResponse,
    TeamRef,
    TeamRequest,
    TeamResponse,
    TeamSimResult,
    TeamXGSummary,
    XGRequest,
    XGResponse,
    ShotXGDetail,
)

# ---------------------------------------------------------------------------
# /xg
# ---------------------------------------------------------------------------

xg_router = APIRouter(prefix="/xg", tags=["Expected Goals"])


@xg_router.get("", response_model=XGResponse)
def get_xg(
    match_id:   Optional[int]  = Query(None),
    team_id:    Optional[int]  = Query(None),
    as_of_date: date           = Query(default_factory=date.today),
    db:         Session        = Depends(get_db),
) -> XGResponse:
    """
    Return expected goals data.
    Provide match_id for a specific match breakdown,
    or team_id for recent team-level xG trends.
    """
    if match_id is None and team_id is None:
        raise HTTPException(status_code=400, detail="Provide match_id or team_id")

    shot_rows = []
    home_summary = away_summary = None

    if match_id:
        # Fetch match teams
        match = db.execute(
            text("SELECT home_team_id, away_team_id FROM matches WHERE id = :mid"),
            {"mid": match_id},
        ).fetchone()
        if not match:
            raise HTTPException(status_code=404, detail=f"Match {match_id} not found")

        home_team = fetch_team(db, match[0])
        away_team = fetch_team(db, match[1])

        # Shots with xG
        shots = db.execute(
            text("""
                SELECT
                    s.id, p.name, s.team_id,
                    s.distance_m, s.angle_deg,
                    s.body_part, s.shot_type,
                    s.minute, s.is_goal, s.xg_value,
                    s.shots_on_target
                FROM shots s
                LEFT JOIN players p ON p.id = s.player_id
                WHERE s.match_id = :mid
                ORDER BY s.minute
            """),
            {"mid": match_id},
        ).fetchall()

        shot_rows = [
            ShotXGDetail(
                shot_id     = r[0],
                player_name = r[1],
                distance_m  = r[3],
                angle_deg   = r[4],
                body_part   = r[5],
                shot_type   = r[6],
                minute      = r[7],
                is_goal     = bool(r[8]),
                xg_value    = float(r[9]) if r[9] else None,
            )
            for r in shots
        ]

        # Team summaries from events table
        for tid, summary_slot in [(match[0], "home"), (match[1], "away")]:
            ev = db.execute(
                text("""
                    SELECT xg_total, xga_total, shots_total, shots_on_target
                    FROM events
                    WHERE match_id = :mid AND team_id = :tid
                """),
                {"mid": match_id, "tid": tid},
            ).fetchone()

            team_info = home_team if tid == match[0] else away_team
            xg_t  = float(ev[0]) if ev and ev[0] else 0.0
            xga_t = float(ev[1]) if ev and ev[1] else 0.0
            sh    = int(ev[2]) if ev and ev[2] else 0
            sot   = int(ev[3]) if ev and ev[3] else None

            summary = TeamXGSummary(
                team_id         = tid,
                team_name       = team_info["name"],
                xg_total        = xg_t,
                xga_total       = xga_t,
                shots           = sh,
                shots_on_target = sot,
                xg_per_shot     = round(xg_t / sh, 3) if sh > 0 else None,
            )
            if summary_slot == "home":
                home_summary = summary
            else:
                away_summary = summary

    return XGResponse(
        match_id    = match_id,
        as_of_date  = as_of_date,
        home_team   = home_summary,
        away_team   = away_summary,
        shot_details= shot_rows,
        total_shots = len(shot_rows),
    )


# ---------------------------------------------------------------------------
# /team
# ---------------------------------------------------------------------------

team_router = APIRouter(prefix="/team", tags=["Team Analytics"])


@team_router.get("", response_model=TeamResponse)
def get_team(
    team_id:    int    = Query(..., gt=0),
    as_of_date: date   = Query(default_factory=date.today),
    window:     int    = Query(5, ge=1, le=20),
    db:         Session = Depends(get_db),
) -> TeamResponse:
    """
    Full team analytics: Elo rating, form metrics, squad strength, and fatigue.
    """
    team_info = fetch_team(db, team_id)

    # Elo
    elo_row = db.execute(
        text("""
            SELECT elo_after FROM elo_ratings
            WHERE team_id = :tid AND rating_date <= :dt AND source_name = 'derived'
            ORDER BY rating_date DESC, id DESC LIMIT 1
        """),
        {"tid": team_id, "dt": as_of_date},
    ).fetchone()
    current_elo = float(elo_row[0]) if elo_row else 1500.0

    # Elo history (last 10)
    elo_history_rows = db.execute(
        text("""
            SELECT er.rating_date, er.elo_after, er.elo_before,
                   t.name, er.match_result
            FROM elo_ratings er
            LEFT JOIN teams t ON t.id = er.opponent_id
            WHERE er.team_id = :tid AND er.rating_date <= :dt AND er.source_name = 'derived'
            ORDER BY er.rating_date DESC, er.id DESC LIMIT 10
        """),
        {"tid": team_id, "dt": as_of_date},
    ).fetchall()

    elo_history = [
        EloHistory(
            date     = r[0],
            elo      = float(r[1]),
            change   = round(float(r[1]) - float(r[2]), 2),
            opponent = r[3],
            result   = r[4],
        )
        for r in elo_history_rows
    ]

    # Elo index (0-100)
    elo_index = round(max(0, min(100, (current_elo - 1000) / 12)), 2)
    elo_trend = round(
        sum(h.change for h in elo_history[:5]) / max(len(elo_history[:5]), 1), 2
    )

    # Form
    form_row = db.execute(
        text("""
            SELECT wins, draws, losses, goals_scored, goals_conceded,
                   xg_for, xg_against, possession_avg, form_score
            FROM team_form
            WHERE team_id = :tid AND as_of_date <= :dt AND window_matches = :wm
            ORDER BY as_of_date DESC LIMIT 1
        """),
        {"tid": team_id, "dt": as_of_date, "wm": window},
    ).fetchone()

    wins = draws = losses = goals_scored = goals_conceded = 0
    xg_for = xg_against = possession_avg = None
    form_score = 50.0

    if form_row:
        wins, draws, losses = int(form_row[0]), int(form_row[1]), int(form_row[2])
        goals_scored = int(form_row[3])
        goals_conceded = int(form_row[4])
        xg_for         = float(form_row[5]) if form_row[5] else None
        xg_against     = float(form_row[6]) if form_row[6] else None
        possession_avg = float(form_row[7]) if form_row[7] else None
        form_score     = float(form_row[8]) if form_row[8] else 50.0

    # Squad
    squad_row = db.execute(
        text("""
            SELECT squad_strength_score, available_players, missing_players,
                   avg_squad_quality, form_adjusted_quality
            FROM squad_availability
            WHERE team_id = :tid AND as_of_date <= :dt
            ORDER BY as_of_date DESC LIMIT 1
        """),
        {"tid": team_id, "dt": as_of_date},
    ).fetchone()

    squad_score = float(squad_row[0]) if squad_row and squad_row[0] else 50.0
    avail_p     = int(squad_row[1]) if squad_row and squad_row[1] else None
    missing_p   = int(squad_row[2]) if squad_row and squad_row[2] else None
    avg_quality = float(squad_row[3]) if squad_row and squad_row[3] else None

    # Team fatigue average (from fatigue table)
    fatigue_row = db.execute(
        text("""
            SELECT AVG(f.fatigue_score)
            FROM fatigue f
            JOIN players p ON p.id = f.player_id
            WHERE p.team_id = :tid AND f.as_of_date <= :dt
              AND f.as_of_date >= :dt - INTERVAL '7 days'
        """),
        {"tid": team_id, "dt": as_of_date},
    ).fetchone()
    team_avg_fatigue = float(fatigue_row[0]) if fatigue_row and fatigue_row[0] else None

    return TeamResponse(
        team           = TeamRef(**team_info),
        as_of_date     = as_of_date,
        current_elo    = round(current_elo, 2),
        elo_index      = elo_index,
        elo_trend      = elo_trend,
        elo_history    = elo_history,
        form_score     = round(form_score, 2),
        wins           = wins,
        draws          = draws,
        losses         = losses,
        goals_scored   = goals_scored,
        goals_conceded = goals_conceded,
        xg_for_avg     = xg_for,
        xg_against_avg = xg_against,
        possession_avg = possession_avg,
        window_matches = window,
        squad_strength_score = squad_score,
        available_players    = avail_p,
        missing_players      = missing_p,
        avg_squad_quality    = avg_quality,
        team_avg_fatigue     = team_avg_fatigue,
    )


# ---------------------------------------------------------------------------
# /player
# ---------------------------------------------------------------------------

player_router = APIRouter(prefix="/player", tags=["Player Analytics"])


@player_router.get("", response_model=PlayerResponse)
def get_player(
    player_id:  int    = Query(..., gt=0),
    as_of_date: date   = Query(default_factory=date.today),
    window:     int    = Query(5, ge=1, le=20),
    db:         Session = Depends(get_db),
) -> PlayerResponse:
    """
    Player form index (0-100), per-90 stats, and fatigue score.
    """
    player_info = fetch_player(db, player_id)

    # Form (rolling window)
    form_row = db.execute(
        text("""
            SELECT goals, assists, xg, xa, minutes_played,
                   progressive_carries, progressive_passes,
                   form_index
            FROM player_form
            WHERE player_id = :pid AND as_of_date <= :dt AND window_matches = :wm
            ORDER BY as_of_date DESC LIMIT 1
        """),
        {"pid": player_id, "dt": as_of_date, "wm": window},
    ).fetchone()

    goals = assists = minutes_played = 0
    xg = xa = None
    prog_carries = prog_passes = None
    form_index = 0.0
    gc_per90 = xg_per90 = None

    if form_row:
        goals         = int(form_row[0] or 0)
        assists       = int(form_row[1] or 0)
        xg            = float(form_row[2]) if form_row[2] else None
        xa            = float(form_row[3]) if form_row[3] else None
        minutes_played= int(form_row[4] or 0)
        prog_carries  = int(form_row[5]) if form_row[5] else None
        prog_passes   = int(form_row[6]) if form_row[6] else None
        form_index    = float(form_row[7] or 0)

        if minutes_played > 0:
            mins_90  = minutes_played / 90
            gc_per90 = round((goals + assists) / mins_90, 3)
            xg_per90 = round((xg or 0) / mins_90, 3)

    # Fatigue
    fat_row = db.execute(
        text("""
            SELECT fatigue_score, minutes_last_7d, consecutive_starts, recovery_days
            FROM fatigue
            WHERE player_id = :pid AND as_of_date <= :dt
            ORDER BY as_of_date DESC LIMIT 1
        """),
        {"pid": player_id, "dt": as_of_date},
    ).fetchone()

    fatigue_score      = float(fat_row[0]) if fat_row and fat_row[0] else 100.0
    minutes_last_7d    = int(fat_row[1]) if fat_row and fat_row[1] else 0
    consecutive_starts = int(fat_row[2]) if fat_row and fat_row[2] else 0
    recovery_days      = int(fat_row[3]) if fat_row and fat_row[3] else 99

    fatigue_tier = (
        "fully_rested"   if fatigue_score >= 90 else
        "light_fatigue"  if fatigue_score >= 70 else
        "moderate_fatigue" if fatigue_score >= 50 else
        "high_fatigue"   if fatigue_score >= 30 else
        "severe_fatigue"
    )

    return PlayerResponse(
        player_id      = player_info["player_id"],
        name           = player_info["name"],
        team           = TeamRef(**player_info["team"]),
        position       = player_info["position"],
        as_of_date     = as_of_date,
        window_matches = window,
        form_index     = round(form_index, 2),
        goals          = goals,
        assists        = assists,
        xg             = xg,
        xa             = xa,
        minutes_played = minutes_played,
        progressive_carries       = prog_carries,
        progressive_passes        = prog_passes,
        goal_contribution_per90   = gc_per90,
        xg_per90                  = xg_per90,
        fatigue_score      = round(fatigue_score, 2),
        fatigue_tier       = fatigue_tier,
        minutes_last_7d    = minutes_last_7d,
        consecutive_starts = consecutive_starts,
        recovery_days      = recovery_days,
    )


# ---------------------------------------------------------------------------
# /simulate
# ---------------------------------------------------------------------------

simulate_router = APIRouter(prefix="/simulate", tags=["Tournament Simulation"])


@simulate_router.post("", response_model=SimulateResponse)
def simulate_tournament(
    request: SimulateRequest,
    db:      Session = Depends(get_db),
) -> SimulateResponse:
    """
    Run a Monte Carlo World Cup tournament simulation.

    Runs up to 1,000,000 iterations (default 100,000).
    Returns qualification probabilities for each round through to Champion.
    """
    from models.simulation.simulator import (
        TournamentSimulator,
        TournamentTeam,
        SimulationConfig,
    )

    # Fetch teams from DB
    query = text("""
        SELECT t.id, t.name, COALESCE(tce.current_elo, 1500) AS elo
        FROM teams t
        LEFT JOIN team_current_elo tce ON tce.team_id = t.id
        WHERE t.is_active = TRUE
        {id_filter}
        ORDER BY elo DESC NULLS LAST
    """.format(
        id_filter="AND t.id = ANY(:ids)" if request.team_ids else ""
    ))

    params = {}
    if request.team_ids:
        params["ids"] = request.team_ids

    rows = db.execute(query, params).fetchall()
    if len(rows) < 4:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough active teams ({len(rows)}) — need at least 4."
        )

    # Assign groups (Elo-seeded round-robin)
    group_letters = "ABCDEFGHIJKLMNOP"
    n_groups = 8
    teams = [
        TournamentTeam(
            team_id   = r[0],
            team_name = r[1],
            group     = group_letters[i % n_groups],
            seed      = (i // n_groups) + 1,
            elo       = float(r[2]),
        )
        for i, r in enumerate(rows)
    ]

    config = SimulationConfig(
        tournament        = request.tournament,
        n_iterations      = request.n_iterations,
        random_seed       = request.random_seed,
        n_groups          = n_groups,
        group_size        = max(4, len(teams) // n_groups),
        teams_advance     = 2,
        third_place_spots = 8,
    )

    # Build Elo lookup for response
    elo_map = {r[0]: float(r[2]) for r in rows}

    simulator = TournamentSimulator(
        teams      = teams,
        config     = config,
        match_model= ModelState.match_model,
    )

    results = simulator.run()

    # Persist to DB
    sim_id = None
    try:
        model_version = ModelState.match_model.version if ModelState.match_model else "elo_only"
        sim_id = simulator.persist(results, model_version=model_version)
    except Exception:
        pass

    team_results = [
        TeamSimResult(
            team_id       = r["team_id"],
            team_name     = r["team_name"],
            group         = r["group"],
            current_elo   = elo_map.get(r["team_id"]),
            group_qual_pct= r["group_qual_pct"],
            r16_pct       = r["r16_pct"],
            qf_pct        = r["qf_pct"],
            sf_pct        = r["sf_pct"],
            final_pct     = r["final_pct"],
            champion_pct  = r["champion_pct"],
        )
        for r in results["team_results"]
    ]

    return SimulateResponse(
        tournament    = request.tournament,
        n_iterations  = request.n_iterations,
        simulated_at  = datetime.now(timezone.utc),
        elapsed_s     = results["elapsed_s"],
        simulation_id = sim_id,
        team_results  = team_results,
    )


# ---------------------------------------------------------------------------
# /history
# ---------------------------------------------------------------------------

history_router = APIRouter(prefix="/history", tags=["Prediction History"])


@history_router.get("", response_model=HistoryResponse)
def get_history(
    team_id:   Optional[int]  = Query(None),
    from_date: Optional[date] = Query(None),
    to_date:   Optional[date] = Query(None),
    page:      int            = Query(1, ge=1),
    page_size: int            = Query(20, ge=1, le=100),
    db:        Session        = Depends(get_db),
) -> HistoryResponse:
    """
    Paginated list of past predictions with actual outcomes where known.
    Filter by team or date range.
    """
    offset = (page - 1) * page_size

    filters = []
    params: dict = {"limit": page_size, "offset": offset}

    if team_id:
        filters.append("(m.home_team_id = :tid OR m.away_team_id = :tid)")
        params["tid"] = team_id
    if from_date:
        filters.append("m.match_date >= :fd")
        params["fd"] = from_date
    if to_date:
        filters.append("m.match_date <= :td")
        params["td"] = to_date

    where = ("WHERE " + " AND ".join(filters)) if filters else ""

    rows = db.execute(
        text(f"""
            SELECT
                p.id, m.id, m.match_date,
                ht.name, at.name,
                p.home_win_prob, p.draw_prob, p.away_win_prob,
                p.actual_outcome, p.was_correct,
                p.model_version, p.predicted_at,
                p.nl_explanation
            FROM predictions p
            JOIN matches m  ON m.id = p.match_id
            JOIN teams ht   ON ht.id = m.home_team_id
            JOIN teams at   ON at.id = m.away_team_id
            {where}
            ORDER BY p.predicted_at DESC
            LIMIT :limit OFFSET :offset
        """),
        params,
    ).fetchall()

    # Total count
    count_row = db.execute(
        text(f"""
            SELECT COUNT(*)
            FROM predictions p
            JOIN matches m ON m.id = p.match_id
            {where}
        """),
        {k: v for k, v in params.items() if k not in ("limit", "offset")},
    ).fetchone()
    total = int(count_row[0]) if count_row else 0

    # Accuracy rate
    acc_row = db.execute(
        text(f"""
            SELECT
                COUNT(*) FILTER (WHERE p.was_correct = TRUE)::float /
                NULLIF(COUNT(*) FILTER (WHERE p.was_correct IS NOT NULL), 0)
            FROM predictions p
            JOIN matches m ON m.id = p.match_id
            {where}
        """),
        {k: v for k, v in params.items() if k not in ("limit", "offset")},
    ).fetchone()
    accuracy_rate = float(acc_row[0]) if acc_row and acc_row[0] else None

    records = [
        PredictionRecord(
            prediction_id  = r[0],
            match_id       = r[1],
            match_date     = r[2],
            home_team      = r[3],
            away_team      = r[4],
            home_win_prob  = float(r[5]),
            draw_prob      = float(r[6]),
            away_win_prob  = float(r[7]),
            actual_outcome = r[8],
            was_correct    = r[9],
            model_version  = r[10],
            predicted_at   = r[11],
            nl_explanation = r[12],
        )
        for r in rows
    ]

    return HistoryResponse(
        predictions   = records,
        total         = total,
        page          = page,
        page_size     = page_size,
        accuracy_rate = accuracy_rate,
    )


# ---------------------------------------------------------------------------
# /model-performance
# ---------------------------------------------------------------------------

perf_router = APIRouter(prefix="/model-performance", tags=["Model Performance"])


@perf_router.get("", response_model=ModelPerformanceResponse)
def get_model_performance(
    db: Session = Depends(get_db),
) -> ModelPerformanceResponse:
    """
    Latest evaluation metrics for all trained models.
    Includes ROC AUC, Brier Score, Log Loss, and vs-Elo baseline delta.
    """
    rows = db.execute(
        text("""
            SELECT DISTINCT ON (model_name)
                model_name, model_version, evaluated_at,
                roc_auc, brier_score, log_loss, accuracy,
                calibration_error, vs_elo_baseline,
                n_samples, notes
            FROM model_performance
            ORDER BY model_name, evaluated_at DESC
        """)
    ).fetchall()

    records = [
        ModelPerformanceRecord(
            model_name        = r[0],
            model_version     = r[1],
            evaluated_at      = r[2],
            roc_auc           = float(r[3]) if r[3] else None,
            brier_score       = float(r[4]) if r[4] else None,
            log_loss          = float(r[5]) if r[5] else None,
            accuracy          = float(r[6]) if r[6] else None,
            calibration_error = float(r[7]) if r[7] else None,
            vs_elo_baseline   = float(r[8]) if r[8] else None,
            n_samples         = int(r[9]) if r[9] else None,
            notes             = r[10],
        )
        for r in rows
    ]

    return ModelPerformanceResponse(
        models     = records,
        updated_at = datetime.now(timezone.utc),
    )
