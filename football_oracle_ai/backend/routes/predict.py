"""Football Oracle AI — /predict Route (live)"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from backend.dependencies import get_db, fetch_team
from backend.schemas import PredictRequest, PredictResponse, SHAPFactor, TeamRef
import backend.model_loader as ml

router = APIRouter(prefix="/predict", tags=["Prediction"])

def _get_elo(db, team_id):
    row = db.execute(text(
        "SELECT current_elo FROM team_current_elo WHERE team_id = :tid"
    ), {"tid": team_id}).fetchone()
    return float(row[0]) if row else 1500.0

def _get_form(db, team_id):
    row = db.execute(text(
        "SELECT form_score, xg_for, xg_against FROM team_form "
        "WHERE team_id = :tid ORDER BY as_of_date DESC LIMIT 1"
    ), {"tid": team_id}).fetchone()
    if row:
        return float(row[0] or 50), float(row[1] or 0), float(row[2] or 0)
    return 50.0, 0.0, 0.0

def _elo_probs(h_elo, a_elo, neutral):
    adv = 0.0 if neutral else 100.0
    hw = 1.0 / (1.0 + 10**((a_elo - h_elo - adv) / 400.0))
    aw = 1.0 / (1.0 + 10**((h_elo - a_elo) / 400.0))
    dp = max(0.0, 1.0 - hw - aw)
    return round(hw, 4), round(dp, 4), round(aw, 4)

@router.post("", response_model=PredictResponse)
def predict_match(request: PredictRequest, db: Session = Depends(get_db)):
    home_team = fetch_team(db, request.home_team_id)
    away_team = fetch_team(db, request.away_team_id)

    h_elo = _get_elo(db, request.home_team_id)
    a_elo = _get_elo(db, request.away_team_id)
    h_form, h_xg, h_xga = _get_form(db, request.home_team_id)
    a_form, a_xg, a_xga = _get_form(db, request.away_team_id)

    # Try ML model
    result = ml.predict(h_elo, a_elo, h_form, a_form,
                        h_xg, h_xga, a_xg, a_xga, request.neutral_venue)

    if result is None:
        hw, dp, aw = _elo_probs(h_elo, a_elo, request.neutral_venue)
        result = {"home_win_prob": hw, "draw_prob": dp, "away_win_prob": aw}
        model_version = "elo_fallback"
    else:
        model_version = "20260609"

    hw = result["home_win_prob"]
    dp = result["draw_prob"]
    aw = result["away_win_prob"]

    elo_diff = round(h_elo - a_elo, 0)
    form_diff = round(h_form - a_form, 1)

    pos = [{"feature": "elo_diff", "shap_value": round(elo_diff/400, 3), "direction": "positive" if elo_diff > 0 else "negative"},
           {"feature": "form_score_diff", "shap_value": round(form_diff/100, 3), "direction": "positive" if form_diff > 0 else "negative"}]
    neg = [f for f in pos if f["direction"] == "negative"]
    pos = [f for f in pos if f["direction"] == "positive"]

    fav = home_team["name"] if hw > aw else (away_team["name"] if aw > hw else "Neither team")
    fav_pct = max(hw, aw)
    nl = (f"{fav} are favoured ({fav_pct:.0%} win probability). "
          f"Elo ratings: {home_team['name']} {h_elo:.0f} vs {away_team['name']} {a_elo:.0f} "
          f"(gap: {abs(elo_diff):.0f} points). "
          f"Recent form: {home_team['name']} {h_form:.0f}/100 vs {away_team['name']} {a_form:.0f}/100.")

    # Persist if match found
    pred_id = None
    try:
        row = db.execute(text(
            "SELECT id FROM matches WHERE home_team_id=:ht AND away_team_id=:at AND match_date=:dt LIMIT 1"
        ), {"ht": request.home_team_id, "at": request.away_team_id, "dt": request.match_date}).fetchone()
        if row:
            r2 = db.execute(text("""
                INSERT INTO predictions (match_id,home_win_prob,draw_prob,away_win_prob,
                    feature_snapshot,nl_explanation,key_positive_factors,key_negative_factors,model_version)
                VALUES (:mid,:hw,:dp,:aw,:fs,:nl,:pos,:neg,:mv) RETURNING id
            """), {"mid": row[0], "hw": hw, "dp": dp, "aw": aw,
                   "fs": json.dumps({"home_elo": h_elo, "away_elo": a_elo, "home_form": h_form, "away_form": a_form}),
                   "nl": nl, "pos": json.dumps(pos), "neg": json.dumps(neg), "mv": model_version})
            pred_id = r2.fetchone()[0]
    except Exception:
        pass

    return PredictResponse(
        home_team=TeamRef(**home_team), away_team=TeamRef(**away_team),
        match_date=request.match_date, neutral_venue=request.neutral_venue,
        home_win_prob=hw, draw_prob=dp, away_win_prob=aw,
        nl_explanation=nl,
        key_positive_factors=[SHAPFactor(**f) for f in pos],
        key_negative_factors=[SHAPFactor(**f) for f in neg],
        shap_values={"elo_diff": round(elo_diff/400, 3), "form_diff": round(form_diff/100, 3)},
        model_version=model_version,
        predicted_at=datetime.now(timezone.utc),
        prediction_id=pred_id,
    )
