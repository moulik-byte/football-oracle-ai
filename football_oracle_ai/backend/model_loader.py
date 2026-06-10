"""
Loads the trained match model artifact and exposes a predict() function
that matches what the /predict route expects.
"""
import numpy as np
import joblib
import os
from pathlib import Path

_artifact = None

def load():
    global _artifact
    path = Path(os.environ.get("MODELS_DIR", "models")) / "match_prediction" / "match_prediction.pkl"
    if path.exists():
        _artifact = joblib.load(path)
        return True
    return False

def predict(home_elo, away_elo, home_form, away_form,
            home_xg, home_xga, away_xg, away_xga, neutral):
    if _artifact is None:
        return None
    adv = 0.0 if neutral else 100.0
    elo_diff = home_elo - away_elo + adv
    import math
    hw = 1.0 / (1.0 + 10**((away_elo-home_elo-adv)/400.0))
    aw = 1.0 / (1.0 + 10**((home_elo-away_elo)/400.0))
    dp = max(0.0, 1.0-hw-aw)
    X = np.array([[elo_diff, home_elo-away_elo, home_elo, away_elo,
                   hw, dp, aw,
                   home_form-away_form, home_form, away_form,
                   home_xg-away_xg, home_xga-away_xga,
                   home_xg, away_xg, home_xga, away_xga,
                   int(neutral)]], dtype=np.float32)
    lgb = _artifact['lgb']; xgb = _artifact['xgb']
    cb  = _artifact['cb'];  meta = _artifact['meta']
    stack = np.hstack([lgb.predict_proba(X), xgb.predict_proba(X), cb.predict_proba(X)])
    p = meta.predict_proba(stack)[0]
    return {"home_win_prob": round(float(p[0]),4),
            "draw_prob":     round(float(p[1]),4),
            "away_win_prob": round(float(p[2]),4)}
