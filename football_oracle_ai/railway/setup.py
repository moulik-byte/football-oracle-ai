"""
Football Oracle AI — Railway First-Deploy Setup
=================================================
This script runs automatically before the API starts on Railway.

What it does:
  1. Checks if the DB has already been initialised (idempotent)
  2. If not: applies schema, downloads data, ingests, computes features, trains model
  3. If yes: skips everything (subsequent deploys are instant)

Set FORCE_REINIT=true in Railway environment variables to re-run setup.
"""

from __future__ import annotations

import logging
import os
import sys
import subprocess
import urllib.request
from pathlib import Path
from datetime import date

logging.basicConfig(
    format="%(asctime)s | SETUP | %(levelname)s | %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("setup")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(cmd: str, check: bool = True) -> int:
    log.info("$ %s", cmd)
    result = subprocess.run(cmd, shell=True)
    if check and result.returncode != 0:
        log.error("Command failed: %s", cmd)
        sys.exit(1)
    return result.returncode


def db_is_initialised() -> bool:
    """Return True if matches table already has data."""
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(os.environ["DATABASE_URL"])
        with engine.connect() as conn:
            count = conn.execute(text("SELECT COUNT(*) FROM matches")).scalar()
            return count > 0
    except Exception:
        return False


def model_exists() -> bool:
    models_dir = Path(os.environ.get("MODELS_DIR", "models"))
    return (models_dir / "match_prediction" / "match_prediction.pkl").exists()


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def apply_schema() -> None:
    log.info("Applying database schema...")
    from sqlalchemy import create_engine, text
    schema = Path("database/schema.sql").read_text()
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as conn:
        conn.execute(text(schema))
        conn.commit()
    log.info("Schema applied.")


def download_data() -> None:
    data_dir = Path("data/raw/international_results")
    data_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "results.csv":    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
        "shootouts.csv":  "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv",
    }
    for fname, url in files.items():
        dest = data_dir / fname
        if not dest.exists():
            log.info("Downloading %s...", fname)
            urllib.request.urlretrieve(url, dest)
            lines = sum(1 for _ in open(dest))
            log.info("Downloaded %s (%d rows)", fname, lines)
        else:
            log.info("%s already exists, skipping.", fname)


def run_ingestion() -> None:
    log.info("Running historical ingestion (this takes ~2 minutes)...")
    os.environ.setdefault("INCREMENTAL", "false")
    os.environ.setdefault("RUN_STATSBOMB", "false")
    os.environ.setdefault("RUN_FBREF", "false")
    os.environ.setdefault("RUN_CLUBELO", "false")

    from ingestion.pipeline import IngestionPipeline, PipelineConfig
    config = PipelineConfig.from_env()
    pipeline = IngestionPipeline(config)
    report = pipeline.run()

    inserted = sum(s.get("inserted", 0) for s in report.loader_stats)
    log.info("Ingestion complete — %d records inserted", inserted)


def run_features() -> None:
    log.info("Computing Elo and form features...")
    from features.elo import EloFeatureEngine
    from features.form import TeamFormEngine

    elo_results = EloFeatureEngine().compute_all(date.today())
    log.info("Elo features: %d teams", len(elo_results))

    form_results = TeamFormEngine().compute_all(date.today())
    log.info("Form features: %d results", len(form_results))


def train_model() -> None:
    log.info("Training match prediction model (this takes ~3 minutes)...")
    import numpy as np
    import joblib
    from sqlalchemy import create_engine, text

    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT m.home_team_id, m.away_team_id, m.home_score, m.away_score,
                   m.neutral_venue, her.elo_before, aer.elo_before,
                   htf.form_score, atf.form_score,
                   htf.xg_for, htf.xg_against, atf.xg_for, atf.xg_against
            FROM matches m
            JOIN elo_ratings her ON her.match_id=m.id AND her.team_id=m.home_team_id
            JOIN elo_ratings aer ON aer.match_id=m.id AND aer.team_id=m.away_team_id
            LEFT JOIN LATERAL (
                SELECT form_score, xg_for, xg_against FROM team_form
                WHERE team_id=m.home_team_id AND as_of_date<m.match_date
                ORDER BY as_of_date DESC LIMIT 1
            ) htf ON TRUE
            LEFT JOIN LATERAL (
                SELECT form_score, xg_for, xg_against FROM team_form
                WHERE team_id=m.away_team_id AND as_of_date<m.match_date
                ORDER BY as_of_date DESC LIMIT 1
            ) atf ON TRUE
            WHERE m.status='completed' AND m.home_score IS NOT NULL
              AND m.match_date >= '1950-01-01'
            ORDER BY m.match_date
        """)).fetchall()

    log.info("Building training dataset from %d matches...", len(rows))

    X_rows, y_rows = [], []
    for r in rows:
        he, ae = float(r[5] or 1500), float(r[6] or 1500)
        nv = int(r[4] or 0)
        adv = 0.0 if nv else 100.0
        hw = 1.0 / (1.0 + 10 ** ((ae - he - adv) / 400.0))
        aw = 1.0 / (1.0 + 10 ** ((he - ae) / 400.0))
        dp = max(0.0, 1.0 - hw - aw)
        hf, af = float(r[7] or 50), float(r[8] or 50)
        hxg, hxga = float(r[9] or 0), float(r[10] or 0)
        axg, axga = float(r[11] or 0), float(r[12] or 0)
        X_rows.append([
            he-ae+adv, he-ae, he, ae, hw, dp, aw,
            hf-af, hf, af,
            hxg-axg, hxga-axga, hxg, axg, hxga, axga, nv
        ])
        hs, as_ = int(r[2]), int(r[3])
        y_rows.append(0 if hs > as_ else (1 if hs == as_ else 2))

    X = np.nan_to_num(np.array(X_rows, dtype=np.float32))
    y = np.array(y_rows, dtype=np.int32)

    split = int(len(y) * 0.85)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    log.info("Train: %d  Test: %d", len(y_tr), len(y_te))

    import warnings
    warnings.filterwarnings("ignore")

    import lightgbm as lgb
    import xgboost as xgb
    import catboost as cb
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

    log.info("Training LightGBM...")
    lgb_m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
    log.info("Training XGBoost...")
    xgb_m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, objective="multi:softprob",
                                num_class=3, use_label_encoder=False, eval_metric="mlogloss",
                                random_state=42, n_jobs=-1, verbosity=0)
    log.info("Training CatBoost...")
    cb_m = cb.CatBoostClassifier(iterations=300, learning_rate=0.05, loss_function="MultiClass",
                                  random_seed=42, verbose=False)

    # OOF stacking
    oof = np.zeros((len(X_tr), 9))
    for tr_i, val_i in StratifiedKFold(n_splits=5, shuffle=False).split(X_tr, y_tr):
        for j, m in enumerate([lgb_m, xgb_m, cb_m]):
            m.fit(X_tr[tr_i], y_tr[tr_i])
            oof[val_i, j*3:(j+1)*3] = m.predict_proba(X_tr[val_i])

    meta = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    meta.fit(oof, y_tr)

    for m in [lgb_m, xgb_m, cb_m]:
        m.fit(X_tr, y_tr)

    # Evaluate
    stack = np.hstack([lgb_m.predict_proba(X_te), xgb_m.predict_proba(X_te), cb_m.predict_proba(X_te)])
    proba = meta.predict_proba(stack)
    auc = roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
    acc = accuracy_score(y_te, np.argmax(proba, axis=1))
    ll = log_loss(y_te, proba)
    elo_ll = log_loss(y_te, X_te[:, 4:7])
    vs_elo = elo_ll - ll

    log.info("Model results: AUC=%.4f  Acc=%.4f  Log-Loss=%.4f  vs_elo=%+.4f", auc, acc, ll, vs_elo)

    # Save
    models_dir = Path(os.environ.get("MODELS_DIR", "models")) / "match_prediction"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"lgb": lgb_m, "xgb": xgb_m, "cb": cb_m, "meta": meta,
         "version": "railway_v1", "model_name": "match_prediction"},
        models_dir / "match_prediction.pkl",
    )
    log.info("Model saved to %s", models_dir / "match_prediction.pkl")

    # Persist metrics to DB
    try:
        import json
        with engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO model_performance
                    (model_name, model_version, roc_auc, log_loss, accuracy, vs_elo_baseline, n_samples, metrics_json)
                VALUES (:mn, :mv, :auc, :ll, :acc, :elo, :n, :json)
                ON CONFLICT (model_name, model_version) DO UPDATE
                SET roc_auc=EXCLUDED.roc_auc, log_loss=EXCLUDED.log_loss,
                    accuracy=EXCLUDED.accuracy, vs_elo_baseline=EXCLUDED.vs_elo_baseline
            """), {
                "mn": "match_prediction", "mv": "railway_v1",
                "auc": float(auc), "ll": float(ll), "acc": float(acc),
                "elo": float(vs_elo), "n": len(y_te),
                "json": json.dumps({"auc": float(auc), "acc": float(acc), "ll": float(ll)}),
            })
            conn.commit()
        log.info("Metrics saved to database.")
    except Exception as e:
        log.warning("Could not save metrics to DB: %s", e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("=" * 60)
    log.info("Football Oracle AI — Railway Setup")
    log.info("=" * 60)

    force = os.environ.get("FORCE_REINIT", "false").lower() == "true"

    if not force and db_is_initialised():
        log.info("Database already initialised — skipping setup.")
        if not model_exists():
            log.info("Model missing — retraining...")
            run_features()
            train_model()
        else:
            log.info("Model already exists — skipping training.")
        log.info("Setup complete (fast path).")
        return

    log.info("Running full first-deploy setup...")

    # Schema
    apply_schema()

    # Data
    download_data()

    # Ingestion (full historical backfill)
    run_ingestion()

    # Features
    run_features()

    # Train model
    train_model()

    log.info("=" * 60)
    log.info("Setup complete — Football Oracle AI is ready.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
