# Football Oracle AI — Implementation Plan

> **Status:** ✅ Approved — ready for code generation.
> **PRD:** Football Oracle AI — most advanced publicly reproducible football intelligence platform for FIFA World Cup prediction.

---

## Build Order Overview

```
Phase 1 → Database & Schema
Phase 2 → Data Ingestion
Phase 3 → Feature Engineering
Phase 4 → ML Models (xG → Form/Fatigue → Team Strength → Match Prediction → Simulator)
Phase 5 → FastAPI Backend
Phase 6 → Streamlit Frontend
Phase 7 → Containerisation & Deployment
```

---

## Module Breakdown

---

### Module 1 — Database Layer
**Path:** `database/`

| File | Responsibility |
|---|---|
| `schema.sql` | DDL for all 10 tables (teams, players, matches, events, shots, predictions, simulations, player_form, team_form, fatigue) |
| `models.py` | SQLAlchemy ORM models mirroring schema |
| `migrations/` | Alembic migration scripts for schema versioning |

**Deliverables:**
- PostgreSQL schema with indexes and foreign keys
- ORM models for use across ingestion, features, and API layers
- Seeded lookup tables (e.g. body_part, play_pattern enums)

**Dependencies:** None (foundation layer)

---

### Module 2 — Data Ingestion Layer
**Path:** `ingestion/`

| File | Source | Key Outputs |
|---|---|---|
| `statsbomb_loader.py` | StatsBomb Open Data | events, shots tables |
| `fbref_loader.py` | FBref | players, matches, player_form raw |
| `clubelo_loader.py` | ClubElo | teams (Elo ratings) |
| `fixtures_loader.py` | Historical International Results / FIFA | matches, fixtures |

**Deliverables:**
- Idempotent loaders (safe to re-run without duplication)
- Raw data written to `data/raw/`, processed to `data/processed/`
- DB upsert logic for incremental updates

**Dependencies:** Module 1

---

### Module 3 — Feature Engineering Layer
**Path:** `features/`

| File | Features Produced |
|---|---|
| `elo.py` | Elo ratings, Elo difference between teams |
| `form.py` | Rolling form index (goals, xG, xGA trend over N games) |
| `fatigue.py` | Minutes last 7/14 days, consecutive starts, recovery days → Fatigue Index |
| `squad.py` | Squad strength aggregation from player ratings |
| `xg.py` | Shot-level features: distance, angle, body part, shot type, play pattern, match state |

**Deliverables:**
- Feature pipelines that read from DB and write back to feature tables
- Reproducible feature snapshots for model training vs. inference

**Dependencies:** Modules 1 & 2

---

### Module 4 — Machine Learning Layer
**Path:** `models/`

#### 4a — xG Model (`models/xg/`)
- **Target:** Goal / No Goal (binary)
- **Models:** XGBoost, LightGBM
- **Evaluation:** ROC AUC, Brier Score, Calibration Curve
- **Outputs:** `xg_model.pkl`, per-shot xG probabilities

#### 4b — Player Form Model (`models/player_form/`)
- **Features:** Goals, Assists, xG, xA, Minutes, Progressive Actions
- **Output:** Player Form Index (continuous score)

#### 4c — Fatigue Model (`models/fatigue/`)
- **Features:** Minutes last 7/14 days, consecutive starts, recovery days
- **Output:** Fatigue Index (continuous score)

#### 4d — Team Strength Model (`models/team_strength/`) *(inferred from TRD)*
- **Features:** Elo, Form Index, xG Trend, xGA Trend, Squad Strength
- **Output:** Team Strength Index

#### 4e — Match Prediction Model (`models/match_prediction/`)
- **Target:** Win / Draw / Loss (multiclass)
- **Base Models:** LightGBM, CatBoost, XGBoost
- **Final Model:** Stacking Ensemble → `ensemble_model.pkl`
- **Features:** Elo diff, Form diff, xG diff, xGA diff, Squad diff, Fatigue diff

#### 4f — Tournament Simulator (`models/simulation/`)
- **Method:** Monte Carlo (100,000+ iterations)
- **Inputs:** Match Prediction Model probabilities
- **Outputs:** Qualification %, Winner Probability, Tournament Path Analysis

**Deliverables per sub-module:**
- Training script
- Evaluation report (metrics + SHAP explanations)
- Serialised model artifact (`.pkl`)
- Inference utility (predict from feature dict)

**Dependencies:** Modules 1–3

---

### Module 5 — FastAPI Backend
**Path:** `backend/`

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Match outcome prediction |
| `/xg` | POST | xG for a given shot |
| `/team` | GET | Team analytics & strength index |
| `/player` | GET | Player analytics & form index |
| `/simulate` | POST | Tournament Monte Carlo simulation |
| `/history` | GET | Past predictions log |
| `/model-performance` | GET | Live model metrics |

**Deliverables:**
- `api.py` entry point with FastAPI app
- Route files under `backend/routes/` per endpoint group
- Pydantic request/response schemas
- Error handling and input validation

**Dependencies:** Modules 1–4

---

### Module 6 — Streamlit Frontend
**Path:** `frontend/`

| Page | Key Features |
|---|---|
| 1. Home | Project overview, quick stats |
| 2. Match Predictor | Team selectors, predict outcome, probability display |
| 3. Team Analytics | Elo trend, xG/xGA charts, form index |
| 4. Player Analytics | Form index, fatigue level, contribution stats |
| 5. xG Dashboard | Shot maps, xG vs actual goals |
| 6. World Cup Simulator | Group/bracket simulation, probability tables |
| 7. Prediction History | Past predictions with outcomes |
| 8. Model Performance | ROC curves, calibration plots, SHAP charts |

**Deliverables:**
- `frontend/app.py` multi-page router
- One file per page under `frontend/pages/`
- Plotly charts for all visualisations
- API client utility to call FastAPI backend

**Dependencies:** Module 5

---

### Module 7 — Containerisation & Deployment
**Path:** `docker/`

| Component | Notes |
|---|---|
| `Dockerfile.api` | FastAPI service |
| `Dockerfile.frontend` | Streamlit service |
| `docker-compose.yml` | Orchestrates API + Frontend + PostgreSQL |
| `.env.example` | Environment variable template |

**Deliverables:**
- Fully working `docker-compose up` local environment
- Health check endpoints
- Volume mounts for persistent DB and model artifacts

**Dependencies:** Modules 1–6

---

### Module 8 — Testing
**Path:** `tests/`

| Test Suite | Coverage |
|---|---|
| `test_ingestion.py` | Loader idempotency, data shape validation |
| `test_features.py` | Feature output ranges and nulls |
| `test_models.py` | Model loading, prediction shapes, metric thresholds |
| `test_api.py` | Endpoint contract tests (request/response schemas) |

**Deliverables:**
- Pytest suite runnable in CI
- Minimum metric thresholds asserted (e.g. xG AUC > 0.75)

**Dependencies:** Modules 1–5

---

## Dependency Graph

```
Module 1 (DB)
    └── Module 2 (Ingestion)
            └── Module 3 (Features)
                    └── Module 4a (xG Model)
                    └── Module 4b (Player Form)
                    └── Module 4c (Fatigue)
                    └── Module 4d (Team Strength)
                            └── Module 4e (Match Prediction)
                                    └── Module 4f (Tournament Simulator)
                                            └── Module 5 (FastAPI)
                                                    └── Module 6 (Streamlit)
                                                            └── Module 7 (Docker)
Module 8 (Tests) — spans Modules 1–5
```

---

## PRD-Derived Clarifications

| Item | Decision |
|---|---|
| **Target users** | Football fans, sports analysts, data scientists, content creators, recruiters |
| **Primary scope** | FIFA World Cup prediction + general international football |
| **Player Form Index** | Normalised 0–100 scale |
| **World Cup Simulator outputs** | Group %, R16 %, QF %, SF %, Final %, Champion % |
| **Explainability** | SHAP + natural language explanation required on every prediction |
| **Retraining cadence** | Daily automated pipeline |
| **Baseline requirement** | Must outperform raw Elo baseline (tracked metric) |
| **Reproducibility** | Public prediction tracking + reproducible results required |

## Remaining Open Questions

1. **Elo for internationals** — ClubElo is club-only. Will we use a separate international Elo dataset (e.g. eloratings.net) or derive our own from historical results?
2. **Auth** — public read-only API, or gated?
3. **Hosting target** — local Docker only, or cloud (AWS/GCP/Azure)?

---

*Approved. Code generation starts with Module 1 — Database Schema.*
