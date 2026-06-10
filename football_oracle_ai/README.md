# Football Oracle AI ⚽

**The most advanced publicly reproducible football intelligence platform.**

Predict FIFA World Cup matches using historical Elo ratings, squad strength,
player form, fatigue analytics, and expected goals — with full SHAP explainability.

---

## Architecture

```
StatsBomb · FBref · Historical Results
              ↓
         Ingestion Layer
              ↓
          PostgreSQL
              ↓
    Feature Engineering (Elo · Form · Fatigue · Squad · xG)
              ↓
     ML Models (xG · Match Prediction · Tournament Simulator)
              ↓
         FastAPI Backend
              ↓
       Streamlit Dashboard
```

## Tech Stack

| Layer           | Technology                                      |
|-----------------|-------------------------------------------------|
| Language        | Python 3.12                                     |
| Database        | PostgreSQL 16                                   |
| Backend         | FastAPI + Uvicorn                               |
| Frontend        | Streamlit + Plotly                              |
| ML              | XGBoost · LightGBM · CatBoost · SHAP           |
| Containerisation| Docker + Docker Compose                         |

---

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/your-org/football-oracle-ai.git
cd football-oracle-ai
cp .env.example .env
# Edit .env — set POSTGRES_PASSWORD at minimum
```

### 2. Start all services

```bash
docker compose up -d
```

Services start in dependency order:
- PostgreSQL (schema auto-applied on first run)
- FastAPI API on `http://localhost:8000`
- Streamlit dashboard on `http://localhost:8501`

### 3. Verify database

```bash
docker compose exec api python -m database.init_db
```

### 4. Download data

```bash
# Historical international results (required)
mkdir -p data/raw/international_results
# Download from: https://github.com/martj42/international_results
# Place results.csv and shootouts.csv in data/raw/international_results/
```

### 5. Run ingestion (full backfill, first time only)

```bash
docker compose run --rm -e INCREMENTAL=false api python -m ingestion.pipeline
```

This will:
- Load all historical match results
- Derive international Elo ratings (full backfill)
- Load StatsBomb shot events
- Load FBref player statistics

### 6. Compute features

```bash
docker compose run --rm api python -c "
from features.pipeline import FeaturePipeline
from datetime import date
FeaturePipeline().run(date.today())
"
```

### 7. Train models

```bash
# xG model (requires shots in DB)
docker compose run --rm api python -c "
from models.xg.xg_model import XGModel
XGModel.build()
"

# Match prediction model (requires completed matches + features)
docker compose run --rm api python -c "
from models.match_prediction.match_model import MatchPredictionModel
MatchPredictionModel.build()
"
```

### 8. Open the dashboard

Navigate to **http://localhost:8501**

---

## Daily Automated Pipeline

Run on a cron schedule (recommended: 04:00 UTC daily):

```bash
# Add to crontab:
0 4 * * * docker compose -f /path/to/docker-compose.yml run --rm api python -m pipeline.daily
```

Or trigger manually:

```bash
docker compose run --rm api python -m pipeline.daily
```

---

## API Reference

Interactive docs at **http://localhost:8000/docs**

| Method | Endpoint              | Description                                  |
|--------|-----------------------|----------------------------------------------|
| POST   | `/predict`            | Match outcome prediction + SHAP explanation  |
| GET    | `/xg`                 | Shot-level xG breakdown                      |
| GET    | `/team`               | Team Elo, form, squad, and fatigue           |
| GET    | `/player`             | Player form index and fatigue score          |
| POST   | `/simulate`           | Monte Carlo World Cup simulation             |
| GET    | `/history`            | Paginated prediction history                 |
| GET    | `/model-performance`  | Live model evaluation metrics                |
| GET    | `/health`             | API health check                             |

---

## Dashboard Pages

| Page                  | Description                                              |
|-----------------------|----------------------------------------------------------|
| 🏠 Home               | Platform overview and live stats                        |
| ⚽ Match Predictor     | Select teams → predict → SHAP explanation               |
| 🌍 Team Analytics      | Elo history, form gauges, squad metrics                 |
| 👤 Player Analytics    | Form index, per-90 stats, fatigue analysis              |
| 📊 xG Dashboard        | Shot maps, xG distributions, match breakdowns           |
| 🏆 World Cup Simulator | Monte Carlo bracket with 100k+ iterations               |
| 📋 Prediction History  | All predictions with accuracy tracking                  |
| 📈 Model Performance   | ROC AUC, Brier Score, vs-Elo benchmark                  |

---

## Models

### xG Model
- **Target:** Goal / No Goal (binary)
- **Features:** Distance, angle, body part, shot type, play pattern, match state
- **Architecture:** XGBoost + LightGBM probability average
- **Penalty xG:** Fixed at 0.76 (research consensus)

### Match Prediction Model
- **Target:** Home Win / Draw / Away Win (3-class)
- **Features:** 32 match-level features (Elo, form, xG, squad, fatigue)
- **Architecture:** LightGBM + CatBoost + XGBoost → Logistic stacking ensemble
- **Training:** Out-of-fold (no data leakage), temporal train/test split

### Tournament Simulator
- **Method:** Monte Carlo (100,000 iterations default)
- **Outputs:** Group%, R16%, QF%, SF%, Final%, Champion%
- **Speed:** ~10 seconds at 100k iterations (vectorised NumPy)

### International Elo System
- **Derived** from historical international results (no external dependency)
- **K-factors:** World Cup=60, Continental=40–45, Qualifier=35–40, Friendly=20
- **Goal-diff multiplier:** FIFA-style (capped at 2.5×)
- **Home advantage:** 100 Elo points (not applied at neutral venues)

---

## Future Cloud Deployment

The architecture is designed for cloud lift-and-shift:

| Target   | Steps                                                      |
|----------|------------------------------------------------------------|
| Railway  | `railway up` — reads `docker-compose.yml` natively        |
| Render   | Web Service (API) + Static Site or Web Service (Frontend)  |
| VPS      | Copy `docker-compose.yml`, set `.env`, `docker compose up` |

No cloud-specific code exists in the codebase — only `DATABASE_URL` and
`API_BASE_URL` need updating.

---

## Data Sources

| Source                       | Usage                                  | Licence          |
|------------------------------|----------------------------------------|------------------|
| StatsBomb Open Data          | Shot events, match events              | Open (CC BY-SA)  |
| FBref (via soccerdata)       | Player match stats                     | Public / scraping|
| martj42/international_results| Historical results, Elo backfill       | Open (MIT)       |
| FIFA Rankings                | Secondary reference                    | Public           |

---

## Project Structure

```
football_oracle/
├── database/          # Schema, ORM models, migrations
├── ingestion/         # 4 data loaders + pipeline orchestrator
├── features/          # 5 feature engines + match feature assembly
├── models/
│   ├── xg/            # Expected goals model
│   ├── match_prediction/ # Stacking ensemble
│   └── simulation/    # Monte Carlo simulator
├── backend/           # FastAPI app + 7 route files
├── frontend/          # Streamlit app + 8 pages
├── pipeline/          # Daily automation runner
├── docker/            # Dockerfiles + Streamlit config
├── docker-compose.yml
├── requirements.txt
├── requirements.frontend.txt
└── .env.example
```

---

## Reproducibility Commitment

- Every prediction stored with full feature snapshot (JSONB)
- Model version tagged on every prediction record
- All Elo ratings derived from public historical data
- No paid APIs or proprietary data sources in the core pipeline
- `random_seed` parameter on tournament simulator for exact reproducibility
