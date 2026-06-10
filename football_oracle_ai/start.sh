#!/bin/bash
# =============================================================================
# Football Oracle AI — Quick Start Script
# Run this once on your machine after cloning the repo.
# =============================================================================
set -e

echo "⚽ Football Oracle AI — Quick Start"
echo "==================================="

# 1. Copy env file
if [ ! -f .env ]; then
    cp .env.example .env
    echo "✅ Created .env — please set POSTGRES_PASSWORD then re-run."
    echo "   Edit .env and change: POSTGRES_PASSWORD=your_password_here"
    exit 0
fi

# 2. Start Docker stack
echo "🐳 Starting Docker services..."
docker compose up -d --build
echo "✅ Services starting (DB → API → Frontend)"

# 3. Wait for DB
echo "⏳ Waiting for database..."
sleep 15
docker compose exec db pg_isready -U oracle -d football_oracle

# 4. Download data
echo "📥 Downloading historical results..."
mkdir -p data/raw/international_results
curl -sL "https://raw.githubusercontent.com/martj42/international_results/master/results.csv" \
     -o data/raw/international_results/results.csv
curl -sL "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv" \
     -o data/raw/international_results/shootouts.csv
LINES=$(wc -l < data/raw/international_results/results.csv)
echo "✅ Downloaded ${LINES} match records"

# 5. Full historical ingestion
echo "📊 Running historical ingestion (Elo backfill ~2 min)..."
docker compose run --rm \
    -e INCREMENTAL=false \
    -e RUN_STATSBOMB=false \
    -e RUN_FBREF=false \
    api python -m ingestion.pipeline

# 6. Feature engineering
echo "⚙️  Computing features..."
docker compose run --rm api python -c "
from features.elo import EloFeatureEngine
from features.form import TeamFormEngine
from datetime import date
EloFeatureEngine().compute_all(date.today())
TeamFormEngine().compute_all(date.today())
print('Features done.')
"

# 7. Train model
echo "🤖 Training match prediction model..."
docker compose run --rm api python -c "
import numpy as np, joblib
from sqlalchemy import create_engine, text
import os, math, pathlib

engine = create_engine(os.environ['DATABASE_URL'])
with engine.connect() as conn:
    rows = conn.execute(text('''
        SELECT m.home_team_id, m.away_team_id, m.home_score, m.away_score,
               m.neutral_venue, her.elo_before, aer.elo_before,
               htf.form_score, atf.form_score,
               htf.xg_for, htf.xg_against, atf.xg_for, atf.xg_against
        FROM matches m
        JOIN elo_ratings her ON her.match_id=m.id AND her.team_id=m.home_team_id
        JOIN elo_ratings aer ON aer.match_id=m.id AND aer.team_id=m.away_team_id
        LEFT JOIN LATERAL (SELECT form_score,xg_for,xg_against FROM team_form
            WHERE team_id=m.home_team_id AND as_of_date<m.match_date ORDER BY as_of_date DESC LIMIT 1) htf ON TRUE
        LEFT JOIN LATERAL (SELECT form_score,xg_for,xg_against FROM team_form
            WHERE team_id=m.away_team_id AND as_of_date<m.match_date ORDER BY as_of_date DESC LIMIT 1) atf ON TRUE
        WHERE m.status=\'completed\' AND m.home_score IS NOT NULL AND m.match_date>=\'1950-01-01\'
        ORDER BY m.match_date
    ''')).fetchall()

X_rows, y_rows = [], []
for r in rows:
    he,ae = float(r[5] or 1500), float(r[6] or 1500)
    nv = int(r[4] or 0)
    adv = 0.0 if nv else 100.0
    hw = 1.0/(1.0+10**((ae-he-adv)/400.0))
    aw = 1.0/(1.0+10**((he-ae)/400.0))
    dp = max(0.0,1.0-hw-aw)
    hf,af = float(r[7] or 50),float(r[8] or 50)
    hxg,hxga = float(r[9] or 0),float(r[10] or 0)
    axg,axga = float(r[11] or 0),float(r[12] or 0)
    X_rows.append([he-ae+adv,he-ae,he,ae,hw,dp,aw,hf-af,hf,af,hxg-axg,hxga-axga,hxg,axg,hxga,axga,nv])
    hs,as_=int(r[2]),int(r[3])
    y_rows.append(0 if hs>as_ else (1 if hs==as_ else 2))

X=np.nan_to_num(np.array(X_rows,dtype=np.float32))
y=np.array(y_rows,dtype=np.int32)
n=len(y); split=int(n*0.85)
X_tr,X_te,y_tr,y_te=X[:split],X[split:],y[:split],y[split:]

import lightgbm as lgb, xgboost as xgb, catboost as cb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

lgb_m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,random_state=42,verbose=-1,n_jobs=-1)
xgb_m=xgb.XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=5,objective='multi:softprob',num_class=3,use_label_encoder=False,eval_metric='mlogloss',random_state=42,n_jobs=-1,verbosity=0)
cb_m=cb.CatBoostClassifier(iterations=300,learning_rate=0.05,depth=5,loss_function='MultiClass',random_seed=42,verbose=False)

oof=np.zeros((len(X_tr),9))
for tr_i,val_i in StratifiedKFold(n_splits=5,shuffle=False).split(X_tr,y_tr):
    for j,m in enumerate([lgb_m,xgb_m,cb_m]):
        m.fit(X_tr[tr_i],y_tr[tr_i])
        oof[val_i,j*3:(j+1)*3]=m.predict_proba(X_tr[val_i])

meta=LogisticRegression(C=1.0,max_iter=500,random_state=42)
meta.fit(oof,y_tr)
for m in [lgb_m,xgb_m,cb_m]: m.fit(X_tr,y_tr)

stack=np.hstack([lgb_m.predict_proba(X_te),xgb_m.predict_proba(X_te),cb_m.predict_proba(X_te)])
proba=meta.predict_proba(stack)
auc=roc_auc_score(y_te,proba,multi_class='ovr',average='macro')
acc=accuracy_score(y_te,np.argmax(proba,axis=1))
ll=log_loss(y_te,proba)
elo_ll=log_loss(y_te,X_te[:,4:7])
vs_elo=elo_ll-ll

print(f'AUC={auc:.4f} Acc={acc:.4f} Log-Loss={ll:.4f} vs_elo={vs_elo:+.4f}')
pathlib.Path('models/match_prediction').mkdir(parents=True,exist_ok=True)
joblib.dump({'lgb':lgb_m,'xgb':xgb_m,'cb':cb_m,'meta':meta,'version':'v1','model_name':'match_prediction'},
            'models/match_prediction/match_prediction.pkl')
print('Model saved.')
"

echo ""
echo "✅ Football Oracle AI is ready!"
echo ""
echo "  📊 Dashboard:  http://localhost:8501"
echo "  🔌 API docs:   http://localhost:8000/docs"
echo ""
