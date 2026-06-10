# Deploying Football Oracle AI
## GitHub + Railway — Step by Step

---

## What you need (all free)

- [Git](https://git-scm.com/downloads) — version control
- [GitHub account](https://github.com) — code hosting
- [Railway account](https://railway.app) — cloud hosting (sign up with GitHub)

---

## Part 1 — Upload to GitHub

### Step 1: Install Git

Download from https://git-scm.com/downloads and install.
Verify it worked: open a terminal and type `git --version`

---

### Step 2: Put all files in one folder

Create a folder called `football-oracle-ai` and place all the output
files inside it. The structure should look like:

```
football-oracle-ai/
├── backend/
├── database/
├── docker/
├── features/
├── frontend/
├── ingestion/
├── models/
├── pipeline/
├── railway/
├── .github/
├── .env.example
├── .gitignore
├── docker-compose.yml
├── nixpacks.toml
├── railway.json
├── railway.toml
├── requirements.txt
├── requirements.frontend.txt
├── README.md
└── start.sh
```

---

### Step 3: Create a GitHub repository

1. Go to https://github.com
2. Click the **+** button (top right) → **New repository**
3. Name it: `football-oracle-ai`
4. Set it to **Public** (required for free Railway deploys)
5. Do NOT tick "Add README" or "Add .gitignore" (you already have them)
6. Click **Create repository**

GitHub will show you a page with commands. Keep this page open.

---

### Step 4: Push your code

Open a terminal inside your `football-oracle-ai` folder:

```bash
git init
git add .
git commit -m "Football Oracle AI — initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/football-oracle-ai.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual GitHub username.

✅ Your code is now on GitHub. You can see it at:
`https://github.com/YOUR_USERNAME/football-oracle-ai`

---

## Part 2 — Deploy on Railway

### Step 5: Create a Railway account

1. Go to https://railway.app
2. Click **Login** → **Login with GitHub**
3. Authorise Railway to access your GitHub

---

### Step 6: Create a new Railway project

1. Click **New Project**
2. Select **Deploy from GitHub repo**
3. Find and select `football-oracle-ai`
4. Click **Deploy Now**

Railway will start building. Let it run — the first build takes 3–5 minutes.

---

### Step 7: Add a PostgreSQL database

Inside your Railway project:

1. Click **+ New** (top right of project view)
2. Select **Database**
3. Select **Add PostgreSQL**

Railway creates a PostgreSQL database and adds it to your project.

4. Click on the PostgreSQL service
5. Go to the **Variables** tab
6. Copy the value of `DATABASE_URL` — you'll need it in the next step

---

### Step 8: Set environment variables for the API service

Click on your main service (the one Railway built from your GitHub repo).
Go to **Variables** tab. Add these one by one:

| Variable | Value |
|---|---|
| `DATABASE_URL` | Paste the value you copied from PostgreSQL |
| `MODELS_DIR` | `models` |
| `INCREMENTAL` | `false` |
| `RUN_STATSBOMB` | `false` |
| `RUN_FBREF` | `false` |
| `RUN_CLUBELO` | `false` |
| `LOG_LEVEL` | `info` |

Click **Add** after each one. Railway will redeploy automatically.

---

### Step 9: Wait for first deploy to complete

The first deploy runs `railway/setup.py` which:
- Downloads 49,000+ historical matches
- Calculates Elo ratings for every match (full backfill)
- Trains the match prediction model

**This takes 5–10 minutes on first deploy only.**
Every subsequent deploy skips all this and starts in ~30 seconds.

Watch the progress in **Deployments** → click the latest deploy → **View Logs**.

You'll see lines like:
```
SETUP | INFO | Running historical ingestion (this takes ~2 minutes)...
SETUP | INFO | Ingested 49443 matches
SETUP | INFO | Training match prediction model...
SETUP | INFO | Model results: AUC=0.7392  Acc=0.6074
SETUP | INFO | Football Oracle AI is ready.
```

---

### Step 10: Add the Streamlit frontend as a second service

1. In your Railway project, click **+ New** → **GitHub Repo**
2. Select the same `football-oracle-ai` repo again
3. This time, before it builds, click **Configure**
4. Set the **Start Command** to:
   ```
   streamlit run frontend/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false
   ```
5. Set the **Nixpacks Config Path** to: `nixpacks.frontend.toml`
6. Add this environment variable:
   | Variable | Value |
   |---|---|
   | `API_BASE_URL` | The Railway URL of your API service (see next step) |

---

### Step 11: Get your API's public URL

1. Click on your API service (the first one)
2. Go to **Settings** → **Networking**
3. Click **Generate Domain**
4. Copy the URL — it looks like `https://football-oracle-ai-production-xxxx.railway.app`

Go back to your frontend service's Variables and set:
```
API_BASE_URL = https://football-oracle-ai-production-xxxx.railway.app
```

---

### Step 12: Get your frontend's public URL

1. Click on your frontend service
2. Go to **Settings** → **Networking**
3. Click **Generate Domain**
4. Your site is live at the URL shown

---

## ✅ Your site is live

Open the frontend URL in any browser. You'll see the Football Oracle AI dashboard.

**What to try first:**

1. **⚽ Match Predictor** — Select Spain vs Germany → click Predict
2. **🏆 World Cup Simulator** → click Run Simulation (100k iterations)
3. **🌍 Team Analytics** → select any team → see their live Elo rating and form
4. **📈 Model Performance** → confirm AUC=0.74 and vs_elo=+3.08

---

## Daily automatic updates

Railway runs your app 24/7. To set up daily data updates:

1. In Railway, click **+ New** → **Cron Job**
2. Set schedule: `0 4 * * *` (4am UTC every day)
3. Set command: `python -m pipeline.daily`
4. Connect it to your API service

This automatically pulls new match results every day, recalculates Elo, and keeps predictions fresh.

---

## Troubleshooting

**Build fails with "module not found"**
→ Check that `requirements.txt` is in the root of your repo.

**"Cannot connect to API" in the dashboard**
→ Check that `API_BASE_URL` in the frontend service matches the API's Railway URL exactly (with `https://`).

**First deploy takes too long / times out**
→ Railway free tier has a 5-minute build timeout. The data download + ingestion + training takes ~8 minutes.
Upgrade to Railway Hobby ($5/month) or set `FORCE_REINIT=false` and manually trigger the setup via the Railway shell.

**"Database not found" error**
→ Make sure `DATABASE_URL` in your API service variables is set to the Railway PostgreSQL URL, not your local one.

---

## Costs

| Service | Free tier | Notes |
|---|---|---|
| GitHub | Free | Unlimited public repos |
| Railway | $5 credit/month | Enough for this app on Hobby plan |
| PostgreSQL on Railway | Included | 1GB storage free |

The app uses ~200MB RAM and minimal CPU outside of simulation runs.
Monthly cost on Railway Hobby: ~$3–5.
