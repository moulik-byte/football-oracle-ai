-- =============================================================================
-- Football Oracle AI — PostgreSQL Schema
-- Module 1: Database Layer
-- =============================================================================
-- Design principles:
--   • All timestamps in UTC
--   • source_id + source_name on every fact table for full lineage tracking
--   • soft-delete via is_active flag where appropriate
--   • audit columns (created_at, updated_at) on every table
--   • ENUM types for constrained categorical values
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Extensions
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm"; -- for fuzzy team/player name search

-- ---------------------------------------------------------------------------
-- ENUM Types
-- ---------------------------------------------------------------------------

CREATE TYPE match_stage AS ENUM (
    'group_stage',
    'round_of_16',
    'quarter_final',
    'semi_final',
    'third_place',
    'final',
    'friendly',
    'qualifier',
    'nations_league',
    'continental_cup',
    'other'
);

CREATE TYPE match_status AS ENUM (
    'scheduled',
    'live',
    'completed',
    'abandoned',
    'postponed'
);

CREATE TYPE prediction_outcome AS ENUM (
    'home_win',
    'draw',
    'away_win'
);

CREATE TYPE body_part AS ENUM (
    'right_foot',
    'left_foot',
    'head',
    'other'
);

CREATE TYPE shot_type AS ENUM (
    'open_play',
    'free_kick',
    'corner',
    'penalty',
    'throw_in'
);

CREATE TYPE play_pattern AS ENUM (
    'regular_play',
    'from_corner',
    'from_free_kick',
    'from_throw_in',
    'from_keeper',
    'from_goal_kick',
    'from_counter',
    'other'
);

CREATE TYPE data_source AS ENUM (
    'statsbomb',
    'fbref',
    'clubelo',
    'historical_results',
    'fifa_rankings',
    'manual',
    'derived'
);

CREATE TYPE validation_status AS ENUM (
    'pending',
    'valid',
    'invalid',
    'warning'
);

-- ---------------------------------------------------------------------------
-- 1. CONFEDERATIONS
-- ---------------------------------------------------------------------------
CREATE TABLE confederations (
    id              SERIAL PRIMARY KEY,
    code            VARCHAR(10)  NOT NULL UNIQUE,   -- UEFA, CONMEBOL, etc.
    name            VARCHAR(100) NOT NULL,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- 2. TEAMS
-- ---------------------------------------------------------------------------
CREATE TABLE teams (
    id                  SERIAL PRIMARY KEY,
    name                VARCHAR(150) NOT NULL,
    name_short          VARCHAR(50),
    country_code        CHAR(3)      NOT NULL UNIQUE,   -- ISO 3166-1 alpha-3
    confederation_id    INT          REFERENCES confederations(id),
    fifa_code           VARCHAR(10),
    is_active           BOOLEAN      NOT NULL DEFAULT TRUE,

    -- source tracking
    source_name         data_source  NOT NULL DEFAULT 'manual',
    source_id           VARCHAR(100),                   -- external system id

    -- audit
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_teams_country_code ON teams(country_code);
CREATE INDEX idx_teams_name_trgm    ON teams USING gin(name gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- 3. PLAYERS
-- ---------------------------------------------------------------------------
CREATE TABLE players (
    id              SERIAL PRIMARY KEY,
    team_id         INT          NOT NULL REFERENCES teams(id),
    name            VARCHAR(200) NOT NULL,
    name_short      VARCHAR(100),
    date_of_birth   DATE,
    position        VARCHAR(30),                         -- GK, DEF, MID, FWD
    nationality     CHAR(3),                             -- ISO 3166-1 alpha-3
    is_active       BOOLEAN      NOT NULL DEFAULT TRUE,

    -- source tracking
    source_name     data_source  NOT NULL DEFAULT 'manual',
    source_id       VARCHAR(100),

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_players_team_id    ON players(team_id);
CREATE INDEX idx_players_name_trgm  ON players USING gin(name gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- 4. MATCHES
-- ---------------------------------------------------------------------------
CREATE TABLE matches (
    id              SERIAL PRIMARY KEY,
    home_team_id    INT          NOT NULL REFERENCES teams(id),
    away_team_id    INT          NOT NULL REFERENCES teams(id),
    match_date      DATE         NOT NULL,
    kick_off_time   TIMETZ,
    tournament      VARCHAR(150),
    stage           match_stage  NOT NULL DEFAULT 'other',
    season          VARCHAR(10),                          -- e.g. '2022', '2021-22'
    neutral_venue   BOOLEAN      NOT NULL DEFAULT FALSE,
    venue           VARCHAR(150),
    city            VARCHAR(100),
    country         CHAR(3),

    -- scores (NULL until completed)
    home_score      SMALLINT,
    away_score      SMALLINT,
    home_score_et   SMALLINT,                             -- extra time
    away_score_et   SMALLINT,
    home_score_pen  SMALLINT,                             -- penalties
    away_score_pen  SMALLINT,

    status          match_status NOT NULL DEFAULT 'scheduled',

    -- source tracking
    source_name     data_source  NOT NULL DEFAULT 'historical_results',
    source_id       VARCHAR(100),

    -- data quality
    validation_status   validation_status NOT NULL DEFAULT 'pending',
    validation_notes    TEXT,

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_different_teams CHECK (home_team_id <> away_team_id),
    CONSTRAINT chk_scores_non_negative CHECK (
        (home_score IS NULL OR home_score >= 0) AND
        (away_score IS NULL OR away_score >= 0)
    )
);

CREATE INDEX idx_matches_home_team    ON matches(home_team_id);
CREATE INDEX idx_matches_away_team    ON matches(away_team_id);
CREATE INDEX idx_matches_date         ON matches(match_date DESC);
CREATE INDEX idx_matches_tournament   ON matches(tournament);
CREATE INDEX idx_matches_status       ON matches(status);
CREATE UNIQUE INDEX idx_matches_source ON matches(source_name, source_id)
    WHERE source_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- 5. EVENTS  (match-level aggregated stats per team)
-- ---------------------------------------------------------------------------
CREATE TABLE events (
    id              BIGSERIAL    PRIMARY KEY,
    match_id        INT          NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    team_id         INT          NOT NULL REFERENCES teams(id),

    -- possession & tempo
    possession_pct  NUMERIC(5,2),
    passes_total    SMALLINT,
    passes_completed SMALLINT,
    pass_accuracy   NUMERIC(5,2),

    -- attacking
    shots_total     SMALLINT,
    shots_on_target SMALLINT,
    corners         SMALLINT,
    crosses         SMALLINT,
    offsides        SMALLINT,

    -- defending
    tackles         SMALLINT,
    interceptions   SMALLINT,
    blocks          SMALLINT,
    clearances      SMALLINT,

    -- discipline
    fouls_committed SMALLINT,
    yellow_cards    SMALLINT,
    red_cards       SMALLINT,

    -- derived xG totals (populated after xG model run)
    xg_total        NUMERIC(6,3),
    xga_total       NUMERIC(6,3),

    -- source tracking
    source_name     data_source  NOT NULL DEFAULT 'statsbomb',
    source_id       VARCHAR(100),

    -- data quality
    validation_status validation_status NOT NULL DEFAULT 'pending',

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_events_match_team UNIQUE (match_id, team_id)
);

CREATE INDEX idx_events_match_id  ON events(match_id);
CREATE INDEX idx_events_team_id   ON events(team_id);

-- ---------------------------------------------------------------------------
-- 6. SHOTS
-- ---------------------------------------------------------------------------
CREATE TABLE shots (
    id              BIGSERIAL    PRIMARY KEY,
    match_id        INT          NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    team_id         INT          NOT NULL REFERENCES teams(id),
    player_id       INT          REFERENCES players(id),

    -- location (StatsBomb coordinate system: 0-120 x, 0-80 y)
    location_x      NUMERIC(6,2),
    location_y      NUMERIC(6,2),
    distance_m      NUMERIC(6,2),                         -- metres to goal centre
    angle_deg       NUMERIC(6,2),                         -- degrees

    -- shot attributes
    body_part       body_part,
    shot_type       shot_type,
    play_pattern    play_pattern,

    -- match state at time of shot
    minute          SMALLINT,
    score_state     SMALLINT,                              -- goal diff at shot time

    -- outcome
    is_goal         BOOLEAN      NOT NULL DEFAULT FALSE,
    on_target       BOOLEAN,

    -- xG (populated by xG model after training)
    xg_value        NUMERIC(6,4),

    -- source tracking
    source_name     data_source  NOT NULL DEFAULT 'statsbomb',
    source_id       VARCHAR(100),

    -- data quality
    validation_status validation_status NOT NULL DEFAULT 'pending',

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_shots_match_id   ON shots(match_id);
CREATE INDEX idx_shots_team_id    ON shots(team_id);
CREATE INDEX idx_shots_player_id  ON shots(player_id);
CREATE INDEX idx_shots_is_goal    ON shots(is_goal);
CREATE UNIQUE INDEX idx_shots_source ON shots(source_name, source_id)
    WHERE source_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- 7. INTERNATIONAL ELO RATINGS  (derived — FIFA-style)
-- ---------------------------------------------------------------------------
CREATE TABLE elo_ratings (
    id              BIGSERIAL    PRIMARY KEY,
    team_id         INT          NOT NULL REFERENCES teams(id),
    match_id        INT          REFERENCES matches(id),  -- NULL = initial/backfill
    rating_date     DATE         NOT NULL,
    elo_before      NUMERIC(8,2) NOT NULL,
    elo_after       NUMERIC(8,2) NOT NULL,
    elo_change      NUMERIC(7,2) NOT NULL GENERATED ALWAYS AS (elo_after - elo_before) STORED,

    -- context
    opponent_id     INT          REFERENCES teams(id),
    match_result    CHAR(1),                              -- W / D / L from team's POV
    k_factor        NUMERIC(6,2),                         -- K used for this calculation

    -- source tracking
    source_name     data_source  NOT NULL DEFAULT 'derived',
    notes           TEXT,

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_elo_team_match UNIQUE (team_id, match_id)
);

CREATE INDEX idx_elo_team_id     ON elo_ratings(team_id);
CREATE INDEX idx_elo_rating_date ON elo_ratings(rating_date DESC);
CREATE INDEX idx_elo_match_id    ON elo_ratings(match_id);

-- Latest Elo per team (materialised view refreshed after each ingestion run)
CREATE MATERIALIZED VIEW team_current_elo AS
    SELECT DISTINCT ON (team_id)
        team_id,
        elo_after   AS current_elo,
        rating_date AS as_of_date
    FROM elo_ratings
    ORDER BY team_id, rating_date DESC, id DESC;

CREATE UNIQUE INDEX idx_team_current_elo_team ON team_current_elo(team_id);

-- ---------------------------------------------------------------------------
-- 8. TEAM FORM  (rolling window aggregates)
-- ---------------------------------------------------------------------------
CREATE TABLE team_form (
    id              BIGSERIAL    PRIMARY KEY,
    team_id         INT          NOT NULL REFERENCES teams(id),
    as_of_date      DATE         NOT NULL,
    window_matches  SMALLINT     NOT NULL DEFAULT 5,       -- last N matches

    wins            SMALLINT     NOT NULL DEFAULT 0,
    draws           SMALLINT     NOT NULL DEFAULT 0,
    losses          SMALLINT     NOT NULL DEFAULT 0,
    goals_scored    SMALLINT     NOT NULL DEFAULT 0,
    goals_conceded  SMALLINT     NOT NULL DEFAULT 0,
    xg_for          NUMERIC(7,3),
    xg_against      NUMERIC(7,3),
    possession_avg  NUMERIC(5,2),

    -- computed index (0–100)
    form_score      NUMERIC(5,2),

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_team_form UNIQUE (team_id, as_of_date, window_matches)
);

CREATE INDEX idx_team_form_team_date ON team_form(team_id, as_of_date DESC);

-- ---------------------------------------------------------------------------
-- 9. PLAYER FORM  (per-player rolling metrics)
-- ---------------------------------------------------------------------------
CREATE TABLE player_form (
    id              BIGSERIAL    PRIMARY KEY,
    player_id       INT          NOT NULL REFERENCES players(id),
    team_id         INT          NOT NULL REFERENCES teams(id),
    as_of_date      DATE         NOT NULL,
    window_matches  SMALLINT     NOT NULL DEFAULT 5,

    goals           SMALLINT     NOT NULL DEFAULT 0,
    assists         SMALLINT     NOT NULL DEFAULT 0,
    xg              NUMERIC(6,3),
    xa              NUMERIC(6,3),
    minutes_played  SMALLINT     NOT NULL DEFAULT 0,
    progressive_carries SMALLINT,
    progressive_passes  SMALLINT,
    shots_total     SMALLINT,
    key_passes      SMALLINT,

    -- normalised index 0–100
    form_index      NUMERIC(5,2),

    -- source tracking
    source_name     data_source  NOT NULL DEFAULT 'fbref',

    -- audit
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_player_form UNIQUE (player_id, as_of_date, window_matches)
);

CREATE INDEX idx_player_form_player_date ON player_form(player_id, as_of_date DESC);
CREATE INDEX idx_player_form_team_date   ON player_form(team_id, as_of_date DESC);

-- ---------------------------------------------------------------------------
-- 10. FATIGUE
-- ---------------------------------------------------------------------------
CREATE TABLE fatigue (
    id                  BIGSERIAL    PRIMARY KEY,
    player_id           INT          NOT NULL REFERENCES players(id),
    team_id             INT          NOT NULL REFERENCES teams(id),
    as_of_date          DATE         NOT NULL,

    minutes_last_7d     SMALLINT     NOT NULL DEFAULT 0,
    minutes_last_14d    SMALLINT     NOT NULL DEFAULT 0,
    consecutive_starts  SMALLINT     NOT NULL DEFAULT 0,
    recovery_days       SMALLINT     NOT NULL DEFAULT 0,  -- days since last match

    -- normalised score 0–100 (100 = fully rested)
    fatigue_score       NUMERIC(5,2),

    -- audit
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_fatigue UNIQUE (player_id, as_of_date)
);

CREATE INDEX idx_fatigue_player_date ON fatigue(player_id, as_of_date DESC);
CREATE INDEX idx_fatigue_team_date   ON fatigue(team_id, as_of_date DESC);

-- ---------------------------------------------------------------------------
-- 11. SQUAD AVAILABILITY
-- ---------------------------------------------------------------------------
CREATE TABLE squad_availability (
    id                      BIGSERIAL    PRIMARY KEY,
    team_id                 INT          NOT NULL REFERENCES teams(id),
    as_of_date              DATE         NOT NULL,

    available_players       SMALLINT,
    missing_players         SMALLINT,
    avg_squad_quality       NUMERIC(5,2),
    form_adjusted_quality   NUMERIC(5,2),

    -- computed index 0–100
    squad_strength_score    NUMERIC(5,2),

    -- audit
    created_at              TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_squad_availability UNIQUE (team_id, as_of_date)
);

CREATE INDEX idx_squad_team_date ON squad_availability(team_id, as_of_date DESC);

-- ---------------------------------------------------------------------------
-- 12. PREDICTIONS
-- ---------------------------------------------------------------------------
CREATE TABLE predictions (
    id                  BIGSERIAL    PRIMARY KEY,
    match_id            INT          NOT NULL REFERENCES matches(id),

    -- probabilities
    home_win_prob       NUMERIC(6,4) NOT NULL,
    draw_prob           NUMERIC(6,4) NOT NULL,
    away_win_prob       NUMERIC(6,4) NOT NULL,

    -- model inputs snapshot (JSON for full reproducibility)
    feature_snapshot    JSONB        NOT NULL DEFAULT '{}',

    -- explainability
    shap_values         JSONB,
    nl_explanation      TEXT,
    key_positive_factors JSONB,
    key_negative_factors JSONB,

    -- model metadata
    model_version       VARCHAR(50),
    predicted_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    -- outcome tracking (populated post-match)
    actual_outcome      prediction_outcome,
    was_correct         BOOLEAN,

    -- audit
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_probs_sum CHECK (
        ABS((home_win_prob + draw_prob + away_win_prob) - 1.0) < 0.01
    )
);

CREATE INDEX idx_predictions_match_id    ON predictions(match_id);
CREATE INDEX idx_predictions_predicted_at ON predictions(predicted_at DESC);
CREATE INDEX idx_predictions_model       ON predictions(model_version);

-- ---------------------------------------------------------------------------
-- 13. SIMULATIONS  (World Cup Monte Carlo)
-- ---------------------------------------------------------------------------
CREATE TABLE simulations (
    id                      BIGSERIAL    PRIMARY KEY,
    tournament              VARCHAR(150) NOT NULL,
    run_at                  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    iterations              INT          NOT NULL DEFAULT 100000,
    model_version           VARCHAR(50),

    -- team-level results stored as JSONB array for flexibility
    -- schema: [{team_id, group_qual_pct, r16_pct, qf_pct, sf_pct, final_pct, champion_pct}]
    team_results            JSONB        NOT NULL DEFAULT '[]',

    -- full path analysis (optional, large)
    path_analysis           JSONB,

    -- metadata
    simulation_params       JSONB        NOT NULL DEFAULT '{}',

    -- audit
    created_at              TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_simulations_tournament ON simulations(tournament);
CREATE INDEX idx_simulations_run_at     ON simulations(run_at DESC);

-- ---------------------------------------------------------------------------
-- 14. DATA QUALITY LOG  (ingestion audit trail)
-- ---------------------------------------------------------------------------
CREATE TABLE data_quality_log (
    id              BIGSERIAL    PRIMARY KEY,
    source_name     data_source  NOT NULL,
    entity_type     VARCHAR(50)  NOT NULL,  -- 'match', 'player', 'shot', etc.
    entity_id       VARCHAR(100),           -- source system id
    run_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    records_fetched     INT      NOT NULL DEFAULT 0,
    records_inserted    INT      NOT NULL DEFAULT 0,
    records_updated     INT      NOT NULL DEFAULT 0,
    records_skipped     INT      NOT NULL DEFAULT 0,
    records_invalid     INT      NOT NULL DEFAULT 0,
    duplicates_detected INT      NOT NULL DEFAULT 0,

    validation_status   validation_status NOT NULL DEFAULT 'pending',
    error_details       JSONB,
    notes               TEXT,

    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_dq_log_source   ON data_quality_log(source_name, run_at DESC);
CREATE INDEX idx_dq_log_entity   ON data_quality_log(entity_type, run_at DESC);

-- ---------------------------------------------------------------------------
-- 15. MODEL PERFORMANCE  (tracked metrics per model version)
-- ---------------------------------------------------------------------------
CREATE TABLE model_performance (
    id              BIGSERIAL    PRIMARY KEY,
    model_name      VARCHAR(100) NOT NULL,
    model_version   VARCHAR(50)  NOT NULL,
    evaluated_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    -- classification metrics
    roc_auc         NUMERIC(6,4),
    brier_score     NUMERIC(6,4),
    log_loss        NUMERIC(8,5),
    accuracy        NUMERIC(6,4),

    -- calibration
    calibration_error NUMERIC(6,4),

    -- match prediction specific
    vs_elo_baseline NUMERIC(6,4),   -- positive = better than Elo

    -- full metrics dump
    metrics_json    JSONB,

    -- dataset info
    train_from      DATE,
    train_to        DATE,
    eval_from       DATE,
    eval_to         DATE,
    n_samples       INT,

    notes           TEXT,

    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_model_version UNIQUE (model_name, model_version)
);

CREATE INDEX idx_model_perf_name ON model_performance(model_name, evaluated_at DESC);

-- ---------------------------------------------------------------------------
-- Trigger: auto-update updated_at on all tables that have it
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION trigger_set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DO $$
DECLARE
    t TEXT;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'confederations', 'teams', 'players', 'matches', 'events', 'shots',
        'team_form', 'player_form', 'fatigue', 'squad_availability',
        'predictions'
    ]
    LOOP
        EXECUTE format(
            'CREATE TRIGGER trg_%s_updated_at
             BEFORE UPDATE ON %I
             FOR EACH ROW EXECUTE FUNCTION trigger_set_updated_at();',
            t, t
        );
    END LOOP;
END;
$$;

-- ---------------------------------------------------------------------------
-- Seed: Confederations
-- ---------------------------------------------------------------------------
INSERT INTO confederations (code, name) VALUES
    ('UEFA',     'Union of European Football Associations'),
    ('CONMEBOL', 'South American Football Confederation'),
    ('CONCACAF', 'Confederation of North, Central America and Caribbean Association Football'),
    ('CAF',      'Confederation of African Football'),
    ('AFC',      'Asian Football Confederation'),
    ('OFC',      'Oceania Football Confederation')
ON CONFLICT (code) DO NOTHING;
