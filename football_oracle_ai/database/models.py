"""
Football Oracle AI — SQLAlchemy ORM Models
Module 1: Database Layer

All models mirror schema.sql exactly.
Use DeclarativeBase with type annotations for SQLAlchemy 2.x style.
"""

from __future__ import annotations

import enum
from datetime import date, datetime, time
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy import DateTime
from sqlalchemy.dialects.postgresql import JSONB

# TIMESTAMPTZ alias for clarity
TIMESTAMPTZ = DateTime(timezone=True)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Python Enums  (mirror PostgreSQL ENUM types)
# ---------------------------------------------------------------------------

class MatchStage(str, enum.Enum):
    group_stage     = "group_stage"
    round_of_16     = "round_of_16"
    quarter_final   = "quarter_final"
    semi_final      = "semi_final"
    third_place     = "third_place"
    final           = "final"
    friendly        = "friendly"
    qualifier       = "qualifier"
    nations_league  = "nations_league"
    continental_cup = "continental_cup"
    other           = "other"


class MatchStatus(str, enum.Enum):
    scheduled   = "scheduled"
    live        = "live"
    completed   = "completed"
    abandoned   = "abandoned"
    postponed   = "postponed"


class PredictionOutcome(str, enum.Enum):
    home_win    = "home_win"
    draw        = "draw"
    away_win    = "away_win"


class BodyPart(str, enum.Enum):
    right_foot  = "right_foot"
    left_foot   = "left_foot"
    head        = "head"
    other       = "other"


class ShotType(str, enum.Enum):
    open_play   = "open_play"
    free_kick   = "free_kick"
    corner      = "corner"
    penalty     = "penalty"
    throw_in    = "throw_in"


class PlayPattern(str, enum.Enum):
    regular_play    = "regular_play"
    from_corner     = "from_corner"
    from_free_kick  = "from_free_kick"
    from_throw_in   = "from_throw_in"
    from_keeper     = "from_keeper"
    from_goal_kick  = "from_goal_kick"
    from_counter    = "from_counter"
    other           = "other"


class DataSource(str, enum.Enum):
    statsbomb           = "statsbomb"
    fbref               = "fbref"
    clubelo             = "clubelo"
    historical_results  = "historical_results"
    fifa_rankings       = "fifa_rankings"
    manual              = "manual"
    derived             = "derived"


class ValidationStatus(str, enum.Enum):
    pending = "pending"
    valid   = "valid"
    invalid = "invalid"
    warning = "warning"


# ---------------------------------------------------------------------------
# SQLAlchemy ENUM objects (reused across models)
# ---------------------------------------------------------------------------

pg_match_stage       = Enum(MatchStage,       name="match_stage",       create_type=False)
pg_match_status      = Enum(MatchStatus,       name="match_status",      create_type=False)
pg_prediction_outcome = Enum(PredictionOutcome, name="prediction_outcome", create_type=False)
pg_body_part         = Enum(BodyPart,          name="body_part",         create_type=False)
pg_shot_type         = Enum(ShotType,          name="shot_type",         create_type=False)
pg_play_pattern      = Enum(PlayPattern,       name="play_pattern",      create_type=False)
pg_data_source       = Enum(DataSource,        name="data_source",       create_type=False)
pg_validation_status = Enum(ValidationStatus,  name="validation_status", create_type=False)


# ---------------------------------------------------------------------------
# 1. Confederation
# ---------------------------------------------------------------------------

class Confederation(Base):
    __tablename__ = "confederations"

    id:         Mapped[int]      = mapped_column(Integer, primary_key=True)
    code:       Mapped[str]      = mapped_column(String(10), nullable=False, unique=True)
    name:       Mapped[str]      = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    # relationships
    teams: Mapped[list["Team"]] = relationship("Team", back_populates="confederation")

    def __repr__(self) -> str:
        return f"<Confederation {self.code}>"


# ---------------------------------------------------------------------------
# 2. Team
# ---------------------------------------------------------------------------

class Team(Base):
    __tablename__ = "teams"

    id:               Mapped[int]            = mapped_column(Integer, primary_key=True)
    name:             Mapped[str]            = mapped_column(String(150), nullable=False)
    name_short:       Mapped[Optional[str]]  = mapped_column(String(50))
    country_code:     Mapped[str]            = mapped_column(String(3), nullable=False, unique=True)
    confederation_id: Mapped[Optional[int]]  = mapped_column(ForeignKey("confederations.id"))
    fifa_code:        Mapped[Optional[str]]  = mapped_column(String(10))
    is_active:        Mapped[bool]           = mapped_column(Boolean, nullable=False, server_default=text("TRUE"))
    source_name:      Mapped[DataSource]     = mapped_column(pg_data_source, nullable=False, server_default="manual")
    source_id:        Mapped[Optional[str]]  = mapped_column(String(100))
    created_at:       Mapped[datetime]       = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:       Mapped[datetime]       = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    # relationships
    confederation: Mapped[Optional["Confederation"]] = relationship("Confederation", back_populates="teams")
    players:       Mapped[list["Player"]]            = relationship("Player", back_populates="team")
    home_matches:  Mapped[list["Match"]]             = relationship("Match", foreign_keys="Match.home_team_id", back_populates="home_team")
    away_matches:  Mapped[list["Match"]]             = relationship("Match", foreign_keys="Match.away_team_id", back_populates="away_team")
    elo_ratings:   Mapped[list["EloRating"]]         = relationship("EloRating", foreign_keys="EloRating.team_id", back_populates="team")
    team_forms:    Mapped[list["TeamForm"]]          = relationship("TeamForm", back_populates="team")

    def __repr__(self) -> str:
        return f"<Team {self.country_code} — {self.name}>"


# ---------------------------------------------------------------------------
# 3. Player
# ---------------------------------------------------------------------------

class Player(Base):
    __tablename__ = "players"

    id:            Mapped[int]           = mapped_column(Integer, primary_key=True)
    team_id:       Mapped[int]           = mapped_column(ForeignKey("teams.id"), nullable=False)
    name:          Mapped[str]           = mapped_column(String(200), nullable=False)
    name_short:    Mapped[Optional[str]] = mapped_column(String(100))
    date_of_birth: Mapped[Optional[date]] = mapped_column(Date)
    position:      Mapped[Optional[str]] = mapped_column(String(30))
    nationality:   Mapped[Optional[str]] = mapped_column(String(3))
    is_active:     Mapped[bool]          = mapped_column(Boolean, nullable=False, server_default=text("TRUE"))
    source_name:   Mapped[DataSource]    = mapped_column(pg_data_source, nullable=False, server_default="manual")
    source_id:     Mapped[Optional[str]] = mapped_column(String(100))
    created_at:    Mapped[datetime]      = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:    Mapped[datetime]      = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    # relationships
    team:         Mapped["Team"]               = relationship("Team", back_populates="players")
    shots:        Mapped[list["Shot"]]         = relationship("Shot", back_populates="player")
    player_forms: Mapped[list["PlayerForm"]]   = relationship("PlayerForm", back_populates="player")
    fatigue_logs: Mapped[list["Fatigue"]]      = relationship("Fatigue", back_populates="player")

    def __repr__(self) -> str:
        return f"<Player {self.id} — {self.name}>"


# ---------------------------------------------------------------------------
# 4. Match
# ---------------------------------------------------------------------------

class Match(Base):
    __tablename__ = "matches"

    id:              Mapped[int]                    = mapped_column(Integer, primary_key=True)
    home_team_id:    Mapped[int]                    = mapped_column(ForeignKey("teams.id"), nullable=False)
    away_team_id:    Mapped[int]                    = mapped_column(ForeignKey("teams.id"), nullable=False)
    match_date:      Mapped[date]                   = mapped_column(Date, nullable=False)
    kick_off_time:   Mapped[Optional[time]]         = mapped_column(Time(timezone=True))
    tournament:      Mapped[Optional[str]]          = mapped_column(String(150))
    stage:           Mapped[MatchStage]             = mapped_column(pg_match_stage, nullable=False, server_default="other")
    season:          Mapped[Optional[str]]          = mapped_column(String(10))
    neutral_venue:   Mapped[bool]                   = mapped_column(Boolean, nullable=False, server_default=text("FALSE"))
    venue:           Mapped[Optional[str]]          = mapped_column(String(150))
    city:            Mapped[Optional[str]]          = mapped_column(String(100))
    country:         Mapped[Optional[str]]          = mapped_column(String(3))
    home_score:      Mapped[Optional[int]]          = mapped_column(SmallInteger)
    away_score:      Mapped[Optional[int]]          = mapped_column(SmallInteger)
    home_score_et:   Mapped[Optional[int]]          = mapped_column(SmallInteger)
    away_score_et:   Mapped[Optional[int]]          = mapped_column(SmallInteger)
    home_score_pen:  Mapped[Optional[int]]          = mapped_column(SmallInteger)
    away_score_pen:  Mapped[Optional[int]]          = mapped_column(SmallInteger)
    status:          Mapped[MatchStatus]            = mapped_column(pg_match_status, nullable=False, server_default="scheduled")
    source_name:     Mapped[DataSource]             = mapped_column(pg_data_source, nullable=False, server_default="historical_results")
    source_id:       Mapped[Optional[str]]          = mapped_column(String(100))
    validation_status: Mapped[ValidationStatus]    = mapped_column(pg_validation_status, nullable=False, server_default="pending")
    validation_notes: Mapped[Optional[str]]        = mapped_column(Text)
    created_at:      Mapped[datetime]               = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:      Mapped[datetime]               = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint("home_team_id <> away_team_id", name="chk_different_teams"),
        CheckConstraint(
            "(home_score IS NULL OR home_score >= 0) AND (away_score IS NULL OR away_score >= 0)",
            name="chk_scores_non_negative",
        ),
        UniqueConstraint("source_name", "source_id", name="idx_matches_source"),
    )

    # relationships
    home_team:   Mapped["Team"]               = relationship("Team", foreign_keys=[home_team_id], back_populates="home_matches")
    away_team:   Mapped["Team"]               = relationship("Team", foreign_keys=[away_team_id], back_populates="away_matches")
    events:      Mapped[list["Event"]]        = relationship("Event", back_populates="match", cascade="all, delete-orphan")
    shots:       Mapped[list["Shot"]]         = relationship("Shot", back_populates="match", cascade="all, delete-orphan")
    elo_ratings: Mapped[list["EloRating"]]    = relationship("EloRating", back_populates="match")
    predictions: Mapped[list["Prediction"]]   = relationship("Prediction", back_populates="match")

    def __repr__(self) -> str:
        return f"<Match {self.id}: {self.home_team_id} vs {self.away_team_id} on {self.match_date}>"


# ---------------------------------------------------------------------------
# 5. Event
# ---------------------------------------------------------------------------

class Event(Base):
    __tablename__ = "events"

    id:               Mapped[int]                  = mapped_column(BigInteger, primary_key=True)
    match_id:         Mapped[int]                  = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False)
    team_id:          Mapped[int]                  = mapped_column(ForeignKey("teams.id"), nullable=False)
    possession_pct:   Mapped[Optional[Decimal]]    = mapped_column(Numeric(5, 2))
    passes_total:     Mapped[Optional[int]]        = mapped_column(SmallInteger)
    passes_completed: Mapped[Optional[int]]        = mapped_column(SmallInteger)
    pass_accuracy:    Mapped[Optional[Decimal]]    = mapped_column(Numeric(5, 2))
    shots_total:      Mapped[Optional[int]]        = mapped_column(SmallInteger)
    shots_on_target:  Mapped[Optional[int]]        = mapped_column(SmallInteger)
    corners:          Mapped[Optional[int]]        = mapped_column(SmallInteger)
    crosses:          Mapped[Optional[int]]        = mapped_column(SmallInteger)
    offsides:         Mapped[Optional[int]]        = mapped_column(SmallInteger)
    tackles:          Mapped[Optional[int]]        = mapped_column(SmallInteger)
    interceptions:    Mapped[Optional[int]]        = mapped_column(SmallInteger)
    blocks:           Mapped[Optional[int]]        = mapped_column(SmallInteger)
    clearances:       Mapped[Optional[int]]        = mapped_column(SmallInteger)
    fouls_committed:  Mapped[Optional[int]]        = mapped_column(SmallInteger)
    yellow_cards:     Mapped[Optional[int]]        = mapped_column(SmallInteger)
    red_cards:        Mapped[Optional[int]]        = mapped_column(SmallInteger)
    xg_total:         Mapped[Optional[Decimal]]    = mapped_column(Numeric(6, 3))
    xga_total:        Mapped[Optional[Decimal]]    = mapped_column(Numeric(6, 3))
    source_name:      Mapped[DataSource]           = mapped_column(pg_data_source, nullable=False, server_default="statsbomb")
    source_id:        Mapped[Optional[str]]        = mapped_column(String(100))
    validation_status: Mapped[ValidationStatus]   = mapped_column(pg_validation_status, nullable=False, server_default="pending")
    created_at:       Mapped[datetime]             = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:       Mapped[datetime]             = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("match_id", "team_id", name="uq_events_match_team"),
    )

    match: Mapped["Match"] = relationship("Match", back_populates="events")

    def __repr__(self) -> str:
        return f"<Event match={self.match_id} team={self.team_id}>"


# ---------------------------------------------------------------------------
# 6. Shot
# ---------------------------------------------------------------------------

class Shot(Base):
    __tablename__ = "shots"

    id:                Mapped[int]                 = mapped_column(BigInteger, primary_key=True)
    match_id:          Mapped[int]                 = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False)
    team_id:           Mapped[int]                 = mapped_column(ForeignKey("teams.id"), nullable=False)
    player_id:         Mapped[Optional[int]]       = mapped_column(ForeignKey("players.id"))
    location_x:        Mapped[Optional[Decimal]]   = mapped_column(Numeric(6, 2))
    location_y:        Mapped[Optional[Decimal]]   = mapped_column(Numeric(6, 2))
    distance_m:        Mapped[Optional[Decimal]]   = mapped_column(Numeric(6, 2))
    angle_deg:         Mapped[Optional[Decimal]]   = mapped_column(Numeric(6, 2))
    body_part:         Mapped[Optional[BodyPart]]  = mapped_column(pg_body_part)
    shot_type:         Mapped[Optional[ShotType]]  = mapped_column(pg_shot_type)
    play_pattern:      Mapped[Optional[PlayPattern]] = mapped_column(pg_play_pattern)
    minute:            Mapped[Optional[int]]       = mapped_column(SmallInteger)
    score_state:       Mapped[Optional[int]]       = mapped_column(SmallInteger)
    is_goal:           Mapped[bool]                = mapped_column(Boolean, nullable=False, server_default=text("FALSE"))
    on_target:         Mapped[Optional[bool]]      = mapped_column(Boolean)
    xg_value:          Mapped[Optional[Decimal]]   = mapped_column(Numeric(6, 4))
    source_name:       Mapped[DataSource]          = mapped_column(pg_data_source, nullable=False, server_default="statsbomb")
    source_id:         Mapped[Optional[str]]       = mapped_column(String(100))
    validation_status: Mapped[ValidationStatus]   = mapped_column(pg_validation_status, nullable=False, server_default="pending")
    created_at:        Mapped[datetime]            = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:        Mapped[datetime]            = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("source_name", "source_id", name="idx_shots_source"),
    )

    match:  Mapped["Match"]           = relationship("Match", back_populates="shots")
    player: Mapped[Optional["Player"]] = relationship("Player", back_populates="shots")

    def __repr__(self) -> str:
        return f"<Shot {self.id} goal={self.is_goal} xg={self.xg_value}>"


# ---------------------------------------------------------------------------
# 7. EloRating
# ---------------------------------------------------------------------------

class EloRating(Base):
    __tablename__ = "elo_ratings"

    id:           Mapped[int]                  = mapped_column(BigInteger, primary_key=True)
    team_id:      Mapped[int]                  = mapped_column(ForeignKey("teams.id"), nullable=False)
    match_id:     Mapped[Optional[int]]        = mapped_column(ForeignKey("matches.id"))
    rating_date:  Mapped[date]                 = mapped_column(Date, nullable=False)
    elo_before:   Mapped[Decimal]              = mapped_column(Numeric(8, 2), nullable=False)
    elo_after:    Mapped[Decimal]              = mapped_column(Numeric(8, 2), nullable=False)
    opponent_id:  Mapped[Optional[int]]        = mapped_column(ForeignKey("teams.id"))
    match_result: Mapped[Optional[str]]        = mapped_column(String(1))     # W / D / L
    k_factor:     Mapped[Optional[Decimal]]    = mapped_column(Numeric(6, 2))
    source_name:  Mapped[DataSource]           = mapped_column(pg_data_source, nullable=False, server_default="derived")
    notes:        Mapped[Optional[str]]        = mapped_column(Text)
    created_at:   Mapped[datetime]             = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("team_id", "match_id", name="uq_elo_team_match"),
    )

    team:     Mapped["Team"]            = relationship("Team", foreign_keys=[team_id], back_populates="elo_ratings")
    match:    Mapped[Optional["Match"]] = relationship("Match", back_populates="elo_ratings")
    opponent: Mapped[Optional["Team"]]  = relationship("Team", foreign_keys=[opponent_id])

    def __repr__(self) -> str:
        return f"<EloRating team={self.team_id} {self.elo_before}→{self.elo_after} on {self.rating_date}>"


# ---------------------------------------------------------------------------
# 8. TeamForm
# ---------------------------------------------------------------------------

class TeamForm(Base):
    __tablename__ = "team_form"

    id:              Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    team_id:         Mapped[int]               = mapped_column(ForeignKey("teams.id"), nullable=False)
    as_of_date:      Mapped[date]              = mapped_column(Date, nullable=False)
    window_matches:  Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("5"))
    wins:            Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    draws:           Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    losses:          Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    goals_scored:    Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    goals_conceded:  Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    xg_for:          Mapped[Optional[Decimal]] = mapped_column(Numeric(7, 3))
    xg_against:      Mapped[Optional[Decimal]] = mapped_column(Numeric(7, 3))
    possession_avg:  Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))
    form_score:      Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))
    created_at:      Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:      Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("team_id", "as_of_date", "window_matches", name="uq_team_form"),
    )

    team: Mapped["Team"] = relationship("Team", back_populates="team_forms")

    def __repr__(self) -> str:
        return f"<TeamForm team={self.team_id} score={self.form_score} as_of={self.as_of_date}>"


# ---------------------------------------------------------------------------
# 9. PlayerForm
# ---------------------------------------------------------------------------

class PlayerForm(Base):
    __tablename__ = "player_form"

    id:                  Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    player_id:           Mapped[int]               = mapped_column(ForeignKey("players.id"), nullable=False)
    team_id:             Mapped[int]               = mapped_column(ForeignKey("teams.id"), nullable=False)
    as_of_date:          Mapped[date]              = mapped_column(Date, nullable=False)
    window_matches:      Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("5"))
    goals:               Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    assists:             Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    xg:                  Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 3))
    xa:                  Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 3))
    minutes_played:      Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    progressive_carries: Mapped[Optional[int]]     = mapped_column(SmallInteger)
    progressive_passes:  Mapped[Optional[int]]     = mapped_column(SmallInteger)
    shots_total:         Mapped[Optional[int]]     = mapped_column(SmallInteger)
    key_passes:          Mapped[Optional[int]]     = mapped_column(SmallInteger)
    form_index:          Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))   # 0–100
    source_name:         Mapped[DataSource]        = mapped_column(pg_data_source, nullable=False, server_default="fbref")
    created_at:          Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:          Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("player_id", "as_of_date", "window_matches", name="uq_player_form"),
    )

    player: Mapped["Player"] = relationship("Player", back_populates="player_forms")

    def __repr__(self) -> str:
        return f"<PlayerForm player={self.player_id} index={self.form_index} as_of={self.as_of_date}>"


# ---------------------------------------------------------------------------
# 10. Fatigue
# ---------------------------------------------------------------------------

class Fatigue(Base):
    __tablename__ = "fatigue"

    id:                 Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    player_id:          Mapped[int]               = mapped_column(ForeignKey("players.id"), nullable=False)
    team_id:            Mapped[int]               = mapped_column(ForeignKey("teams.id"), nullable=False)
    as_of_date:         Mapped[date]              = mapped_column(Date, nullable=False)
    minutes_last_7d:    Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    minutes_last_14d:   Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    consecutive_starts: Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    recovery_days:      Mapped[int]               = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    fatigue_score:      Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))   # 0–100
    created_at:         Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:         Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("player_id", "as_of_date", name="uq_fatigue"),
    )

    player: Mapped["Player"] = relationship("Player", back_populates="fatigue_logs")

    def __repr__(self) -> str:
        return f"<Fatigue player={self.player_id} score={self.fatigue_score} as_of={self.as_of_date}>"


# ---------------------------------------------------------------------------
# 11. SquadAvailability
# ---------------------------------------------------------------------------

class SquadAvailability(Base):
    __tablename__ = "squad_availability"

    id:                     Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    team_id:                Mapped[int]               = mapped_column(ForeignKey("teams.id"), nullable=False)
    as_of_date:             Mapped[date]              = mapped_column(Date, nullable=False)
    available_players:      Mapped[Optional[int]]     = mapped_column(SmallInteger)
    missing_players:        Mapped[Optional[int]]     = mapped_column(SmallInteger)
    avg_squad_quality:      Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))
    form_adjusted_quality:  Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))
    squad_strength_score:   Mapped[Optional[Decimal]] = mapped_column(Numeric(5, 2))   # 0–100
    created_at:             Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:             Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("team_id", "as_of_date", name="uq_squad_availability"),
    )

    def __repr__(self) -> str:
        return f"<SquadAvailability team={self.team_id} score={self.squad_strength_score} as_of={self.as_of_date}>"


# ---------------------------------------------------------------------------
# 12. Prediction
# ---------------------------------------------------------------------------

class Prediction(Base):
    __tablename__ = "predictions"

    id:                    Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    match_id:              Mapped[int]               = mapped_column(ForeignKey("matches.id"), nullable=False)
    home_win_prob:         Mapped[Decimal]           = mapped_column(Numeric(6, 4), nullable=False)
    draw_prob:             Mapped[Decimal]           = mapped_column(Numeric(6, 4), nullable=False)
    away_win_prob:         Mapped[Decimal]           = mapped_column(Numeric(6, 4), nullable=False)
    feature_snapshot:      Mapped[dict]              = mapped_column(JSONB, nullable=False, server_default=text("'{}'"))
    shap_values:           Mapped[Optional[dict]]    = mapped_column(JSONB)
    nl_explanation:        Mapped[Optional[str]]     = mapped_column(Text)
    key_positive_factors:  Mapped[Optional[dict]]    = mapped_column(JSONB)
    key_negative_factors:  Mapped[Optional[dict]]    = mapped_column(JSONB)
    model_version:         Mapped[Optional[str]]     = mapped_column(String(50))
    predicted_at:          Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    actual_outcome:        Mapped[Optional[PredictionOutcome]] = mapped_column(pg_prediction_outcome)
    was_correct:           Mapped[Optional[bool]]    = mapped_column(Boolean)
    created_at:            Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    updated_at:            Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint(
            "ABS((home_win_prob + draw_prob + away_win_prob) - 1.0) < 0.01",
            name="chk_probs_sum",
        ),
    )

    match: Mapped["Match"] = relationship("Match", back_populates="predictions")

    def __repr__(self) -> str:
        return f"<Prediction match={self.match_id} H={self.home_win_prob} D={self.draw_prob} A={self.away_win_prob}>"


# ---------------------------------------------------------------------------
# 13. Simulation
# ---------------------------------------------------------------------------

class Simulation(Base):
    __tablename__ = "simulations"

    id:                Mapped[int]      = mapped_column(BigInteger, primary_key=True)
    tournament:        Mapped[str]      = mapped_column(String(150), nullable=False)
    run_at:            Mapped[datetime] = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    iterations:        Mapped[int]      = mapped_column(Integer, nullable=False, server_default=text("100000"))
    model_version:     Mapped[Optional[str]] = mapped_column(String(50))
    team_results:      Mapped[list]     = mapped_column(JSONB, nullable=False, server_default=text("'[]'"))
    path_analysis:     Mapped[Optional[dict]] = mapped_column(JSONB)
    simulation_params: Mapped[dict]     = mapped_column(JSONB, nullable=False, server_default=text("'{}'"))
    created_at:        Mapped[datetime] = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    def __repr__(self) -> str:
        return f"<Simulation {self.tournament} run_at={self.run_at} iters={self.iterations}>"


# ---------------------------------------------------------------------------
# 14. DataQualityLog
# ---------------------------------------------------------------------------

class DataQualityLog(Base):
    __tablename__ = "data_quality_log"

    id:                   Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    source_name:          Mapped[DataSource]        = mapped_column(pg_data_source, nullable=False)
    entity_type:          Mapped[str]               = mapped_column(String(50), nullable=False)
    entity_id:            Mapped[Optional[str]]     = mapped_column(String(100))
    run_at:               Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    records_fetched:      Mapped[int]               = mapped_column(Integer, nullable=False, server_default=text("0"))
    records_inserted:     Mapped[int]               = mapped_column(Integer, nullable=False, server_default=text("0"))
    records_updated:      Mapped[int]               = mapped_column(Integer, nullable=False, server_default=text("0"))
    records_skipped:      Mapped[int]               = mapped_column(Integer, nullable=False, server_default=text("0"))
    records_invalid:      Mapped[int]               = mapped_column(Integer, nullable=False, server_default=text("0"))
    duplicates_detected:  Mapped[int]               = mapped_column(Integer, nullable=False, server_default=text("0"))
    validation_status:    Mapped[ValidationStatus]  = mapped_column(pg_validation_status, nullable=False, server_default="pending")
    error_details:        Mapped[Optional[dict]]    = mapped_column(JSONB)
    notes:                Mapped[Optional[str]]     = mapped_column(Text)
    created_at:           Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    def __repr__(self) -> str:
        return f"<DataQualityLog {self.source_name} {self.entity_type} {self.run_at}>"


# ---------------------------------------------------------------------------
# 15. ModelPerformance
# ---------------------------------------------------------------------------

class ModelPerformance(Base):
    __tablename__ = "model_performance"

    id:                Mapped[int]               = mapped_column(BigInteger, primary_key=True)
    model_name:        Mapped[str]               = mapped_column(String(100), nullable=False)
    model_version:     Mapped[str]               = mapped_column(String(50), nullable=False)
    evaluated_at:      Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())
    roc_auc:           Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 4))
    brier_score:       Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 4))
    log_loss:          Mapped[Optional[Decimal]] = mapped_column(Numeric(8, 5))
    accuracy:          Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 4))
    calibration_error: Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 4))
    vs_elo_baseline:   Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 4))
    metrics_json:      Mapped[Optional[dict]]    = mapped_column(JSONB)
    train_from:        Mapped[Optional[date]]    = mapped_column(Date)
    train_to:          Mapped[Optional[date]]    = mapped_column(Date)
    eval_from:         Mapped[Optional[date]]    = mapped_column(Date)
    eval_to:           Mapped[Optional[date]]    = mapped_column(Date)
    n_samples:         Mapped[Optional[int]]     = mapped_column(Integer)
    notes:             Mapped[Optional[str]]     = mapped_column(Text)
    created_at:        Mapped[datetime]          = mapped_column(TIMESTAMPTZ, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("model_name", "model_version", name="uq_model_version"),
    )

    def __repr__(self) -> str:
        return f"<ModelPerformance {self.model_name} v{self.model_version} auc={self.roc_auc}>"


# ---------------------------------------------------------------------------
# All models exported
# ---------------------------------------------------------------------------
__all__ = [
    "Base",
    # Enums
    "MatchStage", "MatchStatus", "PredictionOutcome",
    "BodyPart", "ShotType", "PlayPattern",
    "DataSource", "ValidationStatus",
    # Models
    "Confederation",
    "Team",
    "Player",
    "Match",
    "Event",
    "Shot",
    "EloRating",
    "TeamForm",
    "PlayerForm",
    "Fatigue",
    "SquadAvailability",
    "Prediction",
    "Simulation",
    "DataQualityLog",
    "ModelPerformance",
]
