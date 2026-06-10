"""Football Oracle AI — /teams Route"""
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session
from backend.dependencies import get_db

router = APIRouter(prefix="/teams", tags=["Teams"])

@router.get("")
def list_teams(db: Session = Depends(get_db)):
    """Return all active teams with current Elo rating."""
    rows = db.execute(text("""
        SELECT t.id, t.name, t.country_code,
               COALESCE(tce.current_elo, 1500) as elo
        FROM teams t
        LEFT JOIN team_current_elo tce ON tce.team_id = t.id
        WHERE t.is_active = TRUE
        ORDER BY tce.current_elo DESC NULLS LAST
    """)).fetchall()
    return [
        {"team_id": r[0], "name": r[1], "country_code": r[2], "elo": float(r[3])}
        for r in rows
    ]
