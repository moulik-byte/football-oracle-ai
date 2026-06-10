"""Football Oracle AI — Team Analytics Page"""
from __future__ import annotations
import streamlit as st
from datetime import date
from frontend.api_client import get_all_teams, get_team
from frontend.components import elo_history_chart, form_gauge


def render() -> None:
    st.title("🌍 Team Analytics")

    teams = get_all_teams()
    if not teams:
        st.warning("No teams loaded.")
        return

    team_options = {t["name"]: t["team_id"] for t in sorted(teams, key=lambda x: x["name"])}

    col1, col2, col3 = st.columns([3, 2, 1])
    with col1:
        team_name = st.selectbox("Select Team", list(team_options.keys()))
    with col2:
        as_of = st.date_input("As of Date", value=date.today())
    with col3:
        window = st.selectbox("Form Window", [5, 10], index=0)

    with st.spinner("Loading team data…"):
        data = get_team(team_options[team_name], str(as_of), window)

    if not data:
        return

    st.divider()
    st.subheader(f"{data['team']['name']}  ·  {data['team']['country_code']}")

    # ── Top metrics ───────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Elo Rating",      f"{data['current_elo']:.0f}")
    c2.metric("Elo Index",       f"{data['elo_index']:.1f}/100")
    c3.metric("Form Score",      f"{data['form_score']:.1f}/100")
    c4.metric("Squad Strength",  f"{data['squad_strength_score']:.1f}/100")
    avg_fat = data.get("team_avg_fatigue")
    c5.metric("Avg Fatigue",     f"{avg_fat:.1f}/100" if avg_fat else "—")

    st.divider()

    # ── Gauges ────────────────────────────────────────────────────────
    g1, g2, g3 = st.columns(3)
    with g1:
        st.plotly_chart(form_gauge(data["form_score"], "Form Score"), use_container_width=True)
    with g2:
        st.plotly_chart(form_gauge(data["squad_strength_score"], "Squad Strength"), use_container_width=True)
    with g3:
        st.plotly_chart(form_gauge(data.get("team_avg_fatigue") or 50, "Team Freshness"), use_container_width=True)

    # ── Form record ───────────────────────────────────────────────────
    st.subheader(f"Last {window} Matches")
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Wins",           data["wins"])
    r2.metric("Draws",          data["draws"])
    r3.metric("Losses",         data["losses"])
    r4.metric("Goals Scored",   data["goals_scored"])
    r5.metric("Goals Conceded", data["goals_conceded"])

    xg_c1, xg_c2, xg_c3 = st.columns(3)
    xg_c1.metric("xG For (avg)",     f"{data['xg_for_avg']:.2f}"  if data.get('xg_for_avg')  else "—")
    xg_c2.metric("xG Against (avg)", f"{data['xg_against_avg']:.2f}" if data.get('xg_against_avg') else "—")
    xg_c3.metric("Possession (avg)", f"{data['possession_avg']:.1f}%" if data.get('possession_avg') else "—")

    # ── Elo history ───────────────────────────────────────────────────
    if data.get("elo_history"):
        st.divider()
        st.plotly_chart(
            elo_history_chart(data["elo_history"], data["team"]["name"]),
            use_container_width=True,
        )

    # ── Squad info ────────────────────────────────────────────────────
    if data.get("available_players") is not None:
        st.divider()
        st.subheader("Squad Availability")
        sq1, sq2, sq3 = st.columns(3)
        sq1.metric("Available Players", data["available_players"])
        sq2.metric("Missing Players",   data["missing_players"])
        sq3.metric("Avg Squad Quality", f"{data.get('avg_squad_quality', 0):.1f}/100")
