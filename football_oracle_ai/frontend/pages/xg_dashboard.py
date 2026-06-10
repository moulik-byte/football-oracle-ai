"""Football Oracle AI — xG Dashboard Page"""
from __future__ import annotations
import streamlit as st
from datetime import date
from frontend.api_client import get_xg
from frontend.components import shot_map
import plotly.express as px


def render() -> None:
    st.title("📊 xG Dashboard")
    st.caption("Shot quality analysis, expected goals breakdown, and shot maps.")

    tab1, tab2 = st.tabs(["By Match ID", "By Team ID"])

    with tab1:
        match_id = st.number_input("Match ID", min_value=1, value=1, step=1)
        if st.button("📊 Load Match xG", type="primary"):
            with st.spinner("Loading xG data…"):
                data = get_xg(match_id=int(match_id))
            _render_xg(data)

    with tab2:
        team_id  = st.number_input("Team ID", min_value=1, value=1, step=1)
        as_of    = st.date_input("As of Date", value=date.today())
        if st.button("📊 Load Team xG", type="primary"):
            with st.spinner("Loading xG data…"):
                data = get_xg(team_id=int(team_id), as_of_date=str(as_of))
            _render_xg(data)


def _render_xg(data: dict | None) -> None:
    if not data:
        return

    st.divider()

    # ── Team summaries ─────────────────────────────────────────────────
    home = data.get("home_team")
    away = data.get("away_team")

    if home or away:
        c1, c2 = st.columns(2)
        for col, team in [(c1, home), (c2, away)]:
            if not team:
                continue
            with col:
                st.subheader(team["team_name"])
                m1, m2, m3 = st.columns(3)
                m1.metric("xG",           f"{team['xg_total']:.2f}")
                m2.metric("Shots",        team["shots"])
                m3.metric("xG/Shot",      f"{team['xg_per_shot']:.3f}" if team.get("xg_per_shot") else "—")

    st.divider()

    shots = data.get("shot_details", [])
    if not shots:
        st.info("No shot data available for this selection.")
        return

    # ── Shot map for first team ────────────────────────────────────────
    if home:
        home_shots = [s for s in shots if True]   # all shots on map
        st.plotly_chart(
            shot_map(home_shots, "All Shots"),
            use_container_width=True,
        )

    # ── xG distribution ───────────────────────────────────────────────
    xg_vals = [s["xg_value"] for s in shots if s.get("xg_value") is not None]
    if xg_vals:
        import plotly.graph_objects as go
        fig = go.Figure(go.Histogram(
            x=xg_vals, nbinsx=20,
            marker_color="#3B82F6",
            hovertemplate="xG: %{x:.3f}<br>Count: %{y}<extra></extra>",
        ))
        fig.update_layout(
            title="Shot xG Distribution",
            template="plotly_dark",
            height=300,
            xaxis=dict(title="xG Value"),
            yaxis=dict(title="Shots"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Shot table ─────────────────────────────────────────────────────
    with st.expander(f"Shot Details ({len(shots)} shots)"):
        import pandas as pd
        df = pd.DataFrame([{
            "Player":    s.get("player_name") or "—",
            "Minute":    s.get("minute") or "—",
            "xG":        f"{s['xg_value']:.3f}" if s.get("xg_value") else "—",
            "Distance":  f"{s['distance_m']:.1f}m" if s.get("distance_m") else "—",
            "Angle":     f"{s['angle_deg']:.1f}°" if s.get("angle_deg") else "—",
            "Body Part": (s.get("body_part") or "").replace("_", " ").title(),
            "Type":      (s.get("shot_type") or "").replace("_", " ").title(),
            "Goal":      "⚽" if s["is_goal"] else "",
        } for s in shots])
        st.dataframe(df, use_container_width=True, hide_index=True)
