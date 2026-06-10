"""Football Oracle AI — Player Analytics Page"""
from __future__ import annotations
import streamlit as st
from datetime import date
from frontend.api_client import get_player
from frontend.components import form_gauge


def render() -> None:
    st.title("👤 Player Analytics")
    st.caption("Enter a player ID to view their form index, per-90 stats, and fatigue score.")

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        player_id = st.number_input("Player ID", min_value=1, value=1, step=1)
    with col2:
        as_of = st.date_input("As of Date", value=date.today())
    with col3:
        window = st.selectbox("Form Window", [5, 10], index=0)

    if st.button("🔍 Load Player", type="primary"):
        with st.spinner("Loading player data…"):
            data = get_player(int(player_id), str(as_of), window)

        if not data:
            return

        st.divider()

        # ── Header ────────────────────────────────────────────────────
        st.subheader(f"{data['name']}")
        st.caption(f"{data['team']['name']} · {data.get('position') or 'Unknown position'}")

        # ── Index gauges ──────────────────────────────────────────────
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(form_gauge(data["form_index"], "Form Index (0–100)"), use_container_width=True)
        with g2:
            st.plotly_chart(form_gauge(data["fatigue_score"], "Freshness Score (0–100)"), use_container_width=True)

        st.divider()

        # ── Form stats ────────────────────────────────────────────────
        st.subheader(f"Last {window} Matches")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Goals",          data["goals"])
        c2.metric("Assists",        data["assists"])
        c3.metric("xG",             f"{data['xg']:.2f}" if data.get("xg") else "—")
        c4.metric("xA",             f"{data['xa']:.2f}" if data.get("xa") else "—")
        c5.metric("Minutes",        data["minutes_played"])

        c6, c7, c8 = st.columns(3)
        c6.metric("G+A per 90",  f"{data['goal_contribution_per90']:.2f}" if data.get("goal_contribution_per90") else "—")
        c7.metric("xG per 90",   f"{data['xg_per90']:.2f}" if data.get("xg_per90") else "—")
        c8.metric("Prog. Actions",
                  f"{(data.get('progressive_carries') or 0) + (data.get('progressive_passes') or 0)}")

        st.divider()

        # ── Fatigue breakdown ─────────────────────────────────────────
        st.subheader("Fatigue Analysis")
        tier_emoji = {
            "fully_rested": "🟢", "light_fatigue": "🟡",
            "moderate_fatigue": "🟠", "high_fatigue": "🔴", "severe_fatigue": "🚨"
        }
        tier = data.get("fatigue_tier", "unknown")
        st.markdown(f"**Status:** {tier_emoji.get(tier, '❓')} {tier.replace('_', ' ').title()}")

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Fatigue Score",      f"{data['fatigue_score']:.1f}/100")
        f2.metric("Minutes (last 7d)",  data["minutes_last_7d"])
        f3.metric("Consecutive Starts", data["consecutive_starts"])
        f4.metric("Recovery Days",      data["recovery_days"])
