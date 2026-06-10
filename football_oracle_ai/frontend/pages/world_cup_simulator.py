"""Football Oracle AI — World Cup Simulator Page"""
from __future__ import annotations
import streamlit as st
import pandas as pd
from frontend.api_client import simulate_tournament
from frontend.components import tournament_bubble_chart, round_probability_bars


def render() -> None:
    st.title("🏆 World Cup Simulator")
    st.caption("Monte Carlo tournament simulation — 100,000+ iterations per run.")

    with st.expander("⚙️ Simulation Settings", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            tournament = st.text_input("Tournament", value="FIFA World Cup 2026")
        with col2:
            n_iter = st.select_slider(
                "Iterations",
                options=[10_000, 50_000, 100_000, 250_000, 500_000],
                value=100_000,
                format_func=lambda x: f"{x:,}",
            )
        with col3:
            use_seed = st.checkbox("Fix random seed (reproducible)", value=False)
            seed = st.number_input("Seed", value=42, disabled=not use_seed)

    if st.button("🚀 Run Simulation", type="primary", use_container_width=True):
        with st.spinner(f"Running {n_iter:,} simulations… this may take 10–30 seconds."):
            result = simulate_tournament(
                tournament   = tournament,
                n_iterations = n_iter,
                random_seed  = int(seed) if use_seed else None,
            )

        if not result:
            return

        st.success(
            f"✅ Simulation complete — {result['n_iterations']:,} iterations "
            f"in {result['elapsed_s']:.1f}s"
        )
        st.divider()

        team_results = result.get("team_results", [])
        if not team_results:
            st.warning("No team results returned.")
            return

        # ── Bubble chart ──────────────────────────────────────────────
        st.plotly_chart(
            tournament_bubble_chart(team_results, top_n=24),
            use_container_width=True,
        )

        st.divider()

        # ── Top 8 teams spotlight ─────────────────────────────────────
        st.subheader("🏅 Top Contenders")
        cols = st.columns(4)
        for i, team in enumerate(team_results[:8]):
            with cols[i % 4]:
                st.markdown(f"**{team['team_name']}** (Group {team['group']})")
                st.plotly_chart(
                    round_probability_bars(team),
                    use_container_width=True,
                )

        st.divider()

        # ── Full results table ────────────────────────────────────────
        st.subheader("📋 All Teams")
        df = pd.DataFrame([{
            "Team":         r["team_name"],
            "Group":        r["group"],
            "Elo":          f"{r.get('current_elo', 0):.0f}" if r.get("current_elo") else "—",
            "Group %":      f"{r['group_qual_pct']:.1f}%",
            "R16 %":        f"{r['r16_pct']:.1f}%",
            "QF %":         f"{r['qf_pct']:.1f}%",
            "SF %":         f"{r['sf_pct']:.1f}%",
            "Final %":      f"{r['final_pct']:.1f}%",
            "Champion %":   f"{r['champion_pct']:.1f}%",
        } for r in team_results])

        st.dataframe(df, use_container_width=True, hide_index=True, height=400)

        if result.get("simulation_id"):
            st.caption(f"Simulation ID: `{result['simulation_id']}` — saved to database")
