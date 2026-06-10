"""Football Oracle AI — Prediction History Page"""
from __future__ import annotations
import streamlit as st
import pandas as pd
from datetime import date, timedelta
from frontend.api_client import get_history


def render() -> None:
    st.title("📋 Prediction History")
    st.caption("All tracked predictions with actual outcomes and accuracy metrics.")

    # ── Filters ───────────────────────────────────────────────────────
    with st.expander("🔍 Filters", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            team_id = st.number_input("Filter by Team ID (0 = all)", min_value=0, value=0)
        with col2:
            from_date = st.date_input("From Date", value=date.today() - timedelta(days=90))
        with col3:
            to_date = st.date_input("To Date", value=date.today())

        page_size = st.select_slider("Results per page", [10, 20, 50, 100], value=20)

    if "hist_page" not in st.session_state:
        st.session_state.hist_page = 1

    with st.spinner("Loading predictions…"):
        data = get_history(
            team_id   = int(team_id) if team_id > 0 else None,
            from_date = str(from_date),
            to_date   = str(to_date),
            page      = st.session_state.hist_page,
            page_size = page_size,
        )

    if not data:
        return

    # ── Summary metrics ───────────────────────────────────────────────
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Predictions", f"{data['total']:,}")
    accuracy = data.get("accuracy_rate")
    c2.metric("Accuracy Rate", f"{accuracy*100:.1f}%" if accuracy else "N/A (no results yet)")
    c3.metric("This Page",  f"{len(data['predictions'])} predictions")

    st.divider()

    # ── Results table ─────────────────────────────────────────────────
    preds = data.get("predictions", [])
    if not preds:
        st.info("No predictions found for the selected filters.")
        return

    def outcome_emoji(correct: bool | None) -> str:
        if correct is None: return "⏳"
        return "✅" if correct else "❌"

    rows = []
    for p in preds:
        rows.append({
            "Date":         p["match_date"],
            "Home":         p["home_team"],
            "Away":         p["away_team"],
            "H Win%":       f"{p['home_win_prob']*100:.0f}%",
            "Draw%":        f"{p['draw_prob']*100:.0f}%",
            "A Win%":       f"{p['away_win_prob']*100:.0f}%",
            "Actual":       (p.get("actual_outcome") or "—").replace("_", " ").title(),
            "Result":       outcome_emoji(p.get("was_correct")),
            "Model":        p.get("model_version") or "—",
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # ── NL explanations expander ──────────────────────────────────────
    with st.expander("💬 Show AI Explanations"):
        for p in preds:
            if p.get("nl_explanation"):
                st.markdown(f"**{p['home_team']} vs {p['away_team']}** ({p['match_date']})")
                st.caption(p["nl_explanation"])
                st.divider()

    # ── Pagination ────────────────────────────────────────────────────
    total_pages = max(1, (data["total"] + page_size - 1) // page_size)
    st.divider()
    pcol1, pcol2, pcol3 = st.columns([1, 2, 1])
    with pcol1:
        if st.button("← Previous", disabled=st.session_state.hist_page <= 1):
            st.session_state.hist_page -= 1
            st.rerun()
    with pcol2:
        st.caption(f"Page {st.session_state.hist_page} of {total_pages}")
    with pcol3:
        if st.button("Next →", disabled=st.session_state.hist_page >= total_pages):
            st.session_state.hist_page += 1
            st.rerun()
