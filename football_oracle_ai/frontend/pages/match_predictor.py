"""Football Oracle AI — Match Predictor Page"""
from __future__ import annotations
import streamlit as st
from datetime import date
from frontend.api_client import get_all_teams, predict_match
from frontend.components import probability_bar, shap_waterfall


def render() -> None:
    st.title("⚽ Match Predictor")
    st.caption("Select two international teams and get a full AI-powered match prediction.")

    teams = get_all_teams()
    if not teams:
        st.warning("No teams loaded. Ensure the ingestion pipeline has been run.")
        return

    team_options = {t["name"]: t["team_id"] for t in sorted(teams, key=lambda x: x["name"])}
    team_names   = list(team_options.keys())

    # ── Inputs ────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        home_name = st.selectbox("🏠 Home Team", team_names, index=0)
    with col2:
        away_default = min(1, len(team_names) - 1)
        away_name = st.selectbox("✈️ Away Team", team_names, index=away_default)
    with col3:
        neutral = st.checkbox("Neutral Venue", value=False)

    match_date = st.date_input("Match Date", value=date.today())

    if home_name == away_name:
        st.warning("Home and away team must be different.")
        return

    # ── Predict ───────────────────────────────────────────────────────
    if st.button("🔮 Predict", type="primary", use_container_width=True):
        with st.spinner("Running prediction…"):
            result = predict_match(
                home_team_id  = team_options[home_name],
                away_team_id  = team_options[away_name],
                match_date    = str(match_date),
                neutral_venue = neutral,
            )

        if not result:
            return

        st.divider()

        # ── Probability bar ────────────────────────────────────────────
        hw = result["home_win_prob"]
        dp = result["draw_prob"]
        aw = result["away_win_prob"]

        st.subheader(f"{home_name}  vs  {away_name}")
        st.plotly_chart(
            probability_bar(hw, dp, aw, home_name, away_name),
            use_container_width=True,
        )

        # ── Metric row ─────────────────────────────────────────────────
        c1, c2, c3 = st.columns(3)
        c1.metric(f"🏠 {home_name} Win", f"{hw*100:.1f}%")
        c2.metric("🤝 Draw",             f"{dp*100:.1f}%")
        c3.metric(f"✈️ {away_name} Win", f"{aw*100:.1f}%")

        st.divider()

        # ── Natural language explanation ───────────────────────────────
        st.subheader("🧠 AI Explanation")
        st.info(result.get("nl_explanation", "No explanation available."))

        # ── SHAP factors ───────────────────────────────────────────────
        pos = result.get("key_positive_factors", [])
        neg = result.get("key_negative_factors", [])

        if pos or neg:
            st.subheader("📊 Key Factors")
            col_pos, col_neg = st.columns(2)

            with col_pos:
                st.markdown(f"**✅ Supporting {home_name}**")
                for f in pos[:5]:
                    feat  = f["feature"].replace("_", " ").title()
                    val   = f["shap_value"]
                    st.markdown(f"- {feat}: `+{val:.3f}`")

            with col_neg:
                st.markdown(f"**⚠️ Risk Factors**")
                for f in neg[:5]:
                    feat  = f["feature"].replace("_", " ").title()
                    val   = abs(f["shap_value"])
                    st.markdown(f"- {feat}: `-{val:.3f}`")

            st.plotly_chart(
                shap_waterfall(pos, neg, title="SHAP Factor Analysis"),
                use_container_width=True,
            )

        # ── Meta ───────────────────────────────────────────────────────
        with st.expander("Model Details"):
            st.caption(f"Model version: `{result.get('model_version', 'unknown')}`")
            st.caption(f"Predicted at: `{result.get('predicted_at', '')}`")
            if result.get("prediction_id"):
                st.caption(f"Prediction ID: `{result['prediction_id']}`")
