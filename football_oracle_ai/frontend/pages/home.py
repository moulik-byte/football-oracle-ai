"""Football Oracle AI — Home Page"""
import streamlit as st
from frontend.api_client import get_model_performance, get_history


def render() -> None:
    st.title("⚽ Football Oracle AI")
    st.markdown(
        "**The most advanced publicly reproducible football intelligence platform.** "
        "Predict FIFA World Cup matches using Elo ratings, squad strength, player form, "
        "fatigue analytics, and expected goals — all explained with SHAP."
    )
    st.divider()

    # Quick stats row
    col1, col2, col3, col4 = st.columns(4)

    history = get_history(page_size=100)
    perf    = get_model_performance()

    total_preds = history["total"] if history else 0
    accuracy    = history.get("accuracy_rate") if history else None
    auc         = None
    vs_elo      = None

    if perf:
        for m in perf.get("models", []):
            if m["model_name"] == "match_prediction":
                auc    = m.get("roc_auc")
                vs_elo = m.get("vs_elo_baseline")

    with col1:
        st.metric("Total Predictions", f"{total_preds:,}")
    with col2:
        st.metric("Prediction Accuracy", f"{accuracy*100:.1f}%" if accuracy else "—")
    with col3:
        st.metric("Match Model AUC", f"{auc:.4f}" if auc else "—")
    with col4:
        delta_str = f"{vs_elo:+.4f} vs Elo" if vs_elo else None
        st.metric("vs Elo Baseline", f"{vs_elo:+.4f}" if vs_elo else "—", delta=delta_str)

    st.divider()

    # Feature cards
    st.subheader("Platform Capabilities")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        **⚽ Match Prediction**
        Win / Draw / Loss probabilities powered by a LightGBM + CatBoost + XGBoost
        stacking ensemble, with full SHAP explainability and natural language reasoning.
        """)
        st.markdown("""
        **📊 Expected Goals (xG)**
        Shot-level xG model trained on StatsBomb open data. Visualise shot maps,
        team xG totals, and shot quality distributions per match.
        """)

    with c2:
        st.markdown("""
        **🌍 Team Analytics**
        Derived FIFA-style Elo ratings (full historical backfill), rolling form scores,
        xG trends, possession averages, and squad strength indices.
        """)
        st.markdown("""
        **👤 Player Analytics**
        Player Form Index (0–100) from goals, assists, xG, xA, progressive actions.
        Fatigue scoring from minutes load, consecutive starts, and recovery days.
        """)

    with c3:
        st.markdown("""
        **🏆 World Cup Simulator**
        Monte Carlo tournament simulation (100,000+ iterations). Group stage,
        knockout bracket, and full round-by-round probabilities per team.
        """)
        st.markdown("""
        **📈 Explainable AI**
        Every prediction comes with SHAP factor analysis identifying the top
        positive and negative drivers, plus a plain-English natural language summary.
        """)

    st.divider()
    st.caption(
        "Data sources: StatsBomb Open Data · FBref · Historical International Results · "
        "Derived International Elo · All predictions tracked for public accountability."
    )
