"""Football Oracle AI — Model Performance Page"""
from __future__ import annotations
import streamlit as st
import pandas as pd
from frontend.api_client import get_model_performance
from frontend.components import model_performance_gauge


def render() -> None:
    st.title("📈 Model Performance")
    st.caption("Live evaluation metrics for all trained models. Refreshes every 5 minutes.")

    with st.spinner("Loading model metrics…"):
        data = get_model_performance()

    if not data:
        return

    models = data.get("models", [])
    if not models:
        st.info("No model metrics found. Run the training pipeline to generate metrics.")
        return

    # ── Per-model sections ────────────────────────────────────────────
    for model in models:
        name    = model["model_name"].replace("_", " ").title()
        version = model.get("model_version", "unknown")
        n       = model.get("n_samples", 0)

        with st.container(border=True):
            st.subheader(f"🤖 {name}")
            st.caption(f"Version: `{version}` · Evaluated on {n:,} samples · {model.get('evaluated_at', '')[:10]}")

            auc   = model.get("roc_auc")
            brier = model.get("brier_score")
            acc   = model.get("accuracy")
            cal   = model.get("calibration_error")
            vs_elo = model.get("vs_elo_baseline")
            ll    = model.get("log_loss")

            # Gauges
            gauge_cols = st.columns(4)
            if auc is not None:
                with gauge_cols[0]:
                    st.plotly_chart(
                        model_performance_gauge(auc, "ROC AUC", max_val=1.0),
                        use_container_width=True,
                    )
            if acc is not None:
                with gauge_cols[1]:
                    st.plotly_chart(
                        model_performance_gauge(acc, "Accuracy", max_val=1.0),
                        use_container_width=True,
                    )
            if brier is not None:
                with gauge_cols[2]:
                    # Brier: lower is better — invert for gauge
                    st.plotly_chart(
                        model_performance_gauge(1.0 - brier, "1 − Brier Score", max_val=1.0),
                        use_container_width=True,
                    )
            if cal is not None:
                with gauge_cols[3]:
                    st.plotly_chart(
                        model_performance_gauge(1.0 - cal, "Calibration (1−ECE)", max_val=1.0),
                        use_container_width=True,
                    )

            # vs Elo baseline highlight
            if vs_elo is not None:
                if vs_elo > 0:
                    st.success(f"✅ Beats Elo baseline by **{vs_elo:+.4f}** log-loss improvement")
                elif vs_elo < 0:
                    st.warning(f"⚠️ Below Elo baseline by {vs_elo:.4f} log-loss — more data needed")
                else:
                    st.info("Model is at parity with Elo baseline")

            # Metrics table
            with st.expander("Full Metrics"):
                metrics_df = pd.DataFrame([{
                    "Metric": "ROC AUC",         "Value": f"{auc:.4f}" if auc else "—"},
                    {"Metric": "Brier Score",     "Value": f"{brier:.4f}" if brier else "—"},
                    {"Metric": "Log Loss",        "Value": f"{ll:.5f}" if ll else "—"},
                    {"Metric": "Accuracy",        "Value": f"{acc:.4f}" if acc else "—"},
                    {"Metric": "Calibration ECE", "Value": f"{cal:.4f}" if cal else "—"},
                    {"Metric": "vs Elo Baseline", "Value": f"{vs_elo:+.4f}" if vs_elo else "—"},
                ])
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.caption(f"Last updated: {data.get('updated_at', '')[:19]} UTC")
