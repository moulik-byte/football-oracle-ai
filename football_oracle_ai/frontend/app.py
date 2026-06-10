"""
Football Oracle AI — Streamlit App Entry Point
Module 6: Streamlit Frontend

Run:
    streamlit run frontend/app.py

Multi-page navigation via st.navigation (Streamlit ≥ 1.36).
Each page is a separate file under frontend/pages/.
"""

import streamlit as st
from frontend.components import set_page_config, PAGES

set_page_config()

# ---------------------------------------------------------------------------
# Sidebar — branding + navigation
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 1rem 0;'>
            <div style='font-size:3rem;'>⚽</div>
            <h2 style='margin:0; color:#3B82F6;'>Football Oracle</h2>
            <p style='margin:0; color:#94A3B8; font-size:0.85rem;'>AI-Powered Football Intelligence</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        label_visibility="collapsed",
    )
    st.divider()

    # API health indicator
    from frontend.api_client import get_health
    health = get_health()
    if health and health.get("status") == "ok":
        st.success(f"✅ API v{health.get('version', '?')} online")
    else:
        st.error("❌ API offline")

    st.caption("Football Oracle AI · Open Source")

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------

page_key = PAGES[page]

if page_key == "home":
    from frontend.pages.home import render
elif page_key == "match_predictor":
    from frontend.pages.match_predictor import render
elif page_key == "team_analytics":
    from frontend.pages.team_analytics import render
elif page_key == "player_analytics":
    from frontend.pages.player_analytics import render
elif page_key == "xg_dashboard":
    from frontend.pages.xg_dashboard import render
elif page_key == "world_cup_simulator":
    from frontend.pages.world_cup_simulator import render
elif page_key == "prediction_history":
    from frontend.pages.prediction_history import render
elif page_key == "model_performance":
    from frontend.pages.model_performance import render
else:
    st.error(f"Unknown page: {page_key}")
    st.stop()

render()
