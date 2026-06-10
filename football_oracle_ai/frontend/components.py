"""
Football Oracle AI — Shared UI Components
Module 6: Streamlit Frontend

Reusable Plotly chart builders and Streamlit widget helpers.
All pages import from here — no Plotly code in page files.
"""

from __future__ import annotations

from typing import Any, Optional

import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Colour palette (consistent across all charts)
# ---------------------------------------------------------------------------

COLOURS = {
    "home":      "#3B82F6",   # blue
    "away":      "#EF4444",   # red
    "draw":      "#6B7280",   # grey
    "positive":  "#10B981",   # green
    "negative":  "#F59E0B",   # amber
    "neutral":   "#8B5CF6",   # purple
    "background":"#0F172A",   # dark navy
    "card":      "#1E293B",   # slate
    "text":      "#F1F5F9",
}

PLOTLY_TEMPLATE = "plotly_dark"


# ---------------------------------------------------------------------------
# Page config (called once from app.py)
# ---------------------------------------------------------------------------

def set_page_config() -> None:
    st.set_page_config(
        page_title      = "Football Oracle AI",
        page_icon       = "⚽",
        layout          = "wide",
        initial_sidebar_state = "expanded",
    )


# ---------------------------------------------------------------------------
# Metric cards
# ---------------------------------------------------------------------------

def metric_card(label: str, value: str, delta: str | None = None, colour: str = "#3B82F6") -> None:
    """Render a styled metric card using st.metric."""
    st.metric(label=label, value=value, delta=delta)


def probability_bar(home_prob: float, draw_prob: float, away_prob: float,
                    home_name: str, away_name: str) -> go.Figure:
    """Horizontal stacked bar showing Win/Draw/Win probabilities."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=[home_prob * 100],
        y=[""],
        orientation="h",
        name=home_name,
        marker_color=COLOURS["home"],
        text=f"{home_name}<br>{home_prob*100:.1f}%",
        textposition="inside",
        insidetextanchor="middle",
        hovertemplate=f"{home_name} win: {home_prob*100:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=[draw_prob * 100],
        y=[""],
        orientation="h",
        name="Draw",
        marker_color=COLOURS["draw"],
        text=f"Draw<br>{draw_prob*100:.1f}%",
        textposition="inside",
        insidetextanchor="middle",
        hovertemplate=f"Draw: {draw_prob*100:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=[away_prob * 100],
        y=[""],
        orientation="h",
        name=away_name,
        marker_color=COLOURS["away"],
        text=f"{away_name}<br>{away_prob*100:.1f}%",
        textposition="inside",
        insidetextanchor="middle",
        hovertemplate=f"{away_name} win: {away_prob*100:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        barmode      = "stack",
        template     = PLOTLY_TEMPLATE,
        height       = 90,
        showlegend   = False,
        margin       = dict(l=0, r=0, t=0, b=0),
        xaxis        = dict(showticklabels=False, showgrid=False, range=[0, 100]),
        yaxis        = dict(showticklabels=False),
        paper_bgcolor= "rgba(0,0,0,0)",
        plot_bgcolor = "rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# SHAP waterfall chart
# ---------------------------------------------------------------------------

def shap_waterfall(
    positive_factors: list[dict],
    negative_factors: list[dict],
    title: str = "Key Prediction Factors",
) -> go.Figure:
    """Horizontal bar chart of SHAP positive/negative factors."""
    all_factors = positive_factors + negative_factors
    if not all_factors:
        fig = go.Figure()
        fig.update_layout(template=PLOTLY_TEMPLATE, height=200)
        return fig

    labels = [f["feature"].replace("_", " ").title() for f in all_factors]
    values = [f["shap_value"] for f in all_factors]
    colours = [COLOURS["positive"] if v > 0 else COLOURS["negative"] for v in values]

    # Sort by absolute value
    paired = sorted(zip(values, labels, colours), key=lambda x: abs(x[0]))
    values, labels, colours = zip(*paired)

    fig = go.Figure(go.Bar(
        x          = values,
        y          = labels,
        orientation= "h",
        marker_color= colours,
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title    = title,
        template = PLOTLY_TEMPLATE,
        height   = max(200, len(labels) * 35 + 60),
        margin   = dict(l=10, r=10, t=50, b=10),
        xaxis    = dict(title="SHAP Value", zeroline=True, zerolinecolor="white"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Elo history line chart
# ---------------------------------------------------------------------------

def elo_history_chart(elo_history: list[dict], team_name: str) -> go.Figure:
    if not elo_history:
        return go.Figure()

    dates  = [h["date"] for h in reversed(elo_history)]
    elos   = [h["elo"]  for h in reversed(elo_history)]
    results= [h.get("result", "") for h in reversed(elo_history)]

    colours_map = {"W": COLOURS["positive"], "D": COLOURS["draw"], "L": COLOURS["negative"]}
    marker_colours = [colours_map.get(r, COLOURS["neutral"]) for r in results]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x    = dates,
        y    = elos,
        mode = "lines+markers",
        line = dict(color=COLOURS["home"], width=2),
        marker=dict(color=marker_colours, size=10, line=dict(width=1, color="white")),
        hovertemplate="Date: %{x}<br>Elo: %{y:.0f}<extra></extra>",
        name = "Elo Rating",
    ))
    fig.update_layout(
        title    = f"{team_name} — Elo History",
        template = PLOTLY_TEMPLATE,
        height   = 300,
        xaxis    = dict(title="Date"),
        yaxis    = dict(title="Elo Rating"),
        margin   = dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Shot map (pitch)
# ---------------------------------------------------------------------------

def shot_map(shots: list[dict], team_name: str) -> go.Figure:
    """StatsBomb coordinate system: 0-120 x, 0-80 y. Goal at x=120, y=36-44."""
    if not shots:
        return go.Figure()

    goals    = [s for s in shots if s.get("is_goal")]
    non_goals= [s for s in shots if not s.get("is_goal")]

    fig = go.Figure()

    # Pitch outline (half pitch — attacking direction right)
    pitch_shapes = [
        # Pitch boundary
        dict(type="rect", x0=60, y0=0, x1=120, y1=80,
             line=dict(color="white", width=2), fillcolor="rgba(34,139,34,0.3)"),
        # Penalty area
        dict(type="rect", x0=102, y0=18, x1=120, y1=62,
             line=dict(color="white", width=1.5), fillcolor="rgba(0,0,0,0)"),
        # Six-yard box
        dict(type="rect", x0=114, y0=30, x1=120, y1=50,
             line=dict(color="white", width=1), fillcolor="rgba(0,0,0,0)"),
        # Goal
        dict(type="rect", x0=120, y0=36, x1=122, y1=44,
             line=dict(color="white", width=2), fillcolor="rgba(255,255,255,0.2)"),
    ]

    def add_shots(shot_list: list, colour: str, symbol: str, label: str) -> None:
        xs = [s.get("location_x") for s in shot_list if s.get("location_x")]
        ys = [s.get("location_y") for s in shot_list if s.get("location_y")]
        xgs= [f"xG: {s.get('xg_value', 0):.3f}" if s.get('xg_value') else "xG: —" for s in shot_list if s.get("location_x")]
        mins=[f"Min {s.get('minute', '?')}" for s in shot_list if s.get("location_x")]

        if xs:
            fig.add_trace(go.Scatter(
                x    = xs, y = ys,
                mode = "markers",
                marker=dict(color=colour, size=12, symbol=symbol,
                            line=dict(color="white", width=1)),
                name = label,
                hovertemplate= "<b>" + label + "</b><br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
                customdata   = list(zip(xgs, mins)),
            ))

    add_shots(goals,     COLOURS["positive"], "star",   "Goal")
    add_shots(non_goals, COLOURS["negative"], "circle", "Shot")

    fig.update_layout(
        title    = f"{team_name} — Shot Map",
        template = PLOTLY_TEMPLATE,
        height   = 420,
        shapes   = pitch_shapes,
        xaxis    = dict(range=[58, 124], showgrid=False, showticklabels=False, zeroline=False),
        yaxis    = dict(range=[-2, 82],  showgrid=False, showticklabels=False, zeroline=False,
                        scaleanchor="x", scaleratio=1),
        margin   = dict(l=0, r=0, t=50, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(34,139,34,0.15)",
    )
    return fig


# ---------------------------------------------------------------------------
# Tournament probability table + chart
# ---------------------------------------------------------------------------

def tournament_bubble_chart(team_results: list[dict], top_n: int = 20) -> go.Figure:
    """Scatter chart: x=champion%, y=final%, size=sf%, coloured by group."""
    if not team_results:
        return go.Figure()

    top = team_results[:top_n]
    fig = px.scatter(
        top,
        x         = "champion_pct",
        y         = "final_pct",
        size      = "sf_pct",
        color     = "group",
        hover_name= "team_name",
        hover_data= {"r16_pct": True, "qf_pct": True, "champion_pct": ":.1f",
                     "final_pct": ":.1f", "group": False},
        text      = "team_name",
        template  = PLOTLY_TEMPLATE,
        title     = "Tournament Simulation — Top Contenders",
    )
    fig.update_traces(textposition="top center", textfont_size=10)
    fig.update_layout(
        height = 500,
        xaxis  = dict(title="Champion Probability (%)"),
        yaxis  = dict(title="Final Probability (%)"),
        margin = dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
    )
    return fig


def round_probability_bars(team_result: dict) -> go.Figure:
    """Horizontal bar chart of round probabilities for one team."""
    rounds = ["Group Stage", "Round of 16", "Quarter Final", "Semi Final", "Final", "Champion"]
    values = [
        team_result.get("group_qual_pct", 0),
        team_result.get("r16_pct", 0),
        team_result.get("qf_pct", 0),
        team_result.get("sf_pct", 0),
        team_result.get("final_pct", 0),
        team_result.get("champion_pct", 0),
    ]
    colours = [
        "#6B7280", "#3B82F6", "#8B5CF6",
        "#F59E0B", "#EF4444", "#10B981",
    ]

    fig = go.Figure(go.Bar(
        x             = values,
        y             = rounds,
        orientation   = "h",
        marker_color  = colours,
        text          = [f"{v:.1f}%" for v in values],
        textposition  = "outside",
        hovertemplate = "%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        template = PLOTLY_TEMPLATE,
        height   = 300,
        xaxis    = dict(range=[0, 105], title="Probability (%)"),
        yaxis    = dict(autorange="reversed"),
        margin   = dict(l=10, r=60, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Model performance radar
# ---------------------------------------------------------------------------

def model_performance_gauge(value: float, label: str, max_val: float = 1.0) -> go.Figure:
    pct = value / max_val
    colour = COLOURS["positive"] if pct > 0.75 else COLOURS["negative"] if pct < 0.5 else COLOURS["neutral"]

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = round(value, 4),
        title = dict(text=label, font=dict(size=14)),
        gauge = dict(
            axis      = dict(range=[0, max_val], tickformat=".2f"),
            bar       = dict(color=colour),
            bgcolor   = "rgba(255,255,255,0.05)",
            bordercolor="rgba(255,255,255,0.2)",
        ),
        number= dict(font=dict(size=24)),
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
    )
    return fig


# ---------------------------------------------------------------------------
# Form score gauge (0-100)
# ---------------------------------------------------------------------------

def form_gauge(score: float, label: str) -> go.Figure:
    colour = (
        COLOURS["positive"] if score >= 65
        else COLOURS["negative"] if score < 40
        else COLOURS["neutral"]
    )
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = score,
        title = dict(text=label, font=dict(size=13)),
        gauge = dict(
            axis = dict(range=[0, 100]),
            bar  = dict(color=colour),
            steps=[
                dict(range=[0, 40],  color="rgba(239,68,68,0.15)"),
                dict(range=[40, 65], color="rgba(139,92,246,0.15)"),
                dict(range=[65, 100],color="rgba(16,185,129,0.15)"),
            ],
            threshold=dict(line=dict(color="white", width=2), thickness=0.75, value=50),
        ),
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar navigation helper
# ---------------------------------------------------------------------------

PAGES = {
    "🏠 Home":              "home",
    "⚽ Match Predictor":   "match_predictor",
    "🌍 Team Analytics":    "team_analytics",
    "👤 Player Analytics":  "player_analytics",
    "📊 xG Dashboard":      "xg_dashboard",
    "🏆 World Cup Simulator":"world_cup_simulator",
    "📋 Prediction History":"prediction_history",
    "📈 Model Performance": "model_performance",
}
