import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import grid_summary, match_prediction, result_grid
from src.matchday_ui import heading, heatmap, score_panel, simulate, season, models, metrics

data = season()
heading("Model laboratory", "Try any pairing with current team ratings. Experiments never change saved predictions.")
a, b = st.columns(2)
teams = sorted(data.teams)
home = a.selectbox("Home club", teams)
away = b.selectbox("Away club", [t for t in teams if t != home])
date = st.date_input("Hypothetical match date", value="today")
try:
    grid, probs = match_prediction(home, away, data.teams, models(), date.isoformat())
except ValueError as exc:
    st.info(f"Choose a date after the latest completed match for both clubs. {exc}")
    st.stop()
weight = st.slider("Neural weight (%)", 0, 100, 55, 5) / 100
probs["Custom"] = weight*np.asarray(probs["Neural"]) + (1-weight)*np.asarray(probs["XGBoost"])
st.bar_chart(pd.DataFrame(probs, index=[home, "Draw", away])*100, stack=False, height=250, y_label="Probability %")
choice = st.segmented_control("Outcome probabilities", list(probs), default="Custom", required=True)
adjusted = result_grid(grid, probs[choice])
s = grid_summary(adjusted)
metrics([(team, f"{s[k]:.1%}") for team, k in [(home,"Home"),("Draw","Draw"),(away,"Away")]])
a,b = st.columns([1.5,1], gap="large")
with a:
    heatmap(adjusted)
with b:
    score_panel(adjusted)
st.caption("Within each outcome the scoreline mix follows the neural model. The slider only affects Custom.")
simulate(adjusted, home, away)
