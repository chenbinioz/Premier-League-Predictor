import json
import pandas as pd
import streamlit as st

from src.dashboard import locked_probs, match_prediction
from src.evaluation import eligible
from src.matchday_ui import heading, heatmap, match_art, match_select, models, score_panel, season, simulate

data = season()
heading("Match predictions", "Choose a gameweek to inspect a fixture, its forecast and the most likely scores.")
row = match_select(data)
home, away = row.home_team, row.away_team
saved = eligible(row)
left, right = st.columns([1.65, 1], gap="medium")
probabilities = {}
grid = None
if saved:
    from models.neural_dixon_coles import predict_scoreline_grid
    grid = predict_scoreline_grid(row.ndc_lambda, row.ndc_mu, row.ndc_rho, max_goals=12)
    probabilities = {label: locked_probs(row, k) for label, k in
                     [("Blend", "predicted"), ("Neural", "ndc"), ("XGBoost", "xgb")]}
    label = f"Production lock · {pd.Timestamp(row.locked_at):%d %b %Y, %H:%M %Z}"
elif row.status == "pending" and row.schedule_status != "postponed" and row.when > pd.Timestamp.now(tz="UTC"):
    grid, probabilities = match_prediction(home, away, data.teams, models(), row.match_date)
    label = "Current simulation · No verified lock"
else:
    label = "No eligible pre-match forecast. See the classic tracker for archived records."
with left:
    match_art(row, probabilities.get("Blend"))
    st.caption(label)
trials = data.trials(row)
with right:
    st.subheader("Win probabilities", anchor=False)
    for stage, entry in trials.items():
        for model, prediction in entry["predictions"].items():
            p = prediction["probabilities"]
            probabilities[f"{stage} · {model}"] = [p[k] for k in ("home", "draw", "away")]
    if probabilities:
        view = pd.DataFrame.from_dict(probabilities, orient="index", columns=["Home", "Draw", "Away"])
        st.dataframe(view.map(lambda x: f"{x:.1%}"), width="stretch", height=min(320, 38+35*len(view)))
        st.caption("Blend combines neural and XGBoost forecasts. Additional rows are experimental.")
    else:
        st.caption(label)
if grid is not None:
    choices = {"Neural scorelines": grid}
    for stage, entry in trials.items():
        from scripts.trial_models import distributions
        for model, matrix in distributions(data.ledger, entry).items():
            choices[f"{stage} · {model}"] = matrix
    st.divider()
    which = st.selectbox("Score distribution", list(choices))
    selected = choices[which]
    if which == "Neural scorelines":
        st.caption("The production scorelines use the neural model. The headline outcome uses the blend.")
    a, b = st.columns([1.45, 1], gap="large")
    with a:
        heatmap(selected)
    with b:
        score_panel(selected)
    if saved:
        features = json.loads(row.feature_values)
        with st.expander("What went into the forecast?"):
            diff = features["Home_Elo"] - features["Away_Elo"]
            st.write(f"{home if diff >= 0 else away} had a {abs(diff):.0f}-point Elo advantage at the lock. "
                     f"The neural model expected {row.ndc_lambda:.2f} home goals and {row.ndc_mu:.2f} away goals.")
            st.caption("Pre-match inputs describe the matchup. They do not measure individual causal effects.")
            st.dataframe(pd.DataFrame(features.items(), columns=["Input", "Value"]), hide_index=True)
    simulate(selected, home, away)
if row.status == "completed":
    st.subheader("Full-time statistics", anchor=False)
    st.dataframe(pd.DataFrame([{"Measure": k.replace("_", " ").upper(), home: row["home_"+k], away: row["away_"+k]}
                              for k in ("goals", "xg", "shots", "shots_on_target", "corners", "fouls")]), hide_index=True)
