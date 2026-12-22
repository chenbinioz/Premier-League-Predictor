import numpy as np
import pandas as pd
import streamlit as st
from src.dashboard import performance, score_hits, ROOT, read_json
from src.matchday_ui import season, heading, metrics

data = season()
heading("Model performance", "Completed, verified forecasts only. Lower log loss means better probability estimates.")
view = st.segmented_control("Dataset", ["Production", "Live trials", "Historical replay"], default="Production", required=True)
if view == "Production":
    verified = data.verified
    if verified.empty:
        st.info("No verified results yet.")
        st.stop()
    options = {"Blend":"predicted", "Neural":"ndc", "XGBoost":"xgb"}
    choice = st.selectbox("Outcome model", list(options))
    rows = performance(verified, options[choice])
    metrics([("Matches",len(rows)), ("Correct", int(rows.Correct.sum())),
             ("Accuracy",f"{rows.Correct.mean():.1%}"), ("Log loss", f"{rows.Loss.mean():.3f}")])
    hits = [score_hits(r.predicted_score, r.home_goals, r.away_goals) for r in verified.itertuples()]
    rows[["Exact", "Top 3"]] = pd.DataFrame(hits)
    rows["Predicted scores"] = verified.predicted_score.to_numpy()
    st.subheader("Neural scorelines", anchor=False)
    st.caption("The outcome selector changes win and draw predictions only. Scorelines use the saved neural picks.")
    metrics([(f"{key} · {rows[key].count()} matches",
              f"{rows[key].mean():.1%}" if rows[key].count() else "—") for key in ("Exact", "Top 3")])
    left, right = st.columns(2)
    with left:
        st.subheader("Rolling accuracy", anchor=False)
        window = min(20,len(rows))
        st.caption(f"Previous {window} games · percentage correct")
        st.line_chart(rows.Correct.rolling(window, min_periods=window).mean().mul(100).rename("Accuracy %"),
                      height=235, color="#8059E5")
    with right:
        st.subheader("Calibration", anchor=False)
        st.caption("Top pick confidence and observed win rate by probability band")
        bands = pd.cut(rows.Confidence, bins=np.linspace(.3, 1, 8), include_lowest=True)
        grouped = rows.groupby(bands, observed=True)[["Confidence","Correct"]].mean().mul(100)
        grouped.index = [f"{x.right*100-10:.0f}–{x.right*100:.0f}%" for x in grouped.index]
        st.bar_chart(grouped, stack=False, height=235, color=["#8059E5","#0CB486"])
    st.subheader("Forecast history", anchor=False)
    rows["Score"] = [f"{int(r.home_goals)}–{int(r.away_goals)}" for r in verified.itertuples()]
    rows["Outcome"] = rows.Correct.map({1:"Hit",0:"Miss"})
    st.dataframe(rows.iloc[::-1].drop(columns="Correct").round(3), hide_index=True)
    st.download_button("Download history", rows.to_csv(index=False), "forecast-history.csv", "text/csv")
    st.caption(f"{len(data.played)-len(verified)} completed games are excluded from prospective scoring.")
else:
    if view == "Live trials":
        board = data.board
        st.write("Trial coverage", board.get("coverage", {}))
        values = board.get("overall", {})
        if board.get("matched_to_production"):
            option = st.selectbox("Match production on identical fixtures", list(board["matched_to_production"]))
            values = board["matched_to_production"][option]
        st.caption("Only settled forecasts appear. The trial and production versions may have different lead times.")
    else:
        report = read_json(ROOT / "reports/advanced_summary.json")
        season_key = st.selectbox("Test season", ["All seasons", *report.get("folds", {})])
        values = report.get("independent", {}) if season_key == "All seasons" else report["folds"][season_key]["scores"]
        st.caption("Expanding training windows · 24-hour horizon. Historical market odds have no reliable timestamp.")
    if values:
        df = pd.DataFrame(values).T.reindex(columns=["n","accuracy","exact","top3","outcome_loss","score_loss","joint_objective"])
        st.dataframe(df.astype(float).round(4).rename(columns={"n":"Matches","accuracy":"Outcome","exact":"Exact",
                     "top3":"Top 3","outcome_loss":"Outcome loss","score_loss":"Score loss","joint_objective":"Joint loss"}))
    else:
        st.info("No scores available.")
