from src.evaluation import eligible
import streamlit as st

from src.dashboard import locked_probs, performance, standings
from src.matchday_ui import heading, kickoff, match_art, metrics, season

data = season()
upcoming = data.upcoming
verified = data.verified
heading("Matchday overview", "Premier League   /   2026–27     ·     All kickoffs in London time")
left, right = st.columns([1.8, 1], gap="large")
with left:
    if len(upcoming):
        featured = upcoming.head(10)
        names = {r.match_id: f"{r.home_team}  v  {r.away_team}" for r in featured.itertuples()}
        pick = st.selectbox("Upcoming match", list(names), format_func=names.get, label_visibility="collapsed")
        row = featured[featured.match_id == pick].iloc[0]
        probs = locked_probs(row) if eligible(row) else None
        match_art(row, probs)
        if probs is not None:
            st.caption(f"Locked forecast   ·   Neural scorelines    {row.predicted_score}")
        if st.button("Explore match", icon=":material/arrow_forward:", type="primary"):
            st.switch_page("app_pages/matches.py", query_params={"fixture": str(pick)})
    else:
        st.info("No scheduled kickoffs ahead.")
with right:
    st.subheader("Top of the table", anchor=False)
    table = standings(data.played, data.teams)
    st.dataframe(table[["Club", "P", "GD", "Pts"]].head(6), hide_index=True, width="stretch")
    st.page_link("app_pages/league.py", label="See projected standings", icon=":material/leaderboard:")
if len(verified):
    results = performance(verified, "predicted")
    metrics([("Matches played", f"{len(data.played)} / {len(data.games)}"),
             ("Verified forecasts", len(results)), ("Outcome accuracy", f"{results.Correct.mean():.1%}"),
             ("Outcome log loss", f"{results.Loss.mean():.3f}")])
a, b = st.columns(2, gap="large")
for col, title, rows in ((a, "Coming up", upcoming.head(5)), (b, "Latest results", data.played.tail(5).iloc[::-1])):
    with col:
        st.subheader(title, anchor=False)
        for r in rows.itertuples():
            score = f"{int(r.home_goals)} – {int(r.away_goals)}" if r.status == "completed" else "v"
            st.page_link("app_pages/matches.py", label=f"{r.home_team}  {score}  {r.away_team}　·　{kickoff(r)}",
                         icon=":material/chevron_right:", query_params={"fixture": str(r.match_id)})
