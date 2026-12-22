import pandas as pd
import streamlit as st

from src.dashboard import club_results, ROOT, BADGES
from src.matchday_ui import heading, season, metrics

data = season()
heading("Team analysis", "Compare form, chance creation and defence across the current league season.")
teams = sorted(data.teams)
a, b = st.columns(2)
club = a.selectbox("Club", teams)
rival = b.selectbox("Compare with", [t for t in teams if t != club])
n = st.segmented_control("Form window", [5, 10, 38], format_func=lambda x: "Season" if x == 38 else f"Last {x}",
                         default=10, required=True)
series = {}
for col, team in zip(st.columns(2, gap="medium"), (club, rival)):
    rows = club_results(data.played, team).tail(n)
    with col.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.image(str(ROOT / f"assets/badges/{BADGES[team]}.png"), width=44)
            st.subheader(team, anchor=False)
        st.caption(f"{data.teams[team]['current_elo']:.0f} Elo   ·   {len(rows)} matches   ·   {int(rows.Pts.sum())} points")
        if len(rows):
            st.markdown(" ".join(f":{dict(W='green',D='gray',L='red')[x]}-badge[{x}]" for x in rows.Result.tail(5)))
            st.bar_chart(rows.set_index("Opponent")[["GF", "GA"]].reset_index(), x="Opponent", y=["GF", "GA"],
                         stack=False, color=["#754AE3", "#08AE89"], height=190)
            series[team] = {"Goals scored": rows.GF.sum(), "Goals conceded": rows.GA.sum(),
                            "Shots per match": rows.Shots.mean(), "xG per match": rows.xG.mean(),
                            "xGA per match": rows.xGA.mean(), "Clean sheets": (rows.GA == 0).sum()}
if series:
    st.dataframe(pd.DataFrame(series).round(2), width="stretch")
    st.caption("xG averages use observed provider data from matches with coverage.")
st.subheader("Head to head", anchor=False)
@st.cache_data(ttl=3600)
def history():
    frame = pd.read_csv(ROOT / "data/processed/epl_model_features.csv")
    return frame.loc[frame.Season < "2026/27", ["Date","HomeTeam","AwayTeam","FTHG","FTAG"]]
recent = data.played[["match_date","home_team","away_team","home_goals","away_goals"]].copy()
recent.columns = history().columns
matches = pd.concat([history(), recent], ignore_index=True)
h2h = matches[matches.HomeTeam.isin([club, rival]) & matches.AwayTeam.isin([club, rival])]
st.dataframe(h2h.sort_values("Date", ascending=False).head(10).rename(columns={
    "HomeTeam":"Home","AwayTeam":"Away","FTHG":"Home goals","FTAG":"Away goals"}), hide_index=True)
