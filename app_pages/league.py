import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import standings, remaining_grids, simulate_table, ROOT
from src.matchday_ui import data_version, models, season, stamp, heading, metrics

data = season()
heading("League predictions", "Season simulator   /   2026–27")
table = standings(data.played, data.teams)
mode = st.segmented_control("Table", ["Projected", "Current"], required=True, default="Projected")
if mode == "Current":
    table.index += 1
    st.dataframe(table, width="stretch", height=755)
    st.caption("Calculated from completed matches using points, goal difference and goals scored.")
    st.stop()
@st.cache_data(ttl=120, max_entries=3)
def simulate(version, n, seed, _data):
    pairs, grids = remaining_grids(_data, models())
    return simulate_table(standings(_data.played, _data.teams), pairs, grids, n, seed)
a, b = st.columns([3, 1], vertical_alignment="bottom")
n = a.select_slider("Seasons to simulate", options=[500, 1000, 5000, 10000], value=5000)
if b.button("Resimulate", type="primary", icon=":material/refresh:", width="stretch"):
    st.session_state.league_seed = st.session_state.get("league_seed", 42) + 1
try:
    projections, ranks = simulate((data_version(),stamp(ROOT / "models/bin/manifest.json")), n,
                                  st.session_state.get("league_seed",42), data)
except ValueError as exc:
    st.warning(f"Reconcile the fixture schedule before simulating. {exc}")
    st.stop()
favourite = projections.loc[projections["Title %"].idxmax()]
metrics([("Title favourite", favourite.Club), ("Chance of winning", f'{favourite["Title %"]:.1f}%'),
         ("Remaining fixtures", len(data.games)-len(data.played))])
pct = {k: st.column_config.ProgressColumn(k, min_value=0, max_value=100, format="%.1f%%")
       for k in ["Title %","Top 4 %","Relegation %"]}
projections.index += 1
st.dataframe(projections.round(2), column_config=pct, height=465, width="stretch")
team = st.selectbox("Finishing position distribution", projections.Club)
freq = np.bincount(ranks[:,table.Club.tolist().index(team)], minlength=len(table)+1)[1:]
st.bar_chart(pd.Series(freq*100/n, index=range(1,len(table)+1), name="Chance %"),
             x_label="Position", height=235, color="#7956E8")
st.caption("Played results stay fixed. Future scores combine neural scorelines and the approved outcome blend. "
           "Team strength stays fixed while rest follows the schedule. Ties after goal difference and goals scored "
           "are broken randomly. The top four is a finishing position, not a guarantee of qualification.")
st.download_button("Download projection", projections.to_csv(), "league-projection.csv", "text/csv")
