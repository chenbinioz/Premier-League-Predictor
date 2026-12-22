import pandas as pd
import streamlit as st

from src.dashboard import lineup_grid, formation, read_json, ROOT, grid_summary
from src.matchday_ui import heading, pitch, season, simulate

data = season()
heading("Player analysis", "Player ratings, availability and starting eleven simulations")
players = data.ratings.get("players") or {}
clubs = players.get("clubs", {})
if not clubs:
    st.info("Run the daily player trial to collect ratings.")
    st.stop()
st.caption(f"Ratings observed {players['observed_at'][:16].replace('T',' ')} UTC")
view = st.segmented_control("View", ["Lineup builder","Player ratings","Availability"], required=True, default="Lineup builder")
if view == "Player ratings":
    club = st.selectbox("Club", sorted(clubs))
    frame = pd.DataFrame(clubs[club]).T
    position = st.pills("Position", ["GK","DEF","MID","FWD"], selection_mode="multi")
    if position:
        frame = frame[frame.pos.isin(position)]
    for k in ["strength","selection","load7","load28","attack","defence","keeper"]:
        frame[k] = frame[k].astype(float)
    frame = frame.sort_values("strength", ascending=False)
    st.dataframe(frame[["name","pos","strength","attack","defence","keeper","load7","load28"]].round(3)
                 .rename(columns={"name":"Player","pos":"Role","load7":"7d min","load28":"28d min"}),
                 hide_index=True, width="stretch")
    st.caption("Strength combines attack, defence and goalkeeping relative to position priors. "
               "Load covers Premier League minutes only.")
    st.bar_chart(frame.set_index("name").strength.head(12), horizontal=True, color="#8059e5", sort=False)
    st.stop()
if view == "Availability":
    if all("chance" in p for squad in clubs.values() for p in squad.values()):
        source = [(club, p) for club, squad in clubs.items() for p in squad.values() if p["chance"] < 1]
        st.caption("FPL availability at the ratings snapshot. Missing chances use status-based estimates.")
    else:
        paths = sorted((ROOT / "reports").glob("player_preview_*.json"))
        if not paths:
            st.info("No archived availability report.")
            st.stop()
        snapshot = read_json(paths[-1])
        st.info(f"Archived FPL snapshot · {snapshot['cutoff'][:16].replace('T',' ')} UTC. Only covered clubs and players appear.")
        source = [(club, p) for r in snapshot["forecasts"].values()
                  for club, squad in r["teams"].items() for p in squad["absences"]]
    status = {"i":"Injured","s":"Suspended","d":"Doubtful","u":"Unavailable","n":"Not available","a":"Available"}
    absences = [{"Club":club, "Player":p["name"], "Status":status.get(p["status"],p["status"]),
                 "Chance of playing":f'{p["chance"]:.0%}'} for club, p in source]
    if absences:
        st.dataframe(pd.DataFrame(absences).drop_duplicates().sort_values("Club"), hide_index=True)
    else:
        st.caption("No absences reported in this snapshot.")
    st.stop()
available = {}
for r in data.upcoming.itertuples():
    for stage, record in data.trials(r).items():
        if record.get("lineup"):
            available[f"{r.home_team} v {r.away_team} · {stage}"] = record
if not available:
    st.info("No upcoming fixtures have saved player projections yet.")
    st.stop()
choice = st.selectbox("Starting point", list(available))
record = available[choice]
home, away = record["home"], record["away"]
chosen = {}
revision = st.session_state.get("lineup_revision", 0)
for team, col, colour in zip((home, away), st.columns(2), ("#bca7ff","#67f7c6")):
    with col:
        st.subheader(team, anchor=False)
        roster = clubs.get(team, {})
        default = [str(k) for k in record["lineup"][team]]
        if not set(default) <= roster.keys():
            st.warning("A player has left the available ratings snapshot.")
            st.stop()
        ids = st.multiselect("Starting eleven", list(roster), default=default, max_selections=11,
                             format_func=lambda i: f"{roster[i]['name']} · {roster[i]['pos']}",
                             key=f"{choice}-{team}-{revision}")
        chosen[team] = ids
        try:
            shape = formation(roster, ids)
            pitch(roster, ids, colour, f"{team}    /    {shape}")
        except ValueError as exc:
            st.warning(str(exc))
if st.button("Reset both lineups", icon=":material/restart_alt:"):
    st.session_state.lineup_revision = revision + 1
    st.rerun()
try:
    params = data.ledger["players"][record["month"]]["rates"]
    grid = lineup_grid(record, clubs, chosen, params)
except ValueError:
    st.stop()
s = grid_summary(grid)
original = record["predictions"][record["stage"]]["probabilities"]
for col, label, side in zip(st.columns(3), (home, "Draw", away), ("Home","Draw","Away")):
    col.metric(label, f"{s[side]:.1%}", f"{(s[side]-original[side.lower()])*100:+.1f} pp", border=True)
st.caption("Remove a starter to try a replacement. Changes use current player contributions and workload. "
           "Team chemistry, depth and continuity stay fixed at the saved values. Deltas are percentage points.")
simulate(grid, home, away)
