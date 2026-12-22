"""Streamlit presentation helpers shared across Matchday pages."""
import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import live_sync
from src.dashboard import BADGES, ROOT, grid_summary, read_season, sample_scores


def stamp(path):
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_data(ttl=60, max_entries=4)
def _load(path, version):
    return read_season(path)


def data_version():
    db = live_sync.database()
    return tuple((str(p), stamp(p)) for p in sorted([db, *(db.parent / "trial").glob("*.json")]))


def season():
    db = live_sync.database()
    if not db.exists():
        st.error("Live database unavailable. Check LIVE_DB_PATH in your project environment.")
        st.stop()
    return _load(db, data_version())


@st.cache_resource
def start_sync():
    return live_sync.start()


@st.fragment(run_every=30)
def live_updates():
    """Redraw an open page when new data arrives, and show how fresh it is."""
    version = data_version()
    if st.session_state.setdefault("data_version", version) != version:
        st.session_state.data_version = version
        st.rerun(scope="app")
    state = live_sync.status()
    if state.get("error"):
        st.caption(":material/cloud_off: Update check failed. Showing the last saved data.")
    elif state.get("checked_at"):
        minutes = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(state["checked_at"])).total_seconds() // 60
        published = pd.Timestamp(state["published_at"]).tz_convert("Europe/London")
        st.caption(f":material/sync: Data from {published:%a %d %b, %H:%M}  \nChecked {minutes:.0f} min ago")
    else:
        st.caption(":material/sync: Checking for updates")


@st.cache_resource(max_entries=2)
def assets(version):
    from scripts.check_production import check
    from scripts.predict_next_gameweek import _load_ndc, _load_xgb
    check()
    return (*_load_ndc(), _load_xgb())


def models():
    try:
        return assets(stamp(ROOT / "models/bin/manifest.json"))
    except Exception as exc:
        st.error(f"Model verification failed. {exc}")
        st.stop()


def heading(title, line):
    st.title(title, anchor=False)
    st.caption(line)


def metrics(items):
    for col, (title, value) in zip(st.columns(len(items), gap="small"), items):
        col.metric(title, value, border=True)


def kickoff(row):
    return (row.when.tz_convert("Europe/London").strftime("%a %d %b  ·  %H:%M %Z")
            if pd.notna(row.when) else "Kickoff pending")


@lru_cache(maxsize=32)
def crest(club):
    file = ROOT / f"assets/badges/{BADGES.get(club)}.png"
    if file.exists():
        return "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()
    return ""


def match_art(row, probs):
    """A self-contained fixture graphic with locally stored club badges."""
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        viewBox="0 0 760 316" font-family="Arial,sans-serif" text-anchor="middle" fill="#fff">
        <defs><linearGradient id="g" x2="1" y2=".38"><stop stop-color="#251453"/>
        <stop offset=".55" stop-color="#46209b"/><stop offset="1" stop-color="#25144c"/></linearGradient>
        <clipPath id="frame"><rect width="760" height="316" rx="23"/></clipPath></defs>
        <g clip-path="url(#frame)"><rect width="760" height="316" fill="url(#g)"/>
        <path d="M-25 300L190 -50H270L40 340ZM620 350L840 0H790L570 350Z" fill="#996bff" opacity=".14"/>
        <g fill="none" stroke="#cfbaff" opacity=".17" stroke-width="2">
        <path d="M380 0V316M0 57H93V210H0M760 57H667V210H760M0 95H42V172H0M760 95H718V172H760"/>
        <circle cx="380" cy="134" r="71"/><circle cx="380" cy="134" r="59"/></g></g>''']
    svg.append(f'<text x="380" y="35" font-size="16" fill="#dbd4ff" font-weight="700">GW {int(row.gameweek)}   ·   {kickoff(row)}</text>')
    centre = f"{int(row.home_goals)}–{int(row.away_goals)}" if row.status == "completed" else "VS"
    svg.append(f'<text x="380" y="147" font-size="36" font-weight="900">{centre}</text>')
    for club, x in [(row.home_team, 170), (row.away_team, 590)]:
        svg.append(f'''<circle cx="{x}" cy="115" r="55" fill="#fff"/>
        <image x="{x-40}" y="75" width="80" height="80" xlink:href="{crest(club)}"/>
        <text x="{x}" y="205" font-size="26" font-weight="700">{escape(club)}</text>''')
    if probs is not None:
        pos = 40
        for label, p, x, color in zip(("Home", "Draw", "Away"), probs, (113, 380, 647),
                                      ("#54f4bf", "#dfd2ff", "#ffb35b")):
            svg.append(f'''<text x="{x}" y="258" font-size="19" fill="{color}" font-weight="700">{label}   {p:.1%}</text>
             <rect x="{pos}" y="274" width="{680*p}" height="10" fill="{color}">
             <animate attributeName="width" from="0" to="{680*p}" dur=".5s"/></rect>''')
            pos += 680*p
    else:
        svg.append('<text x="380" y="263" font-size="20">No verified forecast</text>')
    st.image("".join(svg) + "</svg>", width="stretch")


def match_select(data):
    rounds = sorted(data.games.gameweek.dropna().astype(int).unique().tolist())
    latest = int(data.upcoming.iloc[0].gameweek) if len(data.upcoming) else rounds[-1]
    selected = data.games[data.games.match_id.astype(str) == st.query_params.get("fixture")]
    default = int(selected.gameweek.iloc[0]) if len(selected) else latest
    a, b = st.columns([1, 3])
    week = a.selectbox("Gameweek", rounds, index=rounds.index(default))
    rows = data.games[data.games.gameweek == week]
    labels = {r.match_id: f"{r.home_team}  v  {r.away_team}" for r in rows.itertuples()}
    chosen = int(selected.match_id.iloc[0]) if len(selected) else None
    ix = list(labels).index(chosen) if chosen in labels else 0
    fixture = b.selectbox("Fixture", list(labels), index=ix, format_func=labels.get)
    return rows[rows.match_id == fixture].iloc[0]


def heatmap(grid):
    # The final row and column include all high scores, preserving 100% of the mass.
    small = np.add.reduceat(np.add.reduceat(grid, np.arange(7), axis=0), np.arange(7), axis=1)
    axes = ["0", "1", "2", "3", "4", "5", "6+"]
    fig = go.Figure(go.Heatmap(z=small, x=axes, y=axes, colorscale=["#f1edff", "#b4a2ff", "#6230cd", "#241050"],
                              texttemplate="%{z:.1%}", showscale=False, xgap=3, ygap=3,
                              hovertemplate="Home %{y} · Away %{x}<br>%{z:.2%}<extra></extra>"))
    fig.update_xaxes(title="Away goals", type="category")
    fig.update_yaxes(title="Home goals", autorange="reversed", type="category")
    fig.update_layout(height=386, margin=dict(l=5, r=5, t=5, b=5))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def score_panel(grid):
    s = grid_summary(grid)
    st.subheader("Most likely scores", anchor=False)
    for i in np.argsort(-grid.ravel())[:3]:
        h, a = np.unravel_index(i, grid.shape)
        st.progress(float(grid[h, a]), text=f"**{h} – {a}**　 {grid[h,a]:.1%}")
    st.metric("Expected total goals", f'{s["Goals"]:.2f}')
    st.write(f'Both teams score　 **{s["Both score"]:.1%}**')
    st.write(f'Over 2.5 goals　 **{s["Over 2.5"]:.1%}**')


def simulate(grid, home, away):
    st.subheader("Match simulator", anchor=False)
    count = st.select_slider("Simulations", options=[100, 500, 1000, 5000, 10000], value=1000)
    if st.button("Run simulations", icon=":material/play_arrow:", type="primary"):
        seed = int(np.random.default_rng().integers(2**31))
        h, a = sample_scores(grid, count, seed).T
        metrics([(home, f"{(h>a).sum():,} wins"), ("Draws", f"{(h==a).sum():,}"), (away, f"{(h<a).sum():,} wins")])
        df = pd.Series([f"{x}–{y}" for x, y in zip(h, a)]).value_counts().head(10)
        st.bar_chart(df.rename("Matches"), sort=False, color="#8156E9", height=220)


def pitch(roster, ids, color, team):
    """Render a formation using the actual selected players and their position groups."""
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 480"
    font-family="Arial,sans-serif" text-anchor="middle" font-weight="bold">
    <defs><pattern id="grass" patternUnits="userSpaceOnUse" width="520" height="96">
    <rect width="520" height="96" fill="#095c4d"/><rect width="520" height="48" fill="#0d6856"/>
    </pattern></defs><rect width="520" height="480" rx="18" fill="url(#grass)"/>
    <g fill="none" stroke="#b7fbe1" stroke-width="2" opacity=".4">
    <rect x="16" y="16" width="488" height="448"/>
    <circle cx="260" cy="240" r="51"/><path d="M16 240H504M150 16V91H370V16M195 16V46H325V16
    M150 464V389H370V464M195 464V434H325V464"/><circle cx="260" cy="240" r="3"/></g>''']
    for y, pos in zip((62,173,289,403), ("FWD","MID","DEF","GK")):
        line = [roster[i] for i in ids if roster[i]["pos"] == pos]
        for idx, player in enumerate(line):
            x = 16 + (idx+.5)*488/len(line)
            shirt = "#ffe488" if pos == "GK" else color
            name = player["name"]
            size = min(15, 139/max(len(name), 1))
            parts.append(f'''<g transform="translate({x} {y})"><title>{escape(name)} · {pos}</title>
            <path d="M-8 -18Q0 -9 8 -18L18 -15 27 -4 19 3 15 -2 15 20 -15 20 -15 -2 -19 3 -27 -4 -18 -15Z"
            fill="{shirt}" stroke="#fff" stroke-width="1.5"/>
            <text y="9" font-size="11" fill="#19132f">{pos}</text>
            <rect x="-45" y="25" width="90" height="23" rx="7" fill="#061f2b"/>
            <text y="41" font-size="{size}" fill="#fff">{escape(name)}</text></g>''')
    st.image("".join(parts)+"</svg>", caption=team, width="stretch")
