"""Streamlit entrypoint. Forecast calculations live in src.dashboard."""
import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from dotenv import load_dotenv
import streamlit as st

from src.matchday_ui import live_updates, start_sync

load_dotenv()
st.set_page_config(page_title="Matchday · Premier League", page_icon=":material/sports_soccer:",
                   layout="wide", initial_sidebar_state="expanded")

start_sync()
sections = {
    "Match centre": [("overview", "Overview", "dashboard"), ("matches", "Match predictions", "sports_soccer"),
                     ("teams", "Team analysis", "shield"), ("players", "Player analysis", "groups")],
    "Forecasts": [("performance", "Model performance", "query_stats"),
                  ("league", "League predictions", "emoji_events"),
                  ("lab", "Model laboratory", "science")],
    "Operations": [("health", "System health", "monitor_heart")],
}
pages = {slug: st.Page(f"app_pages/{slug}.py", title=title, icon=f":material/{icon}:",
                       default=slug == "overview")
         for group in sections.values() for slug, title, icon in group}
classic = st.Page("classic.py", title="Classic tracker", icon=":material/history:")
current = st.navigation([*pages.values(), classic], position="hidden")
with st.sidebar:
    st.image("assets/matchday.svg", width=187)
    st.caption("PREMIER LEAGUE   /   2026–27")
    for label, group in sections.items():
        st.caption(label.upper())
        for slug, _, _ in group:
            st.page_link(pages[slug], width="stretch")
    st.divider()
    st.caption(":material/contrast: Light or dark mode · ⋮ → Light / Dark")
    st.page_link(classic, width="stretch")
    live_updates()

current.run()
