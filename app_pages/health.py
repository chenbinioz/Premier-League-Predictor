import pandas as pd
import streamlit as st

from src.dashboard import ROOT, read_json
from src import live_sync
from src.matchday_ui import heading, season, metrics
from scripts.check_production import check

heading("System health", "Pipeline status, release checks and trial coverage")
if st.button("Check for updates now", icon=":material/refresh:"):
    with st.spinner("Checking GitHub"):
        live_sync.sync()
    st.cache_data.clear()
    st.rerun()
data = season()
synced = live_sync.status()
if synced.get("error"):
    st.warning(f"The last update check failed. {synced['error']}")
latest = data.runs.iloc[0] if len(data.runs) else None
age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(latest.observed_at)).total_seconds()/3600 if latest is not None else None
if latest is not None and latest.status == "ok" and 0 <= age <= 36:
    st.success(f"Last successful reconciliation {age:.1f} hours ago.")
else:
    st.warning("Reconciliation missing, stale or unsuccessful. New locks require a successful refresh within 36 hours.")
try:
    st.write("Approved production version", check())
except (ValueError, OSError) as exc:
    st.error(str(exc))
coverage = data.board.get("coverage", {})
metrics([("Trial records", coverage.get("locks","—")), ("Awaiting results",coverage.get("pending","—")),
         ("Changed fixtures",coverage.get("changed","—"))])
for error in data.board.get("feed_errors", []):
    st.warning(error)
for name, stats in data.board.get("overall", {}).items():
    if stats["monitor"]["status"] == "review":
        st.warning(f"Review {name}. Joint loss has increased over the past 20 fixtures.")
st.subheader("Recent reconciliations", anchor=False)
st.dataframe(data.runs[["run_id","observed_at","status"]], hide_index=True, width="stretch")
st.caption("Each row is one results check, by GitHub or on this computer.")
st.subheader("Data coverage", anchor=False)
st.write(f"Observed xG for {data.played[['home_xg','away_xg']].dropna().shape[0]} of {len(data.played)} completed games.")
st.write("Team ratings updated", data.ratings.get("as_of","Unavailable"))
st.write("Player ratings updated", (data.ratings.get("players") or {}).get("observed_at","Unavailable"))
st.write("Trial months", ", ".join(data.board.get("trial_months",[])) or "None")
if st.button("Run read-only snapshot audit", icon=":material/fact_check:"):
    from scripts.audit_project import audit
    report = audit(live_sync.database(), snapshot=True)
    if report["passed"]:
        st.success("Snapshot audit passed.")
    else:
        st.error("Snapshot audit identified blocking issues.")
    st.json(report)
st.page_link("classic.py", label="Open classic tracker", icon=":material/history:")
