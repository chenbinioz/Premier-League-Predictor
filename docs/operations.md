# Operations

How updates, training, checks and releases work. Run commands from the project root.

## Results and data sources

The updater reads the official Premier League FPL schedule, merges observed match statistics from football-data, cross-checks official scores, and collects available real upcoming bookmaker quotes. Understat xG enrichment is optional (`--understat`); an Understat error cannot break the primary results path. Missing goals never become 0–0s. Missing statistics remain unknown and produce explicit degraded status. Failed or stale ingestion blocks new forecast locks.

A deterministic offline replay of the audit-time source snapshots is available:

```bash
venv/bin/python scripts/update_live_state.py \
  --results-csv data/raw/epl_2627_results.csv \
  --schedule-csv data/raw/epl_2627_schedule.csv
```

These snapshots are dated 4 November 2026. They are for reproduction, not a replacement for future live updates. Official gameweeks own round identity; rescheduled dates and kickoff times update without replacing fixture IDs or old forecasts. Postponed fixtures are excluded from automatic pending-match selection until rescheduled.

## Train models

```bash
venv/bin/python scripts/train_models.py
```

Training rebuilds the historical features and coherent model bundle together:

| Stage | Seasons |
|---|---|
| Base fitting | 2016/17–2022/23 |
| Unweighted calibration / neural early stopping | 2023/24 |
| Ensemble selection | 2024/25 |
| Final historical evaluation | 2025/26 |

Do not tune hyperparameters against the final evaluation. Its results are historical holdout measurements, not prospective live accuracy. The same feature engine generates historical inputs before observing each target match and generates live inputs from replayed observations. It uses a consistent, explicitly defined shot-quality proxy, not interchangeable provider xG or goals. Provider xG is retained separately for research.

The primary XGBoost is market-free. The separate `models/bin/market_xgb.joblib` artifact requires genuine bookmaker features and is not used as a proxy-fed live model. NDC uses only pre-match features. A scalar ensemble is selected on validation log loss. The independent Poisson baseline is fitted only on base-training seasons and is not counted as a locked historical forecast.

Artifact/environment/data/code hashes and temporal boundaries are stored in `models/bin/manifest.json`. Every new forecast stores the manifest, exact feature vector/hash, blend weight/version, state timestamp, and lock timestamp. New model training does not rewrite locked forecasts. Daily updates do not retrain models. Each repaired bundle is retained under `models/versions/<version>/`, so the audit can rerun its models on the exact locked feature vector after a later retrain. Archived source is retained for reference and is never automatically executed.

## Performance and integrity checks

```bash
venv/bin/python -m unittest discover -s tests -v
venv/bin/python scripts/audit_project.py --strict
```

The audit checks prior-season seeding, all current-season state replays, applied-result hashes, original forecast preservation, model contracts/checksums, distribution consistency, forecast timing, ingestion freshness, and missing observations. Strict mode fails on critical/high/medium findings.

The app separates:

- Original legacy forecasts, retained but quarantined from prospective accuracy.
- Verified model-only performance on completed forecasts.
- A bookmaker race using the same eligible matches and quotes actually observed by forecast time.
- Current simulations, labeled separately from locked forecasts.

Missing comparison data displays as unavailable, not zero accuracy. A later bookmaker quote is never retroactively attached to an earlier forecast.

## Database initialization and recovery

Initialization requires a canonical schedule and refuses to overwrite an existing database:

```bash
venv/bin/python src/db/init_live_db.py --db /tmp/new-epl.db \
  --schedule data/raw/epl_2627_schedule.csv
```

The original database, processed data, and models are preserved locally under `data/backups/pre_repair_2026-11-04/` (ignored by Git). Original notebooks remain in Git history; current notebooks delegate to maintained scripts. There is no destructive reset or forecast-overwrite option in the pipeline.

Read the [November audit](project_audit_2026-11-04.md) for the original findings and the [second audit](project_reaudit_2026-11-04.md) for the repair verification and remaining limitations. The GitHub workflow uses these local changes only after they are committed and pushed.

## Scheduled forecast trials and manual release policy

The [daily job](../.github/workflows/epl_live_pipeline.yml) reconciles results, verifies and locks the approved gameweek forecasts, then updates the [trial ledger](../data/live/trial/ledger.json). It is scheduled twice a day because GitHub can start jobs hours late. The [matchday job](../.github/workflows/player_previews.yml) is offered every hour and exits at once unless a kickoff is near or a result is missing. Otherwise [one run](../scripts/matchday_watch.py) stays active for up to 5 hours 20 minutes. It checks every five minutes for confirmed lineups from 75 minutes before kickoff and for results from 115 minutes after. It gives way to the daily job. Late lineup announcements can still be missed.

Football-Data often publishes a day or two after a match. Until then [ESPN](../src/data/espn_results.py) supplies the score and team statistics, checked against the official score once FPL marks the match finished. Football-Data values replace them when available. A score without statistics is held back for two days because the forecasts need both.

### Run the stages by hand

Run the same stages from the project root. The first two commands update the live database. The daily command uses the approved model and allows new production locks. Omit both flags for a trial using the existing snapshot. Use a separate database and folder for simulations.

```sh
venv/bin/python -B scripts/forecast_cycle.py daily --reconcile --approved-forecasts --preview-dir /tmp/epl-players
venv/bin/python -B scripts/forecast_cycle.py results --reconcile
venv/bin/python -B scripts/forecast_cycle.py lineup
venv/bin/python -B scripts/forecast_cycle.py evaluate
```

The local scheduler can check `venv/bin/python -B scripts/fixture_window.py` for due matchday stages. To work offline use `daily --offline` with a fresh audited snapshot. This skips player feeds. The monthly player fit needs the cached FPL archives or access to them. Results refresh [team and player ratings](../data/live/trial/ratings.json) using completed observations. Unavailable player data retains its previous timestamp. The player forecast keeps the historical 24-hour player-stat delay for comparability. Missing or ambiguous starts are recorded in the ratings report.

### Candidate selection

The first successful daily or results run of each UTC month fits the form, dynamic, shared-goal, dispersion and squad candidates. Training adds only completed trial early or projected inputs captured before kickoff. The Bayesian ratings update sequentially. The first run after a whole official round settles recomputes weights over 3,800 historical out-of-season predictions plus eligible settled early trials from completed rounds. A corrected result can trigger a new weight version. Both losses have equal weight. Model revisions and forecast stages have separate checksums. The original early, projected and reported records are retained, including the forecast-time market probabilities when available.

The [leaderboard](../data/live/trial/leaderboard.json) reports overall performance and comparisons against production on the same fixtures. Lead times may differ. A review warning fires when mean joint loss for the most recent 20 completed matches exceeds the previous 20 by more than 0.05. This is an advisory threshold. Changed fixtures are excluded and upcoming matches never count as failures. Check feed errors and sample sizes before comparing scores.

### Approval and recovery

Production stays on the version pinned in `models/approved_version.txt`. The scheduled checks verify its manifest, code and artifact digests. No scheduled command promotes candidates, modifies the production XGBoost or neural weights, or changes the approval file. `scripts/train_models.py` and `scripts/train_static_poisson.py` can still overwrite model files when explicitly run. Use an isolated checkout for release preparation.

A production switch or rollback requires explicit owner approval. Prepare the reviewed bundle and matching source in an isolated branch, preserve all archived bundles and live data, and set the approval file to the reviewed manifest version. Validate with `scripts/check_production.py`, the test suite and the strict snapshot audit. For rollback restore the last approved release's source, dependencies, weights and manifest together. Never restore an older live database or forecast ledger. Keep approval and release files under owner review in repository branch protection. The local pin verifies consistency and does not authenticate the reviewer.

## App behaviour

The app verifies artifact checksums, the feature contract, and model-library versions before loading models. A mismatched or partially replaced bundle fails explicitly.

The launcher always uses `venv/bin/python`, even when Anaconda is active in the terminal. Avoid a bare `streamlit run app.py`, which can select a different installation. In VS Code, the **Run Premier League predictor** task also uses the project interpreter. After changing environments, stop the old server and start the launcher; refreshing a browser alone cannot change a running server's Python environment.

Open the Streamlit menu (⋮) to select Light, Dark or System. The sidebar includes the original Classic tracker alongside the eight Matchday pages. The new pages read the live database and saved trial snapshots. Club badges are cached locally from the [Premier League badge service](https://resources.premierleague.com/premierleague/badges/70/t3.png).

Model performance separates verified pre-kickoff forecasts from historical replays. Exact and top-three hit rates use saved neural scorelines. The lineup builder requires a saved projection for an upcoming match. Availability uses the latest player ratings when available and otherwise shows a dated preview.

The model laboratory and simulators leave saved forecasts unchanged. League simulations retain completed results, hold strengths fixed, vary rest with the schedule and sample scorelines adjusted to the approved outcome blend. Remaining ties after points, goal difference and goals scored are resolved at random.
