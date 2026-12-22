Premier League predictor

A Streamlit app backed by a replayable SQLite results ledger and a versioned pre-match model bundle. The November 2026 repair replaces inferred gameweeks, target-leaked neural inputs, and synthetic bookmaker features.

**Run locally**

Use Python 3.13 and the pinned runtime versions in `requirements.txt`:

```bash
python3.13 -m venv venv
venv/bin/python -m pip install -r requirements.txt
./run_app.sh
```

The app verifies artifact checksums, the feature contract, and model-library versions before loading models. A mismatched or partially replaced bundle fails explicitly.

The launcher always uses `venv/bin/python`, even when Anaconda is active in the terminal. Avoid a bare `streamlit run app.py`, which can select a different installation. In VS Code, the **Run Premier League predictor** task also uses the project interpreter. After changing environments, stop the old server and start the launcher; refreshing a browser alone cannot change a running server's Python environment.

**Matchday dashboard**

Open the Streamlit menu (⋮) to select Light, Dark or System. The sidebar includes the original Classic tracker alongside the eight Matchday pages. The new pages read the live database and saved trial snapshots. Club badges are cached locally from the [Premier League badge service](https://resources.premierleague.com/premierleague/badges/70/t3.png).

Model performance separates verified pre-kickoff forecasts from historical replays. Exact and top-three hit rates use saved neural scorelines. The lineup builder requires a saved projection for an upcoming match. Availability uses the latest player ratings when available and otherwise shows a dated preview.

The model laboratory and simulators leave saved forecasts unchanged. League simulations retain completed results, hold strengths fixed, vary rest with the schedule and sample scorelines adjusted to the approved outcome blend. Remaining ties after points, goal difference and goals scored are resolved at random.

**Update results and predict**

```bash
venv/bin/python scripts/update_live_state.py
venv/bin/python scripts/predict_next_gameweek.py --auto
venv/bin/python scripts/audit_project.py --strict --output reports/latest_audit.json
```

The updater reads the official Premier League FPL schedule, merges observed match statistics from football-data, cross-checks official scores, and collects available real upcoming bookmaker quotes. Understat xG enrichment is optional (`--understat`); an Understat error cannot break the primary results path. Missing goals never become 0–0s. Missing statistics remain unknown and produce explicit degraded status. Failed or stale ingestion blocks new forecast locks.

A deterministic offline replay of the audit-time source snapshots is available:

```bash
venv/bin/python scripts/update_live_state.py \
  --results-csv data/raw/epl_2627_results.csv \
  --schedule-csv data/raw/epl_2627_schedule.csv
```

These snapshots are dated 4 November 2026. They are for reproduction, not a replacement for future live updates. Official gameweeks own round identity; rescheduled dates and kickoff times update without replacing fixture IDs or old forecasts. Postponed fixtures are excluded from automatic pending-match selection until rescheduled.

**Train models**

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

**Inspect performance and integrity**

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

**Database initialization and recovery**

Initialization requires a canonical schedule and refuses to overwrite an existing database:

```bash
venv/bin/python src/db/init_live_db.py --db /tmp/new-epl.db \
  --schedule data/raw/epl_2627_schedule.csv
```

The original database, processed data, and models are preserved locally under `data/backups/pre_repair_2026-11-04/` (ignored by Git). Original notebooks remain in Git history; current notebooks delegate to maintained scripts. There is no destructive reset or forecast-overwrite option in the pipeline.

Read `project_audit_2026-11-04.md` for the original findings and `project_reaudit_2026-11-04.md` for the repair verification and remaining limitations. The GitHub workflow uses these local changes only after they are committed and pushed.

## Goal and outcome challenger

Run the eight-season replay and inspect the daily shadow trial with the following commands.

```sh
venv/bin/python -B scripts/backtest_goals.py --output-dir /tmp/epl-goals
venv/bin/python -B scripts/shadow_forecasts.py --dry-run
venv/bin/python -B scripts/shadow_forecasts.py --evaluate
```

The backtest writes fixture-level predictions to `goal_forecasts.csv` and aggregate metrics to `goal_summary.json`. The [saved report](reports/goal_summary.json) covers 2018/19 through 2025/26. Each season uses prior completed seasons for fitting, a 24-hour forecast horizon and an assumed three-hour delay for result availability. Missing kickoff times use the conservative bounds in the historical replay. The deployed bundle comparison covers only its 2025/26 test season with the same replay inputs. The challenger has more recent training data, so this comparison includes both model and training-window differences.

Two regularized Poisson regressions estimate home and away scoring rates from Elo difference, combined five-match shot proxy and ten-match opponent-adjusted attack and defence. The normalized grid covers zero through twelve goals per team. The independent model sums the grid to predict away, draw and home probabilities. The market version replaces those three probabilities with normalized bookmaker probabilities and preserves the score distribution within each outcome. Historical bookmaker quotes have no observation timestamps, so use the matched market results only as retrospective context.

The joint objective averages outcome and exact-score negative log likelihood with equal weights. Lower is better. Exact-score likelihood already includes the outcome, so also inspect the two losses and hit rates separately. Paired intervals resample calendar weeks within seasons against Elo Poisson. The calibration experiment estimates rate multipliers on the last prior season and applies them after refitting. It worsened both pooled losses, so the daily trial uses the uncalibrated form model.

The existing daily shadow command refits on completed historical seasons through 2025/26 and updates team features with observed current results. It adds the goal model to new pairs only. It records the market variant only for complete quotes observed within 24 hours before cutoff. Compare it against `independent_matched` on those same fixtures. Older pairs retain their original forecasts and contribute only to the original Elo comparison. The trial leaves production predictions unchanged. It does not ingest confirmed lineups.

## Provider xG experiment

Run the historical comparison with the optional read-only live preview. Omit `--preview-db` for historical evaluation alone.

```sh
venv/bin/python -B scripts/backtest_xg.py --output-dir /tmp/epl-xg --preview-db data/live/epl_2627.db
venv/bin/python -B scripts/backtest_xg.py --output-dir /tmp/epl-xg48 --lag-hours 48
```

The first run downloads the [Understat team-match archive](https://huggingface.co/datasets/ganendraditya/understat-data) into an ignored local cache and verifies its pinned SHA-256 digest. The two team records must agree on the score, xG and non-penalty xG in both directions. All 3,800 EPL matches from 2015/16 to 2024/25 matched. For 26 matches in the first two seasons both team records were dated one day later. Replay uses the local fixture date. The archive lacks 2025/26, so the test uses seven complete seasons starting in 2018/19. Compare only within these folds.

The features use match totals from the provider. No individual shot locations are inferred. Each season starts with five prior matches of shrinkage, a ten-game window and a five-match half-life. Expected goals conceded are the opponent's xG. Opponent adjustment subtracts the opponent's pre-match average. Quality divides Understat xG by Football-Data shots when available. The historical publication time is unknown. The [primary report](reports/xg_summary.json) assumes a 24-hour xG delay after kickoff and the [sensitivity run](reports/xg_summary_48h.json) assumes 48 hours. Both use the existing 24-hour forecast horizon and three-hour results delay.

Adding xG to the existing shot-proxy features increased mean joint loss by 0.00063 across 2,660 fixtures. The paired 95% interval was −0.00218 to +0.00339. No tested variant improved pooled joint loss at either delay. The production and daily shadow models remain unchanged.

The [sample preview](reports/xg_preview_2026-12-18.json) uses Football-Data for current-season xG and Understat for historical fitting. Both variants fit through 2024/25. Provider differences and the missing 2025/26 training season limit interpretation. The preview is experimental and never locks forecasts or edits the live database.

## Advanced goal distributions

Reproduce the [eight-season comparison](reports/advanced_summary.json) and optionally generate a [read-only preview](reports/advanced_preview_2026-12-18.json) using the live database.

```sh
venv/bin/python -B scripts/backtest_advanced.py --output-dir /tmp/epl-advanced --preview-db data/live/epl_2627.db
```

Omit `--preview-db` for a historical run alone. The runner writes a fixture-level CSV and a JSON summary. It uses the 24-hour replay with a three-hour assumed result delay. All models use the same 0–12 goal grid. The baseline is the independent Elo and shot-proxy form challenger. The experiment leaves the deployed bundle and daily shadow trial unchanged.

- Bivariate Poisson adds a shared count while preserving the two marginal means before truncation. Negative binomial allows variance above the mean. Each shape parameter is fitted by training likelihood, with independent Poisson included as a boundary.
- Dynamic regression adds the existing sequential attack and defence ratings to the form features.
- The hierarchical Bayesian model uses fixed league priors for team attack and concession effects. It approximates each posterior by Gaussian moment matching, drops cross-team covariance and integrates uncertainty using 16-point Gaussian quadrature. Team effects shrink between seasons.
- The ensemble averages score grids with nonnegative weights summing to one. It minimizes mean outcome and exact-score log loss with equal weights using earlier out-of-season predictions. The 2016/17 and 2017/18 forecasts seed the first evaluation fold. `next_weights` includes the completed 2025/26 season and applies only to subsequent forecasts.
- The exploratory conditional variant keeps the form model's win, draw and loss probabilities while using the ensemble's score probabilities within each outcome. It was devised after reviewing the initial comparison. Its paired intervals are descriptive and do not account for model selection. Both market variants apply the same adjustment using normalized bookmaker probabilities. Historical quote times are unknown. The live preview skips unavailable or stale quotes.

Across 3,040 fixtures the conditional variant improved scoreline log loss by 0.00453, with gains in six of eight seasons. It missed four more first-choice scores and lost ground in 2025/26. Keep it experimental pending prospective evaluation.

## Player and lineup experiment

```sh
venv/bin/python -B scripts/backtest_players.py --output-dir /tmp/epl-players
venv/bin/python -B scripts/player_preview.py --output-dir /tmp/epl-player-preview
venv/bin/python -B scripts/player_preview.py --lineup-only --output-dir /tmp/epl-player-preview
```

The [player backtest](reports/player_summary.json) checks four seasons of [FPL gameweek archives](https://github.com/vaastav/Fantasy-Premier-League/tree/master/data) against both clubs, scores and kickoff times. Six later kickoff times within 30 minutes were accepted with the scheduled cutoff retained. The first run downloads the data to an ignored cache and checks SHA-256. Identical duplicates are collapsed. In 2022/23, 136 matches lacked reliable starts and were excluded from player histories. Predictions need five valid earlier team appearances per side. Player statistics become available after an assumed 24 hours. Ratings reset each season. Both models use the same eligible training and test fixtures, so these numbers are not directly comparable to the eight-season report.

The projected XI uses recency-weighted starts and minutes under FPL position constraints. Ratings shrink goals, assists, xG, expected assists and on-pitch xG conceded towards position or league priors. Goalkeeper estimates use saves and goals conceded relative to xG. Chemistry measures recent shared starts. Depth estimates the same-position alternative for each starter individually. Workload uses league minutes over seven and 28 days. These are estimates, not causal player values. The exported coefficients in the reviewed report train through 2025/26. Regenerating the backtest in a temporary directory leaves those coefficients unchanged.

The [live preview](reports/player_preview_2026-12-18.json) uses [FPL](https://fantasy.premierleague.com/api/bootstrap-static/) availability, including injury and suspension flags. These flags influence selection only in live projections because historical publication times are unknown. Current team assignments and round totals can be ambiguous for transfers or double gameweeks. Team matches with an incomplete starter count are reported and skipped. ESPN club schedules across competitions, identifiable senior international appearances and [manager appointments](https://en.wikipedia.org/wiki/2026%E2%80%9327_Premier_League#Managerial_changes) are contextual only. International coverage relies on country logos and unique name matches, and is incomplete. An empty list is not proof of rest. No adjustment is fitted from these sources yet.

The daily workflow generates player projections. The [matchday workflow](.github/workflows/player_previews.yml) checks for ESPN lineups during scheduled kickoff windows. Full player reports are stored as workflow artifacts and forecasts are retained in the trial ledger. The second forecast requires a matching fixture, pre-match status, 11 distinct starters per side and player history for all 22. It skips unresolved names, debutants without history and late announcements. It does not fall back to treating predicted players as confirmed. Workflow schedules are best effort and require a pushed workflow with Actions enabled. Neither preview command edits locked forecasts or the live database.

## Scheduled forecast trials and manual release policy

The [daily job](.github/workflows/epl_live_pipeline.yml) reconciles results, verifies and locks the approved gameweek forecasts, then updates the [trial ledger](data/live/trial/ledger.json). It is scheduled twice a day because GitHub can start jobs hours late. The [matchday job](.github/workflows/player_previews.yml) is offered every hour and exits at once unless a kickoff is near or a result is missing. Otherwise [one run](scripts/matchday_watch.py) stays active for up to 5 hours 20 minutes. It checks every five minutes for confirmed lineups from 75 minutes before kickoff and for results from 115 minutes after. It gives way to the daily job. Late lineup announcements can still be missed.

Football-Data often publishes a day or two after a match. Until then [ESPN](src/data/espn_results.py) supplies the score and team statistics, checked against the official score once FPL marks the match finished. Football-Data values replace them when available. A score without statistics is held back for two days because the forecasts need both.

### Keeping the app current

The app checks GitHub every five minutes while it runs and copies the published data into `data/synced/`. Open pages redraw when something changes. It never modifies your branches, uncommitted work or `data/live/`. Set `LIVE_DB_PATH` to any other file to turn the copy off. The sidebar shows the age of the data. New code still needs a `git pull` and a restart.

On a Mac, `scripts/background_app.sh install` starts the app at login and restarts it if it stops. Open http://localhost:8501. Remove it with `scripts/background_app.sh uninstall`.

Run the same stages from the project root. The first two commands update the live database. The daily command uses the approved model and allows new production locks. Omit both flags for a trial using the existing snapshot. Use a separate database and folder for simulations.

```sh
venv/bin/python -B scripts/forecast_cycle.py daily --reconcile --approved-forecasts --preview-dir /tmp/epl-players
venv/bin/python -B scripts/forecast_cycle.py results --reconcile
venv/bin/python -B scripts/forecast_cycle.py lineup
venv/bin/python -B scripts/forecast_cycle.py evaluate
```

The local scheduler can check `venv/bin/python -B scripts/fixture_window.py` for due matchday stages. To work offline use `daily --offline` with a fresh audited snapshot. This skips player feeds. The monthly player fit needs the cached FPL archives or access to them. Results refresh [team and player ratings](data/live/trial/ratings.json) using completed observations. Unavailable player data retains its previous timestamp. The player forecast keeps the historical 24-hour player-stat delay for comparability. Missing or ambiguous starts are recorded in the ratings report.

### Candidate selection

The first successful daily or results run of each UTC month fits the form, dynamic, shared-goal, dispersion and squad candidates. Training adds only completed trial early or projected inputs captured before kickoff. The Bayesian ratings update sequentially. The first run after a whole official round settles recomputes weights over 3,800 historical out-of-season predictions plus eligible settled early trials from completed rounds. A corrected result can trigger a new weight version. Both losses have equal weight. Model revisions and forecast stages have separate checksums. The original early, projected and reported records are retained, including the forecast-time market probabilities when available.

The [leaderboard](data/live/trial/leaderboard.json) reports overall performance and comparisons against production on the same fixtures. Lead times may differ. A review warning fires when mean joint loss for the most recent 20 completed matches exceeds the previous 20 by more than 0.05. This is an advisory threshold. Changed fixtures are excluded and upcoming matches never count as failures. Check feed errors and sample sizes before comparing scores.

### Approval and recovery

Production stays on the version pinned in `models/approved_version.txt`. The scheduled checks verify its manifest, code and artifact digests. No scheduled command promotes candidates, modifies the production XGBoost or neural weights, or changes the approval file. The legacy standalone training scripts can still overwrite files when explicitly run. Use an isolated checkout for release preparation.

A production switch or rollback requires explicit owner approval. Prepare the reviewed bundle and matching source in an isolated branch, preserve all archived bundles and live data, and set the approval file to the reviewed manifest version. Validate with `scripts/check_production.py`, the test suite and the strict snapshot audit. For rollback restore the last approved release's source, dependencies, weights and manifest together. Never restore an older live database or forecast ledger. Keep approval and release files under owner review in repository branch protection. The local pin verifies consistency and does not authenticate the reviewer.

## Prediction diagnostics

Run `venv/bin/python -B scripts/diagnose_predictions.py` for the [review](reports/prediction_diagnostics.md) and [detailed results](reports/prediction_diagnostics.json). Use `--output-dir` for a separate comparison. The daily workflow also trains the diagnostic candidates in memory after reconciliation and uploads a `prediction-review` artifact. It requires the workflow changes to be published with Actions enabled. No diagnostic job changes model files, approved versions or forecasts.

- The first complete season seeds the replay. Each test season uses only earlier results available before its first cutoff. The historical horizon is 24 hours with a three-hour result lag and conservative timing for unknown kickoffs.
- The production bundle is evaluated on its designated test season. The base-window form check matches its base training dates. Both use replay features with 2015/16 history available. Training pipelines and calibration schedules differ.
- Pooled and recency-weighted results are separate. The latter halve a match's weight every three seasons. The recency-weighted challenger applies the same decay during training. Bookmaker probabilities are evaluated only on matching fixtures and never enter the diagnostic fits.
- Positive bias means overprediction. Calibration bins are ten percentage points wide. Each club's season stage uses the mean match number of the two sides. Promotion means at least one club was absent from the previous league season. The expected-goals feature is the pre-match shot proxy.
- Feature checks include leave-one-input-out refits for the form model, XGBoost TreeSHAP on raw class margins and 20 deterministic shuffles per feature on calibrated probabilities. The live explanation covers only verified forecasts from the approved version.
- Live comparisons distinguish retrospective models fitted on historical results from prospective trials. Only settled trials on shared fixtures enter paired comparisons. Check stage, sample size and lead times before making a manual release decision.

## Form model trials

Run `venv/bin/python -B scripts/backtest_specialists.py` to rebuild the [comparison](reports/specialist_summary.md) and [season and subgroup results](reports/specialist_summary.json). This reuses the pinned FPL archives, the 24-hour match forecast horizon, a three-hour result lag and the 24-hour delay for player statistics. The first season for each source seeds training. Pre-match Elo differences of at most 50 points define the close-match evaluation group.

The daily and results cycles fit and seal a separate historical form bundle once for the current season and version. Changing the model specification requires a new version key. This reference stays fixed while the original monthly form and player trials continue. Only new records use the additional models. Older sealed records replay with their original models.

- Early forecasts include form, combined opponent-adjusted ratings, total-goal and draw variants. The two specialists use a smooth response to the Elo gap. The draw adjustment preserves the ratio of home to away win probabilities.
- Projected and reported lineups get a stage-specific form reference and an equal mixture of the form and squad grids. Projected selection incorporates availability. Reported lineups require matched starters. Historical replay uses projected starters only.
- The trial leaderboard records `matched_to_form` on common fixtures at the same stage. Existing comparisons with production remain separate. No new model is promoted automatically.

## Boosted model trials

See the [historical comparison](reports/boost_trials.md) and [search results and paired intervals](reports/boost_trials.json). Run the intensive search on the local machine with the project interpreter.

```bash
venv/bin/python -m pip install -r requirements-optimisation.txt
venv/bin/python -B scripts/train_boost_trials.py
```

The script tunes CatBoost, LightGBM and XGBoost with expanding time windows. The cap is 500 attempts per family. After at least 50 attempts, a family stops if 30 attempts pass without a joint-loss improvement of more than 0.0002. Optuna can prune weak trials between seasonal folds. Run the same command again to resume interrupted studies. The ignored journals in `data/optimisation/` are keyed by the search script, package versions and historical tuning inputs. To run just the search use `venv/bin/python -B scripts/boost_search.py --trials 500`.

The ensemble and calibration layers use separate, later seasons. A validation season selects from raw, temperature-scaled and sigmoid-calibrated predictions for each family. The following season evaluates these choices. The trial models retain the form distribution of scores conditional on each outcome. This makes their joint loss equal to outcome loss plus half the conditional score loss, which is constant across the trial candidates on a given fixture.

After evaluation, the script refits the three base learners on completed seasons, checks native model round trips and switches only `models/forecast_trials/active.txt`. The daily workflow needs that pointer, its matching directory and the inference dependencies in `requirements.txt`. It runs predictions through `forecast_cycle.py` without Optuna. New early locks retain the feature vector, version and outcome probabilities. The original grid can be recovered using the sealed form forecast even after a new bundle is trained. Existing locks remain unchanged. Review `matched_to_form` and `matched_to_production` in the trial leaderboard before considering a manual production release.

## Independent scoreline and event experiments

The [evaluation report](reports/event_trials.md) and [per-season results](reports/event_trials.json) cover three statistical models, three boosted Poisson regressors, a neural network over the full score grid and separate event feature tests. The independent models estimate goals directly. Match outcome probabilities come from summing the grid.

Run the evaluations locally with the project interpreter.

```bash
venv/bin/python -B scripts/event_archive.py --refresh
venv/bin/python -B scripts/backtest_events.py
```

The first command checks for new complete EPL seasons. Downloads are cached under `data/backtest/events/` and checked against [SHA-256 hashes](data/backtest/event_hashes.json). The second command can reuse the verified cache offline. The read-only [weekly archive workflow](.github/workflows/event_archive.yml) checks availability and uploads coverage and hashes for review. It does not run intensive training or write forecasts. Refresh locally to incorporate new seasons. New seasons require complete event files and results that agree with Football-Data. This archive does not provide a live matchday feed.

- Historical results come from [Football-Data](https://www.football-data.co.uk/englandm.php). The experiment supplements existing records with the 2014/15 and 2015/16 results files. It leaves the training data used by production unchanged.
- Understat event sources are [Douglas BC’s archive](https://github.com/douglasbc/scraping-understat-dataset) for 2014/15 to 2016/17 and [xGTables](https://www.xgtables.io/understat-data/) from 2017/18. The [team archive](https://huggingface.co/datasets/ganendraditya/understat-data) supplies pressing and deep completions through 2024/25. Own goals are excluded from shot features. Shot-level xG is summed directly and can differ from reported team totals.
- Season-local 3, 5, 10 and 20-match features use non-penalty xG, average shot quality, shots in the box and shots with xG of at least 0.30. Separate experiments cover corners, direct free kicks and other set pieces, crossing and through-ball matchups, pressing and deep completions. No pre-match forecast includes observations from its own match.
- Prior starts and minutes project players. Player creation uses xG plus expected assists relative to positional priors, with a same-role replacement estimate. The goalkeeper measure shrinks full-match save percentages toward 70%. These estimates are proxies. The archived events have neither post-shot expected goals nor confirmed pre-match lineup timestamps.
- Development ends in 2022/23. Each later season refits only on previous seasons. The two-group candidate and the exploratory mixture of complete grids are chosen using development results. Selection and score reporting are separate for each coverage group. No changes to the trial ledger or approved bundle are made by the replay.

## Trials focused on correct first picks

The [historical comparison](reports/target_trials.md) covers CatBoost for match outcomes, two LightGBM goal models, form and their combined forecast. See the [19 December forecasts](reports/target_forecasts_2026-12-19.md) for a side-by-side comparison with production.

With the optimisation requirements installed, run `venv/bin/python -B scripts/train_targets.py` locally. It resumes the Optuna journals under `data/optimisation/`, with a maximum of 500 attempts per family and the same early stopping rule as the boosted trials. The search prioritises the number of correct first picks. A bounded log loss term breaks ties. Later seasons determine separate weights for outcomes and for scores within each outcome. The script evaluates those weights on three subsequent seasons, then fits the trial models to all completed seasons and checks native model files by reloading them.

The daily forecast cycle reads `models/target_trials/active.txt` and its matching bundle. Each new `target` record stores pre-match features, version, goal rates, outcome probabilities and mixture weights. Existing records replay without the original model files. After results arrive, the [trial leaderboard](data/live/trial/leaderboard.json) compares each candidate with form from the same trial version and with eligible production predictions on shared fixtures. Production changes require separate approval.

### Current season shot coverage

Run `venv/bin/python -B scripts/shot_coverage.py --refresh` to fetch missing completed matches from the ESPN scoreboard and match summaries. Omit `--refresh` to audit cached files offline. The [coverage report](reports/shot_coverage.json) checks fixture identity, final score, distinct shot IDs, coordinates and team totals against both ESPN and the local results database. An accepted match passes those checks. The audit does not establish that coordinates are comparable to the historical event archive. This feed stays outside training and live predictions.

## Scoreline calibration

Run `venv/bin/python -B scripts/backtest_calibration.py` to regenerate the [comparison](reports/score_calibration.md) and [probability bands and paired intervals](reports/score_calibration.json). The study checks how often exact scores occur against their summed probabilities, how often the first pick is correct, and whether the model assigns enough probability to high-scoring fixtures.

Two trial adjustments use the current season's scoring rate or the frequency of matches with at least four goals. Each uses the equivalent of 100 historical matches to stabilise early estimates. Adjustments preserve home win, draw and away win probabilities by redistributing mass within each result.

The daily cycle saves a separate `score` record per fixture. `score_form`, `score_season` and `score_tail` use form outcome probabilities. If an eligible approved forecast was already available at the cutoff, the corresponding `score_blend_*` grids keep its outcome probabilities. These trials use the same form score distribution within each result before applying any adjustment. The Matches page exposes each distribution. Existing locks and production predictions stay unchanged.

After settlement, `score_calibration` in the [trial leaderboard](data/live/trial/leaderboard.json) reports expected and observed counts, first picks, correct picks and Brier scores for each event. Check `matched_to_form` against the corresponding unadjusted reference and `matched_to_production` for shared fixtures. Several trial records can describe the same fixture.

## Joint scoreline trials

Run `venv/bin/python -B scripts/backtest_joint_scores.py` to regenerate the [joint scoring report](reports/joint_scores.md) and [paired comparisons](reports/joint_scores.json). The experiment groups each score by result and the lower team score of zero, one or at least two. It keeps the three result probabilities fixed. Diagnostics cover both teams scoring, both teams scoring at least twice, draws of 2–2 or higher and each team's clean sheets.

New score records retain the historical and current counts used at issuance. `score_separate` updates the group frequencies for each result from available current-season results. `score_carry` includes a declining share of the previous season. `score_mixed` averages that forecast with `score_season`. The corresponding `score_blend_*` versions keep the approved outcome probabilities when available. Existing score records replay with their original distributions.

Use `matched_to_season` in the [trial leaderboard](data/live/trial/leaderboard.json) to compare the new forecasts against the season adjustment on identical settled fixtures. Event counts in `score_calibration` cover each model's own fixtures, so check sample sizes before comparing models launched on different dates. Production remains subject to manual review.
