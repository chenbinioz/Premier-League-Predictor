# Premier League predictor

A Streamlit app that forecasts 2026/27 Premier League results and scorelines. GitHub Actions collects results, records forecasts before kickoff and publishes the data. The app picks it up automatically.

## Run the app

Use Python 3.13.

```bash
python3.13 -m venv venv
venv/bin/python -m pip install -r requirements.txt
./run_app.sh
```

Start it with `run_app.sh` rather than `streamlit run app.py`, which can pick up a different Python installation. In VS Code, use the **Run Premier League predictor** task.

To keep it running on a Mac, including after a restart:

```bash
scripts/background_app.sh install
```

Then open http://localhost:8501. Use `status` to check it and `uninstall` to remove it.

## What updates itself

| What | When |
|---|---|
| Scores and match statistics | About two hours after kickoff, with a daily catch-up |
| Production forecasts for the next gameweek | Twice a day |
| Predicted lineups, availability and ratings | Twice a day, with lineups from 30 hours before kickoff |
| Confirmed lineups | From 75 minutes before kickoff |
| Trial models | Refitted monthly and reweighted after each round |
| The app | Checks GitHub every five minutes |

GitHub can start scheduled jobs late, so these times are not guaranteed. The production model changes only with manual approval.

The app copies published data into `data/synced/` and never modifies your branches, uncommitted work or `data/live/`. Set `LIVE_DB_PATH` to another file to turn the copy off. The sidebar shows how old the data is. New code still needs a `git pull` and a restart.

## Forecasts

The production forecast blends a neural Dixon–Coles model with XGBoost. Both use only information available before kickoff. Bookmaker odds are used for comparison, never as inputs. Forecasts are locked before kickoff and are never rewritten.

Rows labelled early, projected, reported, target or score come from trial models. They are recorded for comparison and do not affect the production forecast.

## Common commands

```bash
venv/bin/python -m unittest discover -s tests              # tests
venv/bin/python scripts/audit_project.py --strict          # data and forecast checks
venv/bin/python scripts/update_live_state.py               # fetch results into data/live
venv/bin/python scripts/predict_next_gameweek.py --auto    # lock the next gameweek
```

The last two write to `data/live/`. The app shows the published copy in `data/synced/`, so local runs do not appear in it.

## Where things are

| Path | Contents |
|---|---|
| `app.py`, `app_pages/`, `classic.py` | The app and the original tracker |
| `src/` | Data collection, features, evaluation and app helpers |
| `scripts/` | Scheduled jobs, training and experiments |
| `models/` | Approved model, archived versions and trial models |
| `data/live/` | Results database and forecast records |
| `reports/` | Current evaluation reports |
| `docs/` | Longer documentation |

## More detail

- [Operations](docs/operations.md): data sources, training, checks, scheduling, approval and rollback
- [Architecture](docs/architecture.md): features, models and validation
- [Experiments](docs/experiments.md): every challenger tested, with results
- [First audit](docs/project_audit_2026-11-04.md), [second audit](docs/project_reaudit_2026-11-04.md), [deployment notes](docs/tracker_update_2026-11-13.md) and [model review](docs/model_improvement_2026-11-23.md) from November 2026

Club badges come from the [Premier League badge service](https://resources.premierleague.com/premierleague/badges/70/t3.png).
