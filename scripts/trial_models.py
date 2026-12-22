"""Versioned experimental models. No production paths are written here."""
import numpy as np
import pandas as pd

from scripts import advanced_goals as advanced, goal_models as goals, form_specialists
from scripts.backtest_advanced import reweight_grid
from scripts.backtest_challengers import DYNAMIC_FEATURES
from scripts.backtest_players import export_rates, training_players
from scripts.player_preview import forecast
from src.data.state_manager import digest

PARAMS = ["home_log_mean", "home_log_var", "away_log_mean", "away_log_var"]
INPUTS = form_specialists.INPUTS + DYNAMIC_FEATURES + PARAMS


def refit(frame, completed):
    """Fit the next monthly trial using only prior seasons and pre-kickoff records."""
    columns = goals.COLUMNS + DYNAMIC_FEATURES
    live = []
    for record, fixture in completed:
        label = dict(FTHG=fixture["home_goals"], FTAG=fixture["away_goals"])
        if record["stage"] == "early":
            # Other forecast stages and model versions may store additional inputs.
            # Hash only the common training schema, without NaNs from unused columns.
            live.append({**{k: record["inputs"][k] for k in columns}, **label})
    train = pd.concat([frame[columns + ["FTHG", "FTAG"]], pd.DataFrame(live)], ignore_index=True)
    fitted = goals.predict_rates(goals.fit_rates(train), train)
    actual = train[["FTHG", "FTAG"]].to_numpy(dtype=int)
    result = dict(matches=len(train), live=len(live), form=export_rates(train, goals.COLUMNS),
                  dynamic=export_rates(train, columns),
                  fraction=advanced.fit_shape(advanced.bivariate, fitted, actual, .8),
                  dispersion=advanced.fit_shape(advanced.negative_binomial, fitted, actual, 1.),
                  training_digest=digest(train.to_dict("records")))
    return result


def refit_players(frame, live):
    training, _ = training_players(frame)
    if live:
        training = pd.concat([training, pd.DataFrame(live)], ignore_index=True)
    return dict(matches=len(training), live=len(live), rates=export_rates(training))


def components(model, inputs):
    rates = np.array([forecast(model["form"], inputs, None)["rates"]])
    dynamic = np.array([forecast(model["dynamic"], inputs, None)["rates"]])
    return dict(form=advanced.negative_binomial(rates, 0),
                dynamic=advanced.negative_binomial(dynamic, 0),
                bivariate=advanced.bivariate(rates, model["fraction"]),
                negative_binomial=advanced.negative_binomial(rates, model["dispersion"]),
                bayesian=advanced.bayesian(pd.DataFrame([inputs])))


def optimise(frame, completed, bundles, rounds):
    """Use historical out-of-season predictions plus settled early forecasts."""
    evidence = []
    for season in sorted(frame.Season.unique())[1:]:
        train, test = frame[frame.Season < season], frame[frame.Season == season]
        grids, _ = advanced.predict(train, test)
        evidence.append(advanced.evidence(grids, test[["FTHG", "FTAG"]].to_numpy(dtype=int)))
    live = 0
    for record, fixture in completed:
        if record["stage"] != "early" or fixture["gameweek"] not in rounds:
            continue
        grids = components(bundles[record["month"]], record["inputs"])
        actual = np.array([[fixture["home_goals"], fixture["away_goals"]]], dtype=int)
        evidence.append(advanced.evidence(grids, actual))
        live += 1
    weights = advanced.fit_weights(evidence)
    return dict(rounds=rounds, live=live, matches=sum(len(a) for a in evidence)//2,
                weights=dict(zip(advanced.MODELS, weights.tolist())))


def distributions(state, record):
    if record["stage"] == "score":
        from scripts.score_calibration import live
        params = state["specialists"][record["specialist"]]
        rates = form_specialists.rates(pd.DataFrame([record["inputs"]]), params["form"])
        form = advanced.negative_binomial(rates, 0)[0]
        history = record["calibration"]
        production = history["production"]
        return live(history, form, production["probabilities"] if production else None)
    if record["stage"] == "target":
        from scripts.target_models import replay
        return replay(record["target"])
    if record["stage"] == "early":
        grids = components(state["months"][record["month"]], record["inputs"])
        weights = state["rounds"][record["round_id"]]["weights"]
        mixed = advanced.blend(grids, [weights[k] for k in advanced.MODELS])[0]
        result = {name: grid[0] for name, grid in grids.items()}
        result["ensemble"] = mixed
        result["conditional"] = reweight_grid(mixed, goals.outcome_probs(result["form"]))
    else:
        model = state["players"][record["month"]]
        rates = forecast(model["rates"], record["inputs"], None)["rates"]
        mixed = goals.grid_for(rates)
        result = {record["stage"]: mixed}
    if "specialist" in record:
        params = state["specialists"][record["specialist"]]
        result.update(form_specialists.live(params, record["inputs"], record["stage"], mixed))
    if "boost" in record:
        from scripts.boost_trials import replay
        result.update(replay(record["boost"], result["early_form"]))
    if record.get("market") is not None:
        result["market"] = reweight_grid(mixed, record["market"])
    return result
