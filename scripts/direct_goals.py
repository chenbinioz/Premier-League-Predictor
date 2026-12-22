"""Independent goal forecasts. No outcome-model probabilities enter these grids."""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

from scripts import advanced_goals as advanced, goal_models as goals
from scripts.form_specialists import INPUTS

COLUMNS = INPUTS + ["Home_Rest_Days","Away_Rest_Days","Dynamic_Home_Rate","Dynamic_Away_Rate"]


def regressor(kind):
    params = dict(n_estimators=120, learning_rate=.035, max_depth=3, random_state=42)
    if kind == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**params, loss_function="Poisson", l2_leaf_reg=8,
                                 thread_count=1, allow_writing_files=False, verbose=False)
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params, objective="poisson", num_leaves=8, min_child_samples=45,
                             reg_lambda=8, n_jobs=1, verbosity=-1, force_col_wise=True)
    if kind == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**params, objective="count:poisson", min_child_weight=40, reg_lambda=8, n_jobs=1)
    raise ValueError(kind)


def neural(train, test, columns):
    """Learn a joint grid as a regularized correction to a league Poisson prior."""
    scale = StandardScaler().fit(train[columns])
    x, z = [torch.tensor(scale.transform(f[columns]), dtype=torch.float32) for f in (train,test)]
    actual = torch.tensor(train[["FTHG","FTAG"]].to_numpy(), dtype=torch.long)
    size = goals.MAX_GOALS + 1
    target = actual[:, 0] * size + actual[:, 1]
    prior = goals.grid_for(train[["FTHG","FTAG"]].mean().to_numpy())
    offset = torch.tensor(np.log(prior.ravel()), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = nn.Sequential(nn.Linear(len(columns),16), nn.Tanh(), nn.Linear(16,size*size))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        optimizer = torch.optim.Adam(net.parameters(), lr=.015, weight_decay=.002)
        for _ in range(60):
            optimizer.zero_grad()
            logits = net(x) + offset
            loss = nn.functional.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            probs = torch.softmax((net(z) + offset).double(), dim=1).numpy()
    return probs.reshape(-1, size, size)


def predict(train, test, columns=COLUMNS):
    result = {}
    for kind in ("catboost","lightgbm","xgboost"):
        rates = []
        for target in ("FTHG","FTAG"):
            model = regressor(kind).fit(train[columns], train[target])
            # CatBoost's Poisson regressor returns the log rate for RawFormulaVal.
            if kind == "catboost":
                rate = model.predict(test[columns], prediction_type="Exponent", thread_count=1)
            else:
                rate = model.predict(test[columns])
            rates.append(rate)
        result[kind] = advanced.negative_binomial(np.column_stack(rates), 0)
    result["neural"] = neural(train, test, columns)
    model = goals.fit_rates(train, columns)
    fitted, rates = (goals.predict_rates(model, f) for f in (train,test))
    actual = train[["FTHG","FTAG"]].to_numpy(int)
    result["poisson"] = advanced.negative_binomial(rates, 0)
    for name, fn, bound in (("bivariate",advanced.bivariate,.8),("negative_binomial",advanced.negative_binomial,1.)):
        result[name] = fn(rates, advanced.fit_shape(fn, fitted, actual, bound))
    return result
