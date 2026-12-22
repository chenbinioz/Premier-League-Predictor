import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts import boost_ensemble as blend, boost_search as search, boost_trials as trials
from scripts.goal_models import grid_for, outcome_probs
from scripts.train_boost_trials import META, CALIBRATE, SELECT, EVALUATE
from scripts.train_models import labels
from src.diagnostics import score_rows


class BoostTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        self.frame = pd.DataFrame(rng.normal(size=(90, len(search.FEATURES))), columns=search.FEATURES)
        self.frame["Home_Congestion_Flag"] = rng.integers(0, 2, len(self.frame))
        self.frame["Away_Congestion_Flag"] = rng.integers(0, 2, len(self.frame))
        self.frame["Elo_Diff"] *= 100
        self.frame["Expected_Match_xG"] += 2.7
        self.frame["FTHG"] = [1, 1, 0] * 30
        self.frame["FTAG"] = [0, 1, 1] * 30
        self.p = rng.dirichlet([3, 2, 4], size=(90, len(blend.BASE)))

    def test_layers_and_no_market_inputs(self):
        seasons = [*search.TUNING, *META, CALIBRATE, SELECT, EVALUATE]
        self.assertEqual(seasons, sorted(set(seasons)))
        self.assertFalse(any("B365" in k or "Bookie" in k or "market" in k for k in search.FEATURES))
        frame = pd.DataFrame(dict(Season=["2022/23", "2023/24"],
                                  result_available_utc=["2023-09-01T00:00Z"] * 2,
                                  cutoff_utc=["2023-08-31T00:00Z"] * 2))
        with self.assertRaises(ValueError):
            search.split(frame, "2023/24")

    def test_joint_objective_and_consistent_grids(self):
        frame = self.frame.assign(Date="2024-08-01", Season=SELECT, HomeTeam="A", AwayTeam="B")
        original = np.stack([grid_for([1.8, 1.1])] * len(frame))
        p = self.p[:, 1]
        reconciled = blend.reconcile(original, p)
        np.testing.assert_allclose([outcome_probs(g) for g in reconciled], p)
        result = score_rows(frame, reconciled)
        losses = -np.log(p[np.arange(len(p)), labels(frame)]) + .5 * search.conditional_cost(frame, original)
        np.testing.assert_allclose(result.joint_objective, losses)
        with self.assertRaises(ValueError):
            blend.reconcile(original, p[:-1])

    def test_all_ensemble_and_calibration_methods_round_trip(self):
        params = blend.fit_ensemble(self.frame, self.p)
        self.assertAlmostEqual(sum(params["fixed"]), 1)
        outputs = blend.predict(self.frame, self.p, params)
        maps = {k: blend.fit_calibration(v, labels(self.frame)) for k, v in outputs.items()}
        saved = json.loads(json.dumps([params, maps]))
        variants = blend.variants(self.frame, self.p, *saved)
        self.assertEqual(len(variants), 21)
        for values in variants.values():
            self.assertTrue((values > 0).all())
            np.testing.assert_allclose(values.sum(axis=1), 1)
        for name, original in outputs.items():
            np.testing.assert_allclose(variants[name + "_raw"], original)
        changed = blend.predict(self.frame.assign(FTHG=5, FTAG=4), self.p, params)
        for k in outputs:
            np.testing.assert_allclose(changed[k], outputs[k])

    def test_early_stopping(self):
        entry = SimpleNamespace(state=SimpleNamespace(name="COMPLETE"), value=2.)
        self.assertFalse(search.plateau([entry] * 49))
        self.assertTrue(search.plateau([entry] * 50))
        better = SimpleNamespace(state=entry.state, value=1.9)
        self.assertFalse(search.plateau([entry] * 49 + [better]))

    def test_active_bundle_and_immutable_replay(self):
        bundle = trials.active()
        self.assertIsNotNone(bundle)
        grid = grid_for([1.5, 1.2])
        record = trials.forecast(bundle, self.frame.iloc[0].to_dict(), grid)
        self.assertEqual(record, trials.forecast(bundle, record["features"], grid))
        replayed = trials.replay(json.loads(json.dumps(record)), grid)
        self.assertGreaterEqual(len(replayed), 6)
        for name, target in record["outcomes"].items():
            key = f"ml_{name}_{record['version'][:12]}"
            np.testing.assert_allclose(outcome_probs(replayed[key]), target)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIsNone(trials.active(root))
            (root / "active.txt").write_text("../wrong")
            with self.assertRaises(ValueError):
                trials.active(root)
