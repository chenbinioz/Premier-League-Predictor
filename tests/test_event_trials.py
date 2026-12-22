from collections import deque
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts import direct_goals, event_archive
from scripts.backtest_events import fit_mixture, predict_features
from scripts.goal_models import outcome_probs
from src.features.events import enrich, player_estimates


def side(offset):
    team = dict.fromkeys(("corner","free","set","cross","through","box","attempts","chance",
                          "npx","ppda","deep","save","concede"), 1.)
    team["players"] = [(offset, "GK", 90, 0)] + [(offset+i,"MC",90,.25) for i in range(1,11)]
    return team


class EventTests(unittest.TestCase):
    def test_delay_and_no_current_match_inputs(self):
        frame = pd.DataFrame(dict(Season="2020/21", HomeTeam=["A","A","A"], AwayTeam=["B","C","D"],
                                  Date=["2020-10-01","2020-10-02","2020-10-06"],
                                  cutoff_utc=["2020-09-30T12:00Z","2020-10-01T12:00Z","2020-10-05T12:00Z"],
                                  result_available_utc=["2020-10-01T15:00Z","2020-10-02T15:00Z","2020-10-06T15:00Z"]))
        events = {("2020/21","A",k): [side(0), side(11)] for k in "BCD"}
        events["2020/21","A","B"][0]["corner"] = 7.
        data = enrich(frame, events)
        self.assertEqual(data.corner_attack.iloc[:2].tolist(), [0.,0.])
        self.assertGreater(data.corner_attack.iloc[2], 0)
        events["2020/21","A","D"][0].update(npx=100, players=[])
        pd.testing.assert_frame_equal(data, enrich(frame, events))
        with self.assertRaises(ValueError):
            enrich(frame, events, delay=0)

    def test_keeper_proxy_uses_opposing_shots_only_for_full_match(self):
        home, away = side(0), side(11)
        away.update(save=6, concede=0)
        h = deque([(home,away)])
        self.assertGreater(player_estimates(h)[0], 0)
        home["players"][0] = (0, "GK", 42, 0)
        self.assertEqual(player_estimates(h)[0], 0)

    def test_archive_cache_integrity(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            p = root / "2017_shots.csv"
            p.write_bytes(b"data")
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.object(event_archive.requests,"get", side_effect=AssertionError("network")):
                self.assertEqual(event_archive.download(p.name, sha, root), sha)
                p.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    event_archive.download(p.name, sha, root)

    def test_grid_weights_use_aligned_joint_evidence(self):
        a = pd.DataFrame(dict(Season="2019/20", Date=["2019-09-01","2019-09-03"],
                              HomeTeam="A", AwayTeam=["B","C"], score_loss=2., outcome_loss=.8))
        b = a.assign(score_loss=3., outcome_loss=1.1)
        weights = fit_mixture({"form":a, "alternative":b})
        self.assertAlmostEqual(weights["form"], 1.)
        self.assertAlmostEqual(sum(weights.values()), 1.)
        with self.assertRaisesRegex(ValueError,"Misaligned"):
            fit_mixture({"form":a,"alternative":b.iloc[::-1]})

    def test_missing_group_is_not_imputed(self):
        frame = pd.DataFrame([{k: 1 for k in direct_goals.COLUMNS}])
        frame["save_gap"] = frame["keeper_change"] = np.nan
        with self.assertRaisesRegex(ValueError, "coverage"):
            predict_features(frame, frame, ["keeper"])

    def test_direct_grids_normalized_and_outcome_consistent(self):
        rng = np.random.default_rng(42)
        train = pd.DataFrame(rng.normal(size=(100,len(direct_goals.COLUMNS))),columns=direct_goals.COLUMNS)
        test = train.iloc[:3].copy()
        train["FTHG"], train["FTAG"] = rng.poisson(1.5,(2,len(train)))
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            grids = direct_goals.predict(train, test)
        finally:
            torch.set_num_threads(threads)
        self.assertEqual(len(grids), 7)
        for grid in grids.values():
            self.assertEqual(grid.shape,(3,13,13))
            self.assertTrue((grid >= 0).all())
            np.testing.assert_allclose(grid.sum(axis=(1,2)),1)
            for g in grid:
                self.assertAlmostEqual(outcome_probs(g)[1],np.trace(g))
                self.assertAlmostEqual(outcome_probs(g)[2],np.tril(g,-1).sum())
