from datetime import datetime, timedelta
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import forecast_cycle as cycle, target_models as target
from scripts.shot_coverage import inspect_game
from scripts.target_search import hit_objective
from scripts.trial_evaluation import leaderboard, settled


class TargetTests(unittest.TestCase):
    def test_hit_then_log_loss(self):
        labels = np.array([0, 0])
        one = hit_objective(np.array([[.51, .49], [0, 1]]), labels)
        none = hit_objective(np.array([[.49, .51], [.49, .51]]), labels)
        better = hit_objective(np.array([[.8, .2], [.49, .51]]), labels)
        self.assertLess(one[0], none[0])
        self.assertLess(better[0], one[0])

    def test_mixing_respects_outcomes_and_conditional_scores(self):
        cat = np.array([[.2, .3, .5], [.6, .1, .3]])
        for c, l in [(0, 0), (1, 1), (.4, .7)]:
            grids = target.grids([[1, 1], [2, 1]], [[2, 1], [1, 2]], [[1, 2], [1, 1]],
                                 cat, dict(catboost=c, lightgbm=l))
            result = grids["combined"]
            form, light = grids["form"], grids["lightgbm"]
            np.testing.assert_allclose(result.sum(axis=(1, 2)), 1)
            np.testing.assert_allclose(target.probabilities(result),
                                       (1-c)*target.probabilities(form) + c*cat)
            # The conditional chance of a 1-1 draw should depend only on the score weight.
            def draw_share(g):
                return g[:, 1, 1] / target.probabilities(g)[:, 1]
            np.testing.assert_allclose(draw_share(result), (1-l)*draw_share(form) + l*draw_share(light))

    def test_lock_replays_without_models_and_compares_on_matched_fixtures(self):
        bundle = target.active()
        meta = bundle[0]
        now = datetime.fromisoformat(meta["fitted_at"]) + timedelta(minutes=2)
        inputs = dict.fromkeys(target.INPUTS, .1)
        state = {k: {} for k in cycle.EMPTY}
        row = dict(match_id=9, home_team="A", away_team="B", schedule_status="scheduled",
                   kickoff_at=(now + timedelta(hours=1)).isoformat(), status="pending")
        with patch.object(cycle, "now", return_value=now):
            for expected in (True, False):
                self.assertEqual(cycle.lock(state, row, "target", inputs, now.strftime("%Y-%m"),
                                            None, now.isoformat(), now, target=bundle), expected)
        state = json.loads(json.dumps(state))
        self.assertEqual(settled(state, [row])[1]["pending"], 1)
        record = next(iter(state["forecasts"].values()))
        replay = target.replay(record["target"])
        predicted = target.grids(*target.predict(bundle, pd.DataFrame([inputs])), meta["weights"])
        self.assertEqual(len(replay), 5)
        for name, matrix in predicted.items():
            np.testing.assert_allclose(replay[f"target_{name}_{meta['version'][:12]}"], matrix[0])
        row.update(status="completed", home_goals=2, away_goals=1,
                   result_observed_at=(now + timedelta(hours=4)).isoformat())
        board = leaderboard(state, [row], {9: {"joint_objective": 2}})
        self.assertEqual(len(board["matched_to_form"]), 4)
        for name, comparison in board["matched_to_form"].items():
            self.assertEqual(comparison["candidate"]["n"], 1)
            self.assertEqual(comparison["form"]["n"], 1)
            self.assertEqual(board["matched_to_production"][name]["production"]["n"], 1)
        record["target"]["light"][0] += .1
        with self.assertRaisesRegex(ValueError, "changed"):
            settled(state, [row])


class ShotTests(unittest.TestCase):
    def setUp(self):
        time = "2026-12-01T15:00:00+00:00"
        self.row = dict(home_team="Arsenal", away_team="Chelsea", home_goals=0, away_goals=0,
                        home_shots=1, away_shots=0, kickoff_at=time)
        teams = [dict(homeAway=side, score="0", team=dict(displayName=name),
                      statistics=[dict(name="totalShots", displayValue=shots)])
                 for side, name, shots in [("home", "Arsenal", "1"), ("away", "Chelsea", "0")]]
        game = dict(date=time, competitors=teams, status=dict(type=dict(completed=True)))
        self.play = dict(id="1", type=dict(text="Penalty - Hit Woodwork"), team=teams[0]["team"],
                         fieldPositionX=80, fieldPositionY=50)
        self.data = dict(header=dict(id="42", competitions=[game]), boxscore=dict(teams=teams),
                         commentary=[dict(play=self.play)])

    def test_penalty_off_woodwork_and_incomplete_coordinates(self):
        self.assertTrue(inspect_game(self.row, self.data)["accepted"])
        del self.play["fieldPositionX"]
        self.assertFalse(inspect_game(self.row, self.data)["accepted"])

    def test_wrong_team_totals_and_duplicate_ids(self):
        self.row.update(home_shots=0, away_shots=1)
        result = inspect_game(self.row, self.data)
        self.assertFalse(result["accepted"])
        self.assertEqual(set(result["mismatches"]), {"Arsenal", "Chelsea"})
        self.data["commentary"].append(dict(play=self.play))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inspect_game(self.row, self.data)
