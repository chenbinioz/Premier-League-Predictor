import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.diagnose_predictions import appearances, challengers, recency_weights, trial_comparison
from scripts.goal_models import grid_for
from src.diagnostics import (calibration, compare, diagnostics, market_benchmark,
                             outcome_rows, score_rows, summarize)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Date": ["2025-08-01", "2025-08-08", "2025-08-15"], "Season": "2025/26",
            "HomeTeam": ["A", "B", "A"], "AwayTeam": ["B", "C", "C"],
            "FTHG": [0, 2, 1], "FTAG": [1, 2, 0], "Home_Congestion_Flag": 0,
            "Away_Congestion_Flag": [1, 0, 1], "Elo_Diff": [-100, 0, 200],
            "Expected_Match_xG": [2, 3, 2.5], "cutoff_utc": "2025-07-30T00:00:00Z",
        })
        self.frame["appearance"] = appearances(self.frame)
        self.probs = np.array([[.6, .3, .1], [.1, .4, .5], [.1, .2, .7]])
        self.grid = grid_for([1.4, 1.1])
        self.rows = score_rows(self.frame, [self.grid] * 3, self.probs)

    def test_separate_blended_outcome_and_neural_score(self):
        row = self.rows.iloc[0]
        self.assertAlmostEqual(row.outcome_loss, -np.log(.6))
        self.assertAlmostEqual(row.score_loss, -np.log(self.grid[0, 1]))
        self.assertAlmostEqual(row.joint_objective, (row.outcome_loss + row.score_loss) / 2)
        self.assertEqual(summarize(self.rows)["accuracy"], 2/3)
        draws = calibration(self.rows)["draw"]
        self.assertEqual((draws["actual"], draws["picks"]), (1, 0))
        self.assertAlmostEqual(draws["mean_probability"], .3)

    def test_segments_and_bias(self):
        self.assertEqual(self.frame.appearance.tolist(), [1, 1.5, 2])
        report = diagnostics(self.rows, self.frame, {"2024/25": {"A", "B"}})
        self.assertEqual(report["segments"]["promotion"]["promoted involved"]["n"], 2)
        self.assertAlmostEqual(report["segments"]["club"]["B"]["win_probability_bias"], (.6 - 1 + .5)/2)
        self.assertAlmostEqual(sum(g["expected"] for g in report["total_goal_distribution"].values()), 1)
        self.assertAlmostEqual(report["summary"]["total_bias"], report["expected_goals"] - 2)

    def test_market_only_scores_same_fixtures(self):
        model = {"blend": self.rows}
        self.assertEqual(market_benchmark(self.frame, model, [None] * 3), {"n": 0})
        result = market_benchmark(self.frame, model, [None, [.2, .6, .2], None])
        self.assertEqual(result["scores"]["market"]["accuracy"], 1)
        self.assertEqual(result["scores"]["blend"]["accuracy"], 0)
        self.assertNotIn("score_loss", result["scores"]["market"])
        with self.assertRaises(ValueError):
            market_benchmark(self.frame, {"blend": self.rows.iloc[::-1]}, list(self.probs))

    def test_paired_weekly_delta(self):
        other = self.rows.iloc[1:].copy()
        other["score_loss"] += .25
        result = compare({"base": self.rows, "other": other}, "base")["score_loss"]["other"]
        self.assertEqual(result["n"], 2)
        np.testing.assert_allclose(result["interval_95"], [.25, .25])

    def test_training_cutoff_and_ignored_market_inputs(self):
        train = self.frame.assign(Season="2024/25", result_available_utc="2025-07-30T00:00:00Z")
        with self.assertRaises(ValueError):
            challengers(train, self.frame, locked=True)
        train["result_available_utc"] = "2025-05-01T00:00:00Z"
        plain = challengers(train, self.frame, locked=True)
        odds = challengers(train.assign(B365H=8.), self.frame.assign(B365H=1.2), locked=True)
        for key in plain:
            pd.testing.assert_frame_equal(plain[key], odds[key])

    @patch("scripts.diagnose_predictions.distributions")
    @patch("scripts.diagnose_predictions.settled")
    def test_live_trial_matches_only_common_fixtures(self, settled, distributions):
        data = SimpleNamespace(ledger={"forecasts": {}}, games=self.frame)
        probs = dict(away=.2, draw=.3, home=.5)
        record = dict(predictions={"form": {"probabilities": probs}}, stage="early")
        settled.return_value = ([(record, {"match_id": 4}), (record, {"match_id": 2})], {})
        distributions.return_value = {"form": grid_for([1.3, 1.1], [.2, .3, .5])}
        frame = self.frame.assign(match_id=[1, 2, 3])
        matched = trial_comparison(data, frame, self.rows)["matched"]["form"]
        self.assertEqual(matched["candidate"]["n"], 1)
        self.assertEqual(matched["production"]["accuracy"], 0)
        self.assertAlmostEqual(matched["candidate"]["outcome_loss"], -np.log(.3))
        probs["away"] = .4
        with self.assertRaises(ValueError):
            trial_comparison(data, frame, self.rows)

    def test_recency_and_rejected_invalid_probabilities(self):
        weights = recency_weights(pd.Series(["2022/23", "2025/26"]))
        np.testing.assert_allclose(weights, [.5, 1.])
        with self.assertRaises(ValueError):
            outcome_rows(self.frame, self.probs * 2)
        with self.assertRaises(ValueError):
            score_rows(self.frame, [self.grid * 2] * 3)
