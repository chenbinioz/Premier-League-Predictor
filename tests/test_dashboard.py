import unittest

import numpy as np
import pandas as pd

from src.dashboard import formation, grid_summary, result_grid, sample_scores, score_hits, simulate_table


class DashboardTests(unittest.TestCase):
    def test_outcome_weights_preserve_score_ratios(self):
        grid = np.arange(1, 170, dtype=float).reshape(13, 13)
        probs = [.6, .25, .15]
        adjusted = result_grid(grid, probs)
        summary = grid_summary(adjusted)
        np.testing.assert_allclose([summary[k] for k in ("Home", "Draw", "Away")], probs)
        self.assertAlmostEqual(adjusted[12, 1] / adjusted[2, 0], grid[12, 1] / grid[2, 0])
        self.assertAlmostEqual(adjusted.sum(), 1)

    def test_sampling_preserves_home_and_away(self):
        grid = np.zeros((13, 13))
        grid[9, 1] = 1
        np.testing.assert_array_equal(sample_scores(grid, 10, 42), [[9, 1]] * 10)
        self.assertEqual(grid_summary(grid)["Goals"], 10)

    def test_season_keeps_results_and_awards_points(self):
        table = pd.DataFrame(dict(Club=list("ABCDEFGH"), Pts=[10, 9, 8, 4, 3, 2, 1, 0], GD=0, GF=0))
        before = table.copy()
        grids = [np.array([[0, 1], [0, 0]]), np.eye(2) / 2]
        result, ranks = simulate_table(table, [("A", "B"), ("C", "D")], grids, 100, 1)
        pd.testing.assert_frame_equal(table, before)
        self.assertEqual(result.set_index("Club").Projected.to_dict(), dict(zip("ABCDEFGH", [10,12,9,5,3,2,1,0])))
        self.assertTrue((ranks[:, 1] == 1).all())
        for column, total in [("Title %", 100), ("Top 4 %", 400), ("Relegation %", 300)]:
            self.assertAlmostEqual(result[column].sum(), total)

    def test_formation_constraints(self):
        roles = ["GK"] + ["DEF"] * 4 + ["MID"] * 3 + ["FWD"] * 3 + ["GK"]
        roster = {i: {"pos": role} for i, role in enumerate(roles)}
        self.assertEqual(formation(roster, list(range(11))), "4–3–3")
        for ids in [list(range(10)), list(range(10)) + [0], list(range(10)) + [11]]:
            with self.assertRaises(ValueError):
                formation(roster, ids)

    def test_score_hits_exclude_missing_predictions(self):
        self.assertEqual(score_hits("1 - 0 • 2 - 1 • 0 - 0", 2, 1), (0, 1))
        self.assertEqual(score_hits("2–1 | 1-1 | 0-0", 2, 1), (1, 1))
        self.assertTrue(np.isnan(score_hits(None, 1, 1)).all())
        self.assertTrue(np.isnan(score_hits("1-1", 1, 1)[1]))
