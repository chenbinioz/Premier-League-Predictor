import unittest

import pandas as pd

from scripts.backtest_xg import enrich, match_archive
from src.features.expected_goals import ExpectedGoals


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame([dict(Season="2015/16", Date="2015-11-02", HomeTeam="Tottenham",
                                      AwayTeam="Aston Villa", FTHG=3, FTAG=1)])
        self.table = pd.DataFrame([
            dict(team="Tottenham", home_away="h", goals_for=3, goals_against=1,
                 xG=2., xGA=.7, npxG=1.2, npxGA=.7),
            dict(team="Aston Villa", home_away="a", goals_for=1, goals_against=3,
                 xG=.7, xGA=2., npxG=.7, npxGA=1.2)
        ]).assign(season="2015/16", date="2015-11-03")

    def test_joint_next_day_match_keeps_local_date(self):
        records, count = match_archive(self.raw, self.table)
        self.assertEqual(count, 1)
        self.assertEqual(records["2015/16", "2015-11-02", "Tottenham", "Aston Villa"]["xg"], (2., .7))

    def test_reject_disagreement_or_duplicate(self):
        for field, value in (("xGA", 0), ("goals_for", 2), ("date", "2015-11-04"), ("npxG", -1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = self.table.copy()
                changed.loc[1, field] = value
                match_archive(self.raw, changed)
        with self.assertRaises(ValueError):
            match_archive(self.raw, pd.concat([self.table, self.table]))

    def test_no_early_or_current_result_leakage(self):
        frame = pd.DataFrame(dict(Season=["2020/21"] * 3, Date=["2020-10-01", "2020-10-02", "2020-10-04"],
                                  HomeTeam=["A"] * 3, AwayTeam=["B", "C", "D"],
                                  result_available_utc=["2020-10-01T18:00Z", "2020-10-02T18:00Z",
                                                        "2020-10-04T18:00Z"],
                                  cutoff_utc=["2020-09-30T15:00Z", "2020-10-01T15:00Z", "2020-10-03T15:00Z"]))
        observations = {("2020/21", "2020-10-01", "A", "B"): dict(xg=(3., .2), goals=(1, 0)),
                        ("2020/21", "2020-10-02", "A", "C"): dict(xg=(3., .2), goals=(1, 0))}
        result = enrich(frame, observations, 24)
        self.assertEqual(list(result.xg_attack[:2]), [0., 0.])
        self.assertGreater(result.xg_attack.iloc[2], 0.)
        self.assertEqual(enrich(frame, observations, 72).xg_attack.iloc[2], 0.)

    def test_observations_are_symmetric_and_validate_xg(self):
        state = ExpectedGoals()
        state.observe("A", "B", (2., 1.), (2, 0), shots=(10, 0))
        self.assertAlmostEqual(state.features("A", "B")["xg_adjusted_attack"], 1 / 6)
        self.assertAlmostEqual(state.features("A", "B")["xg_adjusted_defence"], -1 / 6)
        for bad in (None, -1., float("nan")):
            with self.assertRaises(ValueError):
                state.observe("A", "B", (bad, 1.), (1, 0))
