from datetime import datetime, timedelta, timezone
import unittest

import numpy as np
import pandas as pd

from scripts.backtest_players import FIELDS, export_rates
from scripts import goal_models
from scripts.player_preview import forecast
from src.data.player_context import availability, managers, resolve, starters
from src.features.players import COLUMNS, Squad


NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)


def roster():
    positions = ["GK"] + ["DEF"] * 4 + ["MID"] * 4 + ["FWD"] * 2 + ["GK"]
    return [dict(dict.fromkeys(FIELDS, 0), id=i, pos=pos, starts=int(i < 11),
                 minutes=90 if i < 11 else 0) for i, pos in enumerate(positions)]


class PlayerTests(unittest.TestCase):
    def test_injury_replacement_and_chemistry(self):
        squad = Squad()
        for days in (14, 6, 3):
            squad.observe(NOW - timedelta(days=days), roster())
        normal = squad.lineup(NOW)
        self.assertEqual(normal["features"]["chemistry"], 1)
        self.assertEqual(normal["features"]["load7"], 11 * 180)
        self.assertEqual(normal["replacements"][0], 11)
        changed = squad.lineup(NOW, {0: 0})
        self.assertNotIn(0, changed["xi"])
        self.assertIn(11, changed["xi"])
        self.assertAlmostEqual(changed["features"]["chemistry"], 45 / 55)
        with self.assertRaises(ValueError):
            squad.lineup(NOW - timedelta(days=3))

    def test_duplicate_rows_and_unavailable_players(self):
        squad = Squad()
        with self.assertRaises(ValueError):
            squad.observe(NOW, roster() + roster())
        for status in ("i", "s", "u"):
            self.assertEqual(availability({"status": status}), 0)
        self.assertEqual(availability({"status": "d", "chance_of_playing_next_round": 75}), .75)

    def test_only_complete_and_timely_lineups_are_used(self):
        match = dict(date=NOW.isoformat(), status={"type": {"state": "pre"}})
        squads, sides = {}, []
        for club, side in (("A", "home"), ("B", "away")):
            squads[club] = {i: dict(first_name=club, second_name=chr(97+i), web_name=f"{club}{chr(97+i)}") for i in range(11)}
            sides.append(dict(homeAway=side, team={"displayName": club},
                              roster=[dict(starter=True, athlete={"displayName": f"{club} {chr(97+i)}"}) for i in range(11)]))
        summary = dict(header={"competitions": [match]}, rosters=sides)
        clubs = dict(home="A", away="B")
        before = NOW - timedelta(minutes=30)
        self.assertEqual(len(starters(summary, clubs, squads, NOW, before)), 2)
        self.assertFalse(starters(summary, clubs, squads, NOW, NOW))
        match["status"]["type"]["state"] = "post"
        self.assertFalse(starters(summary, clubs, squads, NOW, before))
        match["status"]["type"]["state"] = "pre"
        sides[1]["roster"].pop()
        self.assertFalse(starters(summary, clubs, squads, NOW, before))

    def test_ambiguous_names_and_manager_history(self):
        player = dict(first_name="José", second_name="Silva", web_name="Silva")
        self.assertIsNone(resolve({"displayName": "Jose Silva"}, {1: player, 2: player}))
        page = """<table><tr><th>Team</th><th>Manager</th></tr>
        <tr><td>Spurs</td><td>A Coach<sup>1</sup></td></tr></table>
        <table><tr><th>Team</th><th>Outgoing manager</th></tr>
        <tr><td>Spurs</td><td>Old</td><td>A Coach</td><td>10 August</td></tr></table>"""
        self.assertEqual(managers(page)["Tottenham"]["appointment"], "10 August")

    def test_exported_model_matches_training_pipeline(self):
        cols = goal_models.COLUMNS + COLUMNS
        frame = pd.DataFrame({col: range(8) for col in cols}).assign(FTHG=[1, 2, 0, 1]*2, FTAG=[0, 1]*4)
        expected = goal_models.predict_rates(goal_models.fit_rates(frame, cols), frame)
        result = forecast(export_rates(frame), frame.iloc[3].to_dict(), None)
        np.testing.assert_allclose(expected[3], result["rates"])
        self.assertNotIn("market", result)
