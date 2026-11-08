"""Offline tests (no API calls): python -m unittest discover tests"""
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dixon_coles as dc  # noqa: E402
import goal_model as gm  # noqa: E402
import value_bets as vb  # noqa: E402
import sgo_client as sgo  # noqa: E402
import tracker  # noqa: E402
import lineup_watch as lw  # noqa: E402
import daily_picks as dp  # noqa: E402


class GoalModelTests(unittest.TestCase):
    def test_markets_from_matrix_consistent(self):
        p = gm.markets_from_matrix(gm.independent_matrix(1.6, 1.1))
        self.assertAlmostEqual(p["home_win"] + p["draw"] + p["away_win"], 1, places=6)
        self.assertAlmostEqual(p["home_over_0.5"], 1 - np.exp(-1.6), places=4)
        self.assertGreater(p["match_over_1.5"], p["match_over_2.5"])

    def test_fit_poisson_recovers_rates(self):
        truth = gm.markets_from_matrix(gm.independent_matrix(1.8, 0.9))
        lh, la = gm.fit_poisson_to_probs({k: truth[k] for k in ("home_win", "draw", "away_win",
                                                                "match_over_2.5", "btts")})
        self.assertAlmostEqual(lh, 1.8, delta=0.06)
        self.assertAlmostEqual(la, 0.9, delta=0.06)


class DixonColesTests(unittest.TestCase):
    def test_fit_recovers_strengths(self):
        rng = np.random.default_rng(1)
        teams = [f"T{i}" for i in range(10)]
        att = np.linspace(-0.4, 0.4, 10)
        dfn = -att * 0.5
        start = date(2025, 1, 1)
        matches = []
        for rnd in range(6):
            for i in range(10):
                for j in range(10):
                    if i == j:
                        continue
                    lh = np.exp(0.3 + att[i] + dfn[j])
                    la = np.exp(att[j] + dfn[i])
                    d = start + timedelta(days=rnd * 60 + i * 3 + j % 3)
                    matches.append({"date": d.isoformat(), "home": teams[i], "away": teams[j],
                                    "hg": int(rng.poisson(lh)), "ag": int(rng.poisson(la))})
        m = dc.fit(matches, "2026-01-01", xi=0.0)
        self.assertAlmostEqual(m.home, 0.3, delta=0.1)
        self.assertGreater(np.corrcoef(m.attack, att)[0, 1], 0.9)
        p = m.predict("T9", "T0")
        self.assertGreater(p["home_win"], 0.6)
        self.assertAlmostEqual(p["home_win"] + p["draw"] + p["away_win"], 1, places=6)

    def test_outcomes(self):
        o = dc.outcomes(2, 1)
        self.assertEqual((o["home_win"], o["match_over_2.5"], o["away_over_1.5"], o["btts"]), (1, 1, 0, 1))


class ValueBetTests(unittest.TestCase):
    def _event(self):
        def side(odd_id, opp, fair, book_odds, books):
            return {"oddID": odd_id, "opposingOddID": opp, "betTypeID": "ml3way", "sideID": "home",
                    "statID": "points", "statEntityID": "home", "periodID": "reg", "marketName": "3-Way Moneyline (Regulation)",
                    "fairOdds": fair, "fairOddsAvailable": True, "bookOdds": book_odds,
                    "bookOddsAvailable": True,
                    "byBookmaker": {b: {"odds": o, "available": True,
                                        "lastUpdatedAt": "2026-11-07T10:00:00Z"} for b, o in books.items()}}
        return {"eventID": "E1", "status": {"startsAt": "2026-11-07T20:00:00Z"},
                "teams": {"home": {"names": {"short": "H"}}, "away": {"names": {"short": "A"}}},
                "odds": {"points-home-reg-ml3way-home": side(
                    "points-home-reg-ml3way-home", "points-away-reg-ml3way-away+draw", "+100", "-110",
                    {"a": "-115", "b": "-110", "c": "+120"})}}

    def test_flags_outlier_book_only(self):
        rows = vb.find_value([self._event()], min_ev=0.03, min_books=3,
                             now="2026-11-07T10:30:00Z")
        self.assertEqual([r["book"] for r in rows], ["c"])
        self.assertAlmostEqual(rows[0]["ev"], 0.5 * 2.2 - 1, places=6)

    def test_book_filter(self):
        rows = vb.find_value([self._event()], min_ev=0.03, books=["a", "b"], now="2026-11-07T10:30:00Z")
        self.assertEqual(rows, [])


class DevigTests(unittest.TestCase):
    def test_power_devig(self):
        self.assertAlmostEqual(sgo.devig_pair(1.91, 1.91), 0.5, places=6)
        long = sgo.devig_pair(4.6, 1 + 100 / 600)
        short = sgo.devig_pair(1 + 100 / 600, 4.6)
        self.assertAlmostEqual(long + short, 1, places=6)
        self.assertLess(long, (1 / 4.6) / (1 / 4.6 + 600 / 700))  # below proportional


class SettleTests(unittest.TestCase):
    def test_three_way_and_totals(self):
        self.assertAlmostEqual(tracker.settle("ml3way", "home", None, 2, 1, None, 2.5), 1.5)
        self.assertEqual(tracker.settle("ml3way", "away+draw", None, 2, 1, None, 1.8), -1.0)
        self.assertAlmostEqual(tracker.settle("ou", "over", 2.5, 2, 1, 3, 1.9), 0.9)
        self.assertEqual(tracker.settle("ou", "under", 2.5, 2, 1, 3, 1.9), -1.0)
        self.assertEqual(tracker.settle("ou", "over", 3.0, 2, 1, 3, 1.9), 0.0)   # push

    def test_yes_no(self):
        self.assertAlmostEqual(tracker.settle("yn", "no", None, 0, 2, 0, 4.0), 3.0)
        self.assertEqual(tracker.settle("yn", "yes", None, 0, 2, 0, 1.3), -1.0)

    def test_quarter_lines_split(self):
        # over 2.25 with 2 goals: half on 2.0 pushes, half on 2.5 loses
        self.assertAlmostEqual(tracker.settle("ou", "over", 2.25, 1, 1, 2, 2.0), -0.5)
        # home -0.75 winning by 1: half on -0.5 wins, half on -1.0 pushes
        self.assertAlmostEqual(tracker.settle("sp", "home", -0.75, 1, 0, None, 2.0), 0.5)
        self.assertAlmostEqual(tracker.settle("sp", "away", 0.75, 1, 0, None, 2.0), -0.5)


class LineupTests(unittest.TestCase):
    def test_missing_regulars(self):
        squad = [{"player": n, "apps": a, "position": "", "goals": 0, "injured": False}
                 for n, a in [("Mohamed Salah", 30), ("Virgil van Dijk", 29), ("Alisson Becker", 28),
                              ("Cody Gakpo", 20), ("Unused Kid", 0)]]
        miss = lw.missing_regulars(squad, ["M. Salah", "V. van Dijk", "Alisson"], n_regulars=4)
        self.assertEqual([p["player"] for p in miss], ["Cody Gakpo"])


class DailyPicksTests(unittest.TestCase):
    def _book(self, name, h, d, a, o15, u15):
        return {"name": name, "bets": [
            {"id": 1, "values": [{"value": "Home", "odd": h}, {"value": "Draw", "odd": d},
                                 {"value": "Away", "odd": a}]},
            {"id": 12, "values": [{"value": "Home/Draw", "odd": "1.12"}, {"value": "Draw/Away", "odd": "2.4"},
                                  {"value": "Home/Away", "odd": "1.3"}]},
            {"id": 5, "values": [{"value": "Over 1.5", "odd": o15}, {"value": "Under 1.5", "odd": u15},
                                 {"value": "Over 2.25", "odd": "1.9"}, {"value": "Under 2.25", "odd": "1.9"}]}]}

    def test_consensus_median_and_best_price(self):
        entry = {"bookmakers": [self._book("A", "1.50", "4.2", "6.5", "1.20", "4.5"),
                                self._book("B", "1.52", "4.1", "6.2", "1.22", "4.3"),
                                self._book("Pinnacle", "1.55", "4.3", "6.6", "1.21", "4.6")]}
        c = dp.consensus(entry)
        self.assertIn(("dc_1X", None), c)
        self.assertNotIn(("match_over", 2.25), c)          # quarter lines skipped
        self.assertAlmostEqual(c[("match_over", 1.5)]["price"], 1.22)
        self.assertEqual(c[("match_over", 1.5)]["book"], "B")
        self.assertGreater(c[("dc_1X", None)]["fair"], 0.8)
        self.assertIsNotNone(c[("home_win", None)]["pinnacle"])

    def test_settle_and_outcome_prob(self):
        self.assertAlmostEqual(dp.settle("dc_1X", None, 1, 1, 1.15), 0.15)
        self.assertEqual(dp.settle("dnb_home", None, 0, 0, 1.3), 0.0)
        self.assertEqual(dp.settle("away_under", 1.5, 0, 2, 1.2), -1.0)
        self.assertAlmostEqual(dp.settle("match_over", 1.5, 2, 0, 1.25), 0.25)
        m = gm.independent_matrix(1.5, 1.0)
        mk = gm.markets_from_matrix(m)
        self.assertAlmostEqual(gm.outcome_prob(m, "match_over", 2.5), mk["match_over_2.5"], places=6)
        self.assertAlmostEqual(gm.outcome_prob(m, "dc_X2"), mk["draw"] + mk["away_win"], places=6)
        self.assertAlmostEqual(gm.outcome_prob(m, "home_under", 0.5), 1 - mk["home_over_0.5"], places=6)


if __name__ == "__main__":
    unittest.main()
