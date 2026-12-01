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


class AccaTests(unittest.TestCase):
    def test_generic_quotes_pairs_markets(self):
        import acca
        bk = {"name": "X", "bets": [
            {"name": "Home/Away", "values": [{"value": "Home", "odd": "3.35"}, {"value": "Away", "odd": "1.34"}]},
            {"name": "Over/Under", "values": [{"value": "Over 213.5", "odd": "1.90"}, {"value": "Under 213.5", "odd": "1.90"},
                                              {"value": "Over 214", "odd": "1.95"}, {"value": "Under 214", "odd": "1.85"}]},
            {"name": "Asian Handicap", "values": [{"value": "Home +5.5", "odd": "1.80"}, {"value": "Away -5.5", "odd": "2.00"},
                                                  {"value": "Home -3", "odd": "1.9"}]}]}
        q = acca.generic_quotes(bk, "basketball")
        self.assertAlmostEqual(q[("ha", "home")]["fair"] + q[("ha", "away")]["fair"], 1, places=6)
        self.assertIn("incl. OT", q[("ha", "away")]["label"])
        self.assertAlmostEqual(q[("Over/Under", "over", 213.5)]["fair"], 0.5, places=6)
        self.assertNotIn(("Over/Under", "over", 214.0), q)  # whole lines can push
        self.assertFalse(any(k[0] == "ah" for k in q))  # handicap data unreliable

    def test_consensus_uses_second_best_price(self):
        import acca
        mk = lambda name, h, a: {"name": name, "bets": [{"name": "Home/Away", "values": [
            {"value": "Home", "odd": h}, {"value": "Away", "odd": a}]}]}
        entry = {"bookmakers": [mk("A", "1.30", "3.5"), mk("B", "1.32", "3.4"), mk("C", "1.60", "2.4")]}
        home = next(c for c in acca.consensus(entry, "hockey") if c["label"].startswith("{home}"))
        self.assertEqual((home["best"], home["book"], home["price"]), (1.60, "C", 1.32))

    def test_build_slip_hits_range(self):
        import acca
        legs = [{"fair": 0.80, "price": 1.30}, {"fair": 0.75, "price": 1.40}, {"fair": 0.70, "price": 1.45},
                {"fair": 0.85, "price": 1.20}, {"fair": 0.72, "price": 1.50}, {"fair": 0.78, "price": 1.35},
                {"fair": 0.74, "price": 1.40}]
        slip = acca.build_slip(legs, 5, 7)
        odds = 1.0
        for l in slip:
            odds *= l["price"]
        self.assertTrue(5 <= odds <= 7, odds)
        self.assertEqual(len(acca.build_slip(legs, 5, 7, max_legs=2)), 2)


class AccaSettleTests(unittest.TestCase):
    def test_scores_per_sport(self):
        import acca
        hockey = {"scores": {"home": 2, "away": 3},
                  "periods": {"first": "0-1", "second": "1-0", "third": "1-1", "overtime": "0-0", "penalties": "1-2"}}
        sc = acca.scores("hockey", hockey)
        self.assertEqual((sc["final"], sc["reg"]), ((2, 3), (2, 2)))
        self.assertEqual(acca.settle_leg("hockey", ["3w", "home"], sc), 0)   # Zemgale: lost in regulation
        self.assertEqual(acca.settle_leg("hockey", ["dc", "1X"], sc), 1)
        self.assertEqual(acca.settle_leg("hockey", ["ha", "away"], sc), 1)
        bb = {"scores": {"home": {"over_time": 10, "total": 110}, "away": {"over_time": 5, "total": 105}}}
        sc = acca.scores("basketball", bb)
        self.assertEqual(sc["reg"], (100, 100))
        self.assertEqual(acca.settle_leg("basketball", ["Over/Under", "over", 214.5], sc), 1)
        vb = {"scores": {"home": 0, "away": 3}, "periods": {"first": {"home": 19, "away": 25},
              "second": {"home": 23, "away": 25}, "third": {"home": 20, "away": 25}, "fourth": {"home": None, "away": None}}}
        sc = acca.scores("volleyball", vb)
        self.assertEqual(acca.settle_leg("volleyball", ["Over/Under", "under", 3.5], sc), 1)       # 3 sets
        self.assertEqual(acca.settle_leg("volleyball", ["Total - Home", "over", 60.5], sc), 1)     # 62 points
        fb = {"fixture": {}, "score": {"fulltime": {"home": 2, "away": 0}}}
        sc = acca.scores("football", fb)
        self.assertEqual(acca.settle_leg("football", ["match_over", 2.5], sc), 0)                 # Ibiza leg
        self.assertIsNone(acca.settle_leg("football", ["dnb_home", None], acca.scores("football",
                          {"score": {"fulltime": {"home": 1, "away": 1}}})))

    def test_family(self):
        import acca
        self.assertEqual(acca.family("football", ("away_over", 0.5)), "team total over")
        self.assertEqual(acca.family("hockey", ("3w", "home")), "win (regulation)")
        self.assertEqual(acca.family("basketball", ("Over/Under", "under", 210.5)), "total under")


class AccaStatTests(unittest.TestCase):
    BK = {"name": "Bet365", "bets": [
        {"id": 45, "name": "Corners Over Under", "values": [
            {"value": "Over 9", "odd": "1.80"}, {"value": "Under 9", "odd": "2.00"},
            {"value": "Over 9.5", "odd": "2.00"}, {"value": "Under 9.5", "odd": "1.73"}]},
        {"id": 57, "name": "Home Corners Over/Under", "values": [
            {"value": "Over 4.5", "odd": "2.00"}, {"value": "Under 4.5", "odd": "1.73"}]},
        {"id": 55, "name": "Corners 1x2", "values": [
            {"value": "Home", "odd": "1.91"}, {"value": "Draw", "odd": "8.00"}, {"value": "Away", "odd": "2.10"}]},
        {"id": 211, "name": "Total Shots", "values": [
            {"value": "Over 27.5", "odd": "1.83"}, {"value": "Under 27.5", "odd": "1.83"}]}]}

    def test_stat_quotes(self):
        import acca
        q = acca.stat_quotes(self.BK)
        self.assertNotIn(("corners_match_over", 9.0), q)  # whole lines can push
        o, u = q[("corners_match_over", 9.5)], q[("corners_match_under", 9.5)]
        self.assertAlmostEqual(o["fair"] + u["fair"], 1, places=6)
        self.assertEqual(o["label"], "Total corners over 9.5")
        self.assertEqual(q[("corners_home_under", 4.5)]["label"], "{home} corners under 4.5")
        p = [q[(f"corners_1x2_{s}", None)]["fair"] for s in ("home", "draw", "away")]
        self.assertAlmostEqual(sum(p), 1, places=6)
        self.assertAlmostEqual(q[("shots_match_over", 27.5)]["fair"], 0.5, places=6)
        self.assertEqual(acca.family("football", ("corners_home_under", 4.5)), "corners team total under")
        self.assertEqual(acca.family("football", ("sot_1x2_draw", None)), "shots on target 1x2 draw")
        self.assertEqual(acca.family("football", ("match_over", 2.5)), "total over")

    def test_single_book_stat_logged_not_main(self):
        import acca
        c = {tuple(x["key"]): x for x in acca.consensus({"bookmakers": [self.BK]}, "football")}
        shots = c[("shots_match_over", 27.5)]
        self.assertEqual((shots["n_books"], shots["price"]), (1, 1.83))

    def test_match_stats_and_settle(self):
        import acca
        fx = {"teams": {"home": {"id": 798}, "away": {"id": 713}}, "score": {"fulltime": {"home": 1, "away": 1}}}
        st = lambda tid, c, s, g: {"team": {"id": tid}, "statistics": [
            {"type": "Corner Kicks", "value": c}, {"type": "Total Shots", "value": s}, {"type": "Shots on Goal", "value": g}]}
        resp = [st(713, 3, 14, 4), st(798, 8, 16, 7)]  # away listed first: must be swapped
        stats = acca.match_stats(fx, resp)
        self.assertEqual(stats, {"corners": (8, 3), "shots": (16, 14), "sot": (7, 4)})
        sc = {**acca.scores("football", fx), "stats": stats}
        self.assertEqual(acca.settle_leg("football", ["corners_match_over", 10.5], sc), 1)   # 11
        self.assertEqual(acca.settle_leg("football", ["corners_away_under", 3.5], sc), 1)
        self.assertEqual(acca.settle_leg("football", ["shots_match_under", 27.5], sc), 0)    # 30
        self.assertEqual(acca.settle_leg("football", ["sot_1x2_home", None], sc), 1)
        self.assertEqual(acca.settle_leg("football", ["corners_1x2_draw", None], sc), 0)
        self.assertIsNone(acca.settle_leg("football", ["corners_match_over", 9.5], acca.scores("football", fx)))
        self.assertEqual(acca.match_stats(fx, [st(798, None, 16, 7), st(713, 3, 14, 4)]),
                         {"shots": (16, 14), "sot": (7, 4)})


class ParlayClientTests(unittest.TestCase):
    EVENT = {
        "commence_time": "2026-11-21T15:00:00Z", "home_team": "Arsenal", "away_team": "Chelsea",
        "bookmakers": [
            {"key": "pinnacle_delayed", "last_update": "2026-11-21T10:00:00Z", "markets": [
                {"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 1.9}, {"name": "Draw", "price": 3.6},
                                            {"name": "Chelsea", "price": 4.4}]},
                {"key": "totals", "outcomes": [{"name": "Over", "price": 1.95, "point": 2.5},
                                               {"name": "Under", "price": 1.9, "point": 2.5}]}]},
            {"key": "bet365", "last_update": "2026-11-21T10:00:00Z", "markets": [
                {"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 1.85}, {"name": "Chelsea", "price": 4.2}]}]},
            {"key": "unibet", "last_update": "2026-11-19T10:00:00Z", "markets": [  # stale
                {"key": "totals", "outcomes": [{"name": "Over", "price": 1.9, "point": 2.5},
                                               {"name": "Under", "price": 1.9, "point": 2.5}]}]},
        ]}

    def test_conversion_feeds_daily_picks(self):
        import parlay_client as pa
        from datetime import datetime, timezone
        books = pa.to_aps_bookmakers(self.EVENT, now=datetime(2026, 11, 21, 12, tzinfo=timezone.utc))
        self.assertEqual([b["name"] for b in books], ["Pinnacle"])  # bet365 2-way h2h skipped, unibet stale
        q = dp.book_quotes(books[0])
        self.assertAlmostEqual(q[("home_win", None)]["price"], 1.9)
        self.assertAlmostEqual(q[("home_win", None)]["fair"] + q[("draw", None)]["fair"]
                               + q[("away_win", None)]["fair"], 1, places=6)
        self.assertIn(("match_over", 2.5), q)

    def test_merge_skips_existing_books_and_match(self):
        import parlay_client as pa
        entry = {"bookmakers": [{"name": "Bet365", "bets": []}]}
        merged = pa.merge(entry, [{"name": "bet365", "bets": [1]}, {"name": "Pinnacle", "bets": [1]}])
        self.assertEqual([b["name"] for b in merged["bookmakers"]], ["Bet365", "Pinnacle"])
        self.assertIs(pa.find_event([self.EVENT], "Arsenal FC", "Chelsea", "2026-11-21T15:00:00+00:00"), self.EVENT)
        self.assertIsNone(pa.find_event([self.EVENT], "Arsenal", "Chelsea", "2026-11-22T15:00:00+00:00"))


class BettingDataClientTests(unittest.TestCase):
    EVENT = {
        "event_id": "x", "home_team": "Boston Celtics", "away_team": "Orlando Magic",
        "start_time": "2026-11-17T00:00:00Z",
        "books": [
            {"book": "draftkings", "market": "h2h", "updated_at": "2026-11-16T20:00:00Z",
             "outcomes": [{"name": "Boston Celtics", "price": 1.28}, {"name": "Orlando Magic", "price": 3.85}]},
            {"book": "fanduel", "market": "h2h", "updated_at": "2026-11-15T20:00:00Z",   # stale
             "outcomes": [{"name": "Boston Celtics", "price": 1.27}, {"name": "Orlando Magic", "price": 3.9}]},
            {"book": "betmgm", "market": "h2h", "updated_at": "2026-11-16T20:00:00Z",
             "outcomes": [{"name": "Boston Celtics", "price": 1.29}]},                    # one side only
        ]}

    def test_conversion_feeds_acca_consensus(self):
        import acca
        import bettingdata_client as bd
        from datetime import datetime, timezone
        books = bd.to_aps_bookmakers(self.EVENT, now=datetime(2026, 11, 16, 22, tzinfo=timezone.utc))
        self.assertEqual([b["name"] for b in books], ["DraftKings"])
        q = acca.generic_quotes(books[0], "basketball")
        self.assertAlmostEqual(q[("ha", "home")]["price"], 1.28)
        self.assertAlmostEqual(q[("ha", "home")]["fair"] + q[("ha", "away")]["fair"], 1, places=6)

    def test_league_mapping_and_match(self):
        import bettingdata_client as bd
        self.assertEqual(bd.sport_key("basketball", "NBA"), "basketball_nba")
        self.assertIsNone(bd.sport_key("basketball", "NBA - G League"))
        self.assertIsNone(bd.sport_key("hockey", "NHL"))
        self.assertIs(bd.find_event([self.EVENT], "Boston Celtics", "Orlando Magic",
                                    "2026-11-17T00:00:00+00:00"), self.EVENT)
        self.assertIsNone(bd.find_event([self.EVENT], "Boston Celtics", "Orlando Magic",
                                        "2026-11-18T00:30:00+00:00"))


class FootballDataEloTests(unittest.TestCase):
    CSV = ("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,PSCH,PSCD,PSCA,PC>2.5,PC<2.5,AvgCH,AvgCD,AvgCA\n"
           "E0,15/08/2025,20:00,Liverpool,Bournemouth,4,2,H,1.30,6.0,10.0,1.45,2.85,1.28,5.8,9.5\n"
           "E0,16/08/25,15:00,Wolves,Man City,0,4,A,,,,,,6.2,4.6,1.5\n")

    def test_parse_closing_prices(self):
        import football_data as fd
        rows = fd.parse(self.CSV, "EPL", "2526")
        self.assertEqual([r["date"] for r in rows], ["2025-08-15", "2025-08-16"])
        a, b = rows
        self.assertEqual(a["close_src"], "pinnacle")
        self.assertAlmostEqual(a["close"]["home_win"] + a["close"]["draw"] + a["close"]["away_win"], 1, places=6)
        self.assertLess(a["close"]["home_win"], 1 / 1.30)  # margin removed
        self.assertIn("match_over_2.5", a["close"])
        self.assertEqual(b["close_src"], "average")      # Pinnacle missing -> market average
        self.assertNotIn("match_over_2.5", b["close"])

    def test_elo_draw_moves_ratings_and_probs_sum(self):
        import elo
        r = elo.Elo()
        r.diff("A", "B", "2122")
        r.update("A", "B", 1, 1)  # home side expected to win -> a draw costs it rating
        self.assertLess(r.ratings["A"], elo.START)
        self.assertAlmostEqual(r.ratings["A"] + r.ratings["B"], 2 * elo.START)
        r.diff("C", "D", "2223")  # promoted side in a later season starts low
        self.assertLessEqual(r.ratings["C"], elo.START)
        p = elo.OrderedLogit().predict(150)
        self.assertAlmostEqual(sum(p.values()), 1, places=9)
        self.assertGreater(p["home_win"], elo.OrderedLogit().predict(0)["home_win"])

    def test_ordered_logit_fit_recovers_rates(self):
        import elo
        rng = np.random.default_rng(0)
        true = elo.OrderedLogit(c1=-0.9, c2=0.4, b=0.6)
        pairs = []
        for d in rng.normal(0, 150, 4000):
            p = true.predict(d)
            pairs.append((d, int(rng.choice([0, 1, 2], p=[p["away_win"], p["draw"], p["home_win"]]))))
        fit = elo.OrderedLogit().fit(pairs)
        self.assertAlmostEqual(fit.b, 0.6, delta=0.06)
        self.assertAlmostEqual(fit.c2 - fit.c1, 1.3, delta=0.1)


class PolymarketTests(unittest.TestCase):
    def test_probs_and_gap_report(self):
        import parlay_client as pa
        ev = {"home_team": "Chelsea", "away_team": "Leeds", "bookmakers": [{"key": "polymarket", "markets": [
            {"key": "h2h", "outcomes": [{"name": "Chelsea", "price": 1.926}, {"name": "Leeds", "price": 4.17},
                                        {"name": "Draw", "price": 3.85}]}]}]}
        p = pa.polymarket_probs(ev)
        self.assertAlmostEqual(sum(p.values()), 1, places=6)
        self.assertGreater(p["home_win"], p["draw"])
        self.assertEqual(pa.to_aps_bookmakers(ev), [])  # excluded from the consensus
        by_match = {(f"aps:{i}", "home_win"): {"polymarket": {"prob": 0.5 + (0.05 if i % 2 else -0.05)},
                                               "bk_consensus": {"prob": 0.5, "outcome": i % 2}}
                    for i in range(40)}
        txt = tracker.polymarket_gap(by_match)
        self.assertIn("slope", txt)
        self.assertIn("do not use", txt)  # n < GAP_MIN_N


class ReplacementTests(unittest.TestCase):
    def test_replacement_from_other_fixture_within_gap(self):
        mk = lambda fid, fair, ev: {"fixture_id": fid, "fair": fair, "ev": ev}
        picks = [mk(1, 0.84, 0.01), mk(2, 0.90, 0.00)]
        pool = picks + [mk(1, 0.83, 0.05), mk(3, 0.82, 0.02), mk(4, 0.85, 0.03), mk(5, 0.95, 0.10)]
        alts = dp.replacements(picks, pool)
        self.assertEqual(alts[id(picks[0])]["fixture_id"], 4)   # same fixture excluded, best EV within 3pp
        self.assertNotIn(id(picks[1]), alts)                     # 0.95 is >3pp away; fixtures 3/4 too far


class TopSinglesTests(unittest.TestCase):
    def test_band_one_per_game_ev_cap_and_alt(self):
        import acca
        from datetime import datetime, timezone
        from unittest import mock

        def leg(sport, gid, fair, price, books=5, key=("home_win", None)):
            g = {"id": gid, "kickoff": datetime(2026, 11, 17, 19, tzinfo=timezone.utc), "league": "L",
                 "country": "", "home": f"H{gid}", "away": f"A{gid}", "status": "NS", "league_id": 0}
            return {"sport": sport, "game": g, "key": key, "fair": fair, "price": price, "best": price,
                    "book": "B", "n_books": books, "pick": "Home", "market": "M", "label": "Home",
                    "pinnacle": None, "spread": 0.01, "major": True}

        logged = [leg("basketball", 1, 0.86, 1.18), leg("basketball", 1, 0.84, 1.20, key=("o", 200.5)),
                  leg("hockey", 2, 0.85, 1.16), leg("hockey", 3, 0.84, 1.40),   # EV +18%: stale, dropped
                  leg("football", 4, 0.88, 1.13), leg("football", 5, 0.87, 1.14, books=2),  # too few books
                  leg("baseball", 6, 0.70, 1.40), leg("hockey", 7, 0.86, 1.15)]
        with mock.patch.object(acca, "scan_sports", return_value=([], logged, ["stub"])):
            txt = acca.top_singles(n=2, log=False)
        lines = [l for l in txt.splitlines() if l[:3].strip() in ("1", "2", "alt")]
        self.assertEqual(len([l for l in lines if l[:3].strip() in ("1", "2")]), 2)
        self.assertNotIn("H3 v A3", txt)
        self.assertNotIn("H5 v A5", txt)
        self.assertNotIn("H6 v A6", txt)
        self.assertIn("alt", txt)
        pool = acca.single_pool(logged, 0.83, 0.93)
        self.assertEqual({c["fixture_id"] for c in pool},
                         {("basketball", 1), ("hockey", 2), ("football", 4), ("hockey", 7)})


class SlipReplacementTests(unittest.TestCase):
    def test_alt_from_other_game_within_gap(self):
        import acca
        from datetime import datetime, timezone

        def leg(gid, fair, price):
            return {"sport": "hockey", "game": {"id": gid, "kickoff": datetime(2026, 11, 17, tzinfo=timezone.utc)},
                    "fair": fair, "price": price}
        a, b = leg(1, 0.85, 1.15), leg(2, 0.84, 1.16)
        legs = [a, b, leg(1, 0.86, 1.14), leg(3, 0.83, 1.18), leg(4, 0.85, 1.12), leg(5, 0.60, 1.60)]
        alts = acca.slip_replacements([a, b], legs)
        self.assertEqual(alts[id(a)]["game"]["id"], 3)   # cheaper by leg_cost than game 4; game 1 is on the slip
        self.assertEqual(alts[id(b)]["game"]["id"], 4)   # game 3 already used


class MatchJsonTests(unittest.TestCase):
    def test_template_analysis(self):
        import json
        import match_json as mj
        data = json.loads((Path(__file__).resolve().parents[1] / "templates" / "match_template.json").read_text())
        r = mj.analyse(data)
        self.assertAlmostEqual(sum(r["market"]["fair"].values()), 1, places=6)
        self.assertAlmostEqual(sum(r["blend"].values()), 1, places=6)
        self.assertGreater(r["rates"]["home"], r["rates"]["away"])
        data.pop("bookmaker_odds")
        self.assertNotIn("value", mj.analyse(data))


class XgDataTests(unittest.TestCase):
    def test_team_matching(self):
        import xg_data as xd
        names = ["Man City", "Man United", "Nott'm Forest", "Wolves", "Tottenham", "Brighton",
                 "Sheffield United", "Sheffield Weds"]
        for full, short in (("Manchester City", "Man City"), ("Manchester United", "Man United"),
                            ("Nottingham Forest", "Nott'm Forest"), ("Wolverhampton Wanderers", "Wolves"),
                            ("Tottenham Hotspur", "Tottenham"), ("Brighton & Hove Albion", "Brighton"),
                            ("Sheffield Utd", "Sheffield United"), ("Sheffield Wednesday", "Sheffield Weds")):
            self.assertEqual(xd.match_team(full, names)[0], short, full)

    def test_rows_and_xg_parse(self):
        import xg_data as xd
        rows = xd._rows_from_matches([{"kickoff": "2026-11-08T16:30:00Z", "home": "A", "away": "B",
                                       "hg": 4, "ag": 3, "xg_h": 3.55, "xg_a": 2.88}])
        a = next(r for r in rows if r["team"] == "A")
        b = next(r for r in rows if r["team"] == "B")
        self.assertEqual((a["home_away"], a["goals_scored"], a["xg_against"]), ("home", 4, 2.88))
        self.assertEqual((b["home_away"], b["goals_conceded"], b["xg_for"]), ("away", 4, 2.88))
        stats = {"stats": [{"stats": [{"key": "expected_goals", "stats": [None, None]},
                                      {"key": "expected_goals", "stats": ["3.55", "2.88"]}]}]}
        self.assertEqual(xd._find_xg(stats), (3.55, 2.88))

    def test_match_json_uses_venue_and_form_xg(self):
        import json
        import match_json as mj
        data = json.loads((Path(__file__).resolve().parents[1] / "templates" / "match_template.json").read_text())
        base = mj.goal_rates(data)
        data["home_team"].update(xg_per_game_attack_venue=2.5, matches_venue=10)
        self.assertGreater(mj.goal_rates(data)["xg_home"], base["xg_home"])
        for g in data["home_team"]["last_5_home"]:
            g.update(xg_for=1.0, xg_against=1.0)
        for g in data["away_team"]["last_5_away"]:
            g.update(xg_for=1.0, xg_against=1.0)
        r = mj.goal_rates(data)
        self.assertAlmostEqual(r["form_home"], 1.0 / 1.34, places=6)


class AltMarketsTests(unittest.TestCase):
    @staticmethod
    def _book(h, d, a, over=None, under=None):
        bets = [{"id": 1, "values": [{"value": "Home", "odd": h}, {"value": "Draw", "odd": d},
                                     {"value": "Away", "odd": a}]}]
        if over:
            bets.append({"id": 5, "values": [{"value": "Over 2.5", "odd": over},
                                              {"value": "Under 2.5", "odd": under}]})
        return {"name": "Book", "bets": bets}

    def test_weekend_window(self):
        import alt_markets as am
        for d in ("2026-11-20", "2026-11-22", "2026-11-23"):        # Fri, Sun, Mon -> same weekend
            start, end = am.weekend_window(date.fromisoformat(d))
            self.assertEqual(start.date(), date(2026, 11, 20))
            self.assertEqual(end.date(), date(2026, 11, 24))
        start, _ = am.weekend_window(date(2026, 11, 25))             # Wed -> next Friday
        self.assertEqual(start.date(), date(2026, 11, 27))

    def test_htft_sums_to_one(self):
        import alt_markets as am
        self.assertAlmostEqual(sum(am.htft_probs(1.7, 1.0).values()), 1, places=6)

    def test_home_favourite_markets(self):
        import alt_markets as am
        ev = {"home_team": "Home FC", "away_team": "Away FC", "commence_time": "2026-11-21T15:00:00Z",
              "_league": "EPL", "_books": [self._book(1.45, 4.6, 7.0, 1.7, 2.2),
                                           self._book(1.47, 4.5, 6.8, 1.72, 2.15)]}
        r = am.analyse_event(ev)
        self.assertTrue(r["predicted_outcome"].startswith("1"))
        self.assertEqual(r["confidence"].split("(")[1], "2 books)")
        alts = r["alternative_markets"]
        self.assertEqual(len(alts), 3)
        probs = [a["implied_probability"] for a in alts]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(a["market"] == "Asian Handicap" for a in alts), 1)
        for a in alts:                        # never backs the away side
            self.assertNotIn("Away FC", a["selection"].replace("Away FC Over", ""))
            self.assertNotEqual(a["selection"], "X2")
            self.assertTrue(a["reasoning"].startswith("Score not specified"))

    def test_unpriced_match(self):
        import alt_markets as am
        r = am.analyse_event({"home_team": "A", "away_team": "B", "commence_time": "2026-11-21T15:00:00Z",
                              "_books": []})
        self.assertEqual(r["alternative_markets"], [])
        self.assertIn("note", r)


class TeamGoalsTests(unittest.TestCase):
    def test_team_rows(self):
        import team_goals as tg
        book = AltMarketsTests._book(1.45, 4.6, 7.0, 1.7, 2.2)
        ev = {"home_team": "Home FC", "away_team": "Away FC", "commence_time": "2026-11-22T15:00:00Z",
              "_league": "EPL", "_books": [book, book]}
        home, away = tg.team_rows(ev)
        self.assertEqual((home["venue"], away["venue"]), ("home", "away"))
        self.assertGreater(home["expected_goals"], away["expected_goals"])
        for r in (home, away):    # more goals is less likely
            self.assertGreater(r["over_0.5"], r["over_1.5"])
            self.assertGreater(r["over_1.5"], r["over_2.5"])
            self.assertAlmostEqual(r["over_0.5_fair_odds"], 100 / r["over_0.5"], delta=0.05)
        ranked = tg.ranking([home, away], [0.5, 1.5], min_pct=50)
        self.assertEqual([p["prob"] for p in ranked], sorted((p["prob"] for p in ranked), reverse=True))
        self.assertTrue(all(p["prob"] >= 50 for p in ranked))
        self.assertEqual(tg.team_rows({**ev, "_books": []}), [])


class WeekendRecordsTests(unittest.TestCase):
    def test_settle(self):
        import weekend_records as wr
        self.assertEqual(wr.settle("dc_1X", None, 1, 1), 1)
        self.assertEqual(wr.settle("dc_X2", None, 2, 1), 0)
        self.assertIsNone(wr.settle("dnb_home", None, 0, 0))
        self.assertEqual(wr.settle("ah_away", 1.5, 2, 1), 1)      # away +1.5 survives a 1-goal loss
        self.assertEqual(wr.settle("ah_home", -1.5, 2, 1), 0)
        self.assertEqual(wr.settle("match_under", 4.5, 3, 1), 1)
        self.assertEqual(wr.settle("away_over", 0.5, 3, 0), 0)
        self.assertEqual(wr.settle("cs", None, 2, 1, "2-1"), 1)
        self.assertIsNone(wr.settle("htft", None, 2, 1, "1/1"))

    def test_calibration_shrinks_toward_hit_rate(self):
        import sqlite3
        import weekend_records as wr
        con = sqlite3.connect(":memory:")
        con.row_factory = sqlite3.Row
        con.execute("CREATE TABLE predictions (source TEXT, prob REAL, outcome INTEGER)")
        self.assertEqual(wr.calibrated("handicap_pick", 0.8, con), 0.8)      # no history: unchanged
        con.executemany("INSERT INTO predictions VALUES ('handicap_pick', 0.82, ?)", [(1,)] * 30 + [(0,)] * 20)
        p = wr.calibrated("handicap_pick", 0.82, con)                      # 60% hit over 50 picks
        self.assertAlmostEqual(p, (50 * 0.82 + 50 * 0.6) / 100, places=6)


class HandicapPicksTests(unittest.TestCase):
    def test_away_favourite_is_x2(self):
        import handicap_picks as hp
        book = AltMarketsTests._book(6.5, 4.4, 1.5)
        ev = {"home_team": "Minnows", "away_team": "Giants", "commence_time": "2026-11-22T15:00:00Z",
              "_league": "EPL", "_books": [book, book]}
        c = hp.candidate(ev, min_books=2, con=None)
        self.assertEqual((c["favourite"], c["market"], c["venue"]), ("Giants", "dc_X2", "away"))
        self.assertIn("Away (0:1)", c["selection"])
        self.assertAlmostEqual(c["prob"], c["p_win"] + c["p_draw"], places=9)
        hp.add_price(c, 1.10)
        self.assertAlmostEqual(c["ev"], c["calibrated"] * 1.10 - 1, places=9)
        self.assertLessEqual(c["stake"], hp.KELLY_CAP)
        self.assertEqual(hp.parse_prices("Liverpool=1.23, AC Milan=1.21"), {"Liverpool": 1.23, "AC Milan": 1.21})


class TeamNameMatchTests(unittest.TestCase):
    def test_is_same_club(self):
        import weekend_records as wr
        self.assertFalse(wr._is("Manchester United", "Manchester City"))
        self.assertTrue(wr._is("Chicago Fire", "Chicago Fire FC"))
        self.assertTrue(wr._is("Borussia Mönchengladbach", "Borussia Monchengladbach"))
        self.assertTrue(wr._is("Brighton", "Brighton & Hove Albion"))
        # 'Inter' does contain-match 'Inter Miami': _results() keeps one league at a time for that reason


class MidOddsTests(unittest.TestCase):
    def test_options_in_band_and_variety(self):
        import mid_odds as mo
        book = AltMarketsTests._book(1.6, 4.0, 5.5)
        ev = {"id": "x", "home_team": "Hosts", "away_team": "Guests", "commence_time": "2026-11-24T20:00:00Z",
              "_league": "EPL", "_books": [book, book]}
        g = mo.game_options(ev, 1, 1.4, 1.9, 0.05)
        self.assertTrue(g["options"])
        for o in g["options"]:
            self.assertTrue(1.4 <= o["est_price"] <= 1.9)
            self.assertAlmostEqual(o["est_price"], 1 / o["prob"] / 1.05, places=9)
        self.assertEqual(len({o["code"] for o in g["options"]}), len(g["options"]))
        # two identical games: the second avoids the first pick's market type if close
        ev2 = {**ev, "id": "y", "home_team": "Hosts B", "away_team": "Guests B"}
        picks = mo.choose([g, mo.game_options(ev2, 1, 1.4, 1.9, 0.05)], penalty=1.0)
        self.assertNotEqual(picks[0]["type"], picks[1]["type"])

    def test_combo_settle(self):
        import weekend_records as wr
        note = "home_win:+match_over:1.5"
        self.assertEqual(wr.settle("combo", None, 2, 0, note), 1)
        self.assertEqual(wr.settle("combo", None, 1, 0, note), 0)
        self.assertEqual(wr.settle("combo", None, 1, 1, "dc_X2:+match_over:1.5"), 1)
        self.assertIsNone(wr.settle("combo", None, 1, 1, "dnb_home:+match_over:1.5"))


class FotmobScoresTests(unittest.TestCase):
    def test_fallback_shape_and_window(self):
        from datetime import datetime, timezone
        from unittest import mock
        import weekend_records as wr
        fx = [{"id": "1", "kickoff": "2026-11-22T15:00:00Z", "home": "Genk", "away": "Gent", "finished": True, "hg": 2, "ag": 1},
              {"id": "2", "kickoff": "2026-11-10T15:00:00Z", "home": "A", "away": "B", "finished": True, "hg": 0, "ag": 0},
              {"id": "3", "kickoff": "2026-11-28T15:00:00Z", "home": "C", "away": "D", "finished": False, "hg": None, "ag": None}]
        with mock.patch("xg_data.fotmob_fixtures", return_value=fx):
            got = wr.fotmob_scores("BELGIUM_PRO_LEAGUE", 3, now=datetime(2026, 11, 25, tzinfo=timezone.utc))
        self.assertEqual(got, [{"id": "fm:1", "commence_time": "2026-11-22T15:00:00Z", "home_team": "Genk",
                                "away_team": "Gent", "hg": 2, "ag": 1}])


class FootballDataScoresTests(unittest.TestCase):
    def test_new_csv_parse_and_fd_scores(self):
        from datetime import datetime, timezone
        from unittest import mock
        import football_data as fd
        import weekend_records as wr
        text = ("Country,League,Season,Date,Time,Home,Away,HG,AG,Res\n"
                "Argentina,Liga Profesional,2026,29/11/2026,23:30,Boca Juniors,Gimnasia L.P.,0,0,D\n"
                "Argentina,Liga Profesional,2026,01/11/2026,20:00,A,B,1,0,H\n"
                "Argentina,Liga Profesional,2026,30/11/2026,20:00,C,D,,,\n")
        rows = fd.parse_new(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["kickoff"], "2026-11-29T23:30:00+00:00")
        with mock.patch("football_data.fetch_new_csv", return_value=text):
            got = wr.fd_scores("ARGENTINA_PRIMERA", 7, now=datetime(2026, 12, 1, tzinfo=timezone.utc))
        self.assertEqual(got, [{"id": "fd:2026-11-29:Boca Juniors:Gimnasia L.P.",
                                "commence_time": "2026-11-29T23:30:00+00:00", "home_team": "Boca Juniors",
                                "away_team": "Gimnasia L.P.", "hg": 0, "ag": 0}])

    def test_fallback_skips_failing_source(self):
        from unittest import mock
        import weekend_records as wr
        game = [{"id": "fm:1"}]
        with mock.patch("weekend_records.fd_scores", side_effect=RuntimeError("down")), \
                mock.patch("weekend_records.fotmob_scores", return_value=game):
            self.assertEqual(wr.fallback_scores("CHAMPIONSHIP", 7), game)


class HeadToHeadContextTests(unittest.TestCase):
    def test_aliases_and_summary(self):
        import mid_odds as mo
        import weekend_records as wr
        self.assertTrue(wr._is("PSG", "Paris Saint-Germain"))
        self.assertTrue(wr._is("Bayern Munich", "Bayern München"))
        self.assertFalse(wr._is("Gimnasia La Plata", "Gimnasia Mendoza"))
        self.assertFalse(wr._is("PSG", "Paris FC"))
        self.assertTrue(wr._is("Paris FC", "Paris"))
        self.assertEqual(wr.FD_ALIASES["Man United"], "Manchester United")
        res = [{"date": "2026-03-01", "home": "Mainz 05", "away": "Hosts", "hg": 2, "ag": 1},
               {"date": "2025-10-01", "home": "Hosts", "away": "Mainz 05", "hg": 1, "ag": 1},
               {"date": "2025-04-01", "home": "Hosts", "away": "Other", "hg": 3, "ag": 0}]
        c = {"event": {"home_team": "Hosts", "away_team": "Mainz 05"},
             "h2h": wr.head_to_head("Hosts", "Mainz 05", results=res)}
        self.assertEqual(len(c["h2h"]), 2)
        self.assertEqual(mo.h2h_summary(c), "H2H (2): Hosts 0W 1D 1L; last Mainz 05 2-1 Hosts (2026-03-01)")
        self.assertEqual(wr.form("Hosts", results=res), "LDW")
