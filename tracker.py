"""Record predictions from every source, grade them after the games, and score them.

Sources (db.predictions.source):
  apifootball  APIfootball's own probabilities (1X2, over 1.5/2.5/3.5, BTTS)
  af_poisson   team 1+/2+ goals derived from those by fitting goal rates
  dixon_coles  our Dixon-Coles model (all markets)
  sgo_market   SGO no-vig market probabilities (MLS / UCL only)
  value_bet    value-bet picks: book, price taken, fair prob at the time

Fixture-level sources share the key 'af:<match_id>' (SGO events are matched to
APIfootball fixtures), so they can be compared head to head on the same games.
Picks are keyed by SGO event and graded from SGO results, which also carry the
closing prices used for closing-line value (CLV).

CLI:
  python tracker.py record 2026-11-08 [2026-11-09] [--leagues EPL,MLS | --all]
  python tracker.py grade
  python tracker.py report [--since 2026-11-01]
"""

import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import db
import dixon_coles as dc
import football_client as fb
import goal_model as gm
import sgo_client as sgo

TARGET_LEAGUES = ["EPL", "CHAMPIONSHIP", "FA_CUP", "LIGUE_1", "SERIE_A", "LA_LIGA",
                  "SCOTTISH_PREMIERSHIP", "BUNDESLIGA", "AUSTRIA_BUNDESLIGA", "MLS",
                  "UEFA_CHAMPIONS_LEAGUE"]
TEAM_MARKETS = ["home_over_0.5", "home_over_1.5", "away_over_0.5", "away_over_1.5"]


def _kickoff(e: dict) -> str:
    return f"{e['match_date']}T{e['match_time']}:00Z"


# --- recording -----------------------------------------------------------------

def record_apifootball(date_from: str, date_to: str, leagues: list[str] | None) -> int:
    """APIfootball predictions (+ derived team goals) for the given leagues, or all if None."""
    con = db.connect()
    preds = []
    if leagues is None:
        preds = fb.get_predictions_range(date_from, date_to)
    else:
        for lg in leagues:
            preds.extend(fb.get_predictions_range(date_from, date_to, lg))
    n = 0
    for p in preds:
        probs = fb.parse_prediction(p)
        if not probs:
            continue
        common = dict(league=f"{p.get('country_name', '')} - {p.get('league_name', '')}",
                      kickoff=_kickoff(p), home=p["match_hometeam_name"], away=p["match_awayteam_name"],
                      match_key=f"af:{p['match_id']}")
        for mk, v in probs.items():
            db.upsert_prediction(con, source="apifootball", market=mk, prob=v, **common)
        rates = gm.fit_poisson_to_probs(probs)
        if rates:
            derived = gm.markets_from_matrix(gm.independent_matrix(*rates))
            for mk in TEAM_MARKETS:
                db.upsert_prediction(con, source="af_poisson", market=mk, prob=derived[mk], **common)
        n += 1
    con.commit()
    return n


def record_dixon_coles(league: str, date_from: str, date_to: str) -> int:
    con = db.connect()
    _, rows = dc.predict_fixtures(league, date_from, date_to)
    n = 0
    for r in rows:
        if not r.get("pred"):
            continue
        for mk, v in r["pred"].items():
            if mk.startswith("xg_"):
                continue
            db.upsert_prediction(con, source="dixon_coles", match_key=f"af:{r['id']}", market=mk, prob=v,
                                 league=league.upper(), kickoff=r["kickoff"].replace("+00:00", "Z"),
                                 home=r["home"], away=r["away"])
        n += 1
    con.commit()
    return n


def sgo_market_probs(event: dict) -> dict[str, float]:
    """SGO no-vig probabilities in the common market vocabulary."""
    out = {}
    odds = event.get("odds") or {}
    three = {"home_win": "points-home-reg-ml3way-home", "draw": "points-all-reg-ml3way-draw",
             "away_win": "points-away-reg-ml3way-away"}
    fair = {k: sgo.american_to_decimal((odds.get(v) or {}).get("fairOdds")) for k, v in three.items()}
    if all(fair.values()):
        s = sum(1 / d for d in fair.values())
        out.update({k: (1 / d) / s for k, d in fair.items()})
    match = sgo.over_probs(event, "points-all-reg-ou-over")
    for line in (1.5, 2.5, 3.5):
        if line in match:
            out[f"match_over_{line}"] = match[line]
    for side in ("home", "away"):
        team = sgo.over_probs(event, f"points-{side}-reg-ou-over")
        for line in (0.5, 1.5):
            if line in team:
                out[f"{side}_over_{line}"] = team[line]
    return out


def record_sgo_market(league: str, date_from: str, date_to: str) -> int:
    """SGO market probabilities for upcoming events, keyed to APIfootball fixtures when matched."""
    con = db.connect()
    events = sgo.get_upcoming_events(league, max_events=200, include_alt_lines=True)
    fixtures = [{"id": e["match_id"], "kickoff": f"{e['match_date']}T{e['match_time']}:00+00:00",
                 "home": e["match_hometeam_name"], "away": e["match_awayteam_name"]}
                for e in fb.get_events_range(date_from, date_to, league)]
    n = 0
    for f in fixtures:
        ev, _ = fb.match_sgo_event(f, events)
        if not ev:
            continue
        for mk, v in sgo_market_probs(ev).items():
            db.upsert_prediction(con, source="sgo_market", match_key=f"af:{f['id']}", market=mk, prob=v,
                                 league=league.upper(), kickoff=f["kickoff"].replace("+00:00", "Z"),
                                 home=f["home"], away=f["away"], note=f"sgo:{ev.get('eventID')}")
        n += 1
    con.commit()
    return n


def record(date_from: str, date_to: str | None = None, leagues: list[str] | None = None,
           all_leagues: bool = False) -> str:
    """Record every source for the date range. Default leagues: TARGET_LEAGUES."""
    date_to = date_to or date_from
    leagues = leagues or TARGET_LEAGUES
    out = []
    n = record_apifootball(date_from, date_to, None if all_leagues else leagues)
    out.append(f"apifootball: {n} fixtures" + (" (all leagues)" if all_leagues else ""))
    for lg in leagues:
        try:
            n = record_dixon_coles(lg, date_from, date_to)
            out.append(f"dixon_coles {lg}: {n} fixtures")
        except (fb.FootballAPIError, ValueError) as e:
            out.append(f"dixon_coles {lg}: skipped ({e})")
        if lg.upper() in fb.SGO_LEAGUES:
            try:
                out.append(f"sgo_market {lg}: {record_sgo_market(lg, date_from, date_to)} fixtures")
            except (sgo.SGOError, fb.FootballAPIError) as e:
                out.append(f"sgo_market {lg}: skipped ({e})")
    return "\n".join(out)


# --- grading -------------------------------------------------------------------

def _settle_line(margin: float) -> float | None:
    """Profit multiplier sign for a half-goal-resolved bet: 1 win, 0 loss, None push."""
    if margin > 0:
        return 1.0
    if margin < 0:
        return 0.0
    return None


def settle(kind: str, side: str, line: float | None, home: float, away: float,
           stat: float | None, odds_dec: float) -> float | None:
    """Profit per unit staked, or None if the bet can't be graded.

    kind: SGO betTypeID. Quarter lines (e.g. 2.25) are split into two half
    stakes on the neighbouring lines, as Asian handicaps settle.
    """
    def one(ln: float | None) -> float | None:
        if kind == "ml3way":
            win = {"home": home > away, "away": away > home, "draw": home == away,
                   "home+draw": home >= away, "away+draw": away >= home,
                   "not_draw": home != away}.get(side)
            return None if win is None else (odds_dec - 1 if win else -1.0)
        if kind == "ml":
            if home == away:
                return 0.0
            return odds_dec - 1 if (home > away) == (side == "home") else -1.0
        if kind == "yn":  # "Any Goals Yes/No": did the team / match score in the period
            if stat is None or side not in ("yes", "no"):
                return None
            return odds_dec - 1 if (stat > 0) == (side == "yes") else -1.0
        if kind == "ou":
            if stat is None or ln is None:
                return None
            r = _settle_line(stat - ln if side == "over" else ln - stat)
        elif kind == "sp":
            if ln is None:
                return None
            margin = (home - away) if side == "home" else (away - home)
            r = _settle_line(margin + ln)
        else:
            return None
        return 0.0 if r is None else (odds_dec - 1 if r else -1.0)

    if line is not None and abs(line * 4 - round(line * 4)) < 1e-9 and round(line * 4) % 2 == 1:
        a, b = one(line - 0.25), one(line + 0.25)
        return None if a is None or b is None else (a + b) / 2
    return one(line)


def grade(now: str | None = None) -> str:
    """Grade every ungraded prediction whose kickoff was > 2.5 hours ago."""
    con = db.connect()
    cutoff = (datetime.fromisoformat((now or db.now()).replace("Z", "+00:00"))
              - timedelta(hours=2.5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = con.execute("SELECT * FROM predictions WHERE graded_at IS NULL AND kickoff != '' "
                       "AND kickoff < ?", (cutoff,)).fetchall()
    af_rows = [r for r in rows if r["match_key"].startswith("af:")]
    sgo_rows = [r for r in rows if r["match_key"].startswith("sgo:")]
    stamp = db.now()
    graded = void = 0

    errors = []

    def af_block():
        nonlocal graded, void
        # fixture-level predictions: APIfootball results, one request per date
        by_date = defaultdict(list)
        for r in af_rows:
            by_date[r["kickoff"][:10]].append(r)
        for day, items in sorted(by_date.items()):
            events = {e["match_id"]: e for e in fb._get("get_events", **{"from": day, "to": day}, timezone="UTC")}
            for r in items:
                e = events.get(r["match_key"][3:])
                if not e:
                    continue
                status = e.get("match_status") or ""
                sc = fb.final_score(e)
                if sc:
                    o = dc.outcomes(*sc).get(r["market"])
                    con.execute("UPDATE predictions SET outcome=?, graded_at=? WHERE id=?", (o, stamp, r["id"]))
                    graded += 1
                elif status in ("Postponed", "Cancelled", "Awarded", "Abandoned"):
                    con.execute("UPDATE predictions SET graded_at=?, note=? WHERE id=?",
                                (stamp, f"void: {status}", r["id"]))
                    void += 1

    def aps_block():
        nonlocal graded, void
        aps_rows = [r for r in rows if r["match_key"].startswith("aps:")]
        if not aps_rows:
            return
        import api_sports_client as aps
        import daily_picks as dp
        by_day = defaultdict(list)
        for r in aps_rows:
            by_day[r["kickoff"][:10]].append(r)
        for day, items in sorted(by_day.items()):
            try:
                fx = {str(f["fixture"]["id"]): f for f in aps.get_fixtures_by_date(day, max_age_hours=0.25)[0]}
            except aps.APISportsError:  # free plan: date outside yesterday..tomorrow
                fx = {}
                for fid in sorted({r["match_key"][4:] for r in items}):
                    try:
                        f = aps.get_fixture(int(fid))
                    except aps.APISportsError as e:  # e.g. daily quota used up: rest wait for next run
                        errors.append(f"API-Sports fixture {fid}: {e}")
                        break
                    if f:
                        fx[fid] = f
            for r in items:
                f = fx.get(r["match_key"][4:])
                if not f:
                    continue
                st = f["fixture"]["status"]["short"]
                ft = (f.get("score") or {}).get("fulltime") or {}
                if st in ("FT", "AET", "PEN") and ft.get("home") is not None:
                    line = None if r["line"] == db.NO_LINE else r["line"]
                    # probability-only rows (polymarket, bk_consensus) have no price: settle at
                    # even money for the outcome and store no profit
                    res = dp.settle(r["market"], line, ft["home"], ft["away"], r["odds_dec"] or 2.0)
                    outcome = None if res is None or res == 0 else int(res > 0)
                    profit = res if r["odds_dec"] else None
                    con.execute("UPDATE predictions SET outcome=?, profit=?, graded_at=? WHERE id=?",
                                (outcome, profit, stamp, r["id"]))
                    graded += 1
                elif st in ("PST", "CANC", "ABD", "AWD", "WO"):
                    con.execute("UPDATE predictions SET graded_at=?, note=note||? WHERE id=?",
                                (stamp, f" void: {st}", r["id"]))
                    void += 1

    def sgo_block():
        nonlocal graded, void
        # picks: SGO results + closing prices
        ids = sorted({r["match_key"][4:] for r in sgo_rows})
        for k in range(0, len(ids), 25):
            chunk = ids[k:k + 25]
            odd_ids = sorted({r["market"] for r in sgo_rows if r["match_key"][4:] in chunk})
            for e in sgo.get_events(event_ids=chunk, odd_ids=odd_ids, max_events=len(chunk)):
                if not e.get("status", {}).get("ended"):
                    continue
                for r in [x for x in sgo_rows if x["match_key"] == f"sgo:{e['eventID']}"]:
                    odd = (e.get("odds") or {}).get(r["market"]) or {}
                    line = None if r["line"] == db.NO_LINE else r["line"]
                    if odd.get("cancelled") or not odd:
                        con.execute("UPDATE predictions SET graded_at=?, note=note||' void' WHERE id=?",
                                    (stamp, r["id"]))
                        void += 1
                        continue
                    res = (e.get("results") or {}).get(odd.get("periodID") or "reg", {})
                    home = (res.get("home") or {}).get("points")
                    away = (res.get("away") or {}).get("points")
                    stat = odd.get("score")
                    if home is None or away is None:
                        continue
                    profit = settle(odd.get("betTypeID"), odd.get("sideID"), line, home, away, stat, r["odds_dec"])
                    outcome = None if profit is None or profit == 0 else int(profit > 0)
                    bet = odd.get("betTypeID")
                    close_line = (odd.get("closeFairOverUnder") if bet == "ou"
                                  else odd.get("closeFairSpread") if bet == "sp" else None)
                    cf = sgo.american_to_decimal(odd.get("closeFairOdds"))
                    same = line is None or (close_line not in (None, "") and float(close_line) == line)
                    book_line = (odd.get("closeBookOverUnder") if bet == "ou"
                                 else odd.get("closeBookSpread") if bet == "sp" else None)
                    cb = sgo.american_to_decimal(odd.get("closeBookOdds"))
                    same_b = line is None or (book_line not in (None, "") and float(book_line) == line)
                    con.execute("UPDATE predictions SET outcome=?, profit=?, close_fair_prob=?, close_book_dec=?, "
                                "graded_at=? WHERE id=?",
                                (outcome, profit, (1 / cf) if cf and same else None,
                                 cb if cb and same_b else None, stamp, r["id"]))
                    graded += 1

    # Each source is graded and committed on its own, so one failing API doesn't
    # throw away the others' results.
    acca_note: list[str] = []

    def acca_block():  # accumulator legs (db.acca_legs), all sports
        import acca
        acca_note.append(acca.grade_legs())

    for name, block in (("APIfootball", af_block), ("API-Sports", aps_block), ("SGO", sgo_block),
                        ("Accumulator legs", acca_block)):
        try:
            block()
            con.commit()
        except Exception as e:  # report and continue with the next source
            con.rollback()
            errors.append(f"{name}: {e}")
    con.commit()
    left = con.execute("SELECT COUNT(*) FROM predictions WHERE graded_at IS NULL").fetchone()[0]
    return (f"Graded {graded}, void {void}; {left} predictions still waiting for results."
            + "".join(f"\n{n}" for n in acca_note) + "".join(f"\n  {e}" for e in errors))


# --- reporting -----------------------------------------------------------------

def _ll(p: float, o: int) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(o * math.log(p) + (1 - o) * math.log(1 - p))


GAP_MIN_N = 300   # graded outcomes before the Polymarket gap may be used at all


def polymarket_gap(by_match: dict) -> str:
    """Does Polymarket's gap to the bookmaker consensus predict outcomes?

    Regress (outcome - consensus prob) on (polymarket - consensus) across graded
    1X2 outcomes. A slope reliably above 0 means the gap carries information the
    books' price lacks; only then should picks use it (and only with n >= GAP_MIN_N).
    """
    pts = [(s["polymarket"]["prob"] - s["bk_consensus"]["prob"],
            s["bk_consensus"]["prob"], s["polymarket"]["prob"], s["bk_consensus"]["outcome"])
           for (_, mk), s in by_match.items() if "polymarket" in s and "bk_consensus" in s]
    if not pts:
        return "\nPolymarket gap: no graded fixtures yet."
    lines = [f"\nPolymarket vs bookmaker consensus ({len(pts)} graded 1X2 outcomes):"]
    for name, cond in (("Polymarket higher by >3pp", lambda g: g > 0.03),
                       ("within 3pp", lambda g: -0.03 <= g <= 0.03),
                       ("Polymarket lower by >3pp", lambda g: g < -0.03)):
        b = [p for p in pts if cond(p[0])]
        if b:
            lines.append(f"  {name:26} n={len(b):4d} books {sum(p[1] for p in b) / len(b):.1%} "
                         f"polymarket {sum(p[2] for p in b) / len(b):.1%} actual {sum(p[3] for p in b) / len(b):.1%}")
    gaps = [p[0] for p in pts]
    resid = [p[3] - p[1] for p in pts]
    n = len(pts)
    mg = sum(gaps) / n
    sxx = sum((g - mg) ** 2 for g in gaps)
    if n >= 30 and sxx > 0:
        slope = sum((g - mg) * r for g, r in zip(gaps, resid)) / sxx
        mr = sum(resid) / n
        sse = sum((r - mr - slope * (g - mg)) ** 2 for g, r in zip(gaps, resid))
        se = math.sqrt(sse / (n - 2) / sxx)
        usable = n >= GAP_MIN_N and slope - 1.96 * se > 0
        lines.append(f"  slope of (actual - books) on gap: {slope:+.2f} ± {1.96 * se:.2f} (95%); "
                     + ("gap PREDICTS outcomes: may be used." if usable else
                        f"not proven (needs n >= {GAP_MIN_N} and interval above 0): do not use."))
    else:
        lines.append(f"  too few for a test (need >= 30; use needs >= {GAP_MIN_N}).")
    return "\n".join(lines)


def report(since: str | None = None) -> str:
    con = db.connect()
    q = "SELECT * FROM predictions WHERE outcome IS NOT NULL"
    args: tuple = ()
    if since:
        q += " AND kickoff >= ?"
        args = (since,)
    rows = [dict(r) for r in con.execute(q, args)]
    preds = [r for r in rows if r["source"] not in ("value_bet", "daily_pick")]
    out = [f"Graded predictions: {len(preds)} fixture-level, "
           f"{sum(r['source'] == 'value_bet' for r in rows)} value-bet picks"
           + (f" (kickoff since {since})" if since else "")]

    # per source x market
    groups = defaultdict(list)
    for r in preds:
        groups[(r["market"], r["source"])].append(r)
    if groups:
        out.append(f"\n{'market':16} {'source':12} {'n':>5} {'avg pred':>9} {'actual':>7} "
                   f"{'Brier':>7} {'base':>7} {'logloss':>8}")
        for (mk, src), g in sorted(groups.items()):
            if len(g) < 5:
                continue
            pm = sum(r["prob"] for r in g) / len(g)
            act = sum(r["outcome"] for r in g) / len(g)
            br = sum((r["prob"] - r["outcome"]) ** 2 for r in g) / len(g)
            ll = sum(_ll(r["prob"], r["outcome"]) for r in g) / len(g)
            out.append(f"{mk:16} {src:12} {len(g):5d} {pm:9.1%} {act:7.1%} {br:7.4f} "
                       f"{act * (1 - act):7.4f} {ll:8.4f}")
        out.append("(base = Brier of always predicting the actual hit rate; a useful source beats it)")

    # head to head on the same fixtures
    by_match = defaultdict(dict)
    for r in preds:
        by_match[(r["match_key"], r["market"])][r["source"]] = r
    pairs = defaultdict(lambda: [0, 0.0, 0.0])
    for (_, mk), srcs in by_match.items():
        names = sorted(srcs)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = srcs[names[i]], srcs[names[j]]
                key = (names[i], names[j])
                pairs[key][0] += 1
                pairs[key][1] += (a["prob"] - a["outcome"]) ** 2
                pairs[key][2] += (b["prob"] - b["outcome"]) ** 2
    if pairs:
        out.append("\nHead to head (same fixtures and markets), mean Brier:")
        for (a, b), (n, ba, bb) in sorted(pairs.items()):
            if n >= 10:
                out.append(f"  {a} {ba / n:.4f}  vs  {b} {bb / n:.4f}   (n={n})")

    out.append(polymarket_gap(by_match))

    # calibration pooled per source
    out.append("\nCalibration (all markets pooled):")
    for src in sorted({r["source"] for r in preds}):
        g = [r for r in preds if r["source"] == src]
        cells = []
        for lo in [i / 10 for i in range(10)]:
            b = [r for r in g if lo <= r["prob"] < lo + 0.1]
            if len(b) >= 10:
                cells.append(f"{lo:.0%}+: {sum(r['prob'] for r in b) / len(b):.0%}→"
                             f"{sum(r['outcome'] for r in b) / len(b):.0%} (n={len(b)})")
        if cells:
            out.append(f"  {src}: " + "; ".join(cells))

    # daily picks: hit rate vs stated probability, and P/L
    dps = [dict(r) for r in con.execute(
        "SELECT * FROM predictions WHERE source='daily_pick' AND graded_at IS NOT NULL AND profit IS NOT NULL"
        + (" AND kickoff >= ?" if since else ""), args)]
    if dps:
        settled = [d for d in dps if d["outcome"] is not None]
        hits = sum(d["outcome"] for d in settled)
        avg_p = sum(d["prob"] for d in settled) / len(settled) if settled else 0
        profit = sum(d["profit"] for d in dps)
        if settled:
            out.append(f"\nDaily picks (85-93% band): {len(settled)} settled, won {hits} "
                       f"({hits / len(settled):.1%} vs {avg_p:.1%} stated); P/L {profit:+.2f} units "
                       f"(ROI {profit / len(dps):+.1%} at best prices)")
        else:
            out.append("\nDaily picks: none settled yet")

    # picks: ROI and CLV
    picks = [dict(r) for r in con.execute(
        "SELECT * FROM predictions WHERE source='value_bet' AND graded_at IS NOT NULL"
        + (" AND kickoff >= ?" if since else ""), args)]
    settled = [p for p in picks if p["profit"] is not None]
    if picks:
        out.append(f"\nValue-bet picks: {len(picks)} graded, {len(settled)} settled")
        if settled:
            profit = sum(p["profit"] for p in settled)
            out.append(f"  P/L {profit:+.2f} units on {len(settled)} (ROI {profit / len(settled):+.1%}), "
                       f"avg price {sum(p['odds_dec'] for p in settled) / len(settled):.2f}, "
                       f"expected ROI at pick {sum(p['prob'] * p['odds_dec'] - 1 for p in settled) / len(settled):+.1%}")
        clv = [p for p in picks if p["close_fair_prob"]]
        if clv:
            vals = [p["odds_dec"] * p["close_fair_prob"] - 1 for p in clv]
            beat = sum(v > 0 for v in vals)
            out.append(f"  CLV (price taken vs closing fair): mean {sum(vals) / len(vals):+.1%}, "
                       f"beat the close {beat}/{len(clv)}  <- the early signal of real edge")
        else:
            out.append("  CLV: no picks with a closing price at the same line yet")
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console default cp1252 lacks "→"
    args = sys.argv[1:]
    cmd = args[0] if args else "report"
    if cmd == "record":
        dates = [a for a in args[1:] if not a.startswith("--")]
        lg = None
        if "--leagues" in args:
            lg = args[args.index("--leagues") + 1].split(",")
            dates = [d for d in dates if d != args[args.index("--leagues") + 1]]
        print(record(dates[0], dates[1] if len(dates) > 1 else None, lg, all_leagues="--all" in args))
    elif cmd == "grade":
        print(grade())
    elif cmd == "report":
        print(report(args[args.index("--since") + 1] if "--since" in args else None))
