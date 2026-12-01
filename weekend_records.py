"""Records for the weekend scripts (alt_markets, team_goals, handicap_picks).

  record_fixture / record_pick  save the market's fair 1X2 (source `pa_consensus`)
                                and each script's picks to db `predictions`,
                                keyed `pa:<ParlayAPI event id>`.
  grade()                       settles them from ParlayAPI scores
                                (`/sports/{key}/scores?daysFrom=3`, 2 credits
                                per league, only leagues with games to grade) and
                                stores every final score in db `matches`
                                (match_id `pa:<id>`, league_id = sport key).
  report()                      predicted vs actual by source and probability
                                band (hit rate, Brier).
  calibrated(source, p)         the probability shrunk toward the observed hit
                                rate of earlier graded picks in the same band
                                (no change until a band has graded picks).
  form() / head_to_head()       last results of a team / of a pairing from the
                                stored scores plus FotMob's current season
                                (free, leagues in xg_data.FOTMOB_LEAGUES).

Head-to-head is shown as context only: past meetings add little once the
market price (which already reflects form) is known, so it never changes a
probability. Calibration is what the records feed back into future picks.

Market codes (column `market`, `line`):
  home_win draw away_win dc_1X dc_X2 dc_12 dnb_home dnb_away btts_yes btts_no
  match_over/match_under, home_over/home_under, away_over/away_under (line)
  ah_home / ah_away (line = that side's handicap, e.g. +1.5)
  cs (note "2-1"), htft (note "1/1"; not gradable from final scores -> void)

CLI:
  python weekend_records.py grade [--days=3]
  python weekend_records.py report [--since=2026-11-20]
  python weekend_records.py form "Liverpool" ["Manchester United"] [--league=EPL]
"""

import statistics
import sys
from datetime import datetime, timedelta, timezone

import api_sports_client as aps
import db
import parlay_client as pa

FAIR_SOURCE = "pa_consensus"
SOURCES = ("pa_consensus", "alt_market", "team_goals", "handicap_pick", "mid_odds_pick")
BANDS = [(0.5, 0.7), (0.7, 0.8), (0.8, 0.85), (0.85, 0.9), (0.9, 0.95), (0.95, 1.01)]
PRIOR_N = 50          # calibration: pseudo-count given to the price itself


def match_key(event: dict) -> str:
    return f"pa:{event['id']}"


def _base(event: dict) -> dict:
    return {"match_key": match_key(event), "league": event.get("_league", ""),
            "kickoff": event["commence_time"], "home": event["home_team"], "away": event["away_team"]}


def record_fixture(con, event: dict, probs: dict) -> None:
    """The market's fair 1X2 (+ derived double chance, O/U 2.5) for a fixture."""
    b = _base(event)
    ph, pd_, pa_ = probs["home_win"], probs["draw"], probs["away_win"]
    rows = {"home_win": ph, "draw": pd_, "away_win": pa_, "dc_1X": ph + pd_, "dc_X2": pd_ + pa_}
    for market, p in rows.items():
        db.upsert_prediction(con, source=FAIR_SOURCE, market=market, prob=p,
                             note=f"{probs['n_books']} books", **b)
    if "match_over_2.5" in probs:
        db.upsert_prediction(con, source=FAIR_SOURCE, market="match_over", line=2.5,
                             prob=probs["match_over_2.5"], note=f"{probs['n_books']} books", **b)


def record_pick(con, source: str, event: dict, market: str, prob: float, line: float | None = None,
                odds: float | None = None, note: str = "") -> None:
    db.upsert_prediction(con, source=source, market=market, prob=prob, line=line, odds_dec=odds,
                         note=note, **_base(event))


# --- settlement -------------------------------------------------------------------

def settle(market: str, line: float | None, hg: int, ag: int, note: str = "") -> int | None:
    """1 won, 0 lost, None void/push/not gradable from the final score."""
    diff, tot = hg - ag, hg + ag
    simple = {"home_win": diff > 0, "draw": diff == 0, "away_win": diff < 0,
              "dc_1X": diff >= 0, "dc_X2": diff <= 0, "dc_12": diff != 0,
              "btts_yes": hg > 0 and ag > 0, "btts_no": not (hg > 0 and ag > 0)}
    if market in simple:
        return int(simple[market])
    if market in ("dnb_home", "dnb_away"):
        return None if diff == 0 else int((diff > 0) == (market == "dnb_home"))
    if market == "cs":
        return int(note == f"{hg}-{ag}")
    if market == "combo":   # note "home_win:+match_over:1.5": every leg must win
        legs = []
        for part in note.split("+"):
            m, _, ln = part.partition(":")
            legs.append(settle(m, float(ln) if ln else None, hg, ag))
        return None if None in legs else int(all(legs))
    if market in ("ah_home", "ah_away") and line is not None:
        margin = (diff if market == "ah_home" else -diff) + line
        return None if margin == 0 else int(margin > 0)
    goals = {"match": tot, "home": hg, "away": ag}
    who, _, side = market.partition("_")
    if who in goals and side in ("over", "under") and line is not None:
        g = goals[who]
        return None if g == line else int((g > line) == (side == "over"))
    return None   # htft and anything unknown


# --- results ----------------------------------------------------------------------

# ParlayAPI /scores returned [] for these on 25 Nov 2026 although games had finished: use
# football-data.co.uk instead (FotMob's API answers 401 since 1 Dec 2026; kept as a last try)
NO_PA_SCORES = {"CHAMPIONSHIP", "BELGIUM_PRO_LEAGUE", "TURKEY_SUPER_LIG", "EREDIVISIE",
                "ARGENTINA_PRIMERA", "BRAZIL_SERIE_A", "SCOTTISH_PREMIERSHIP"}
# football-data updates a day or more after the games, so wait longer before closing a pick unresulted
FD_GRADE_DAYS = 7


def fd_scores(league: str, days: int = FD_GRADE_DAYS, now: datetime | None = None) -> list[dict]:
    """Finished football-data.co.uk games of the last `days` days, in the ParlayAPI scores shape
    (id 'fd:<date>:<home>:<away>', names through FD_ALIASES)."""
    import football_data as fd
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=days + 1)).strftime("%Y-%m-%d")
    out = []
    for m in fd.recent_results(league, since):
        home, away = FD_ALIASES.get(m["home"], m["home"]), FD_ALIASES.get(m["away"], m["away"])
        out.append({"id": f"fd:{m['date']}:{m['home']}:{m['away']}", "commence_time": m["kickoff"],
                    "home_team": home, "away_team": away, "hg": m["hg"], "ag": m["ag"]})
    return out


def fallback_scores(league: str, days: int) -> list[dict]:
    """football-data.co.uk, then FotMob; a source that fails is skipped."""
    for name, f in (("football-data", fd_scores), ("FotMob", fotmob_scores)):
        try:
            got = f(league, days)
        except Exception as e:  # noqa: BLE001 - try the next source
            print(f"({league}: {name} results unavailable: {e})", file=sys.stderr)
            continue
        if got:
            return got
    return []


def fotmob_scores(league: str, days: int = 3, now: datetime | None = None) -> list[dict]:
    """Finished FotMob games of the last `days` days, in the ParlayAPI scores shape (id 'fm:<id>')."""
    import xg_data
    if league.upper() not in xg_data.FOTMOB_LEAGUES:
        return []
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=days + 1)).strftime("%Y-%m-%d")
    return [{"id": f"fm:{m['id']}", "commence_time": m["kickoff"], "home_team": m["home"],
             "away_team": m["away"], "hg": m["hg"], "ag": m["ag"]}
            for m in xg_data.fotmob_fixtures(league, max_age_hours=2)
            if m["finished"] and (m["kickoff"] or "") >= since]


def fetch_scores(league: str, days: int = 3) -> list[dict]:
    """Completed games of a league in the last `days` days from ParlayAPI (cached 2 h);
    football-data / FotMob for leagues ParlayAPI has no scores for, or when it returns none."""
    if league in NO_PA_SCORES:
        return fallback_scores(league, max(days, FD_GRADE_DAYS))
    sport = pa.SPORT_KEYS.get(league)
    if not sport or not pa.enabled():
        return fallback_scores(league, days)

    def fetch():
        if not pa.can_spend(2):
            raise RuntimeError("ParlayAPI daily credit allowance reached")
        body = pa._get(f"sports/{sport}/scores", daysFrom=days)
        pa._add_spent(2)
        return body
    try:
        body, _ = aps._cached(f"pa:scores:{sport}:{days}", 2.0, fetch)
    except Exception as e:  # noqa: BLE001 - over the credit allowance or ParlayAPI down
        print(f"({league}: ParlayAPI scores unavailable: {e}; trying football-data)", file=sys.stderr)
        return fallback_scores(league, days)
    out = []
    for e in body or []:
        sc = {s.get("name"): s.get("score") for s in e.get("scores") or []}
        try:
            hg, ag = int(sc[e["home_team"]]), int(sc[e["away_team"]])
        except (KeyError, TypeError, ValueError):
            continue
        if e.get("completed"):
            out.append({**e, "hg": hg, "ag": ag})
    return out or fallback_scores(league, days)


def store_results(con, league: str, games: list[dict]) -> int:
    sport = pa.SPORT_KEYS.get(league, league)
    for g in games:
        con.execute("INSERT OR REPLACE INTO matches (match_id, league_id, date, home, away, hg, ag) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (g["id"] if g["id"][:3] in ("fm:", "fd:") else f"pa:{g['id']}", sport, g["commence_time"], g["home_team"], g["away_team"], g["hg"], g["ag"]))
    return len(games)


def _find_game(row, games: list[dict]) -> dict | None:
    import alt_markets as am
    best, score = None, 0.0
    day = datetime.fromisoformat(row["kickoff"][:10])
    for g in games:
        # +-1 day: football-data dates are UK local time, kickoffs here are UTC
        if abs((datetime.fromisoformat(g["commence_time"][:10]) - day).days) > 1:
            continue
        s = sum(1.0 if _is(a, b) else am.similar(a, b)   # _is knows aliases (PSG = Paris SG)
                for a, b in ((row["home"], g["home_team"]), (row["away"], g["away_team"])))
        if s > score:
            best, score = g, s
    return best if score >= 1.4 else None


def grade(days: int = 3, now: datetime | None = None) -> str:
    """Settle every ungraded pa: prediction whose game ended (kickoff + 2.5 h)."""
    now = now or datetime.now(timezone.utc)
    cutoff = (now - timedelta(hours=2.5)).strftime("%Y-%m-%dT%H:%M:%S")
    oldest = (now - timedelta(days=days)).strftime("%Y-%m-%d")
    con = db.connect()
    rows = con.execute("SELECT * FROM predictions WHERE outcome IS NULL AND graded_at IS NULL "
                       "AND match_key LIKE 'pa:%' AND kickoff < ?", (cutoff,)).fetchall()
    by_league: dict[str, list] = {}
    for r in rows:
        by_league.setdefault(r["league"], []).append(r)
    graded = voided = unmatched = stored = 0
    notes = []
    for league, items in by_league.items():
        try:
            games = fetch_scores(league, days)
        except Exception as e:  # noqa: BLE001 - one league failing must not stop the rest
            notes.append(f"{league}: scores unavailable ({e})")
            continue
        stored += store_results(con, league, games)
        for r in items:
            g = _find_game(r, games)
            if g is None:
                lim = oldest if league not in NO_PA_SCORES else \
                    (now - timedelta(days=max(days, FD_GRADE_DAYS))).strftime("%Y-%m-%d")
                if r["kickoff"][:10] < lim:   # outside the scores window: give up
                    con.execute("UPDATE predictions SET graded_at=?, note=note || ' [no result]' WHERE id=?",
                                (db.now(), r["id"]))
                unmatched += 1
                continue
            line = None if r["line"] == db.NO_LINE else r["line"]
            res = settle(r["market"], line, g["hg"], g["ag"], r["note"].split(" ")[0])
            profit = None
            if res is not None and r["odds_dec"]:
                profit = r["odds_dec"] - 1 if res else -1.0
            con.execute("UPDATE predictions SET outcome=?, profit=?, graded_at=? WHERE id=?",
                        (res, profit, db.now(), r["id"]))
            graded += res is not None
            voided += res is None
        con.commit()   # release the write lock: the next fetch_scores caches via its own connection
    con.commit()
    return (f"Weekend records: {graded} graded, {voided} void/push, {unmatched} without a result yet; "
            f"{stored} final scores stored." + ("".join("\n" + n for n in notes)))


# --- learning from the records ------------------------------------------------------

def _band(p: float) -> tuple[float, float]:
    return next((b for b in BANDS if b[0] <= p < b[1]), BANDS[0])


def band_record(source: str, p: float, con=None) -> tuple[int, float | None]:
    """(graded picks, hit rate) of `source` in p's probability band."""
    con = con or db.connect()
    lo, hi = _band(p)
    rows = con.execute("SELECT outcome FROM predictions WHERE source=? AND outcome IS NOT NULL "
                       "AND prob >= ? AND prob < ?", (source, lo, hi)).fetchall()
    if not rows:
        return 0, None
    return len(rows), sum(r["outcome"] for r in rows) / len(rows)


def calibrated(source: str, p: float, con=None) -> float:
    """p shrunk toward the band's observed hit rate: (PRIOR_N*p + n*hit) / (PRIOR_N + n)."""
    n, hit = band_record(source, p, con)
    return p if not n else (PRIOR_N * p + n * hit) / (PRIOR_N + n)


def report(since: str | None = None) -> str:
    con = db.connect()
    q = "SELECT source, prob, outcome, odds_dec, profit FROM predictions WHERE match_key LIKE 'pa:%' " \
        "AND outcome IS NOT NULL" + (" AND kickoff >= ?" if since else "")
    rows = con.execute(q, (since,) if since else ()).fetchall()
    if not rows:
        return "Weekend records: nothing graded yet (run `python weekend_records.py grade` after the games)."
    out = ["Weekend records: predicted vs actual (graded picks only)",
           f"{'source':14} {'band':9} {'n':>5} {'predicted':>9} {'actual':>7} {'Brier':>6} {'profit/unit':>11}"]
    for src in SOURCES:
        rs = [r for r in rows if r["source"] == src and r["prob"] is not None]
        if not rs:
            continue
        for lo, hi in BANDS + [(0.0, 1.01)]:
            b = [r for r in rs if lo <= r["prob"] < hi]
            if not b:
                continue
            priced = [r["profit"] for r in b if r["profit"] is not None]
            out.append(f"{src:14} {'all' if lo == 0 else f'{lo:.0%}-{min(hi, 1):.0%}':9} {len(b):5d} "
                       f"{statistics.mean(r['prob'] for r in b):9.1%} "
                       f"{statistics.mean(r['outcome'] for r in b):7.1%} "
                       f"{statistics.mean((r['prob'] - r['outcome']) ** 2 for r in b):6.3f} "
                       f"{(f'{statistics.mean(priced):+.3f} ({len(priced)})' if priced else '-'):>11}")
    out.append("Bands need ~50+ graded picks before the hit rate means much.")
    return "\n".join(out)


# --- form and head-to-head (context only) -----------------------------------------

# football-data.co.uk short names -> the full names ParlayAPI / FotMob use (so _is can match them)
FD_ALIASES = {
    "Man United": "Manchester United", "Man City": "Manchester City", "Nott'm Forest": "Nottingham Forest",
    "Wolves": "Wolverhampton Wanderers", "Sheffield Weds": "Sheffield Wednesday", "Sheffield United":
    "Sheffield United", "West Brom": "West Bromwich Albion", "QPR": "Queens Park Rangers",
    "Ath Madrid": "Atletico Madrid", "Ath Bilbao": "Athletic Bilbao", "Sociedad": "Real Sociedad",
    "Betis": "Real Betis", "Celta": "Celta Vigo", "Vallecano": "Rayo Vallecano", "Espanol": "Espanyol",
    "Alaves": "Deportivo Alaves", "Paris SG": "Paris Saint Germain", "St Etienne": "Saint Etienne",
    "M'gladbach": "Borussia Monchengladbach", "Dortmund": "Borussia Dortmund", "Leverkusen":
    "Bayer Leverkusen", "Ein Frankfurt": "Eintracht Frankfurt", "FC Koln": "FC Koln", "Hoffenheim":
    "TSG Hoffenheim", "Stuttgart": "VfB Stuttgart", "Freiburg": "SC Freiburg", "Mainz": "Mainz 05",
    "Hamburg": "Hamburger SV", "Schalke 04": "Schalke 04", "Heidenheim": "FC Heidenheim",
    "Milan": "AC Milan", "Roma": "AS Roma", "Verona": "Hellas Verona", "Sp Lisbon": "Sporting Lisbon",
    "Sp Braga": "Braga", "Guimaraes": "Vitoria Guimaraes", "PSV Eindhoven": "PSV Eindhoven",
    "For Sittard": "Fortuna Sittard", "Go Ahead Eagles": "Go Ahead Eagles", "Nijmegen": "NEC Nijmegen",
    "Zwolle": "PEC Zwolle", "St Mirren": "St. Mirren", "St Johnstone": "St. Johnstone",
    "Dundee United": "Dundee United", "St. Gilloise": "Union Saint-Gilloise", "Club Brugge": "Club Brugge",
    "St Truiden": "Sint-Truiden", "Oud-Heverlee Leuven": "OH Leuven", "Standard": "Standard Liege",
    "Gaziantep": "Gaziantep FK", "Buyuksehyr": "Istanbul Basaksehir", "Karagumruk": "Fatih Karagumruk",
}
FD_EXTRA_DIVS = {"BELGIUM_PRO_LEAGUE": "B1", "TURKEY_SUPER_LIG": "T1"}   # main-league CSVs, same format
FOTMOB_ALIAS = {"UEFA_CHAMPIONS_LEAGUE": "UCL"}
H2H_SEASONS = 4   # previous football-data seasons loaded for head-to-head


def _fd_history(league: str) -> list[dict]:
    """Previous seasons' results from football-data.co.uk (free, cached 24 h); the current
    season comes from FotMob, so it is left out here to avoid double counting."""
    import football_data as fd
    fd.DIVS.update(FD_EXTRA_DIVS)
    if league not in fd.DIVS:
        return []
    cur = int(fd._current_season()[:2])
    seasons = [f"{y - 1:02d}{y:02d}" for y in range(cur, cur - H2H_SEASONS, -1)]
    return [{"date": m["date"], "home": FD_ALIASES.get(m["home"], m["home"]),
             "away": FD_ALIASES.get(m["away"], m["away"]), "hg": m["hg"], "ag": m["ag"]}
            for m in fd.load(league, seasons)]


def _results(league: str | None) -> list[dict]:
    """Stored final scores (ParlayAPI and FotMob-graded), FotMob's current season and
    football-data.co.uk's previous seasons for the league (where covered)."""
    con = db.connect()
    # one league only, so 'Inter' never meets 'Inter Miami' (see _is)
    lg = (league or "").upper()
    sport = pa.SPORT_KEYS.get(lg)
    rows = [dict(r) for r in con.execute("SELECT date, home, away, hg, ag FROM matches WHERE "
                                         "(match_id LIKE 'pa:%' OR match_id LIKE 'fm:%' OR match_id LIKE 'fd:%') AND league_id = ?",
                                         (sport,)).fetchall()]
    if league:
        try:
            import xg_data
            fm = FOTMOB_ALIAS.get(lg, lg)
            if fm in xg_data.FOTMOB_LEAGUES:
                rows += [{"date": m["kickoff"], "home": m["home"], "away": m["away"], "hg": m["hg"], "ag": m["ag"]}
                         for m in xg_data.fotmob_fixtures(fm) if m["finished"]]
        except Exception as e:  # noqa: BLE001 - context only
            print(f"(FotMob results unavailable: {e}; using football-data for this season)", file=sys.stderr)
            try:
                import football_data as fd
                rows += [{"date": m["date"], "home": FD_ALIASES.get(m["home"], m["home"]),
                          "away": FD_ALIASES.get(m["away"], m["away"]), "hg": m["hg"], "ag": m["ag"]}
                         for m in fd.recent_results(lg, "2000-01-01", 24)]
            except Exception as e2:  # noqa: BLE001 - context only
                print(f"(football-data current season unavailable: {e2})", file=sys.stderr)
        try:
            rows += _fd_history(lg)
        except Exception as e:  # noqa: BLE001 - context only
            print(f"(football-data history unavailable: {e})", file=sys.stderr)
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["date"] or "", reverse=True):
        k = ((r["date"] or "")[:10], r["hg"], r["ag"])
        if k + (r["home"][:4],) in seen:
            continue
        seen.add(k + (r["home"][:4],))
        out.append(r)
    return out


# normalised (alt_markets._norm) spellings that differ between ParlayAPI, FotMob and football-data
TEAM_ALIASES = {
    "psg": "paris saint germain", "bayern munchen": "bayern munich", "sporting cp": "sporting lisbon",
    "gimnasia lp": "gimnasia la plata", "gimnasia esgrima mendoza": "gimnasia mendoza",
    "inter milan": "inter", "internazionale": "inter",
    "paris": "paris fc",   # 'Paris FC' normalises to 'paris', which whole-word-matches PSG
}


def _is(team: str, name: str) -> bool:
    """Same club? Stricter than alt_markets.similar: 'Manchester United' vs
    'Manchester City' scores 0.81 there, so use containment or ratio >= 0.9."""
    import difflib
    import alt_markets as am
    a, b = am._norm(team), am._norm(name)
    a, b = TEAM_ALIASES.get(a, a), TEAM_ALIASES.get(b, b)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 4 and (f" {short} " in f" {long_} "):    # whole-word containment
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


def _letter(r: dict, team: str) -> str:
    gf, ga = (r["hg"], r["ag"]) if _is(team, r["home"]) else (r["ag"], r["hg"])
    return "W" if gf > ga else ("D" if gf == ga else "L")


def form(team: str, league: str | None = None, n: int = 5, results: list[dict] | None = None) -> str:
    """Last n results of a team, newest first, e.g. 'WWDLW'."""
    results = results if results is not None else _results(league)
    games = [r for r in results if _is(team, r["home"]) or _is(team, r["away"])][:n]
    return "".join(_letter(r, team) for r in games)


def head_to_head(home: str, away: str, league: str | None = None, n: int = 5,
                 results: list[dict] | None = None) -> list[str]:
    """Last n meetings, newest first, as 'YYYY-MM-DD Home 2-1 Away'."""
    results = results if results is not None else _results(league)
    games = [r for r in results if (_is(home, r["home"]) and _is(away, r["away"]))
             or (_is(away, r["home"]) and _is(home, r["away"]))][:n]
    return [f"{(r['date'] or '')[:10]} {r['home']} {r['hg']}-{r['ag']} {r['away']}" for r in games]


def main(argv: list[str]) -> None:
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    args = [a for a in argv if not a.startswith("--")]
    if args and args[0] == "grade":
        print(grade(int(opts.get("days", 3))))
    elif args and args[0] == "report":
        print(report(opts.get("since")))
    elif args and args[0] == "form" and len(args) >= 2:
        league = opts.get("league")
        res = _results(league)
        for t in args[1:3]:
            print(f"{t}: last 5 {form(t, results=res) or '-'}")
        if len(args) >= 3:
            print("Head-to-head:", *(head_to_head(args[1], args[2], results=res) or ["none stored"]), sep="\n  ")
    else:
        print(__doc__)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
