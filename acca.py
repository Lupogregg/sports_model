"""Accumulator builder with leg logging, per-sport grading and a feature report.

Sources: API-Sports football (v3) plus its basketball, hockey, handball,
volleyball, baseball and rugby APIs (same key; each sport has its own free
quota of 100 requests/day). Scan pipeline:

  1. Games starting in the next `hours` (default 24) that have not started.
     Major leagues are scanned first, then the rest by kickoff, up to
     `max_requests` new odds requests per sport (odds cached 3 h).
  2. Per outcome: median no-vig probability across books (power method), the
     second-best price (one stale or boosted quote can't inflate the slip),
     Pinnacle's no-vig probability and the spread between books.
  3. Every outcome with fair probability in [LOG_MIN, LOG_MAX] and >= 3 books is
     logged to db.acca_legs. Re-scans update it and keep the first probability,
     so movement between scans is measured.
  4. Per game, the leg with fair probability in [min_prob, max_prob] and price
     >= min_price that loses the least probability per unit of odds:
     cost = ln(1/p) / ln(price) (< 1 means EV > 0). Legs whose EV at the
     second-best price exceeds `max_ev` are treated as bad data.
  5. Legs are added cheapest first until the total reaches `lo`, never above
     `hi`. The slip is saved to db.acca_slips.

grade_legs() settles logged legs from each sport's results; report() compares
predicted with actual hit rates by sport, market family, probability band,
number of books, Pinnacle's view, book spread, movement and league tier.

Markets: Home/Away, 3Way Result + Double Chance, Over/Under, Total - Home/Away
(.5 lines only, so no pushes). No Asian Handicap: its signs are inconsistent
across books on API-Sports. Football uses daily_picks' markets plus match-statistic
markets: corners (total, per team, 1x2) and shots / shots on target (total, 1x2).
Those are logged and graded (via fixtures/statistics, one request per game) but kept
off slips (SLIP_STATS) until the report shows how they price; shots come from Bet365
only, so they are logged from a single book.

CLI:
  python acca.py [LO-HI] [--sports football,basketball] [--hours 24] [--no-log]
  python acca.py grade
  python acca.py report [--since 2026-11-12] [--chosen]   (--chosen: best leg per game only)
"""

import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import api_sports_client as aps
import bettingdata_client as bd
import daily_picks as dp
import db
import parlay_client as pa
import sgo_client as sgo

DEFAULT_SPORTS = ["football", "basketball", "hockey", "handball", "volleyball", "baseball", "rugby"]
LOG_MIN, LOG_MAX = 0.50, 0.97  # probability band logged for the report (wider than the slip band)

# League-name fragments scanned first (bigger markets: more books, sharper prices).
MAJOR = ("NBA", "Euroleague", "Eurocup", "NCAA", "NHL", "KHL", "SHL", "Liiga", "MLB", "Champions League",
         "Bundesliga", "Handbollsligan", "Superliga", "Top 14", "Premiership", "Super Rugby")

# Sports where Home/Away settles including overtime / extra innings.
INCL_OT = {"basketball": " (incl. OT)", "hockey": " (incl. OT)", "baseball": " (incl. extra innings)"}

FINISHED = {"FT", "AOT", "AP", "AET", "PEN"}
VOID = {"CANC", "PST", "ABD", "AWD", "WO", "INTR", "SUSP"}


def _f(x) -> float | None:
    try:
        v = float(x)
        return v if v > 1 else None
    except (TypeError, ValueError):
        return None


def _half_line(x: float) -> bool:
    return abs(x * 2 - round(x * 2)) < 1e-9 and round(x * 2) % 2 == 1


def _split(value: str) -> tuple[str, float] | None:
    """'Over 213.5' -> ('Over', 213.5)."""
    parts = str(value).split()
    if len(parts) != 2:
        return None
    try:
        return parts[0], float(parts[1])
    except ValueError:
        return None


# --- market parsing -------------------------------------------------------------------

def generic_quotes(bookmaker: dict, sport: str) -> dict[tuple, dict]:
    """One bookmaker's no-vig probability and price per outcome, keyed by a selection tuple.

    Keys: ('ha', side), ('3w', side), ('dc', '1X'|'X2'), (market name, 'over'|'under', line).
    Values carry 'label' with {home}/{away} placeholders and the bookmaker's market name.
    """
    bets = {b.get("name"): b.get("values") or [] for b in bookmaker.get("bets") or []}
    out: dict[tuple, dict] = {}

    def put(key, fair, price, lbl, market):
        out[key] = {"fair": fair, "price": price, "label": lbl, "market": market}

    ha = {v.get("value"): _f(v.get("odd")) for v in bets.get("Home/Away", [])}
    if ha.get("Home") and ha.get("Away"):
        ot = INCL_OT.get(sport, "")
        put(("ha", "home"), sgo.devig_pair(ha["Home"], ha["Away"]), ha["Home"], "{home} to win" + ot, "Home/Away")
        put(("ha", "away"), sgo.devig_pair(ha["Away"], ha["Home"]), ha["Away"], "{away} to win" + ot, "Home/Away")

    tw = {v.get("value"): _f(v.get("odd")) for v in bets.get("3Way Result", [])}
    if all(tw.get(k) for k in ("Home", "Draw", "Away")):
        ph, pd, pa = sgo.devig_multi([tw["Home"], tw["Draw"], tw["Away"]])
        reg = "" if sport in ("handball", "rugby") else " (regulation)"
        put(("3w", "home"), ph, tw["Home"], "{home} to win" + reg, "3Way Result")
        put(("3w", "away"), pa, tw["Away"], "{away} to win" + reg, "3Way Result")
        dc = {v.get("value"): _f(v.get("odd")) for v in bets.get("Double Chance", [])}
        for sel, fair, name, lbl in (("1X", ph + pd, "Home/Draw", "{home} or draw"),
                                     ("X2", pd + pa, "Draw/Away", "{away} or draw")):
            if dc.get(name):
                put(("dc", sel), fair, dc[name], lbl + reg, "Double Chance")

    for market, who in (("Over/Under", "Total"), ("Total - Home", "{home}"), ("Total - Away", "{away}")):
        lines: dict[float, dict[str, float]] = {}
        for v in bets.get(market, []):
            s, d = _split(v.get("value")), _f(v.get("odd"))
            if s and d and s[0] in ("Over", "Under") and _half_line(s[1]):
                lines.setdefault(s[1], {})[s[0]] = d
        for line, p in lines.items():
            if p.get("Over") and p.get("Under"):
                put((market, "over", line), sgo.devig_pair(p["Over"], p["Under"]), p["Over"],
                    f"{who} over {line:g}", market)
                put((market, "under", line), sgo.devig_pair(p["Under"], p["Over"]), p["Under"],
                    f"{who} under {line:g}", market)
    # Asian Handicap is deliberately skipped: API-Sports basketball handicap signs are
    # inconsistent across books (Nov 2026: "Away -3" priced shorter than "Away -1"), which
    # produced 76% legs at 2.16.
    return out


# Football match-statistic markets (API-Sports bet ids). Keys: (f"{stat}_{who}_{side}", line)
# for .5-line over/unders, (f"{stat}_1x2_{side}", None) for "which team has more".
# Corners: ~1/3 of fixtures, 5-6 books (Bet365, Betano, 1xBet, Marathonbet, Pinnacle).
# Shots: Bet365 only, bigger leagues; logged from one book, so treat as thin.
STAT_OU = {45: ("corners", "match"), 57: ("corners", "home"), 58: ("corners", "away"),
           211: ("shots", "match"), 87: ("sot", "match")}
STAT_1X2 = {55: "corners", 340: "shots", 176: "sot"}
STAT_TYPES = {"corners": "Corner Kicks", "shots": "Total Shots", "sot": "Shots on Goal"}
STAT_WORDS = {"corners": "corners", "shots": "shots", "sot": "shots on target"}
STAT_MARKETS = {"corners": "Corners", "shots": "Total Shots", "sot": "Shots on Target"}
STAT_MIN_BOOKS = 1   # log stat markets from fewer books than goals (the report splits by books)
SLIP_STATS = False   # stat markets are logged and graded but not put on slips until proven


def stat_kind(key) -> str | None:
    """'corners' / 'shots' / 'sot' for a football stat-market key, else None."""
    k0 = key[0] if isinstance(key, (list, tuple)) else key
    s = str(k0).split("_")[0]
    return s if s in STAT_TYPES else None


def stat_quotes(bookmaker: dict) -> dict[tuple, dict]:
    """One bookmaker's corners / shots / shots-on-target quotes (no-vig, power method)."""
    bets = {b.get("id"): b.get("values") or [] for b in bookmaker.get("bets") or []}
    out: dict[tuple, dict] = {}
    for bet_id, (stat, who) in STAT_OU.items():
        subject = {"match": "Total", "home": "{home}", "away": "{away}"}[who]
        market = STAT_MARKETS[stat] + ("" if who == "match" else f" - {who.title()}")
        for line, p in dp._pairs_by_line(bets.get(bet_id, [])).items():
            if p.get("over") and p.get("under"):
                for side, a, b in (("over", p["over"], p["under"]), ("under", p["under"], p["over"])):
                    out[(f"{stat}_{who}_{side}", line)] = {
                        "fair": sgo.devig_pair(a, b), "price": a, "market": market,
                        "label": f"{subject} {STAT_WORDS[stat]} {side} {line:g}"}
    for bet_id, stat in STAT_1X2.items():
        v = {x.get("value"): _f(x.get("odd")) for x in bets.get(bet_id, [])}
        if all(v.get(k) for k in ("Home", "Draw", "Away")):
            probs = sgo.devig_multi([v["Home"], v["Draw"], v["Away"]])
            for side, name, fair, lbl in (("home", "Home", probs[0], "{home} more " + STAT_WORDS[stat]),
                                          ("draw", "Draw", probs[1], "Level on " + STAT_WORDS[stat]),
                                          ("away", "Away", probs[2], "{away} more " + STAT_WORDS[stat])):
                out[(f"{stat}_1x2_{side}", None)] = {"fair": fair, "price": v[name], "label": lbl,
                                                    "market": STAT_MARKETS[stat] + " 1x2"}
    return out


def football_quotes(bookmaker: dict, sport: str = "football") -> dict[tuple, dict]:
    """daily_picks.book_quotes plus stat_quotes in the generic shape; keys are (market, line)."""
    names = {"home_win": "Match Winner", "away_win": "Match Winner", "draw": "Match Winner",
             "dc_1X": "Double Chance", "dc_X2": "Double Chance", "dc_12": "Double Chance",
             "dnb_home": "Home/Away (draw no bet)", "dnb_away": "Home/Away (draw no bet)",
             "btts_yes": "Both Teams Score", "btts_no": "Both Teams Score"}
    out = {}
    for (m, line), q in dp.book_quotes(bookmaker).items():
        lbl = dp.LABELS[m].replace("{line}", f"{line:g}" if line is not None else "")
        market = names.get(m) or {"match": "Goals Over/Under", "home": "Total - Home",
                                  "away": "Total - Away"}[m.split("_")[0]]
        out[(m, line)] = {"fair": q["fair"], "price": q["price"], "label": lbl, "market": market}
    out.update(stat_quotes(bookmaker))
    return out


def family(sport: str, key: tuple) -> str:
    """Coarse market family for the report."""
    k0 = key[0]
    if sport == "football" and stat_kind(key):
        stat, who, side = k0.split("_")
        w = STAT_WORDS[stat]
        if who == "1x2":
            return f"{w} 1x2" + (" draw" if side == "draw" else "")
        return f"{w} {'total' if who == 'match' else 'team total'} {side}"
    if sport == "football":
        if k0 in ("home_win", "away_win"):
            return "win (90 min)"
        if k0 == "draw":
            return "draw"
        if k0.startswith("dc_"):
            return "double chance"
        if k0.startswith("dnb_"):
            return "draw no bet"
        if k0.startswith("btts"):
            return "btts " + k0.split("_")[1]
        who, side = k0.split("_")
        return f"{'total' if who == 'match' else 'team total'} {side}"
    if k0 == "ha":
        return "win" + INCL_OT.get(sport, "")
    if k0 == "3w":
        return "win (regulation)"
    if k0 == "dc":
        return "double chance"
    return f"{'total' if k0 == 'Over/Under' else 'team total'} {key[1]}"


def consensus(entry: dict, sport: str, min_books: int = 3) -> list[dict]:
    """Per outcome: median fair, Pinnacle fair, spread, best and second-best price."""
    quotes = football_quotes if sport == "football" else generic_quotes
    per: dict[tuple, dict] = {}
    for bk in entry.get("bookmakers") or []:
        for key, q in quotes(bk, sport).items():
            e = per.setdefault(key, {"fairs": [], "prices": [], "label": q["label"], "market": q["market"],
                                     "pinnacle": None})
            e["fairs"].append(q["fair"])
            if q["price"]:
                e["prices"].append((q["price"], bk.get("name", "?")))
            if str(bk.get("name", "")).lower() == "pinnacle":
                e["pinnacle"] = q["fair"]
    out = []
    for key, e in per.items():
        stat = sport == "football" and stat_kind(key)
        if stat:  # thin markets: log from fewer books; price is the best when only one book quotes
            if len(e["fairs"]) < min(min_books, STAT_MIN_BOOKS) or not e["prices"]:
                continue
        elif len(e["fairs"]) < min_books or len(e["prices"]) < 2:
            continue
        ranked = sorted(e["prices"], reverse=True)
        out.append({"key": key, "fair": statistics.median(e["fairs"]), "best": ranked[0][0],
                    "book": ranked[0][1], "price": ranked[min(1, len(ranked) - 1)][0], "n_books": len(e["fairs"]),
                    "label": e["label"], "market": e["market"], "pinnacle": e["pinnacle"],
                    "spread": max(e["fairs"]) - min(e["fairs"])})
    return out


def leg_cost(fair: float, price: float) -> float:
    """Probability lost per unit of log-odds gained; < 1 means EV > 0."""
    return math.log(1 / fair) / math.log(price)


def build_slip(legs: list[dict], lo: float, hi: float, max_legs: int = 10) -> list[dict]:
    """Cheapest legs first until the product of prices reaches lo, staying <= hi."""
    slip, odds = [], 1.0
    for leg in sorted(legs, key=lambda c: leg_cost(c["fair"], c["price"])):
        if odds >= lo or len(slip) >= max_legs:
            break
        if odds * leg["price"] <= hi:
            slip.append(leg)
            odds *= leg["price"]
    return slip


def slip_replacements(slip: list[dict], legs: list[dict], max_gap: float = 0.03) -> dict[int, dict]:
    """For each slip leg, a stand-in from another game (not on the slip) whose probability is
    within max_gap, cheapest by leg_cost; each game used once. Keyed by id(leg)."""
    used = {(l["sport"], l["game"]["id"]) for l in slip}
    out: dict[int, dict] = {}
    for leg in slip:
        best = None
        for c in legs:
            g = (c["sport"], c["game"]["id"])
            if g in used or abs(c["fair"] - leg["fair"]) > max_gap:
                continue
            if best is None or leg_cost(c["fair"], c["price"]) < leg_cost(best["fair"], best["price"]):
                best = c
        if best:
            out[id(leg)] = best
            used.add((best["sport"], best["game"]["id"]))
    return out


# --- scanning -------------------------------------------------------------------------

def _norm_game(sport: str, g: dict) -> dict | None:
    try:
        fx = g["fixture"] if sport == "football" else g
        country = g["league"].get("country") or (g.get("country") or {}).get("name") or ""
        return {"id": fx["id"], "kickoff": datetime.fromisoformat(fx["date"]),
                "status": fx["status"]["short"], "league_id": g["league"]["id"],
                "league": g["league"]["name"], "country": country,
                "home": g["teams"]["home"]["name"], "away": g["teams"]["away"]["name"]}
    except (KeyError, TypeError, ValueError):
        return None  # unexpected shape for this sport


def _games(sport: str, dates: list[str]) -> list[dict]:
    out = []
    for d in dates:
        rows = aps.get_fixtures_by_date(d)[0] if sport == "football" else aps.get_games_by_date(sport, d)[0]
        out += [n for n in (_norm_game(sport, g) for g in rows) if n]
    return out


def _is_major(sport: str, g: dict) -> bool:
    if sport == "football":
        return g["league_id"] in aps.LEAGUES.values()
    return any(m.lower() in g["league"].lower() for m in MAJOR)


def candidates(sport: str, hours: float = 24, max_requests: int = 25, min_prob: float = 0.70,
               max_prob: float = 0.93, min_price: float = 1.15, min_books: int = 3,
               max_ev: float = 0.10) -> tuple[list[dict], list[dict], str]:
    """(best leg per game, every outcome in the log band, one-line scan summary) for one sport."""
    now = datetime.now(timezone.utc)
    end = now + timedelta(hours=hours)
    dates = [(now.date() + timedelta(days=i)).isoformat() for i in range((end.date() - now.date()).days + 1)]
    games = [g for g in _games(sport, dates) if g["status"] == "NS"
             and now + timedelta(minutes=10) < g["kickoff"] <= end]
    games.sort(key=lambda g: (not _is_major(sport, g), g["kickoff"]))
    get_odds = aps.get_fixture_odds if sport == "football" else (lambda i: aps.get_game_odds(sport, i))

    legs, logged, spent, scanned, pa_books, bd_books = [], [], 0, 0, 0, 0
    league_keys = {v: k for k, v in aps.LEAGUES.items()}
    for g in games:
        if spent >= max_requests:
            break
        entry, hit = get_odds(g["id"])
        spent += 0 if hit else 1
        scanned += 1
        if sport == "football" and g["league_id"] in league_keys:
            entry, n_pa = pa.augment(entry, league_keys[g["league_id"]], g["home"], g["away"],
                                     g["kickoff"].isoformat())
            pa_books += n_pa
        elif sport != "football":
            entry, n_bd = bd.augment(entry, sport, g["league"], g["home"], g["away"],
                                     g["kickoff"].isoformat())
            bd_books += n_bd
        if not entry:
            continue
        best = None
        for q in consensus(entry, sport, min_books):
            leg = {**q, "sport": sport, "game": g, "major": _is_major(sport, g),
                   "pick": q["label"].format(home=g["home"], away=g["away"])}
            if LOG_MIN <= q["fair"] <= LOG_MAX:
                logged.append(leg)
            if sport == "football" and stat_kind(q["key"]) and (not SLIP_STATS or q["n_books"] < min_books):
                continue
            if (min_prob <= q["fair"] <= max_prob and q["price"] >= min_price
                    and q["fair"] * q["price"] - 1 <= max_ev):
                if best is None or leg_cost(q["fair"], q["price"]) < leg_cost(best["fair"], best["price"]):
                    best = leg
        if best:
            legs.append(best)
    left = aps.remaining_for(sport)
    note = (f"{sport}: {len(games)} games in window, {scanned} scanned ({spent} new requests"
            + (f", {left} left today" if left else "") + f"), {len(legs)} usable legs"
            + (f"; ParlayAPI +{pa_books} book quotes" if pa_books else "")
            + (f"; Betting Data API +{bd_books} book quotes" if bd_books else ""))
    return legs, logged, note


def _sel(key: tuple) -> str:
    return json.dumps(list(key))


def log_legs(logged: list[dict], chosen: list[dict], slip: list[dict],
             stamp: str | None = None, singles: list[dict] | None = None) -> dict[tuple, int]:
    """Upsert scanned outcomes into acca_legs; returns {(sport, game_id, sel): id}.

    `stamp` is the scan time (default now); backfills pass when the odds were fetched."""
    con = db.connect()
    stamp = stamp or db.now()
    chosen_ids = {(l["sport"], l["game"]["id"], _sel(l["key"])) for l in chosen}
    slip_ids = {(l["sport"], l["game"]["id"], _sel(l["key"])) for l in slip}
    single_ids = {(l["sport"], l["game"]["id"], _sel(l["key"])) for l in singles or []}
    ids = {}
    for l in logged:
        g = l["game"]
        k = (l["sport"], g["id"], _sel(l["key"]))
        con.execute(
            """INSERT INTO acca_legs (sport, game_id, sel, kickoff, league, country, major, home, away, label,
                   market, family, first_seen, last_seen, first_fair, fair, pinnacle, n_books, spread, best,
                   best_book, price, chosen, on_slip, single)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (sport, game_id, sel) DO UPDATE SET
                   last_seen=excluded.last_seen, scans=scans+1, fair=excluded.fair,
                   pinnacle=COALESCE(excluded.pinnacle, pinnacle), n_books=excluded.n_books,
                   spread=excluded.spread, best=excluded.best, best_book=excluded.best_book,
                   price=excluded.price, kickoff=excluded.kickoff,
                   chosen=MAX(chosen, excluded.chosen), on_slip=MAX(on_slip, excluded.on_slip),
                   single=MAX(single, excluded.single)""",
            (*k, g["kickoff"].strftime("%Y-%m-%dT%H:%M:%SZ"), g["league"], g["country"], int(l["major"]),
             g["home"], g["away"], l["pick"], l["market"], family(l["sport"], l["key"]), stamp, stamp,
             l["fair"], l["fair"], l["pinnacle"], l["n_books"], l["spread"], l["best"], l["book"], l["price"],
             int(k in chosen_ids), int(k in slip_ids), int(k in single_ids)))
    con.commit()
    for k in slip_ids:
        row = con.execute("SELECT id FROM acca_legs WHERE sport=? AND game_id=? AND sel=?", k).fetchone()
        if row:
            ids[k] = row["id"]
    return ids


def scan_sports(sports: list[str], hours: float, max_requests: int, min_prob: float, max_prob: float,
                min_price: float) -> tuple[list[dict], list[dict], list[str]]:
    """candidates() for each sport in parallel: (best legs, logged outcomes, notes)."""
    def scan(s: str):
        if s != "football" and s not in aps.SPORT_HOSTS:
            return [], [], f"{s}: unknown sport (use football, {', '.join(aps.SPORT_HOSTS)})"
        try:
            return candidates(s, hours, max_requests, min_prob, max_prob, min_price)
        except aps.APISportsError as e:
            return [], [], f"{s}: {e}"

    # One thread per sport: each sport API has its own per-minute limit.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(sports)) as pool:
        results = list(pool.map(scan, sports))
    return ([x for r in results for x in r[0]], [x for r in results for x in r[1]], [r[2] for r in results])


def single_pool(logged: list[dict], min_prob: float, max_prob: float, max_ev: float = 0.10,
                min_books: int = 3) -> list[dict]:
    """Outcomes eligible as single picks: fair in band, >= min_books, EV at the 2nd-best price
    <= max_ev (bigger 'edges' are almost always stale or wrong prices). Adds ev and fixture_id."""
    out = []
    for l in logged:
        if not (min_prob <= l["fair"] <= max_prob) or l["n_books"] < min_books:
            continue
        if l["sport"] == "football" and stat_kind(l["key"]) and not SLIP_STATS:
            continue
        ev = l["fair"] * l["price"] - 1
        if ev > max_ev:
            continue
        out.append({**l, "ev": ev, "fixture_id": (l["sport"], l["game"]["id"])})
    return out


def top_singles(n: int = 3, min_prob: float = 0.83, max_prob: float = 0.93, sports: list[str] | None = None,
                hours: float = 24, max_requests: int = 25, min_ev: float | None = None,
                log: bool = True) -> str:
    """The day's n best single outcomes across sports at min..max market probability, one per
    game, ranked by EV at the second-best price, each with a replacement from another game
    within 3pp. Logged to acca_legs (single=1) and graded with the accumulator legs."""
    legs, logged, notes = scan_sports(sports or DEFAULT_SPORTS, hours, max_requests, min_prob, max_prob, 1.01)
    band = single_pool(logged, min_prob, max_prob)
    pool = band if min_ev is None else [c for c in band if c["ev"] >= min_ev]
    best: dict = {}
    for c in sorted(pool, key=lambda c: (-c["ev"], -c["fair"])):
        best.setdefault(c["fixture_id"], c)
    picks = sorted(best.values(), key=lambda c: (-c["ev"], -c["fair"]))[:n]
    alts = dp.replacements(picks, pool)
    if log:
        log_legs(logged, legs, [], singles=picks)
    out = [f"Top {n} singles at {min_prob:.0%}-{max_prob:.0%}, games in the next {hours:g} h"] + notes
    out.append(f"{len(band)} outcomes in the band from {len({c['fixture_id'] for c in band})} games; "
               f"{sum(c['ev'] >= 0.05 for c in band)} at EV >= +5% vs the 2nd-best price"
               + (f"; minimum EV {min_ev:+.0%} applied" if min_ev is not None else "") + ".")
    if not picks:
        return "\n".join(out + ["No viable picks today."])
    out.append("")
    out.append(f"{'#':>3} {'KO UTC':8} {'Sport':10} {'League':20} {'Pick':50} {'Fair':>5} {'Odds':>5} "
               f"{'Best':>5} {'Book':11} {'EV':>6} {'Stake':>6}")

    def row(tag: str, c: dict) -> str:
        g = c["game"]
        # quarter-Kelly capped at 2%: at 1.10 odds full Kelly turns a +2% (unproven) gap into 20%+
        kelly = min(max(c["ev"] / (c["price"] - 1), 0.0) / 4, 0.02) if c["price"] > 1 else 0.0
        pick = f"{c['pick']}  [{g['home']} v {g['away']}]"
        return (f"{tag:>3} {g['kickoff'].strftime('%d %H:%M'):8} {c['sport'][:10]:10} {g['league'][:20]:20} "
                f"{pick[:50]:50} {c['fair']:5.0%} {c['price']:5.2f} {c['best']:5.2f} {c['book'][:11]:11} "
                f"{c['ev']:+6.1%} {kelly:6.1%}")

    for i, p in enumerate(picks, 1):
        out.append(row(str(i), p))
        if id(p) in alts:
            out.append(row("alt", alts[id(p)]))
    out.append("")
    out.append(f"Expected winners {sum(p['fair'] for p in picks):.1f} of {len(picks)}; chance all "
               f"{len(picks)} win {math.prod(p['fair'] for p in picks):.0%} "
               f"(as one treble: odds {math.prod(p['price'] for p in picks):.2f}).")
    out.append("Fair = median no-vig probability across books (the market; no model here beats it). "
               "Odds = 2nd-best price, Best = top price. EV is vs the books' own median, so a few % is price "
               "noise, not proven edge. Stake = quarter-Kelly capped at 2% of bankroll; 0% = no edge. "
               "alt = replacement from another game within 3pp. Graded with the accumulator legs: "
               "python acca.py report ('picked by tool: top single').")
    return "\n".join(out)


def find_acca(lo: float = 5.0, hi: float = 7.0, sports: list[str] | None = None, hours: float = 24,
              max_requests: int = 25, min_prob: float = 0.70, max_prob: float = 0.93,
              min_price: float = 1.15, max_legs: int = 10, log: bool = True) -> str:
    legs, logged, notes = scan_sports(sports or DEFAULT_SPORTS, hours, max_requests, min_prob, max_prob,
                                      min_price)

    slip = build_slip(legs, lo, hi, max_legs)
    odds = math.prod(l["price"] for l in slip) if slip else 1.0
    p = math.prod(l["fair"] for l in slip) if slip else 1.0
    out = [f"Accumulator {lo:g}-{hi:g} odds, games in the next {hours:g} h"] + notes
    if log:
        ids = log_legs(logged, legs, slip)
        if slip:
            con = db.connect()
            con.execute("INSERT INTO acca_slips (created_at, lo, hi, odds, prob, leg_ids) VALUES (?,?,?,?,?,?)",
                        (db.now(), lo, hi, odds, p,
                         json.dumps([ids.get((l["sport"], l["game"]["id"], _sel(l["key"]))) for l in slip])))
            con.commit()
        out.append(f"Logged {len(logged)} outcomes ({LOG_MIN:.0%}-{LOG_MAX:.0%}) for grading; "
                   f"python acca.py report shows how they did.")
    out.append("")
    if not slip:
        return "\n".join(out + ["No usable legs found."])
    slip.sort(key=lambda l: l["game"]["kickoff"])
    out.append(f"{'KO UTC':11} {'Sport':10} {'League':22} {'Pick':52} {'Market':16} {'Odds':>5} {'Best':>5} "
               f"{'Book':11} {'Prob':>4}")
    alts = slip_replacements(slip, legs)

    def leg_line(l: dict, tag: str = "") -> str:
        g = l["game"]
        lg = f"{g['league']} ({g['country']})" if g["country"] else g["league"]
        pick = f"{tag}{l['pick']}  [{g['home']} v {g['away']}]"
        return (f"{g['kickoff'].strftime('%d %H:%M'):11} {l['sport'][:10]:10} {lg[:22]:22} {pick[:52]:52} "
                f"{l['market'][:16]:16} {l['price']:5.2f} {l['best']:5.2f} {l['book'][:11]:11} {l['fair']:4.0%}")

    for l in slip:
        out.append(leg_line(l))
        if id(l) in alts:
            out.append(leg_line(alts[id(l)], "  alt: "))
    out.append("")
    out.append(f"Total odds {odds:.2f} ({len(slip)} legs). Chance all win: {p:.0%}. "
               f"EV at these prices: {p * odds - 1:+.0%}.")
    kelly = (p * odds - 1) / (odds - 1) if odds > 1 else 0.0
    out.append(f"Kelly stake: {max(kelly, 0):.1%} of bankroll" + (
        " (EV is negative: the fair probabilities say do not bet this slip; stake only what you would "
        "spend on entertainment)" if kelly <= 0 else " (quarter-Kelly or less is customary)")
        + f". Break-even needs {1 / odds:.0%}; at {odds:.1f} odds no slip can win 80%+ unless the "
          f"prices are badly wrong.")
    if odds < lo:
        out.append(f"Could not reach {lo:g} within {hi:g} with the legs available; widen the range or the window.")
    if alts:
        out.append(f"alt = replacement from another game within 3pp of the leg it sits under ({len(alts)} of "
                   f"{len(slip)} legs have one); swapping changes the total odds slightly.")
    out.append("Odds = second-best price across books (Best = top price, Book = who offers it). Prob = median "
               "no-vig probability. Check each price at your bookmaker; settle rules (OT, regulation) as shown.")
    return "\n".join(out)


# --- settlement -----------------------------------------------------------------------

def _pair(x) -> tuple[int, int] | None:
    """'2-1' or {'home': 2, 'away': 1} -> (2, 1)."""
    if isinstance(x, dict):
        h, a = x.get("home"), x.get("away")
        return (int(h), int(a)) if h is not None and a is not None else None
    if isinstance(x, str) and "-" in x:
        h, a = x.split("-", 1)
        try:
            return int(h), int(a)
        except ValueError:
            return None
    return None


def scores(sport: str, g: dict) -> dict | None:
    """{'final': (h, a), 'reg': (h, a), 'points': (h, a) | None} from a finished game.

    final includes OT / extra innings / the shootout goal (hockey); reg is regulation
    time; points is volleyball points summed over sets (final there is sets won).
    """
    s = g.get("scores") or {}
    try:
        if sport == "football":
            ft = s.get("fulltime") or g.get("score", {}).get("fulltime") or {}
            pair = (int(ft["home"]), int(ft["away"]))
            return {"final": pair, "reg": pair, "points": None}
        if sport in ("basketball", "baseball"):
            final = (int(s["home"]["total"]), int(s["away"]["total"]))
            reg = final
            if sport == "basketball":
                reg = (final[0] - int(s["home"].get("over_time") or 0), final[1] - int(s["away"].get("over_time") or 0))
            return {"final": final, "reg": reg, "points": None}
        final = (int(s["home"]), int(s["away"]))
        periods = g.get("periods") or {}
        reg, points = final, None
        if sport == "hockey":
            ps = [_pair(periods.get(k)) for k in ("first", "second", "third")]
            if all(ps):
                reg = (sum(p[0] for p in ps), sum(p[1] for p in ps))
        elif sport == "handball":
            ps = [_pair(periods.get(k)) for k in ("first", "second")]
            if all(ps):
                reg = (sum(p[0] for p in ps), sum(p[1] for p in ps))
        elif sport == "volleyball":
            ps = [p for p in (_pair(v) for v in periods.values()) if p]
            points = (sum(p[0] for p in ps), sum(p[1] for p in ps)) if ps else None
        return {"final": final, "reg": reg, "points": points}
    except (KeyError, TypeError, ValueError):
        return None


def settle_leg(sport: str, key: list, sc: dict) -> int | None:
    """1 won, 0 lost, None push / not gradable."""
    k0 = key[0]
    if sport == "football" and stat_kind(key):
        pair = (sc.get("stats") or {}).get(stat_kind(key))
        if not pair:
            return None
        h, a = pair
        _, who, side = k0.split("_")
        if who == "1x2":
            return int({"home": h > a, "draw": h == a, "away": a > h}[side])
        stat = {"match": h + a, "home": h, "away": a}[who]
        return int(stat > key[1] if side == "over" else stat < key[1])
    if sport == "football":
        hg, ag = sc["final"]
        profit = dp.settle(k0, key[1], hg, ag, 2.0)
        return None if profit is None or profit == 0 else int(profit > 0)
    if k0 == "ha":
        h, a = sc["final"]
        return None if h == a else int((h > a) == (key[1] == "home"))
    if k0 in ("3w", "dc"):
        h, a = sc["reg"]
        win = {"home": h > a, "away": a > h, "1X": h >= a, "X2": a >= h}.get(key[1])
        return None if win is None else int(win)
    market, side, line = key
    h, a = sc["final"]
    if sport == "volleyball" and line > 10:  # points totals; small lines are sets
        if not sc["points"]:
            return None
        h, a = sc["points"]
    stat = {"Over/Under": h + a, "Total - Home": h, "Total - Away": a}.get(market)
    if stat is None:
        return None
    return int(stat > line if side == "over" else stat < line)


def match_stats(fixture: dict, resp: list[dict]) -> dict[str, tuple[int, int]]:
    """fixtures/statistics response -> {'corners': (h, a), 'shots': ..., 'sot': ...}, matched
    to home/away by team id (falls back to response order). Missing values are left out."""
    if len(resp) != 2:
        return {}
    home_id = ((fixture.get("teams") or {}).get("home") or {}).get("id")
    if home_id is not None and resp[1].get("team", {}).get("id") == home_id:
        resp = [resp[1], resp[0]]
    vals = [{s.get("type"): s.get("value") for s in t.get("statistics") or []} for t in resp]
    out = {}
    for stat, name in STAT_TYPES.items():
        try:
            out[stat] = (int(vals[0][name]), int(vals[1][name]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def grade_legs(max_id_lookups: int = 15, max_stat_lookups: int = 25, stats_wait_days: float = 1) -> str:
    """Settle logged legs whose games kicked off > 4 h ago. One games-by-date request per
    sport and date; dates outside the free plan's yesterday..tomorrow window fall back to
    one request per game, at most `max_id_lookups` per run.

    Football corner/shot legs also need fixtures/statistics: one request per game (cached
    once published), at most `max_stat_lookups` per run. Games whose statistics are still
    missing `stats_wait_days` after kickoff are voided ("void: no stats")."""
    con = db.connect()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = con.execute("SELECT * FROM acca_legs WHERE graded_at IS NULL AND kickoff < ?", (cutoff,)).fetchall()
    by = defaultdict(list)
    for r in rows:
        by[(r["sport"], r["kickoff"][:10])].append(r)
    stamp = db.now()
    graded = void = lookups = stat_lookups = 0
    errors = []
    stats_cache: dict[int, dict | None] = {}
    stats_blocked = False
    stats_cutoff = (datetime.now(timezone.utc) - timedelta(days=stats_wait_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def stats_for(gid: int, g: dict) -> dict | None:
        """Parsed stats, {} if published-but-empty, None if not fetched (cap or error)."""
        nonlocal stat_lookups, stats_blocked
        if gid in stats_cache:
            return stats_cache[gid]
        cached = db.connect().execute("SELECT 1 FROM api_cache WHERE key=?", (f"aps:stats:{gid}",)).fetchone()
        if not cached and (stats_blocked or stat_lookups >= max_stat_lookups):
            return None
        # the fetch caches through its own connection: release our pending write lock first,
        # or SQLite reports "database is locked" (seen 16 Nov 2026, first corner/shot grading)
        con.commit()
        try:
            resp = aps.get_fixture_statistics(gid)
        except aps.APISportsError as e:
            errors.append(f"stats {gid}: {e}")
            stats_blocked = True
            return None
        stat_lookups += 0 if cached else 1
        stats_cache[gid] = match_stats(g, resp)
        return stats_cache[gid]
    for (sport, day), items in sorted(by.items()):
        try:
            raw = aps.get_fixtures_by_date(day, 0.25)[0] if sport == "football" else \
                aps.get_games_by_date(sport, day, 0.25)[0]
            games = {(g["fixture"] if sport == "football" else g)["id"]: g for g in raw}
        except aps.APISportsError:
            games = {}
            for gid in sorted({r["game_id"] for r in items}):
                if lookups >= max_id_lookups:
                    break
                try:
                    g = aps.get_fixture(gid) if sport == "football" else aps.get_game(sport, gid)
                except aps.APISportsError as e:
                    errors.append(f"{sport} {gid}: {e}")
                    break
                lookups += 1
                if g:
                    games[gid] = g
        for r in items:
            g = games.get(r["game_id"])
            if not g:
                continue
            st = (g["fixture"] if sport == "football" else g)["status"]["short"]
            if st in VOID:
                con.execute("UPDATE acca_legs SET graded_at=?, note=? WHERE id=?", (stamp, f"void: {st}", r["id"]))
                void += 1
                continue
            if st not in FINISHED:
                continue
            sc = scores(sport, g)
            if not sc:
                continue
            key = json.loads(r["sel"])
            if sport == "football" and stat_kind(key):
                st_ = stats_for(r["game_id"], g)
                if st_ is None:
                    continue  # not fetched this run (cap reached or request failed)
                if stat_kind(key) not in st_:
                    if r["kickoff"] < stats_cutoff:
                        con.execute("UPDATE acca_legs SET graded_at=?, note=? WHERE id=?",
                                    (stamp, "void: no stats", r["id"]))
                        void += 1
                    continue
                sc = {**sc, "stats": st_}
            o = settle_leg(sport, key, sc)
            con.execute("UPDATE acca_legs SET outcome=?, graded_at=?, note=? WHERE id=?",
                        (o, stamp, "" if o is not None else "push", r["id"]))
            graded += 1
        con.commit()
    left = con.execute("SELECT COUNT(*) FROM acca_legs WHERE graded_at IS NULL").fetchone()[0]
    return (f"Accumulator legs: graded {graded}, void {void}; {left} waiting"
            + (f" ({lookups} by-id lookups)" if lookups else "")
            + (f"; {stat_lookups} match-statistics requests" if stat_lookups else "")
            + "".join(f"\n  {e}" for e in errors))


# --- report ---------------------------------------------------------------------------

def _bucket(r: dict) -> dict[str, str]:
    p = r["fair"]
    band = next(f"{lo:.0%}-{hi:.0%}" for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.85),
                                                     (0.85, 0.9), (0.9, 1.01)) if lo <= p < hi)
    if r["pinnacle"] is None:
        pin = "no Pinnacle price"
    else:
        d = r["pinnacle"] - p
        pin = ("Pinnacle >=2pp lower" if d <= -0.02 else "Pinnacle >=2pp higher" if d >= 0.02
               else "Pinnacle within 2pp")
    move = r["fair"] - r["first_fair"]
    mv = ("one scan" if r["scans"] < 2 else "shortened >=2pp" if move >= 0.02
          else "drifted >=2pp" if move <= -0.02 else "steady")
    n = r["n_books"]
    kind = stat_kind(json.loads(r["sel"])) if r["sport"] == "football" else None
    group = (STAT_WORDS[kind] if kind else "goals & result") if r["sport"] == "football" else "other sports"
    return {
        "sport": r["sport"], "market group": group, "market family": r["family"], "probability band": band,
        "books": "1-2 books" if n <= 2 else "3-4 books" if n <= 4 else "5-7 books" if n <= 7 else "8+ books",
        "Pinnacle vs median": pin,
        "book spread": "<4pp" if r["spread"] < 0.04 else "4-8pp" if r["spread"] < 0.08 else ">8pp",
        "movement between scans": mv,
        "league tier": "major" if r["major"] else "other",
        "picked by tool": "top single" if r.get("single") else "on a slip" if r["on_slip"] else "game's best leg" if r["chosen"] else "not picked",
    }


def report(since: str | None = None, all_legs: bool = True, min_n: int = 10) -> str:
    """Predicted vs actual hit rate by feature for graded legs.

    Each leg is weighted 1 / (graded legs from its game), so a game with 20 logged lines
    counts as much as a game with 2 and the 'games' column is the effective sample size.
    z = (weighted wins - weighted expected) / sd; |z| >= 2 is worth a look, not proof
    (legs from one day share conditions, so z is somewhat optimistic).
    """
    con = db.connect()
    q = "SELECT * FROM acca_legs WHERE outcome IS NOT NULL"
    args: tuple = ()
    if since:
        q += " AND kickoff >= ?"
        args = (since,)
    if not all_legs:
        q += " AND chosen = 1"
    rows = [dict(r) for r in con.execute(q, args)]
    if not rows:
        return "No graded accumulator legs yet. Scan (python acca.py), wait for results, then python acca.py grade."
    per_game = defaultdict(int)
    for r in rows:
        per_game[(r["sport"], r["game_id"])] += 1
    for r in rows:
        r["w"] = 1 / per_game[(r["sport"], r["game_id"])]
        r["b"] = _bucket(r)

    def line(name: str, g: list[dict]) -> str:
        w = sum(r["w"] for r in g)
        pred = sum(r["w"] * r["fair"] for r in g) / w
        act = sum(r["w"] * r["outcome"] for r in g) / w
        sd = math.sqrt(sum(r["w"] ** 2 * r["fair"] * (1 - r["fair"]) for r in g)) or 1e-9
        z = (sum(r["w"] * r["outcome"] for r in g) - sum(r["w"] * r["fair"] for r in g)) / sd
        roi = sum(r["w"] * ((r["price"] - 1) if r["outcome"] else -1) for r in g) / w
        games = len({(r["sport"], r["game_id"]) for r in g})
        flag = "  <--" if abs(z) >= 2 else ""
        return (f"  {name[:26]:26} {len(g):6d} {games:6d} {pred:7.1%} {act:7.1%} {act - pred:+7.1%} "
                f"{z:+5.1f} {roi:+7.1%}{flag}")

    head = f"  {'':26} {'legs':>6} {'games':>6} {'pred':>7} {'actual':>7} {'diff':>7} {'z':>5} {'ROI':>7}"
    out = [f"Accumulator legs graded: {len(rows)} from {len(per_game)} games"
           + (f" since {since}" if since else "") + ("" if all_legs else " (best leg per game only)"),
           head, line("all", rows)]
    for feat in rows[0]["b"]:
        groups = defaultdict(list)
        for r in rows:
            groups[r["b"][feat]].append(r)
        shown = [(k, g) for k, g in sorted(groups.items()) if len({(r['sport'], r['game_id']) for r in g}) >= min_n]
        if shown:
            out.append(f"\nBy {feat}:")
            out += [line(k, g) for k, g in shown]
    out.append(f"\nGroups with fewer than {min_n} games are hidden. pred = average stated probability, "
               "actual = hit rate, ROI = flat stake at the second-best price.")

    slips = [dict(r) for r in con.execute("SELECT * FROM acca_slips" + (" WHERE created_at >= ?" if since else ""),
                                          args)]
    if slips:
        won = lost = pending = 0
        for s in slips:
            ids = [i for i in json.loads(s["leg_ids"]) if i]
            res = [con.execute("SELECT outcome, graded_at FROM acca_legs WHERE id=?", (i,)).fetchone() for i in ids]
            if any(r and r["graded_at"] and r["outcome"] == 0 for r in res):
                lost += 1
            elif all(r and r["graded_at"] for r in res):
                won += 1  # pushes / voids count as won legs at 1.00
            else:
                pending += 1
        exp = sum(s["prob"] for s in slips)
        out.append(f"\nSlips: {len(slips)} built, {won} won, {lost} lost, {pending} pending "
                   f"(expected wins ~{exp:.1f} if the probabilities are right).")
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if args and args[0] == "grade":
        print(grade_legs())
    elif args and args[0] == "singles":
        opts = dict(a[2:].split("=", 1) for a in args[1:] if a.startswith("--") and "=" in a)
        pct = lambda x: float(x) / 100 if abs(float(x)) > 1 else float(x)  # 83 or 0.83
        print(top_singles(int(opts.get("n", 3)), pct(opts.get("min", 83)), pct(opts.get("max", 93)),
                          [x.strip() for x in opts["sports"].split(",")] if "sports" in opts else None,
                          float(opts.get("hours", 24)),
                          min_ev=pct(opts["min-ev"]) if "min-ev" in opts else None,
                          log="--no-log" not in args))
    elif args and args[0] == "report":
        print(report(args[args.index("--since") + 1] if "--since" in args else None,
                     all_legs="--chosen" not in args))
    else:
        lo, hi = 5.0, 7.0
        sports, hours = None, 24.0
        min_prob, max_prob = 0.70, 0.93
        pct = lambda x: float(x) / 100 if float(x) > 1 else float(x)  # 83 or 0.83
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("--min="):
                min_prob = pct(a.split("=", 1)[1])
            elif a.startswith("--max="):
                max_prob = pct(a.split("=", 1)[1])
            elif a == "--sports":
                sports = [s.strip().lower() for s in args[i + 1].split(",")]
                i += 1
            elif a == "--hours":
                hours = float(args[i + 1])
                i += 1
            elif "-" in a and not a.startswith("--"):
                lo, hi = (float(x) for x in a.split("-", 1))
            i += 1
        print(find_acca(lo, hi, sports, hours, min_prob=min_prob, max_prob=max_prob,
                        log="--no-log" not in args))
