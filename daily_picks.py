"""Daily high-conviction picks: 5-8 outcomes at 85-93% market probability.

Pipeline for a date (default today, UTC):
  1. Fixtures from API-Sports (one request, cached) in the chosen leagues,
     not yet started.
  2. Odds per fixture from API-Sports (one request each, cached 3 h; the free
     plan only serves current-season odds by fixture). ~10 bookmakers incl.
     Pinnacle.
  3. Fair probability per outcome = median across books of each book's
     no-vig probability (power method). Markets: 1X2, double chance,
     draw-no-bet, match / team over-under (.5 lines), BTTS.
  4. Keep outcomes with fair probability in [min_prob, max_prob] and >= 3 books.
  5. Cross-check with Dixon-Coles where the league is covered: drop a pick if
     the model disagrees by more than `max_model_gap`.
  6. At most one pick per fixture; rank by EV at the best price, then by
     probability; return up to max_picks.

Picks are saved to the tracker (source daily_pick) and graded from API-Sports
results, so the report shows whether "85-93%" really hits 85-93%.

Expectations: 6 picks at ~89% all win only ~50% of the time, and at fair
prices singles have ~0 expected profit. EV > 0 only where the best price
beats the fair price.

CLI: python daily_picks.py [YYYY-MM-DD] [--no-record]
"""

import statistics
import sys
from datetime import datetime, timedelta, timezone

import api_sports_client as aps
import db
import football_client as fb
import goal_model as gm
import parlay_client as pa
import sgo_client as sgo

BET_MATCH_WINNER, BET_HOME_AWAY, BET_GOALS_OU, BET_BTTS = 1, 2, 5, 8
BET_DOUBLE_CHANCE, BET_TOTAL_HOME, BET_TOTAL_AWAY = 12, 16, 17

LABELS = {
    "home_win": "{home} to win", "away_win": "{away} to win", "draw": "Draw",
    "dc_1X": "{home} or draw", "dc_X2": "{away} or draw", "dc_12": "No draw (either team wins)",
    "dnb_home": "{home} draw-no-bet", "dnb_away": "{away} draw-no-bet",
    "btts_yes": "Both teams to score", "btts_no": "Both teams NOT to score",
    "match_over": "Over {line} goals", "match_under": "Under {line} goals",
    "home_over": "{home} over {line} goals", "home_under": "{home} under {line} goals",
    "away_over": "{away} over {line} goals", "away_under": "{away} under {line} goals",
}


def label(market: str, line: float | None, home: str, away: str) -> str:
    return LABELS[market].format(home=home, away=away, line=f"{line:g}" if line is not None else "")


def _f(x) -> float | None:
    try:
        v = float(x)
        return v if v > 1 else None
    except (TypeError, ValueError):
        return None


def _pairs_by_line(values: list[dict]) -> dict[float, dict[str, float]]:
    """'Over 1.5'/'Under 1.5' values -> {1.5: {'over': d, 'under': d}}, .5 lines only."""
    out: dict[float, dict[str, float]] = {}
    for v in values:
        parts = str(v.get("value", "")).split()
        if len(parts) != 2 or parts[0] not in ("Over", "Under"):
            continue
        try:
            line = float(parts[1])
        except ValueError:
            continue
        d = _f(v.get("odd"))
        if d and abs(line * 2 - round(line * 2)) < 1e-9 and round(line * 2) % 2 == 1:
            out.setdefault(line, {})[parts[0].lower()] = d
    return out


def book_quotes(bookmaker: dict) -> dict[tuple[str, float | None], dict]:
    """One bookmaker's no-vig probability and price for each (market, line)."""
    bets = {b.get("id"): b.get("values") or [] for b in bookmaker.get("bets") or []}
    out: dict[tuple[str, float | None], dict] = {}

    vals = {v.get("value"): _f(v.get("odd")) for v in bets.get(BET_MATCH_WINNER, [])}
    if all(vals.get(k) for k in ("Home", "Draw", "Away")):
        ph, pd, pa = sgo.devig_multi([vals["Home"], vals["Draw"], vals["Away"]])
        out[("home_win", None)] = {"fair": ph, "price": vals["Home"]}
        out[("draw", None)] = {"fair": pd, "price": vals["Draw"]}
        out[("away_win", None)] = {"fair": pa, "price": vals["Away"]}
        dc = {v.get("value"): _f(v.get("odd")) for v in bets.get(BET_DOUBLE_CHANCE, [])}
        for key, fair, name in (("dc_1X", ph + pd, "Home/Draw"), ("dc_X2", pd + pa, "Draw/Away"),
                                ("dc_12", ph + pa, "Home/Away")):
            out[(key, None)] = {"fair": fair, "price": dc.get(name)}

    ha = {v.get("value"): _f(v.get("odd")) for v in bets.get(BET_HOME_AWAY, [])}
    if ha.get("Home") and ha.get("Away"):
        out[("dnb_home", None)] = {"fair": sgo.devig_pair(ha["Home"], ha["Away"]), "price": ha["Home"]}
        out[("dnb_away", None)] = {"fair": sgo.devig_pair(ha["Away"], ha["Home"]), "price": ha["Away"]}

    yn = {v.get("value"): _f(v.get("odd")) for v in bets.get(BET_BTTS, [])}
    if yn.get("Yes") and yn.get("No"):
        out[("btts_yes", None)] = {"fair": sgo.devig_pair(yn["Yes"], yn["No"]), "price": yn["Yes"]}
        out[("btts_no", None)] = {"fair": sgo.devig_pair(yn["No"], yn["Yes"]), "price": yn["No"]}

    for bet_id, who in ((BET_GOALS_OU, "match"), (BET_TOTAL_HOME, "home"), (BET_TOTAL_AWAY, "away")):
        for line, p in _pairs_by_line(bets.get(bet_id, [])).items():
            if p.get("over") and p.get("under"):
                out[(f"{who}_over", line)] = {"fair": sgo.devig_pair(p["over"], p["under"]), "price": p["over"]}
                out[(f"{who}_under", line)] = {"fair": sgo.devig_pair(p["under"], p["over"]), "price": p["under"]}
    return out


def consensus(odds_entry: dict, min_books: int = 3) -> dict[tuple[str, float | None], dict]:
    """Median no-vig probability across books, best price and Pinnacle's view per outcome."""
    per: dict[tuple[str, float | None], dict] = {}
    for bk in odds_entry.get("bookmakers") or []:
        for key, q in book_quotes(bk).items():
            e = per.setdefault(key, {"fairs": [], "prices": [], "pinnacle": None})
            e["fairs"].append(q["fair"])
            if q["price"]:
                e["prices"].append((q["price"], bk.get("name", "?")))
            if bk.get("name") == "Pinnacle":
                e["pinnacle"] = q["fair"]
    out = {}
    for key, e in per.items():
        if len(e["fairs"]) < min_books or not e["prices"]:
            continue
        ranked = sorted(e["prices"], reverse=True)
        price, book = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else None
        fair = statistics.median(e["fairs"])
        out[key] = {"fair": fair, "price": price, "book": book, "second": second,
                    "n_books": len(e["fairs"]), "pinnacle": e["pinnacle"], "ev": fair * price - 1}
    return out


def replacements(picks: list[dict], pool: list[dict], max_gap: float = 0.03) -> dict[int, dict]:
    """For each pick, a stand-in from another fixture at a similar market probability
    (within max_gap), best EV first; each fixture used at most once. Keyed by id(pick)."""
    used = {p["fixture_id"] for p in picks}
    out: dict[int, dict] = {}
    for p in sorted(picks, key=lambda c: -c["fair"]):
        best = None
        for c in pool:
            if c["fixture_id"] in used or abs(c["fair"] - p["fair"]) > max_gap:
                continue
            if best is None or (c["ev"], c["fair"]) > (best["ev"], best["fair"]):
                best = c
        if best:
            out[id(p)] = best
            used.add(best["fixture_id"])
    return out


# --- Dixon-Coles cross-check -------------------------------------------------------

def _dc_lookup(league: str, date: str, cache: dict):
    """(model, apifootball rows) for a league/date, or None if not covered."""
    if league not in fb.LEAGUES:
        return None
    if league not in cache:
        try:
            import dixon_coles as dc
            cache[league] = dc.predict_fixtures(league, date)
        except Exception as e:  # model is a cross-check only; never block the picks
            cache[league] = None
            print(f"(Dixon-Coles {league} unavailable: {e})", file=sys.stderr)
    return cache[league]


def _dc_match(fixture: dict, rows: list[dict]) -> dict | None:
    ko = datetime.fromisoformat(fixture["fixture"]["date"])
    best, best_s = None, 0.0
    for r in rows:
        if abs((datetime.fromisoformat(r["kickoff"]) - ko).total_seconds()) > 3 * 3600:
            continue
        s = min(fb._name_score(fixture["teams"]["home"]["name"], {"long": r["home"]}),
                fb._name_score(fixture["teams"]["away"]["name"], {"long": r["away"]}))
        if s > best_s:
            best, best_s = r, s
    return best if best_s >= 0.6 else None


# --- main ---------------------------------------------------------------------------

def find_picks(date: str | None = None, leagues: list[str] | None = None, min_prob: float = 0.85,
               max_prob: float = 0.93, max_picks: int = 8, min_picks: int = 5,
               max_requests: int = 40, max_model_gap: float = 0.06, model_check: bool = True,
               record: bool = True, min_books: int = 3) -> str:
    now = datetime.now(timezone.utc)
    date = date or now.strftime("%Y-%m-%d")
    leagues = [l.upper() for l in (leagues or aps.DEFAULT_LEAGUES)]
    ids = {aps.LEAGUES[l]: l for l in leagues if l in aps.LEAGUES}
    unknown = [l for l in leagues if l not in aps.LEAGUES]

    fixtures, _ = aps.get_fixtures_by_date(date)
    todo = [f for f in fixtures if f["league"]["id"] in ids and f["fixture"]["status"]["short"] == "NS"
            and datetime.fromisoformat(f["fixture"]["date"]) > now + timedelta(minutes=10)]
    todo.sort(key=lambda f: f["fixture"]["date"])

    spent, skipped, no_odds, pa_books, poly_rows = 0, 0, 0, 0, 0
    candidates = []
    dc_cache: dict = {}
    for f in todo:
        fid = f["fixture"]["id"]
        cached = db.connect().execute("SELECT 1 FROM api_cache WHERE key=?", (f"aps:odds:{fid}",)).fetchone()
        home, away = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
        league = ids[f["league"]["id"]]
        capped = not cached and spent >= max_requests
        entry = None
        if not capped:
            entry, hit = aps.get_fixture_odds(fid)
            spent += 0 if hit else 1
        entry, n_pa = pa.augment(entry, league, home, away, f["fixture"]["date"])
        pa_books += n_pa
        if record and pa.enabled():
            con = db.connect()
            poly_rows += pa.log_polymarket(con, f"aps:{fid}", league, home, away, f["fixture"]["date"], entry)
            con.commit()
        if not entry:
            if capped:
                skipped += 1
            else:
                no_odds += 1
            continue
        matrix = None
        if model_check:
            looked = _dc_lookup(league, date, dc_cache)
            if looked:
                model, rows = looked
                r = _dc_match(f, rows)
                if r and r.get("pred"):
                    matrix = model.matrix(r["home"], r["away"])
        for (market, line), q in consensus(entry, min_books).items():
            if not (min_prob <= q["fair"] <= max_prob):
                continue
            dc_p = gm.outcome_prob(matrix, market, line) if matrix is not None else None
            ok = dc_p is None or abs(dc_p - q["fair"]) <= max_model_gap
            candidates.append({**q, "fixture_id": fid, "kickoff": f["fixture"]["date"], "league": league,
                               "home": home, "away": away, "market": market, "line": line,
                               "dc": dc_p, "model_ok": ok})

    kept = [c for c in candidates if c["model_ok"]]
    best_per_fixture: dict[int, dict] = {}
    for c in sorted(kept, key=lambda c: (-c["ev"], -c["fair"])):
        best_per_fixture.setdefault(c["fixture_id"], c)
    picks = sorted(best_per_fixture.values(), key=lambda c: (-c["ev"], -c["fair"]))[:max_picks]
    alts = replacements(picks, kept)

    if record and picks:
        con = db.connect()
        for p in picks:
            db.upsert_prediction(
                con, source="daily_pick", match_key=f"aps:{p['fixture_id']}", market=p["market"],
                prob=p["fair"], league=p["league"],
                kickoff=datetime.fromisoformat(p["kickoff"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                home=p["home"], away=p["away"], book=p["book"], line=p["line"], odds_dec=p["price"],
                note=(f"{p['n_books']} books; Pinnacle {p['pinnacle']:.3f}" if p["pinnacle"] else
                      f"{p['n_books']} books") + (f"; DC {p['dc']:.3f}" if p["dc"] is not None else ""))
        con.commit()

    out = [f"Daily picks {date}: {len(picks)} outcomes at {min_prob:.0%}-{max_prob:.0%} market probability"]
    out.append(f"Scanned {len(todo) - skipped} of {len(todo)} upcoming fixtures in {len(ids)} leagues "
               f"({spent} new odds requests; {no_odds} without odds"
               + (f"; {skipped} skipped: request cap {max_requests}" if skipped else "") + ")")
    if pa.enabled():
        out.append(f"ParlayAPI added {pa_books} book quotes; Polymarket logged for {poly_rows // 6} fixtures. "
                   f"{pa.usage_summary()}")
    if unknown:
        out.append(f"Unknown league keys ignored: {', '.join(unknown)}")
    dropped = len(candidates) - len(kept)
    out.append(f"{len(candidates)} outcomes in range; {dropped} dropped where Dixon-Coles disagreed by "
               f">{max_model_gap:.0%}; one pick per fixture.")
    if len(picks) < min_picks:
        out.append(f"Only {len(picks)} qualify (target {min_picks}-{max_picks}). Not padding with weaker picks.")
    if picks:
        out.append("")
        out.append(f"{'#':>2} {'Kickoff':5} {'League':14} {'Pick':44} {'Fair':>5} {'Best':>5} {'Book':12} "
                   f"{'EV':>6} {'2nd':>5} {'Pinn':>5} {'Model':>5}")
        for i, p in enumerate(picks, 1):
            name = f"{label(p['market'], p['line'], p['home'], p['away'])}  ({p['home']} v {p['away']})"
            pinn = f"{p['pinnacle']:.0%}" if p["pinnacle"] else "-"
            model = f"{p['dc']:.0%}" if p["dc"] is not None else "-"
            second = f"{p['second']:.2f}" if p.get("second") else "-"
            out.append(f"{i:2d} {p['kickoff'][11:16]:5} {p['league'][:14]:14} {name[:44]:44} "
                       f"{p['fair']:5.0%} {p['price']:5.2f} {p['book'][:12]:12} {p['ev']:+6.1%} "
                       f"{second:>5} {pinn:>5} {model:>5}")
            a = alts.get(id(p))
            if a:
                aname = f"{label(a['market'], a['line'], a['home'], a['away'])}  ({a['home']} v {a['away']})"
                out.append(f"   alt {a['kickoff'][11:16]:5} {a['league'][:10]:10} {aname[:44]:44} "
                           f"{a['fair']:5.0%} {a['price']:5.2f} {a['book'][:12]:12} {a['ev']:+6.1%}")
        allwin = 1.0
        for p in picks:
            allwin *= p["fair"]
        out.append("")
        out.append(f"Expected winners: {sum(p['fair'] for p in picks):.1f} of {len(picks)}. "
                   f"Chance all {len(picks)} win: {allwin:.0%} (assuming the fair probabilities are right).")
        books = [p["book"] for p in picks]
        top = max(set(books), key=books.count)
        if books.count(top) > len(books) / 2:
            out.append(f"Warning: {books.count(top)} of {len(picks)} best prices are from {top}. One book "
                       f"topping every market usually means stale or boosted prices: check them at "
                       f"{top} before relying on the EV, and compare the 2nd-best column.")
        out.append("Fair = median no-vig probability across books; Best = best price (book); "
                   "2nd = next-best price; Pinn = Pinnacle no-vig; Model = Dixon-Coles; alt = replacement "
                   "from another fixture within 3pp (not saved to the tracker).")
        if record:
            out.append("Saved to the tracker as daily_pick; grade_predictions settles them after the games.")
    left = aps.remaining_today()
    if left:
        out.append(left)
    return "\n".join(out)


# --- settlement (used by tracker.grade) ---------------------------------------------

def settle(market: str, line: float | None, hg: int, ag: int, odds: float) -> float | None:
    """Profit per unit for a daily-pick market on the 90-minute score; 0 = push (DNB draw)."""
    win = None
    if market == "home_win":
        win = hg > ag
    elif market == "away_win":
        win = ag > hg
    elif market == "draw":
        win = hg == ag
    elif market == "dc_1X":
        win = hg >= ag
    elif market == "dc_X2":
        win = ag >= hg
    elif market == "dc_12":
        win = hg != ag
    elif market in ("dnb_home", "dnb_away"):
        if hg == ag:
            return 0.0
        win = (hg > ag) == (market == "dnb_home")
    elif market == "btts_yes":
        win = hg > 0 and ag > 0
    elif market == "btts_no":
        win = not (hg > 0 and ag > 0)
    elif line is not None and "_" in market:
        who, side = market.rsplit("_", 1)
        goals = {"match": hg + ag, "home": hg, "away": ag}.get(who)
        if goals is None:
            return None
        win = goals > line if side == "over" else goals < line
    if win is None:
        return None
    return odds - 1 if win else -1.0


if __name__ == "__main__":
    args = sys.argv[1:]
    dates = [a for a in args if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
    pct = lambda x: float(x) / 100 if float(x) > 1 else float(x)  # 83 or 0.83
    print(find_picks(dates[0] if dates else None, min_prob=pct(opts.get("min", 0.85)),
                     max_prob=pct(opts.get("max", 0.93)), record="--no-record" not in args))
