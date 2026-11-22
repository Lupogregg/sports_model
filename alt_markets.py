"""Top-3 alternative markets per fixture for a Friday-Monday football weekend.

For every fixture in the chosen leagues between Friday 00:00 and Monday 23:59
UTC:
  1. Odds from ParlayAPI (`parlay_client.get_league_odds`, one call per league,
     2 credits, cached 6 h, capped by the daily credit allowance).
  2. Fair probabilities = median no-vig price across books
     (`daily_picks.consensus`): 1X2, double chance, draw-no-bet, O/U 2.5.
  3. A Poisson score matrix fitted to 1X2 + O/U 2.5 (`goal_model`) prices the
     markets the books don't quote here: other goal lines, BTTS, Asian
     handicap +/-1.5, team totals, correct score, HT/FT.
  4. Predicted outcome = the market favourite (highest 1X2 probability); no
     scoreline is invented, so every reasoning starts "Score not specified".
  5. Candidate markets must win in at least `min_cond` (default 50%) of the
     scorelines where the predicted outcome happens, and never back the other
     side (no X2 / underdog handicap when the home side is predicted). The 3
     most likely are kept, at most one Asian handicap per match.
Risk: Low >= 85%, Medium 70-84%, High < 70%.

No corners or cards: the feed has no prices for them. These are probabilities,
not value bets: a 95% market pays ~1.05 and has no edge at the fair price.

Output: reports/alt_markets_<friday>.json (one object per match, the format
used in chat) plus _by_match.csv and _by_market.csv.

CLI:
  python alt_markets.py [YYYY-MM-DD] [--leagues=EPL,LA_LIGA] [--min-books=1]
                        [--min-cond=0.5] [--no-strict] [--no-record] [--out=reports]
Fair 1X2 and the picks are saved to the DB and graded by `weekend_records.py grade`
(--no-record skips that).
The date picks the weekend: Fri-Mon -> that weekend, Tue-Thu -> the next one.
--no-strict skips the cross-check against ParlayAPI's events list, which drops
games of other competitions (U19, 2. Bundesliga) that its odds feed mixes in.
"""

import csv
import difflib
import json
import re
import sys
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import daily_picks as dp
import goal_model as gm
import parlay_client as pa

# parlay_client.SPORT_KEYS key -> display name
LEAGUES = {
    "EPL": "Premier League", "CHAMPIONSHIP": "Championship", "LA_LIGA": "La Liga",
    "SERIE_A": "Serie A", "BUNDESLIGA": "Bundesliga", "LIGUE_1": "Ligue 1",
    "EREDIVISIE": "Eredivisie", "PRIMEIRA_LIGA": "Primeira Liga",
    "SCOTTISH_PREMIERSHIP": "Scottish Premiership", "BELGIUM_PRO_LEAGUE": "Belgian Pro League",
    "TURKEY_SUPER_LIG": "Turkish Super Lig", "MLS": "MLS",
    "UEFA_CHAMPIONS_LEAGUE": "Champions League", "BRAZIL_SERIE_A": "Brazil Serie A",
    "ARGENTINA_PRIMERA": "Argentina Primera",
}
# Leagues whose ParlayAPI feed (odds *and* events list) mixes in another division:
# keep only games between these clubs. Update each season (2026/27, from the
# 20-22 Nov 2026 fixtures).
LEAGUE_TEAMS = {
    "BUNDESLIGA": ["Bayern Munich", "Borussia Dortmund", "RB Leipzig", "Bayer Leverkusen",
                   "Eintracht Frankfurt", "VfB Stuttgart", "SC Freiburg", "TSG Hoffenheim",
                   "Borussia Monchengladbach", "Werder Bremen", "FC Augsburg", "Mainz 05",
                   "Union Berlin", "FC Koln", "Hamburger SV", "Schalke 04", "SC Paderborn", "SV Elversberg"],
}
EXCLUDE_NAME = re.compile(r"\b(U1[6-9]|U2[0-3]|Reserves?|Women)\b|\(Bookings\)", re.I)
G = np.arange(11)
HT_SHARE = 0.45   # share of goals scored before half-time (league-average ~45%)


# --- dates ----------------------------------------------------------------------

def weekend_window(day: date | None = None) -> tuple[datetime, datetime]:
    """(Friday 00:00, Tuesday 00:00) UTC of the weekend containing `day` (Fri-Mon)
    or the next one (Tue-Thu)."""
    day = day or datetime.now(timezone.utc).date()
    offset = (day.weekday() - 4) % 7          # days since the last Friday
    friday = day - timedelta(days=offset) if offset <= 3 else day + timedelta(days=7 - offset)
    start = datetime(friday.year, friday.month, friday.day, tzinfo=timezone.utc)
    return start, start + timedelta(days=4)


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


# --- fixtures -------------------------------------------------------------------

def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|afc|cf|sc|ac|bc|ca|sk|rc|club|de|cr|se|ec|fk|ss|ssc|us|calcio|\d+)\b", " ", s)
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def similar(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if a and b and (a in b or b in a):
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _same(e1: dict, e2: dict, threshold: float = 0.6) -> bool:
    return (e1["commence_time"][:10] == e2["commence_time"][:10]
            and similar(e1["home_team"], e2["home_team"]) > threshold
            and similar(e1["away_team"], e2["away_team"]) > threshold)


def _listed_events(league: str) -> list[dict] | None:
    """ParlayAPI's events list for a league (cached 6 h), or None if unavailable."""
    import api_sports_client as aps
    sport = pa.SPORT_KEYS.get(league)
    if not sport or not pa.enabled():
        return None
    try:
        body, _ = aps._cached(f"pa:events:{sport}", 6.0, lambda: pa.get_events(sport))
    except Exception as e:  # noqa: BLE001 - the cross-check is optional
        print(f"({league}: events list unavailable: {e})", file=sys.stderr)
        return None
    return body if isinstance(body, list) else None


def fetch_events(leagues: list[str], start: datetime, end: datetime, strict: bool = True,
                 now: datetime | None = None) -> list[dict]:
    """Upcoming ParlayAPI events with odds in [start, end), deduplicated, each with
    `_league` and `_books` (API-Sports bookmaker shape)."""
    now = now or datetime.now(timezone.utc)
    events = []
    for lg in leagues:
        try:
            odds = pa.get_league_odds(lg) or []
        except Exception as e:  # noqa: BLE001 - one league down must not lose the weekend
            print(f"({lg}: odds unavailable, skipped: {e})", file=sys.stderr)
            continue
        listed = _listed_events(lg) if strict and odds else None
        for e in odds:
            if not e.get("commence_time") or not e.get("home_team") or not e.get("away_team"):
                continue
            ko = _ts(e["commence_time"])
            if not (start <= ko < end and ko > now):
                continue
            if EXCLUDE_NAME.search(e["home_team"]) or EXCLUDE_NAME.search(e["away_team"]):
                continue
            if listed and not any(_same(e, x) for x in listed if x.get("commence_time")):
                continue
            teams = LEAGUE_TEAMS.get(lg)
            if teams and not all(max(similar(side, t) for t in teams) > 0.8
                                 for side in (e["home_team"], e["away_team"])):
                continue
            events.append({**e, "_league": lg, "_books": pa.to_aps_bookmakers(e)})
    kept: list[dict] = []
    for e in sorted(events, key=lambda e: -len(e["_books"])):   # keep the best-priced copy
        if not any(e["commence_time"] == k["commence_time"] and _same(e, k) for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: (e["commence_time"], e["_league"]))


# --- probabilities --------------------------------------------------------------

def match_probs(bookmakers: list[dict], min_books: int = 1) -> dict | None:
    """Median no-vig 1X2 (+ O/U 2.5 when quoted) and the number of books, or None."""
    for need in sorted({max(min_books, 2), min_books}, reverse=True):
        c = dp.consensus({"bookmakers": bookmakers}, min_books=need)
        if ("home_win", None) in c:
            break
    else:
        return None
    if not all(k in c for k in (("home_win", None), ("draw", None), ("away_win", None))):
        return None
    out = {"home_win": c[("home_win", None)]["fair"], "draw": c[("draw", None)]["fair"],
           "away_win": c[("away_win", None)]["fair"], "n_books": c[("home_win", None)]["n_books"]}
    if ("match_over", 2.5) in c:
        out["match_over_2.5"] = c[("match_over", 2.5)]["fair"]
    return out


def fit_matrix(probs: dict) -> tuple[float, float, np.ndarray]:
    target = {k: probs[k] for k in ("home_win", "draw", "away_win", "match_over_2.5") if k in probs}
    lh, la = gm.fit_poisson_to_probs(target)
    m = gm.independent_matrix(lh, la)
    return lh, la, m / m.sum()


def htft_probs(lh: float, la: float, share: float = HT_SHARE) -> dict[str, float]:
    """HT/FT probabilities ('1/1', 'X/1', ...) with independent Poisson halves."""
    def diff_dist(a: float, b: float) -> np.ndarray:            # P(home - away = d), d = -10..10
        m = gm.independent_matrix(a, b)
        out = np.zeros(21)
        for i in range(11):
            for j in range(11):
                out[i - j + 10] += m[i, j]
        return out
    first, second = diff_dist(lh * share, la * share), diff_dist(lh * (1 - share), la * (1 - share))
    sign = lambda d: "1" if d > 0 else ("X" if d == 0 else "2")
    out: dict[str, float] = {}
    for d1 in range(-10, 11):
        for d2 in range(-10, 11):
            p = first[d1 + 10] * second[d2 + 10]
            if p:
                key = f"{sign(d1)}/{sign(d1 + d2)}"
                out[key] = out.get(key, 0.0) + p
    return out


# --- market selection -----------------------------------------------------------

def candidates(home: str, away: str, probs: dict, m: np.ndarray, lh: float, la: float) -> list[dict]:
    """Every market from the brief: market, selection, prob, win mask over the score
    matrix, side ('H'/'A'/None) and a short reason. Book prices are used where quoted."""
    hg, ag = np.broadcast_arrays(G[:, None], G[None, :])
    tot = hg + ag
    ph, pd_, pa_ = probs["home_win"], probs["draw"], probs["away_win"]
    xg = f"{lh + la:.1f} expected goals"
    out = []

    def add(market, selection, win, reason, prob=None, side=None, code=None):
        out.append({"market": market, "selection": selection, "win": win, "side": side,
                    "prob": float(m[win].sum()) if prob is None else prob, "reason": reason,
                    "code": code})   # (market code, line, note) for weekend_records grading

    for line in (1.5, 2.5, 3.5, 4.5):
        book = probs.get("match_over_2.5") if line == 2.5 else None
        add(f"Over/Under {line} Goals", f"Over {line}", tot > line, xg, book, code=("match_over", line, ""))
        add(f"Over/Under {line} Goals", f"Under {line}", tot < line, xg, None if book is None else 1 - book,
            code=("match_under", line, ""))
    add("Both Teams To Score", "Yes", (hg > 0) & (ag > 0), f"expected goals {lh:.1f}-{la:.1f}",
        code=("btts_yes", None, ""))
    add("Both Teams To Score", "No", ~((hg > 0) & (ag > 0)), f"expected goals {lh:.1f}-{la:.1f}",
        code=("btts_no", None, ""))
    add("Double Chance", "1X", hg >= ag, "home win or draw", ph + pd_, "H", ("dc_1X", None, ""))
    add("Double Chance", "X2", hg <= ag, "away win or draw", pd_ + pa_, "A", ("dc_X2", None, ""))
    add("Double Chance", "12", hg != ag, "only a draw loses", code=("dc_12", None, ""))
    out[-1]["prob"] = ph + pa_
    add("Draw No Bet", home, hg > ag, "draw refunded", ph / (ph + pa_), "H", ("dnb_home", None, ""))
    add("Draw No Bet", away, hg < ag, "draw refunded", pa_ / (ph + pa_), "A", ("dnb_away", None, ""))
    add("Asian Handicap", f"{home} -1.5", hg - ag >= 2, "needs a 2+ goal home win", side="H",
        code=("ah_home", -1.5, ""))
    add("Asian Handicap", f"{home} +1.5", ag - hg <= 1, "loses only to a 2+ goal away win", side="H",
        code=("ah_home", 1.5, ""))
    add("Asian Handicap", f"{away} -1.5", ag - hg >= 2, "needs a 2+ goal away win", side="A",
        code=("ah_away", -1.5, ""))
    add("Asian Handicap", f"{away} +1.5", hg - ag <= 1, "loses only to a 2+ goal home win", side="A",
        code=("ah_away", 1.5, ""))
    add("Team Total Goals", f"{home} Over 1.5", hg >= 2, f"home expected goals {lh:.1f}",
        code=("home_over", 1.5, ""))
    add("Team Total Goals", f"{home} Under 1.5", hg <= 1, f"home expected goals {lh:.1f}",
        code=("home_under", 1.5, ""))
    add("Team Total Goals", f"{away} Over 0.5", ag >= 1, f"away expected goals {la:.1f}",
        code=("away_over", 0.5, ""))
    add("Team Total Goals", f"{away} Under 0.5", ag == 0, f"away expected goals {la:.1f}",
        code=("away_under", 0.5, ""))
    i, j = np.unravel_index(m.argmax(), m.shape)
    add("Correct Score", f"{i}-{j}", (hg == i) & (ag == j), "the single most likely scoreline",
        code=("cs", None, f"{i}-{j}"))
    hf = htft_probs(lh, la)
    best = max(hf, key=hf.get)
    ft = {"1": hg > ag, "X": hg == ag, "2": hg < ag}[best[-1]]
    add("Half-Time/Full-Time", best, ft, "the most likely half-time/full-time result", hf[best],
        code=("htft", None, best))
    return out


def top_markets(cands: list[dict], predicted: str, m: np.ndarray, n: int = 3,
                min_cond: float = 0.5, max_prob: float = 0.995) -> list[dict]:
    """The n most likely candidates that fit the predicted outcome ('1', 'X', '2')."""
    hg, ag = np.broadcast_arrays(G[:, None], G[None, :])
    outcome = {"1": hg > ag, "X": hg == ag, "2": hg < ag}[predicted]
    p_outcome = m[outcome].sum()
    against = {"1": "A", "2": "H"}.get(predicted)
    ok = [c for c in cands
          if c["side"] != against and c["prob"] < max_prob
          and m[c["win"] & outcome].sum() / p_outcome >= min_cond]
    picked, seen = [], set()
    for c in sorted(ok, key=lambda c: -c["prob"]):
        family = c["market"] if c["market"] == "Asian Handicap" else (c["market"], c["selection"])
        if family in seen:
            continue
        seen.add(family)
        picked.append(c)
        if len(picked) == n:
            break
    return picked


def risk(p: float) -> str:
    pct = round(p * 100)              # band on the shown (rounded) percentage
    return "Low" if pct >= 85 else ("Medium" if pct >= 70 else "High")


def analyse_event(event: dict, min_books: int = 1, min_cond: float = 0.5, con=None) -> dict:
    """One fixture's predicted outcome and top-3 markets; with `con`, the fair 1X2 and the
    picks are saved for grading (weekend_records)."""
    home, away = event["home_team"], event["away_team"]
    row = {"match": f"{home} vs {away}", "competition": LEAGUES.get(event.get("_league"), event.get("_league")),
           "kickoff_utc": event["commence_time"][:16].replace("T", " "), "predicted_score": None}
    probs = match_probs(event.get("_books") or [], min_books)
    if not probs:
        return {**row, "predicted_outcome": None, "confidence": None, "alternative_markets": [],
                "note": f"Fewer than {min_books} bookmaker(s) price this match; no outcome or probabilities."}
    lh, la, m = fit_matrix(probs)
    predicted, p = max((("1", probs["home_win"]), ("X", probs["draw"]), ("2", probs["away_win"])),
                       key=lambda x: x[1])
    label = {"1": f"1 ({home} win)", "X": "X (draw)", "2": f"2 ({away} win)"}[predicted]
    books = probs["n_books"]
    picks = top_markets(candidates(home, away, probs, m, lh, la), predicted, m, min_cond=min_cond)
    if con is not None:
        import weekend_records as wr
        wr.record_fixture(con, event, probs)
        for c in picks:
            market, line, note = c["code"]
            wr.record_pick(con, "alt_market", event, market, c["prob"], line, note=note or c["selection"])
    return {**row, "predicted_outcome": label,
            "confidence": f"{p * 100:.0f}% ({books} book{'s' if books != 1 else ''})",
            "alternative_markets": [{"market": c["market"], "selection": c["selection"],
                                     "implied_probability": round(c["prob"] * 100),
                                     "reasoning": f"Score not specified; {c['reason']}.",
                                     "risk": risk(c["prob"])} for c in picks]}


def build(day: date | None = None, leagues: list[str] | None = None, min_books: int = 1,
          min_cond: float = 0.5, strict: bool = True, record: bool = True) -> tuple[list[dict], datetime]:
    start, end = weekend_window(day)
    events = fetch_events(leagues or list(LEAGUES), start, end, strict)
    con = None
    if record:
        import db
        con = db.connect()
    rows = [analyse_event(e, min_books, min_cond, con) for e in events]
    if con is not None:
        con.commit()
    return rows, start


# --- output ---------------------------------------------------------------------

def write_outputs(rows: list[dict], start: datetime, out_dir: str | Path = "reports") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"alt_markets_{start.date().isoformat()}"
    paths = [stem.with_suffix(".json"), Path(f"{stem}_by_match.csv"), Path(f"{stem}_by_market.csv")]
    paths[0].write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n",
                        encoding="utf-8")
    head = ["Kick-off (UTC)", "Competition", "Match", "Predicted outcome", "Confidence"]
    with open(paths[1], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head + [f"Alt {i}{s}" for i in (1, 2, 3) for s in ("", " %", " risk")] + ["Note"])
        for r in rows:
            alts = []
            for a in r["alternative_markets"]:
                alts += [f"{a['selection']} ({a['market']})", a["implied_probability"], a["risk"]]
            alts += [""] * (9 - len(alts))
            w.writerow([r["kickoff_utc"], r["competition"], r["match"], r["predicted_outcome"] or "",
                        r["confidence"] or ""] + alts + [r.get("note", "")])
    with open(paths[2], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head + ["Rank", "Market", "Selection", "Probability %", "Risk", "Reasoning"])
        for r in rows:
            base = [r["kickoff_utc"], r["competition"], r["match"], r["predicted_outcome"] or "",
                    r["confidence"] or ""]
            if not r["alternative_markets"]:
                w.writerow(base + ["", "", "", "", "", r.get("note", "")])
            for i, a in enumerate(r["alternative_markets"], 1):
                w.writerow(base + [i, a["market"], a["selection"], a["implied_probability"], a["risk"],
                                   a["reasoning"]])
    return paths


TAG = {"Asian Handicap": "AH ", "Double Chance": "DC ", "Draw No Bet": "DNB ", "Team Total Goals": "TT ",
       "Both Teams To Score": "BTTS ", "Correct Score": "CS ", "Half-Time/Full-Time": "HT/FT "}


def summary(rows: list[dict], start: datetime, paths: list[Path]) -> str:
    priced = [r for r in rows if r["alternative_markets"]]
    one_book = sum(1 for r in priced if r["confidence"].endswith("(1 book)"))
    out = [f"Weekend {start:%a %d %b} - {start + timedelta(days=3):%a %d %b %Y} (UTC): "
           f"{len(rows)} fixtures, {len(priced)} priced ({one_book} from a single book)."]
    for r in priced:
        alts = " | ".join(f"{TAG.get(a['market'], '')}{a['selection']} {a['implied_probability']}%"
                          for a in r["alternative_markets"])
        out.append(f"{r['kickoff_utc'][5:]}  {r['match'][:44]:44} {r['predicted_outcome'].split()[0]} "
                   f"{r['confidence']:>12}  {alts}")
    out += [f"(no prices) {r['kickoff_utc'][5:]} {r['match']}" for r in rows if not r["alternative_markets"]]
    out.append(pa.usage_summary())
    out.append("Saved: " + ", ".join(str(p) for p in paths))
    return "\n".join(out)


def main(argv: list[str]) -> None:
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    day = next((date.fromisoformat(a) for a in argv if not a.startswith("--")), None)
    leagues = [x.strip().upper() for x in opts["leagues"].split(",")] if "leagues" in opts else None
    unknown = [lg for lg in leagues or [] if lg not in pa.SPORT_KEYS]
    if unknown:
        sys.exit(f"Unknown league(s) {unknown}. Use: {', '.join(pa.SPORT_KEYS)}")
    rows, start = build(day, leagues, int(opts.get("min-books", 1)), float(opts.get("min-cond", 0.5)),
                        strict="--no-strict" not in argv, record="--no-record" not in argv)
    paths = write_outputs(rows, start, opts.get("out", "reports"))
    print(summary(rows, start, paths))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
