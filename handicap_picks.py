"""Favourites on a +1 European handicap ("Home (1:0)" / "Away (0:1)") for a Fri-Mon weekend.

A +1 European handicap on the favourite wins if the favourite wins or draws,
i.e. it settles exactly like double chance 1X (home favourite) or X2 (away
favourite). For every not-yet-started fixture of the weekend (leagues, odds and
filters from `alt_markets.py`):
  1. Favourite = the side with the higher median no-vig win probability.
  2. P(handicap wins) = P(favourite wins) + P(draw); fair odds = 1 / P.
  3. Records: the probability is shrunk toward the hit rate of earlier graded
     handicap picks in the same band (`weekend_records.calibrated`; no change
     until some are graded), so the script learns from its own results.
  4. Context, not used in the probability: each side's last-5 form and the last
     meetings, from stored results plus FotMob's current season.
  5. Picks between --min and --max (default 75-95%), ranked by the calibrated
     probability, are saved as `handicap_pick` and graded by
     `python weekend_records.py grade`.
With --prices (your bookmaker's odds for the favourite's +1 handicap) each pick
gets its EV = P x odds - 1 and a quarter-Kelly stake capped at 2%; a price below
the fair odds has negative EV, however likely the pick is.

CLI:
  python handicap_picks.py [YYYY-MM-DD] [--min=75] [--max=95] [--n=10] [--min-books=2]
                           [--prices="Liverpool=1.23,AC Milan=1.21"] [--leagues=EPL,SERIE_A]
                           [--no-context] [--no-record] [--no-strict]
"""

import csv
import json
import sys
from datetime import date, datetime
from pathlib import Path

import alt_markets as am
import db
import parlay_client as pa
import weekend_records as wr

SOURCE = "handicap_pick"
KELLY_CAP = 0.02


def parse_prices(text: str | None) -> dict[str, float]:
    out = {}
    for part in (text or "").split(","):
        if "=" in part:
            team, odds = part.rsplit("=", 1)
            out[team.strip()] = float(odds)
    return out


def _price_for(team: str, prices: dict[str, float]) -> float | None:
    best = max(prices, key=lambda t: am.similar(t, team), default=None)
    return prices[best] if best and am.similar(best, team) >= 0.8 else None


def candidate(event: dict, min_books: int = 2, con=None) -> dict | None:
    """The favourite's +1 handicap for one fixture, or None if unpriced."""
    probs = am.match_probs(event.get("_books") or [], min_books)
    if not probs:
        return None
    home_fav = probs["home_win"] >= probs["away_win"]
    fav, dog = (event["home_team"], event["away_team"]) if home_fav else (event["away_team"], event["home_team"])
    p_win = probs["home_win"] if home_fav else probs["away_win"]
    p = p_win + probs["draw"]
    return {"event": event, "probs": probs, "favourite": fav, "opponent": dog,
            "venue": "home" if home_fav else "away",
            "selection": f"{fav} {'Home (1:0)' if home_fav else 'Away (0:1)'}",
            "market": "dc_1X" if home_fav else "dc_X2",
            "p_win": p_win, "p_draw": probs["draw"], "prob": p,
            "calibrated": wr.calibrated(SOURCE, p, con), "band": wr.band_record(SOURCE, p, con),
            "fair_odds": 1 / p, "books": probs["n_books"],
            "kickoff_utc": event["commence_time"][:16].replace("T", " "),
            "competition": am.LEAGUES.get(event.get("_league"), event.get("_league")),
            "match": f"{event['home_team']} vs {event['away_team']}"}


def add_price(c: dict, price: float | None) -> dict:
    c["price"] = price
    if price:
        p = c["calibrated"]
        c["ev"] = p * price - 1
        c["stake"] = min(max(c["ev"] / (price - 1), 0) / 4, KELLY_CAP) if price > 1 else 0.0
    else:
        c["ev"] = c["stake"] = None
    return c


def add_context(picks: list[dict]) -> None:
    """Form and head-to-head per pick (one results load per league)."""
    cache: dict[str, list] = {}
    for c in picks:
        lg = c["event"].get("_league")
        if lg not in cache:
            cache[lg] = wr._results(lg)
        res = cache[lg]
        c["form_fav"] = wr.form(c["favourite"], results=res) or "-"
        c["form_opp"] = wr.form(c["opponent"], results=res) or "-"
        c["h2h"] = wr.head_to_head(c["event"]["home_team"], c["event"]["away_team"], n=3, results=res)


def build(day: date | None = None, leagues: list[str] | None = None, min_pct: float = 75,
          max_pct: float = 95, n: int = 10, min_books: int = 2, prices: dict | None = None,
          context: bool = True, record: bool = True, strict: bool = True) -> tuple[list[dict], datetime]:
    start, end = am.weekend_window(day)
    events = am.fetch_events(leagues or list(am.LEAGUES), start, end, strict)
    con = db.connect()
    cands = [c for c in (candidate(e, min_books, con) for e in events) if c]
    pool = [c for c in cands if min_pct / 100 <= c["prob"] <= max_pct / 100]
    for c in pool:
        add_price(c, _price_for(c["favourite"], prices or {}))
    picks = sorted(pool, key=lambda c: (-c["calibrated"], -(c["ev"] or 0)))[:n]
    if context:
        add_context(picks)
    if record:
        for c in picks:
            wr.record_fixture(con, c["event"], c["probs"])
            wr.record_pick(con, SOURCE, c["event"], c["market"], c["prob"], odds=c["price"],
                           note=c["selection"])
        con.commit()
    return picks, start


def write_outputs(picks: list[dict], start: datetime, out_dir: str | Path = "reports") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"handicap_picks_{start.date().isoformat()}"
    keys = ["kickoff_utc", "competition", "match", "selection", "favourite", "venue", "p_win", "p_draw",
            "prob", "calibrated", "fair_odds", "price", "ev", "stake", "books", "form_fav", "form_opp", "h2h"]
    rows = [{k: c.get(k) for k in keys} for c in picks]
    paths = [stem.with_suffix(".json"), stem.with_suffix(".csv")]
    paths[0].write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(paths[1], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "h2h": " | ".join(r["h2h"] or [])})
    return paths


def summary(picks: list[dict], start: datetime, min_pct: float, max_pct: float, paths: list[Path]) -> str:
    out = [f"Favourite +1 handicap (win or draw), weekend {start:%a %d %b %Y} (UTC), "
           f"{min_pct:g}-{max_pct:g}%: {len(picks)} picks"]
    for i, c in enumerate(picks, 1):
        n, hit = c["band"]
        hist = f"band record {hit:.0%} of {n}" if n else "no graded history yet"
        price = (f"  price {c['price']:.2f} EV {c['ev']:+.1%} stake {c['stake']:.1%}" if c["price"]
                 else f"  fair odds {c['fair_odds']:.2f}")
        cal = "" if abs(c["calibrated"] - c["prob"]) < 0.005 else f" -> {c['calibrated']:.0%} calibrated"
        books = f"{c['books']} book{'s' if c['books'] != 1 else ''}"
        out.append(f"{i:2}. {c['kickoff_utc'][5:]}  {c['selection'][:38]:38} vs {c['opponent'][:22]:22} "
                   f"{c['prob']:.0%} (win {c['p_win']:.0%} + draw {c['p_draw']:.0%}){cal}"
                   f"{price}  {books}; {hist}")
        if "form_fav" in c:
            out.append(f"      form {c['favourite'][:20]} {c['form_fav']}  {c['opponent'][:20]} {c['form_opp']}"
                       + (f"  H2H: {'; '.join(c['h2h'])}" if c["h2h"] else ""))
    if picks:
        import math
        p_all = math.prod(c["calibrated"] for c in picks)
        out.append(f"All {len(picks)} together: {p_all:.1%} chance at fair odds {1 / p_all:.2f}"
                   + (f", your price {math.prod(c['price'] for c in picks):.2f}"
                      if all(c["price"] for c in picks) else ""))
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
    lo, hi = float(opts.get("min", 75)), float(opts.get("max", 95))
    picks, start = build(day, leagues, lo, hi, int(opts.get("n", 10)), int(opts.get("min-books", 2)),
                         parse_prices(opts.get("prices")), context="--no-context" not in argv,
                         record="--no-record" not in argv, strict="--no-strict" not in argv)
    paths = write_outputs(picks, start, opts.get("out", "reports"))
    print(summary(picks, start, lo, hi, paths))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
