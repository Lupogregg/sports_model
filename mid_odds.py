"""One pick per game in the 1.40-1.90 odds range (about 53-71% to win), any market.

A step up in risk from handicap_picks / daily_picks (75-95%): every game in the
window (default: today, UTC) gets the single best market whose expected
bookmaker price falls in --odds (default 1.40-1.90). For each fixture:
  1. Median no-vig 1X2 + O/U 2.5 from ParlayAPI and the Poisson score matrix
     fitted to it (`alt_markets.match_probs` / `fit_matrix`).
  2. Every market from `alt_markets.candidates` (O/U 1.5-4.5, BTTS, double
     chance, DNB, AH +-1.5, team totals) plus straight wins, more team totals
     and combos (win & over 1.5, double chance & over 1.5, BTTS & over 2.5,
     win & BTTS no), all priced on the same matrix.
  3. Expected book price = fair odds / (1 + --margin) (default 5%), since a
     bookmaker pays below fair. Only markets whose expected price is in the
     range are kept.
  4. Per game, the most likely of those wins, minus a small penalty for each
     earlier pick of the same market type, so the slip mixes market types
     instead of being all "Over 1.5". Probabilities are calibrated against
     earlier graded picks (`weekend_records.calibrated`).
Picks are saved as `mid_odds_pick` and graded by `python weekend_records.py grade`.
Games priced by a single book are included (marked "1 book"): their fair price is
that book's de-vigged odds, so they are less reliable; --min-books=2 drops them.
Many picks at 55-70% each: expect to lose several per day; a slip of them is long odds.

CLI:
  python mid_odds.py [YYYY-MM-DD] [--odds=1.4-1.9] [--margin=0.05] [--hours=24]
                     [--leagues=EPL,UEFA_CHAMPIONS_LEAGUE] [--min-books=1] [--n=20]
                     [--no-record] [--no-strict] [--no-context]
"""

import csv
import json
import math
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import alt_markets as am
import db
import parlay_client as pa
import weekend_records as wr

SOURCE = "mid_odds_pick"
VARIETY_PENALTY = 0.03   # probability given up per earlier pick of the same market type


def day_window(day: date | None = None, hours: float = 24) -> tuple[datetime, datetime]:
    """Midnight UTC of `day` (default today) to `hours` later."""
    day = day or datetime.now(timezone.utc).date()
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return start, start + timedelta(hours=hours)


def _combo_code(*parts: tuple[str, float | None]) -> tuple[str, None, str]:
    return ("combo", None, "+".join(f"{m}:{'' if l is None else l:}" for m, l in parts))


def extra_candidates(home: str, away: str, probs: dict, m: np.ndarray, lh: float, la: float) -> list[dict]:
    """Markets beyond alt_markets.candidates: straight wins, more team totals, combos."""
    hg, ag = np.broadcast_arrays(am.G[:, None], am.G[None, :])
    tot = hg + ag
    out = []

    def add(market, selection, win, reason, code, side=None, prob=None):
        out.append({"market": market, "selection": selection, "win": win, "side": side, "reason": reason,
                    "prob": float(m[win].sum()) if prob is None else prob, "code": code})

    add("Match Result", f"{home} to win", hg > ag, "1X2 home", ("home_win", None, ""), "H", probs["home_win"])
    add("Match Result", f"{away} to win", hg < ag, "1X2 away", ("away_win", None, ""), "A", probs["away_win"])
    for team, g, x, who in ((home, hg, lh, "home"), (away, ag, la, "away")):
        for line in ((0.5,) if who == "home" else (1.5,)):   # the others are in candidates
            add("Team Total Goals", f"{team} Over {line}", g > line, f"{who} expected goals {x:.1f}",
                (f"{who}_over", line, ""))
    for team, win, who, side in ((home, hg > ag, "home_win", "H"), (away, hg < ag, "away_win", "A")):
        add("Win & Over 1.5", f"{team} to win & Over 1.5", win & (tot > 1.5), "win in a 2+ goal game",
            _combo_code((who, None), ("match_over", 1.5)), side)
        add("Win & BTTS No", f"{team} to win & BTTS No", win & ~((hg > 0) & (ag > 0)), "win to nil",
            _combo_code((who, None), ("btts_no", None)), side)
    for sel, win, dc, side in (("1X", hg >= ag, "dc_1X", "H"), ("X2", hg <= ag, "dc_X2", "A")):
        add("Double Chance & Over 1.5", f"{sel} & Over 1.5", win & (tot > 1.5), "double chance in a 2+ goal game",
            _combo_code((dc, None), ("match_over", 1.5)), side)
    add("BTTS & Over 2.5", "BTTS Yes & Over 2.5", (hg > 0) & (ag > 0) & (tot > 2.5), "both score, 3+ goals",
        _combo_code(("btts_yes", None), ("match_over", 2.5)))
    return out


def label(c: dict) -> str:
    """Selection text that stands on its own on a slip."""
    m, sel = c["market"], c["selection"]
    if m == "Both Teams To Score":
        return f"BTTS {sel}"
    if m == "Draw No Bet":
        return f"{sel} (Draw No Bet)"
    if m == "Double Chance":
        return f"Double Chance {sel}"
    if m.startswith("Over/Under"):
        return f"{sel} goals"
    if m == "Asian Handicap":
        return f"{sel} (Asian Handicap)"
    if m == "Double Chance & Over 1.5":
        return f"Double Chance {sel}"
    return sel


def market_type(c: dict) -> str:
    sel = c["selection"]
    if c["market"].startswith("Over/Under"):
        return sel.split()[0] + " " + sel.split()[1]      # "Over 1.5", "Under 3.5"
    return c["market"]


def game_options(event: dict, min_books: int, lo: float, hi: float, margin: float, con=None) -> dict | None:
    probs = am.match_probs(event.get("_books") or [], min_books)
    if not probs:
        return None
    home, away = event["home_team"], event["away_team"]
    lh, la, m = am.fit_matrix(probs)
    opts = []
    for c in am.candidates(home, away, probs, m, lh, la) + extra_candidates(home, away, probs, m, lh, la):
        if c["code"] is None or c["code"][0] in ("cs", "htft") or c["prob"] <= 0:
            continue
        fair = 1 / c["prob"]
        book = fair / (1 + margin)
        if lo <= book <= hi:
            if any(o["code"] == c["code"] for o in opts):
                continue
            c.update(fair_odds=fair, est_price=book, type=market_type(c), label=label(c),
                     calibrated=wr.calibrated(SOURCE, c["prob"], con))
            opts.append(c)
    return {"event": event, "probs": probs, "options": opts, "xg": (lh, la)} if opts else None


def choose(games: list[dict], penalty: float = VARIETY_PENALTY) -> list[dict]:
    """One option per game; games with the strongest best option choose first."""
    used: dict[str, int] = {}
    picks = []
    for g in sorted(games, key=lambda g: -max(o["calibrated"] for o in g["options"])):
        best = max(g["options"], key=lambda o: o["calibrated"] - penalty * used.get(o["type"], 0))
        used[best["type"]] = used.get(best["type"], 0) + 1
        e = g["event"]
        picks.append({**best, "event": e, "probs": g["probs"],
                      "match": f"{e['home_team']} vs {e['away_team']}",
                      "competition": am.LEAGUES.get(e.get("_league"), e.get("_league")),
                      "kickoff_utc": e["commence_time"][:16].replace("T", " "),
                      "books": g["probs"]["n_books"], "xg": g["xg"],
                      "alternatives": [f"{o['label']} {o['prob']:.0%}"
                                       for o in sorted(g["options"], key=lambda o: -o["prob"])
                                       if o is not best][:2]})
    return picks


def build(day: date | None = None, hours: float = 24, leagues: list[str] | None = None, lo: float = 1.4,
          hi: float = 1.9, margin: float = 0.05, min_books: int = 1, n: int = 20, record: bool = True,
          strict: bool = True, context: bool = True) -> tuple[list[dict], datetime, int]:
    start, end = day_window(day, hours)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    events = [e for e in am.fetch_events(leagues or list(am.LEAGUES), start, end, strict)
              if e["commence_time"][:19] > now]   # not-yet-started games only
    con = db.connect()
    games = [g for g in (game_options(e, min_books, lo, hi, margin, con) for e in events) if g]
    picks = sorted(choose(games), key=lambda c: -c["calibrated"])[:n]
    picks.sort(key=lambda c: c["kickoff_utc"])
    if context:
        add_context(picks)
    if record:
        for c in picks:   # a rerun replaces the game's earlier, still ungraded pick
            con.execute("DELETE FROM predictions WHERE source=? AND match_key=? AND outcome IS NULL",
                        (SOURCE, wr.match_key(c["event"])))
            market, line, note = c["code"]
            wr.record_fixture(con, c["event"], c["probs"])
            wr.record_pick(con, SOURCE, c["event"], market, c["prob"], line, note=note or c["label"])
        con.commit()
    return picks, start, len(events)


def add_context(picks: list[dict]) -> None:
    """Last-5 form and last-5 head-to-head per pick (context only: never changes a probability)."""
    cache: dict[str, list] = {}
    for c in picks:
        e, lg = c["event"], c["event"].get("_league")
        if lg not in cache:
            cache[lg] = wr._results(lg)
        res = cache[lg]
        c["form_home"] = wr.form(e["home_team"], results=res) or "-"
        c["form_away"] = wr.form(e["away_team"], results=res) or "-"
        c["h2h"] = wr.head_to_head(e["home_team"], e["away_team"], n=5, results=res)


def h2h_summary(c: dict) -> str:
    """'H2H (5): Hosts 2W, 1D, Guests 2W; last Hosts 2-1 Guests' from the pick's h2h lines."""
    home = c["event"]["home_team"]
    lines = c.get("h2h") or []
    if not lines:
        return "H2H: none stored"
    w = d = l = 0
    for ln in lines:
        _, rest = ln.split(" ", 1)
        m = re.search(r" (\d+)-(\d+) ", rest)
        hg, ag = int(m.group(1)), int(m.group(2))
        first = rest[:m.start()]
        gf, ga = (hg, ag) if wr._is(home, first) else (ag, hg)
        w, d, l = w + (gf > ga), d + (gf == ga), l + (gf < ga)
    return (f"H2H ({len(lines)}): {home} {w}W {d}D {l}L; last {lines[0][11:]} ({lines[0][:10]})")


def write_outputs(picks: list[dict], start: datetime, out_dir: str | Path = "reports") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"mid_odds_{start.date().isoformat()}"
    keys = ["kickoff_utc", "competition", "match", "market", "label", "prob", "calibrated",
            "fair_odds", "est_price", "reason", "books", "alternatives", "form_home", "form_away", "h2h"]
    rows = [{k: c.get(k) for k in keys} for c in picks]
    paths = [stem.with_suffix(".json"), stem.with_suffix(".csv")]
    paths[0].write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(paths[1], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "prob": round(r["prob"] * 100), "calibrated": round(r["calibrated"] * 100),
                        "fair_odds": round(r["fair_odds"], 2), "est_price": round(r["est_price"], 2),
                        "alternatives": " | ".join(r["alternatives"]), "h2h": " | ".join(r["h2h"] or [])})
    return paths


def summary(picks: list[dict], start: datetime, n_events: int, lo: float, hi: float, margin: float,
            paths: list[Path]) -> str:
    out = [f"Mid-odds picks {start:%a %d %b %Y} (UTC): {len(picks)} picks from {n_events} games, "
           f"expected book price {lo:.2f}-{hi:.2f} (fair odds / {1 + margin:.2f})"]
    for i, c in enumerate(picks, 1):
        cal = "" if abs(c["calibrated"] - c["prob"]) < 0.005 else f" ({c['calibrated']:.0%} calibrated)"
        out.append(f"{i:2}. {c['kickoff_utc'][11:]}  {c['match'][:40]:40} {c['label'][:36]:36} "
                   f"{c['prob']:.0%}{cal}  fair {c['fair_odds']:.2f} ~book {c['est_price']:.2f}  "
                   f"[{c['competition']}, {c['books']} book{'s' if c['books'] != 1 else ''}]")
        if c["alternatives"]:
            out.append(f"      alt: {'; '.join(c['alternatives'])}")
        if "h2h" in c:
            out.append(f"      form {c['form_home']} / {c['form_away']}; {h2h_summary(c)}")
    if picks:
        exp = sum(c["calibrated"] for c in picks)
        types = sorted({c["type"] for c in picks})
        out.append(f"Expected winners: {exp:.1f} of {len(picks)}; {len(types)} market types. "
                   f"All together: {math.prod(c['calibrated'] for c in picks):.2%}. "
                   "Take a pick only at a price above its fair odds.")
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
    lo, hi = (float(x) for x in opts.get("odds", "1.4-1.9").split("-"))
    margin = float(opts.get("margin", 0.05))
    picks, start, n_events = build(day, float(opts.get("hours", 24)), leagues, lo, hi, margin,
                                   int(opts.get("min-books", 1)), int(opts.get("n", 20)),
                                   record="--no-record" not in argv, strict="--no-strict" not in argv,
                                   context="--no-context" not in argv)
    paths = write_outputs(picks, start, opts.get("out", "reports"))
    print(summary(picks, start, n_events, lo, hi, margin, paths))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
