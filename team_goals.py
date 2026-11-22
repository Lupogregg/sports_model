"""Team goals for a Friday-Monday football weekend: which teams score 1+, 2+ (3+) goals.

For every not-yet-started fixture in the weekend (same leagues, odds and filters
as `alt_markets.py`):
  1. Median no-vig 1X2 + O/U 2.5 from ParlayAPI (`alt_markets.match_probs`).
  2. A Poisson score matrix fitted to those prices (`alt_markets.fit_matrix`)
     gives each team's expected goals and P(team scores >= k).
  3. Each team is listed with Over 0.5 (scores 1+), Over 1.5 (2+) and
     Over 2.5 (3+), plus the fair decimal odds (1 / probability), so a
     bookmaker's team-total price can be compared with it: a price above the
     fair odds is value, below it is not.
Team totals come from the model, not from bookmaker team-total prices
(ParlayAPI's h2h/totals feed has none). Poisson slightly understates 0-0s, so
treat Over 0.5 near 90%+ as a little optimistic.

Output: reports/team_goals_<friday>.json and .csv (one row per team), plus a
printed ranking of the most likely team totals across all fixtures.

CLI:
  python team_goals.py [YYYY-MM-DD] [--lines=0.5,1.5] [--min=70] [--top=25]
                       [--leagues=EPL,LA_LIGA] [--min-books=1] [--no-strict] [--no-record]
Every team total is saved to the DB and graded by `weekend_records.py grade`.
--lines picks the team-total lines ranked (0.5 = scores 1+, 1.5 = 2+,
2.5 = 3+); --min is the lowest probability (%) shown in the ranking.
"""

import csv
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

import alt_markets as am
import parlay_client as pa

LINES = (0.5, 1.5, 2.5)


def team_rows(event: dict, min_books: int = 1, con=None) -> list[dict]:
    """Two rows (home, away) with expected goals and P(over line) for each line,
    or [] when the fixture has no prices. With `con`, the fair 1X2 and every team
    total are saved for grading (weekend_records)."""
    probs = am.match_probs(event.get("_books") or [], min_books)
    if not probs:
        return []
    lh, la, m = am.fit_matrix(probs)
    home_goals, away_goals = m.sum(axis=1), m.sum(axis=0)
    match = f"{event['home_team']} vs {event['away_team']}"
    base = {"match": match, "competition": am.LEAGUES.get(event.get("_league"), event.get("_league")),
            "kickoff_utc": event["commence_time"][:16].replace("T", " "), "books": probs["n_books"]}
    out = []
    for team, opp, venue, xg, dist, win in (
            (event["home_team"], event["away_team"], "home", lh, home_goals, probs["home_win"]),
            (event["away_team"], event["home_team"], "away", la, away_goals, probs["away_win"])):
        row = {**base, "team": team, "opponent": opp, "venue": venue,
               "expected_goals": round(xg, 2), "win_prob": round(win * 100)}
        for line in LINES:
            p = float(dist[int(np.ceil(line)):].sum())
            row[f"over_{line}"] = round(p * 100)
            row[f"over_{line}_fair_odds"] = round(1 / p, 2) if p > 0 else None
        out.append(row)
    if con is not None:
        import weekend_records as wr
        wr.record_fixture(con, event, probs)
        for row in out:
            for line in LINES:
                wr.record_pick(con, "team_goals", event, f"{row['venue']}_over", row[f"over_{line}"] / 100,
                               line, note=row["team"])
    return out


def build(day: date | None = None, leagues: list[str] | None = None, min_books: int = 1,
          strict: bool = True, record: bool = True) -> tuple[list[dict], datetime]:
    start, end = am.weekend_window(day)
    events = am.fetch_events(leagues or list(am.LEAGUES), start, end, strict)
    con = None
    if record:
        import db
        con = db.connect()
    rows = [r for e in events for r in team_rows(e, min_books, con)]
    if con is not None:
        con.commit()
    return rows, start


def ranking(rows: list[dict], lines: list[float], min_pct: int = 70) -> list[dict]:
    """Every (team, line) at or above min_pct, most likely first."""
    picks = [{**r, "line": line, "prob": r[f"over_{line}"], "fair_odds": r[f"over_{line}_fair_odds"]}
             for r in rows for line in lines if r[f"over_{line}"] >= min_pct]
    return sorted(picks, key=lambda p: (-p["prob"], -p["line"], p["kickoff_utc"]))


def write_outputs(rows: list[dict], start: datetime, out_dir: str | Path = "reports") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"team_goals_{start.date().isoformat()}"
    paths = [stem.with_suffix(".json"), stem.with_suffix(".csv")]
    paths[0].write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n",
                        encoding="utf-8")
    head = ["Kick-off (UTC)", "Competition", "Match", "Team", "Venue", "Expected goals", "Win %"]
    for line in LINES:
        head += [f"Over {line} %", f"Over {line} fair odds", f"Over {line} risk"]
    with open(paths[1], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head + ["Books"])
        for r in rows:
            vals = [r["kickoff_utc"], r["competition"], r["match"], r["team"], r["venue"],
                    r["expected_goals"], r["win_prob"]]
            for line in LINES:
                vals += [r[f"over_{line}"], r[f"over_{line}_fair_odds"], am.risk(r[f"over_{line}"] / 100)]
            w.writerow(vals + [r["books"]])
    return paths


def summary(rows: list[dict], start: datetime, lines: list[float], min_pct: int, top: int,
            paths: list[Path]) -> str:
    fixtures = len({(r["match"], r["kickoff_utc"]) for r in rows})
    label = {0.5: "1+", 1.5: "2+", 2.5: "3+"}
    ranked = ranking(rows, lines, min_pct)
    out = [f"Team goals, weekend {start:%a %d %b %Y} (UTC): {fixtures} fixtures, {len(rows)} teams. "
           f"Top {min(top, len(ranked))} of {len(ranked)} team totals at >= {min_pct}% "
           f"(lines {', '.join(f'{x:g}' for x in lines)}):"]
    for p in ranked[:top]:
        out.append(f"{p['kickoff_utc'][5:]}  {p['team'][:24]:24} ({p['venue']:4} v {p['opponent'][:20]:20}) "
                   f"Over {p['line']:g} = scores {label.get(p['line'], '?')}: {p['prob']:3d}%  "
                   f"fair {p['fair_odds']:.2f}  xG {p['expected_goals']:.1f}  {am.risk(p['prob'] / 100)}"
                   f"{'  (1 book)' if p['books'] == 1 else ''}")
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
    lines = [float(x) for x in opts.get("lines", "0.5,1.5").split(",")]
    bad = [x for x in lines if x not in LINES]
    if bad:
        sys.exit(f"Unsupported line(s) {bad}. Use {', '.join(map(str, LINES))}")
    rows, start = build(day, leagues, int(opts.get("min-books", 1)), strict="--no-strict" not in argv,
                        record="--no-record" not in argv)
    paths = write_outputs(rows, start, opts.get("out", "reports"))
    print(summary(rows, start, lines, int(opts.get("min", 70)), int(opts.get("top", 25)), paths))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
