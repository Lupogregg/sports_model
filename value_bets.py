"""Price shopping: find bookmaker prices above SGO's no-vig fair value.

For every open odd and every bookmaker quoting it (main line and alt lines),
compare that book's decimal price with the fair probability at the same line:
  EV = fair_prob x decimal_price - 1
A positive EV means the book pays more than the market-consensus chance
implies. Fair probabilities come from sgo_client.line_fair_probs (SGO fairOdds
at its fair line, otherwise per-line consensus de-vigged across books).

Caveats worth keeping in view:
  - The consensus includes the flagged book, so an outlier is usually a slow or
    stale price; it may be pulled or limited when you try to bet it.
  - SGO's books here are US sportsbooks. Use `books` to restrict the scan to
    books you can actually bet with.
"""

from datetime import datetime

import db
import sgo_client as sgo

DEFAULT_BET_TYPES = ("ml3way", "ml", "ou", "sp", "yn")


def _age_minutes(ts: str | None, now: datetime) -> float | None:
    if not ts:
        return None
    try:
        t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (now - t).total_seconds() / 60


def find_value(events: list[dict], min_ev: float = 0.03, min_books: int = 3,
               books: list[str] | None = None, max_decimal_odds: float = 6.0,
               include_props: bool = False, max_age_minutes: float | None = 120,
               now: str | None = None) -> list[dict]:
    """Return value rows sorted by EV (highest first). min_ev is a fraction (0.03 = 3%)."""
    t_now = datetime.fromisoformat((now or db.now()).replace("Z", "+00:00"))
    wanted = {b.lower() for b in books} if books else None
    rows = []
    for event in events:
        match = sgo.match_name(event)
        for odd in sgo.iter_open_odds(event):
            if odd.get("betTypeID") not in DEFAULT_BET_TYPES:
                continue
            if not include_props and (odd.get("statID") != "points"
                                      or odd.get("statEntityID") not in ("home", "away", "all")):
                continue
            fair_by_line = sgo.line_fair_probs(event, odd)
            if not fair_by_line:
                continue
            lined = odd.get("betTypeID") in ("ou", "sp")
            for book, entry in (odd.get("byBookmaker") or {}).items():
                if wanted and book.lower() not in wanted:
                    continue
                for quote in [entry, *(entry.get("altLines") or [])]:
                    if not quote.get("available"):
                        continue
                    line = sgo._line_key(quote) if lined else None
                    if lined and line is None:
                        continue
                    fair = fair_by_line.get(line)
                    if not fair or fair[1] < min_books:
                        continue
                    dec = sgo.american_to_decimal(quote.get("odds"))
                    if not dec or dec > max_decimal_odds:
                        continue
                    age = _age_minutes(quote.get("lastUpdatedAt") or entry.get("lastUpdatedAt"), t_now)
                    if max_age_minutes is not None and age is not None and age > max_age_minutes:
                        continue
                    p = fair[0]
                    ev = p * dec - 1
                    if ev < min_ev:
                        continue
                    rows.append({
                        "event_id": event.get("eventID", ""),
                        "kickoff": event.get("status", {}).get("startsAt", ""),
                        "match": match,
                        "odd_id": odd.get("oddID"),
                        "market": odd.get("marketName") or odd.get("oddID"),
                        "side": odd.get("sideID"),
                        "line": line,
                        "book": book,
                        "american": quote.get("odds"),
                        "decimal": round(dec, 3),
                        "fair_prob": p,
                        "fair_decimal": round(1 / p, 3),
                        "ev": ev,
                        "kelly_quarter": max(ev / (dec - 1), 0) / 4,
                        "n_books": fair[1],
                        "age_min": None if age is None else round(age),
                    })
    rows.sort(key=lambda r: -r["ev"])
    return rows


def record_picks(rows: list[dict], league: str) -> int:
    """Store value rows as picks (source value_bet); a pick keeps its first price."""
    con = db.connect()
    for r in rows:
        teams = r["match"].split(" @ ")
        db.upsert_prediction(
            con, source="value_bet", match_key=f"sgo:{r['event_id']}", market=r["odd_id"],
            prob=r["fair_prob"], league=league.upper(), kickoff=r["kickoff"],
            home=teams[-1], away=teams[0] if len(teams) > 1 else "", book=r["book"],
            line=r["line"], odds_dec=r["decimal"], note=f"EV {r['ev']:.1%} vs {r['n_books']} books",
        )
    con.commit()
    return len(rows)


def format_rows(rows: list[dict], max_rows: int = 40) -> str:
    if not rows:
        return "No prices above fair value with these filters."
    out = [f"{'kickoff':16} {'match':14} {'market':34} {'side':>9} {'line':>5} {'book':12} "
           f"{'price':>6} {'fair':>6} {'EV':>6} {'¼Kelly':>6} {'books':>5} {'age':>4}"]
    for r in rows[:max_rows]:
        line = "" if r["line"] is None else f"{r['line']:g}"
        out.append(f"{r['kickoff'][:16].replace('T', ' '):16} {r['match'][:14]:14} {r['market'][:34]:34} "
                   f"{r['side'] or '':>9} {line:>5} {r['book'][:12]:12} {r['decimal']:6.2f} "
                   f"{r['fair_decimal']:6.2f} {r['ev']:6.1%} {r['kelly_quarter']:6.1%} "
                   f"{r['n_books']:5d} {'' if r['age_min'] is None else r['age_min']:>4}")
    if len(rows) > max_rows:
        out.append(f"... {len(rows) - max_rows} more")
    return "\n".join(out)
