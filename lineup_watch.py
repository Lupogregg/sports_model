"""Team-news timing: confirmed lineups vs how the market price has moved.

Lineups appear on APIfootball ~20-60 minutes before kickoff. For each fixture
in the window this lists the regular starters (most appearances) missing from
the announced XI, and SGO's fair 3-way probabilities now vs at the opening
price and vs the previous snapshot saved by this tool. A team missing several
regulars whose price has not moved since before the lineups is flagged: the
market may not have caught up yet.

Run it once before lineups (to store a baseline snapshot) and again after
they're announced, e.g. with /loop every 10-15 minutes around kickoff.
"""

import difflib
from datetime import datetime, timedelta

import db
import football_client as fb
import sgo_client as sgo

THREE_WAY = {"home": "points-home-reg-ml3way-home", "draw": "points-all-reg-ml3way-draw",
             "away": "points-away-reg-ml3way-away"}


def _name_in_xi(name: str, xi_norm: list[str]) -> bool:
    n = fb._norm(name)
    tokens = set(n.split())
    for x in xi_norm:
        # "M. Salah" -> surname "salah" in "mohamed salah"; "Alisson" in "alisson becker"
        x_last = x.split()[-1] if x else ""
        if n == x or (x_last and len(x_last) > 2 and x_last in tokens):
            return True
        if difflib.SequenceMatcher(None, n, x).ratio() >= 0.8:
            return True
    return False


def missing_regulars(squad: list[dict], xi: list[str], n_regulars: int = 11) -> list[dict]:
    """Regulars (top n by appearances) not named in the starting XI."""
    regulars = [p for p in squad if p["apps"] > 0][:n_regulars]
    xi_norm = [fb._norm(x) for x in xi]
    return [p for p in regulars if not _name_in_xi(p["player"], xi_norm)]


def _fair(event: dict, odd_id: str, key: str = "fairOdds") -> float | None:
    d = sgo.american_to_decimal(((event.get("odds") or {}).get(odd_id) or {}).get(key))
    return 1 / d if d else None


def _best_price(event: dict, odd_id: str) -> tuple[float | None, str]:
    best, book = None, ""
    for b, q in (((event.get("odds") or {}).get(odd_id) or {}).get("byBookmaker") or {}).items():
        d = sgo.american_to_decimal(q.get("odds")) if q.get("available") else None
        if d and (best is None or d > best):
            best, book = d, b
    return best, book


def watch(league: str, date: str | None = None, window_minutes: int = 120,
          n_regulars: int = 11, min_missing: int = 2, move_threshold: float = 0.01,
          now: str | None = None) -> str:
    t_now = datetime.fromisoformat((now or db.now()).replace("Z", "+00:00"))
    date = date or t_now.strftime("%Y-%m-%d")
    fixtures = fb.get_fixtures(league, date)
    upcoming = []
    for f in fixtures:
        ko = datetime.fromisoformat(f["kickoff"])
        mins = (ko - t_now).total_seconds() / 60
        if -15 <= mins <= window_minutes:
            upcoming.append((mins, f))
    if not upcoming:
        return (f"No {league} fixtures kicking off in the next {window_minutes} min "
                f"({len(fixtures)} on {date}).")

    events, note = [], ""
    if league.upper() in fb.SGO_LEAGUES:
        try:
            events = sgo.get_upcoming_events(league, max_events=100)
        except sgo.SGOError as e:
            note = f"(SGO unavailable: {e})\n"
    else:
        note = f"({league} is not on the SGO plan: lineups only, no price movement)\n"

    con = db.connect()
    stamp = db.now()
    blocks = []
    for mins, f in sorted(upcoming, key=lambda x: x[0]):
        lines = [f"{f['kickoff'][11:16]}Z (in {mins:.0f} min)  {f['home']} vs {f['away']}  [{f['status']}]"]
        ev, _ = fb.match_sgo_event(f, events) if events else (None, 0)
        moved: dict[str, float | None] = {}
        if ev:
            now_p = {k: _fair(ev, v) for k, v in THREE_WAY.items()}
            open_p = {k: _fair(ev, v, "openFairOdds") for k, v in THREE_WAY.items()}
            prev = {r["odd_id"]: r["fair_prob"] for r in con.execute(
                "SELECT odd_id, fair_prob FROM snapshots WHERE event_id=? AND taken_at = "
                "(SELECT MAX(taken_at) FROM snapshots WHERE event_id=? AND taken_at < ?)",
                (ev["eventID"], ev["eventID"], (t_now - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")))}
            for k, oid in THREE_WAY.items():
                if now_p[k] is not None:
                    con.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                                (stamp, ev["eventID"], oid, now_p[k]))
                base = prev.get(oid)
                moved[k] = None if base is None or now_p[k] is None else now_p[k] - base

            def pct(x):
                return "–" if x is None else f"{x:.1%}"

            def dlt(x):
                return "" if x is None else f" ({x * 100:+.1f}pp vs last snapshot)"
            lines.append("  Fair now:  " + " / ".join(f"{k} {pct(now_p[k])}{dlt(moved[k])}"
                                                      for k in THREE_WAY))
            lines.append("  At open:   " + " / ".join(f"{k} {pct(open_p[k])}" for k in THREE_WAY))
        elif events:
            lines.append("  SGO: no matching event")

        if not (f["home_xi"] or f["away_xi"]):
            lines.append("  Lineups: not announced yet" + (" (snapshot saved as baseline)" if ev else ""))
            blocks.append("\n".join(lines))
            continue
        for side, other in (("home", "away"), ("away", "home")):
            try:
                squad = fb.get_squad(f[f"{side}_id"])
            except fb.FootballAPIError as e:
                lines.append(f"  {f[side]}: squad unavailable ({e})")
                continue
            miss = missing_regulars(squad, f[f"{side}_xi"], n_regulars)
            desc = ", ".join(f"{p['player']} ({p['position'] or '?'}, {p['apps']} apps"
                             + (f", {p['goals']} g" if p["goals"] else "")
                             + (", injured" if p["injured"] else "") + ")" for p in miss)
            lines.append(f"  {f[side]}: {len(miss)} of top-{n_regulars} regulars not starting"
                         + (f": {desc}" if miss else ""))
            if ev and len(miss) >= min_missing:
                mv = moved.get(side)
                if mv is None:
                    lines.append("    ⚑ key absences; no earlier snapshot to tell if the price has moved "
                                 "(run before lineups next time)")
                elif mv > -move_threshold:
                    price, book = _best_price(ev, THREE_WAY[other])
                    fair_other = _fair(ev, THREE_WAY[other])
                    ev_txt = (f"; best {other} price {price:.2f} at {book}, EV vs current fair "
                              f"{fair_other * price - 1:+.1%}" if price and fair_other else "")
                    lines.append(f"    ⚑ key absences but {f[side]} win prob moved only {mv * 100:+.1f}pp "
                                 f"since last snapshot{ev_txt}. Check before acting: the fair price "
                                 f"may simply already include the news.")
        blocks.append("\n".join(lines))
    con.commit()
    return note + f"{league} lineup watch {stamp}\n\n" + "\n\n".join(blocks)
