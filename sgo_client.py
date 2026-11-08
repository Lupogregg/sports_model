"""Shared client for the Sports Game Odds (SGO) v2 API."""

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# Load .env from the project directory so the key is found no matter which
# working directory the script / MCP server is launched from.
load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_URL = "https://api.sportsgameodds.com/v2"
TIMEOUT = 30


class SGOError(RuntimeError):
    pass


def _headers() -> dict:
    key = os.getenv("SGO_API_KEY")
    if not key:
        raise SGOError("SGO_API_KEY is not set. Add it to .env or your environment.")
    return {"X-Api-Key": key, "Accept": "application/json"}


def _get(path: str, params: dict | None = None, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}/{path}", headers=_headers(), params=params,
                                timeout=TIMEOUT)
            break
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise SGOError(f"SGO request failed after {retries} tries: {e}")
            time.sleep(2 * (attempt + 1))
    if resp.status_code == 429 and retries > 0:
        # amateur tier: 10 requests/minute. Wait for the window to roll over.
        time.sleep(61)
        return _get(path, params, retries - 1)
    if resp.status_code != 200:
        raise SGOError(f"SGO API error {resp.status_code}: {resp.text[:500]}")
    body = resp.json()
    if not body.get("success", True):
        raise SGOError(f"SGO API error: {body.get('error')}")
    return body


def get_usage() -> dict:
    """Account tier and rate-limit usage (does not count toward entity limits).

    Amateur tier (Nov 2026): 10 requests/minute and 2,500 entities/month, where
    every event returned by /events counts as one entity. Budget accordingly.
    """
    return _get("account/usage").get("data", {})


def usage_summary() -> str:
    u = get_usage()
    lim = u.get("rateLimits", {})
    m = lim.get("per-month", {})
    return (f"SGO {u.get('tier', '?')} tier: {m.get('current-entities', '?')}/"
            f"{m.get('max-entities', '?')} events used this month; "
            f"{lim.get('per-minute', {}).get('max-requests', '?')} requests/minute")


def get_sports() -> list[dict]:
    return _get("sports/").get("data", [])


def get_upcoming_events(
    league_id: str = "NBA", max_events: int = 50, include_alt_lines: bool = False
) -> list[dict]:
    """Return upcoming events with odds for a league, following pagination up to max_events.

    With include_alt_lines, each byBookmaker entry may carry an `altLines` list.
    """
    events: list[dict] = []
    cursor = None
    while len(events) < max_events:
        params = {
            "leagueID": league_id.upper(),
            "oddsAvailable": "true",
            "started": "false",
            "limit": min(max_events - len(events), 50),
        }
        if include_alt_lines:
            params["includeAltLines"] = "true"
        if cursor:
            params["cursor"] = cursor
        body = _get("events/", params)
        events.extend(body.get("data", []))
        cursor = body.get("nextCursor")
        if not cursor or not body.get("data"):
            break
    return events[:max_events]


def get_events(
    league_id: str | None = None,
    starts_after: str | None = None,
    starts_before: str | None = None,
    ended: bool | None = None,
    event_ids: list[str] | None = None,
    include_alt_lines: bool = False,
    odd_ids: list[str] | None = None,
    max_events: int = 500,
    page_size: int = 50,
) -> list[dict]:
    """General event query (any status), following pagination up to max_events.

    Finished events carry closing prices (closeBookOdds, closeFairOdds,
    closeFairOverUnder, ...) on each odd, plus `score` and event `results`.
    Times are ISO-8601 UTC, e.g. '2026-11-04T00:00:00Z'.

    Pass odd_ids to fetch only those markets: a soccer event carries ~2,000
    odds, and 50 finished events without a filter can take minutes to download.
    """
    params: dict = {}
    if league_id:
        params["leagueID"] = league_id.upper()
    if starts_after:
        params["startsAfter"] = starts_after
    if starts_before:
        params["startsBefore"] = starts_before
    if ended is not None:
        params["ended"] = "true" if ended else "false"
    if event_ids:
        params["eventIDs"] = ",".join(event_ids)
    if include_alt_lines:
        params["includeAltLines"] = "true"
    if odd_ids:
        params["oddIDs"] = ",".join(odd_ids)
    events: list[dict] = []
    cursor = None
    while len(events) < max_events:
        params["limit"] = min(max_events - len(events), page_size)
        if cursor:
            params["cursor"] = cursor
        body = _get("events/", params)
        events.extend(body.get("data", []))
        cursor = body.get("nextCursor")
        if not cursor or not body.get("data"):
            break
    return events[:max_events]


def american_to_decimal(american: str | int | float | None) -> float | None:
    """Convert American odds (e.g. '-150', '+130') to decimal odds."""
    if american in (None, ""):
        return None
    try:
        a = float(american)
    except (TypeError, ValueError):
        return None
    if a >= 100:
        return 1 + a / 100
    if a <= -100:
        return 1 + 100 / abs(a)
    return None


def devig_pair(d_side: float, d_other: float) -> float:
    """No-vig probability of one side of a two-way price pair (decimal odds), power method.

    Solves (1/d_side)^k + (1/d_other)^k = 1 for k. Unlike proportional
    de-vigging, this puts more of the margin on the longer price, matching the
    favourite-longshot bias in how books price: e.g. +360 / -600 gives 16.6%
    for the +360 side, where proportional scaling gives 20.2%.
    """
    a, b = 1 / d_side, 1 / d_other
    if a + b <= 1:  # no margin (or arbitrage): fall back to proportional
        return a / (a + b)
    lo, hi = 1.0, 10.0
    for _ in range(60):
        k = (lo + hi) / 2
        if a ** k + b ** k > 1:
            lo = k
        else:
            hi = k
    return a ** ((lo + hi) / 2)


def devig_multi(decimals: list[float]) -> list[float]:
    """No-vig probabilities for a full set of outcomes (e.g. 1X2), power method.

    Solves sum((1/d_i)^k) = 1. With two outcomes this equals devig_pair.
    """
    imp = [1 / d for d in decimals]
    if sum(imp) <= 1:
        s = sum(imp)
        return [p / s for p in imp]
    lo, hi = 1.0, 10.0
    for _ in range(60):
        k = (lo + hi) / 2
        if sum(p ** k for p in imp) > 1:
            lo = k
        else:
            hi = k
    k = (lo + hi) / 2
    out = [p ** k for p in imp]
    s = sum(out)
    return [p / s for p in out]


def match_name(event: dict) -> str:
    teams = event.get("teams", {})
    home = teams.get("home", {}).get("names", {}).get("short", "Home")
    away = teams.get("away", {}).get("names", {}).get("short", "Away")
    return f"{away} @ {home}"


def iter_open_odds(event: dict):
    """Yield odds entries for an event that are still bettable."""
    for odd in (event.get("odds") or {}).values():
        if odd.get("started") or odd.get("ended") or odd.get("cancelled"):
            continue
        if not odd.get("bookOddsAvailable"):
            continue
        yield odd


def _line_key(entry: dict, negate: bool = False) -> float | None:
    raw = entry.get("overUnder", entry.get("spread"))
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return -val if negate else val


def iter_alt_lines(event: dict, odd: dict):
    """Yield de-vigged alternate lines for one side of a line-based market.

    Requires events fetched with include_alt_lines=True. For each book, every
    line it offers on this side (main entry + altLines) is paired with the same
    line on the opposing side at that book; the two-way margin is removed
    with the power method (devig_pair). Lines with no opposing price at any book are skipped,
    since a one-sided price can't be de-vigged.

    The consensus main line (bookOverUnder/bookSpread) is skipped: SGO's own
    fairOdds already covers it.

    Yields dicts: line, fair_prob (0-1, median across books), best_odds
    (American string), best_book, n_books.
    """
    opp = (event.get("odds") or {}).get(odd.get("opposingOddID") or "", {})
    negate = odd.get("betTypeID") == "sp"  # opposing spread line is mirrored
    main = odd.get("bookOverUnder") or odd.get("bookSpread")
    main_line = float(main) if main not in (None, "") else None

    by_line: dict[float, list[tuple[float, float, str, str]]] = {}
    opp_books = opp.get("byBookmaker") or {}
    for book, entry in (odd.get("byBookmaker") or {}).items():
        opp_entry = opp_books.get(book)
        if not opp_entry:
            continue
        theirs = {}
        for t in [opp_entry, *(opp_entry.get("altLines") or [])]:
            key = _line_key(t, negate)
            if key is not None and t.get("available"):
                theirs[key] = t.get("odds")
        for mine in [entry, *(entry.get("altLines") or [])]:
            key = _line_key(mine)
            if key is None or key == main_line or not mine.get("available"):
                continue
            d_mine = american_to_decimal(mine.get("odds"))
            d_opp = american_to_decimal(theirs.get(key))
            if not d_mine or not d_opp:
                continue
            by_line.setdefault(key, []).append(
                (devig_pair(d_mine, d_opp), d_mine, mine.get("odds"), book)
            )

    for line, quotes in by_line.items():
        fairs = sorted(q[0] for q in quotes)
        n = len(fairs)
        median = fairs[n // 2] if n % 2 else (fairs[n // 2 - 1] + fairs[n // 2]) / 2
        _, _, best_odds, best_book = max(quotes, key=lambda q: q[1])
        yield {
            "line": line,
            "fair_prob": median,
            "best_odds": best_odds,
            "best_book": best_book,
            "n_books": n,
        }


def over_probs(event: dict, odd_id: str) -> dict[float, float]:
    """No-vig probability of the over at every available line of an over/under market.

    Combines SGO's fairOdds (at fairOverUnder), the consensus book main line
    de-vigged against its opposing side, and de-vigged alt lines (needs the event
    fetched with include_alt_lines=True). Returns {line: probability 0-1}.
    """
    odds = event.get("odds") or {}
    odd = odds.get(odd_id)
    if not odd or not odd.get("bookOddsAvailable"):
        return {}
    out: dict[float, float] = {}
    try:
        fair = american_to_decimal(odd.get("fairOdds"))
        if fair:
            out[float(odd["fairOverUnder"])] = 1 / fair
    except (KeyError, TypeError, ValueError):
        pass
    # Note: fairOverUnder can differ from bookOverUnder, so de-vig the book main
    # line separately rather than attaching fairOdds to it.
    opp = odds.get(odd.get("opposingOddID") or "", {})
    try:
        line = float(odd["bookOverUnder"])
        mine = american_to_decimal(odd.get("bookOdds"))
        theirs = american_to_decimal(opp.get("bookOdds"))
        if line not in out and mine and theirs and opp.get("bookOverUnder") == odd["bookOverUnder"]:
            out[line] = devig_pair(mine, theirs)
    except (KeyError, TypeError, ValueError):
        pass
    for alt in iter_alt_lines(event, odd):
        out[alt["line"]] = alt["fair_prob"]
    return out


def line_fair_probs(event: dict, odd: dict) -> dict[float | None, tuple[float, int]]:
    """No-vig probability of one side of a market, keyed by line.

    Returns {line: (probability 0-1, n_books)}. Moneyline-style markets (no
    line) use key None with SGO's fairOdds. For over/under and spread markets
    the result combines SGO's fairOdds at its fair line, the consensus main line
    de-vigged against the opposing side, and every alt line de-vigged per book
    (median across books; needs include_alt_lines=True). Spread lines are this
    side's handicap (e.g. -0.5 for the home side giving half a goal).
    """
    odds = event.get("odds") or {}
    n_main = len(odd.get("byBookmaker") or {})
    bet = odd.get("betTypeID")
    out: dict[float | None, tuple[float, int]] = {}
    fair = american_to_decimal(odd.get("fairOdds")) if odd.get("fairOddsAvailable", True) else None
    if bet not in ("ou", "sp"):
        if fair:
            out[None] = (1 / fair, n_main)
        return out
    fair_line = odd.get("fairOverUnder") if bet == "ou" else odd.get("fairSpread")
    book_line = odd.get("bookOverUnder") if bet == "ou" else odd.get("bookSpread")
    try:
        if fair and fair_line not in (None, ""):
            out[float(fair_line)] = (1 / fair, n_main)
    except (TypeError, ValueError):
        pass
    opp = odds.get(odd.get("opposingOddID") or "", {})
    opp_line = opp.get("bookOverUnder") if bet == "ou" else opp.get("bookSpread")
    try:
        line = float(book_line)
        mine = american_to_decimal(odd.get("bookOdds"))
        theirs = american_to_decimal(opp.get("bookOdds"))
        same = float(opp_line) == (line if bet == "ou" else -line)
        if line not in out and mine and theirs and same:
            out[line] = (devig_pair(mine, theirs), n_main)
    except (TypeError, ValueError):
        pass
    for alt in iter_alt_lines(event, odd):
        out.setdefault(alt["line"], (alt["fair_prob"], alt["n_books"]))
    return out
