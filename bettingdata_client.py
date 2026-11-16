"""Client for Betting Data API (api.bettingdataapi.com), an extra US-book odds source.

Key: BETTING_DATA_API_KEY in .env, sent as header x-api-key. Free tier (verified
16 Nov 2026 via /me/): 25 requests/day (resets midnight UTC), NBA / MLB / NFL,
h2h (moneyline) only, US books. One /odds/ call returns every upcoming game of a
league for all books and counts as one request. /me/ (usage) is free.

augment() converts its moneylines to the API-Sports "Home/Away" bet shape and
merges the books API-Sports does not already have into acca's basketball /
baseball / american-football odds (see acca.candidates). Cached 3 h in api_cache
(bd:odds:*); at most DAILY_CAP requests a day so a manual run is always possible.
No-op without a key.
"""

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_URL = "https://api.bettingdataapi.com"
TIMEOUT = 30
DAILY_LIMIT = 25          # free tier
DAILY_CAP = 20            # what scans may spend; the rest is kept for manual calls
MAX_AGE_H = 3.0           # cache life of a league's odds
MAX_QUOTE_AGE_H = 6       # ignore a book's quote older than this
MARKETS = ("h2h",)        # free tier: moneyline only

# (API-Sports sport, API-Sports league name) -> Betting Data API sport_key (free tier)
SPORT_KEYS = {
    ("basketball", "NBA"): "basketball_nba",
    ("baseball", "MLB"): "baseball_mlb",
    ("american-football", "NFL"): "americanfootball_nfl",
}
TITLES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM",
          "caesars": "Caesars", "williamhill_us": "Caesars", "betrivers": "BetRivers",
          "fanatics": "Fanatics", "bovada": "Bovada", "espnbet": "ESPN BET",
          "betonlineag": "BetOnline", "betonline": "BetOnline", "pinnacle": "Pinnacle",
          "circa": "Circa", "hardrockbet": "Hard Rock Bet"}

last_usage: dict[str, str] = {}


class BettingDataAPIError(RuntimeError):
    pass


class _OverBudget(Exception):
    pass


def enabled() -> bool:
    return bool((os.getenv("BETTING_DATA_API_KEY") or "").strip())


def _headers() -> dict:
    key = (os.getenv("BETTING_DATA_API_KEY") or "").strip()
    if not key:
        raise BettingDataAPIError("BETTING_DATA_API_KEY is not set. Add it to .env.")
    return {"x-api-key": key, "User-Agent": "sports-model-client"}


def _get(path: str, retries: int = 3, **params):
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}/{path.lstrip('/')}", headers=_headers(),
                                params=params, timeout=TIMEOUT)
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise BettingDataAPIError(f"Betting Data API request failed after {retries} tries: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if resp.status_code in (502, 503) and attempt < retries - 1:
            time.sleep(5 * (attempt + 1))
            continue
        break
    for h in ("X-RateLimit-Remaining", "X-RateLimit-Reset"):
        if h in resp.headers:
            last_usage[h] = resp.headers[h]
    if resp.status_code != 200:
        raise BettingDataAPIError(f"Betting Data API error {resp.status_code}: {resp.text[:300]}")
    body = resp.json()
    if isinstance(body, dict) and body.get("success") is False:
        raise BettingDataAPIError(f"Betting Data API error: {str(body)[:300]}")
    return body


# --- budget ------------------------------------------------------------------------

def _day_key() -> str:
    return "bd:spent:" + datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _spent_today() -> int:
    import db
    row = db.connect().execute("SELECT body FROM api_cache WHERE key=?", (_day_key(),)).fetchone()
    return int(row["body"]) if row else 0


def _add_spent(n: int = 1) -> None:
    import db
    con = db.connect()
    con.execute("INSERT OR REPLACE INTO api_cache VALUES (?,?,?)",
                (_day_key(), db.now(), str(_spent_today() + n)))
    con.commit()


def can_spend(n: int = 1) -> bool:
    return enabled() and _spent_today() + n <= DAILY_CAP


def me() -> dict:
    """Tier and today's usage (free call)."""
    return _get("me/").get("data") or {}


def usage_summary() -> str:
    if not enabled():
        return "Betting Data API: BETTING_DATA_API_KEY not set"
    try:
        d = me()
    except BettingDataAPIError as e:
        return f"Betting Data API: {e}"
    return (f"Betting Data API ({d.get('tier', '?')} tier): {d.get('requests_today', '?')} of "
            f"{d.get('daily_limit', '?')} used today; scans capped at {DAILY_CAP}")


# --- data --------------------------------------------------------------------------

def sport_key(sport: str, league: str) -> str | None:
    return SPORT_KEYS.get((sport, (league or "").strip()))


def get_league_odds(key: str, max_age_hours: float = MAX_AGE_H) -> list[dict] | None:
    """Upcoming events of a Betting Data API sport_key with every book's prices (decimal), cached.

    None when disabled, or over today's cap with nothing cached.
    """
    import api_sports_client as aps

    if not enabled():
        return None
    cache_key = f"bd:odds:{key}:{','.join(MARKETS)}"

    def fetch():
        if not can_spend(1):
            raise _OverBudget
        body = _get("odds/", sport_key=key, markets=",".join(MARKETS), oddsFormat="decimal")
        _add_spent(1)
        return body.get("data") if isinstance(body, dict) else body

    try:
        body, _ = aps._cached(cache_key, max_age_hours, fetch)
    except _OverBudget:
        import json

        import db
        row = db.connect().execute("SELECT body FROM api_cache WHERE key=?", (cache_key,)).fetchone()
        if not row:
            return None
        body = json.loads(row["body"])  # stale; kickoff matching still applies
    return body if isinstance(body, list) else None


# --- conversion to API-Sports shape -------------------------------------------------

def _ts(x) -> datetime | None:
    try:
        return datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    except ValueError:
        return None


def to_aps_bookmakers(event: dict, now: datetime | None = None) -> list[dict]:
    """Betting Data API event -> [{"name", "bets": [{"name": "Home/Away", "values": [...]}]}].

    Only two-way h2h with both teams priced; prices <= 1.0 (American leftovers) skipped.
    """
    now = now or datetime.now(timezone.utc)
    home, away = event.get("home_team"), event.get("away_team")
    books: dict[str, dict] = {}
    for bk in event.get("books") or []:
        if bk.get("market") != "h2h":
            continue
        t = _ts(bk.get("updated_at"))
        if t and now - t > timedelta(hours=MAX_QUOTE_AGE_H):
            continue
        vals = {}
        for o in bk.get("outcomes") or []:
            side = "Home" if o.get("name") == home else "Away" if o.get("name") == away else None
            try:
                price = float(o.get("price"))
            except (TypeError, ValueError):
                continue
            if side and price > 1.0:
                vals[side] = price
        if len(vals) != 2:
            continue
        key = str(bk.get("book") or "")
        name = TITLES.get(key) or key
        books[name] = {"id": f"bd:{key}", "name": name, "source": "bettingdataapi",
                       "bets": [{"name": "Home/Away",
                                 "values": [{"value": k, "odd": str(v)} for k, v in vals.items()]}]}
    return list(books.values())


def find_event(events: list[dict], home: str, away: str, kickoff: str,
               max_hours: float = 3.0, min_score: float = 0.6) -> dict | None:
    import football_client as fb

    ko = _ts(kickoff)
    best, best_score = None, 0.0
    for e in events:
        t = _ts(e.get("start_time"))
        if not t or not ko or abs((t - ko).total_seconds()) > max_hours * 3600:
            continue
        score = min(fb._name_score(home, {"long": e.get("home_team")}),
                    fb._name_score(away, {"long": e.get("away_team")}))
        if score > best_score:
            best, best_score = e, score
    return best if best_score >= min_score else None


def augment(entry: dict | None, sport: str, league: str, home: str, away: str,
            kickoff: str) -> tuple[dict | None, int]:
    """API-Sports odds entry (or None) plus matching Betting Data API books. (entry, books added).

    Returns the entry unchanged if the league is not covered, the key is missing,
    the cap is reached or the API errors.
    """
    import parlay_client as pa

    key = sport_key(sport, league)
    if not key:
        return entry, 0
    try:
        events = get_league_odds(key)
    except BettingDataAPIError:
        return entry, 0
    if not events:
        return entry, 0
    ev = find_event(events, home, away, kickoff)
    if not ev:
        return entry, 0
    before = len((entry or {}).get("bookmakers") or [])
    merged = pa.merge(entry, to_aps_bookmakers(ev))
    return merged, len((merged or {}).get("bookmakers") or []) - before


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if not args or args[0] == "usage":
        print(usage_summary())
    elif args[0] == "odds":
        k = args[1] if len(args) > 1 else "basketball_nba"
        evs = get_league_odds(k) or []
        print(f"{k}: {len(evs)} events")
        for e in evs[:15]:
            books = to_aps_bookmakers(e)
            print(f"  {e.get('start_time')}  {e.get('away_team')} @ {e.get('home_team')}: "
                  + ", ".join(f"{b['name']} {b['bets'][0]['values'][0]['odd']}/{b['bets'][0]['values'][1]['odd']}"
                              for b in books))
        print(usage_summary())
    else:
        print("usage: python bettingdata_client.py [usage | odds <sport_key>]")
