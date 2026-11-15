"""Client for API-Football v3 by API-Sports (v3.football.api-sports.io).

NOT the same service as apifootball.com (football_client.py): different key,
team/league IDs and endpoints. Key: API_SPORTS_KEY in .env.

Responses look like {"get", "parameters", "errors", "results", "paging",
"response"}. Errors arrive with HTTP 200 and a non-empty "errors" (list or
dict). The /status endpoint does not count toward the daily quota.
"""

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_URL = "https://v3.football.api-sports.io"
TIMEOUT = 30

# Rate-limit headers from the most recent request (daily and per-minute).
last_limits: dict[str, str] = {}
limits_by_base: dict[str, dict[str, str]] = {}  # per sport API (separate quotas)


class APISportsError(RuntimeError):
    pass


def _headers() -> dict:
    key = (os.getenv("API_SPORTS_KEY") or "").strip()
    if not key:
        raise APISportsError("API_SPORTS_KEY is not set. Add it to .env.")
    return {"x-apisports-key": key}


PER_MINUTE = 10          # free plan; the X-RateLimit-Limit header confirms it
_recent: dict[str, list[float]] = {}  # per host: timestamps of requests in the last minute


def _pace(base: str = BASE_URL) -> None:
    """Sleep as needed to stay under PER_MINUTE requests to one host in any 60-second window.

    Each sport API has its own per-minute limit, so hosts are paced separately.
    """
    recent = _recent.setdefault(base, [])
    now = time.monotonic()
    recent[:] = [t for t in recent if now - t < 60]
    if len(recent) >= PER_MINUTE - 1:  # keep one spare for /status or other callers
        time.sleep(60 - (now - recent[0]) + 0.5)
    recent.append(time.monotonic())


def _get(path: str, retries: int = 3, base: str = BASE_URL, **params) -> dict:
    _pace(base)
    for attempt in range(retries):
        try:
            resp = requests.get(f"{base}/{path.lstrip('/')}", headers=_headers(),
                                params=params, timeout=TIMEOUT)
            break
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise APISportsError(f"API-Sports request failed after {retries} tries: {e}")
            time.sleep(2 * (attempt + 1))
    for h in ("x-ratelimit-requests-limit", "x-ratelimit-requests-remaining",
              "X-RateLimit-Limit", "X-RateLimit-Remaining"):
        if h in resp.headers:
            last_limits[h] = resp.headers[h]
            limits_by_base.setdefault(base, {})[h.lower()] = resp.headers[h]
    if resp.status_code == 429 and retries > 0 and "minute" in resp.text:
        time.sleep(61)
        return _get(path, retries - 1, base, **params)
    if resp.status_code != 200:
        raise APISportsError(f"API-Sports error {resp.status_code}: {resp.text[:300]}")
    body = resp.json()
    errors = body.get("errors")
    if errors and isinstance(errors, dict) and "rateLimit" in errors and retries > 0:
        time.sleep(61)
        return _get(path, retries - 1, base, **params)
    if errors:
        raise APISportsError(f"API-Sports error: {errors}")
    return body


def get_all(path: str, max_pages: int = 20, **params) -> list:
    """All pages of an endpoint's "response" list (only some endpoints page)."""
    out, page = [], 1
    while page <= max_pages:
        body = _get(path, **({**params, "page": page} if page > 1 else params))
        out.extend(body.get("response") or [])
        paging = body.get("paging") or {}
        if paging.get("current", 1) >= paging.get("total", 1):
            break
        page += 1
    return out


def status() -> dict:
    """Account, plan and today's request usage. Free: does not use quota."""
    return _get("status").get("response") or {}


def status_summary() -> str:
    s = status()
    sub = s.get("subscription") or {}
    req = s.get("requests") or {}
    lines = [
        f"Plan: {sub.get('plan', '?')} (active: {sub.get('active', '?')}, ends {sub.get('end', '?')})",
        f"Requests today: {req.get('current', '?')} of {req.get('limit_day', '?')}",
    ]
    if "X-RateLimit-Limit" in last_limits:
        lines.append(f"Per-minute limit: {last_limits['X-RateLimit-Limit']}")
    return "\n".join(lines)



# --- leagues, cached fixtures and odds ------------------------------------------

# League key -> API-Sports league id (verified from /fixtures, Nov 2026). Keys
# match football_client.LEAGUES where both services cover a league, so the
# Dixon-Coles cross-check can find the same league on apifootball.com.
LEAGUES = {
    "EPL": 39, "CHAMPIONSHIP": 40, "FA_CUP": 45, "LIGUE_1": 61, "SERIE_A": 135,
    "LA_LIGA": 140, "SCOTTISH_PREMIERSHIP": 179, "BUNDESLIGA": 78, "BUNDESLIGA_2": 79,
    "AUSTRIA_BUNDESLIGA": 218, "EREDIVISIE": 88, "PRIMEIRA_LIGA": 94, "MLS": 253,
    "UEFA_CHAMPIONS_LEAGUE": 2, "SERIE_B": 136, "LA_LIGA_2": 141,
}
DEFAULT_LEAGUES = ["EPL", "CHAMPIONSHIP", "FA_CUP", "LIGUE_1", "SERIE_A", "LA_LIGA",
                   "SCOTTISH_PREMIERSHIP", "BUNDESLIGA", "AUSTRIA_BUNDESLIGA", "MLS",
                   "UEFA_CHAMPIONS_LEAGUE", "EREDIVISIE", "PRIMEIRA_LIGA"]


def _cached(key: str, max_age_hours: float, fetch):
    """Return a cached JSON body if younger than max_age_hours, else fetch and store it."""
    import json
    from datetime import datetime, timezone

    import db
    con = db.connect()
    row = con.execute("SELECT fetched_at, body FROM api_cache WHERE key=?", (key,)).fetchone()
    now = datetime.now(timezone.utc)
    if row:
        age = (now - datetime.fromisoformat(row["fetched_at"].replace("Z", "+00:00"))).total_seconds() / 3600
        if age <= max_age_hours:
            return json.loads(row["body"]), True
    body = fetch()
    con.execute("INSERT OR REPLACE INTO api_cache VALUES (?,?,?)", (key, db.now(), json.dumps(body)))
    con.commit()
    return body, False


def get_fixtures_by_date(date: str, max_age_hours: float = 1.0) -> tuple[list[dict], bool]:
    """All fixtures on a UTC date (one request, cached). Returns (fixtures, from_cache).

    Free plan: only dates from yesterday to tomorrow (else APISportsError "Free plans do
    not have access to this date"); use get_fixture(id) for older games.
    """
    body, hit = _cached(f"aps:fixtures:{date}", max_age_hours,
                        lambda: _get("fixtures", date=date, timezone="UTC"))
    return body.get("response") or [], hit


def get_fixture(fixture_id: int, max_age_hours: float = 0.25) -> dict | None:
    """One fixture by id (one request, cached). Works on the free plan for dates outside
    the yesterday-to-tomorrow window that `fixtures?date=` is limited to; `ids=` batching
    is not allowed on the free plan."""
    body, _ = _cached(f"aps:fixture:{fixture_id}", max_age_hours, lambda: _get("fixtures", id=fixture_id))
    resp = body.get("response") or []
    return resp[0] if resp else None


def get_fixture_odds(fixture_id: int, max_age_hours: float = 3.0) -> tuple[dict | None, bool]:
    """Pre-match odds for one fixture, all bookmakers (one request, cached).

    API-Sports refreshes pre-match odds about every 4 hours, so a 3-hour cache
    loses little. Returns (odds entry or None, from_cache).
    """
    body, hit = _cached(f"aps:odds:{fixture_id}", max_age_hours,
                        lambda: _get("odds", fixture=fixture_id))
    resp = body.get("response") or []
    return (resp[0] if resp else None), hit


def get_fixture_statistics(fixture_id: int) -> list[dict]:
    """Team match statistics for a finished fixture (one request; cached for good once
    non-empty). Each item: {"team": {"id", "name"}, "statistics": [{"type", "value"}]} with
    types such as "Corner Kicks", "Total Shots", "Shots on Goal". Works on the free plan
    (verified Nov 2026). An empty response (minor league / not yet published) is not
    cached, so a later run retries."""
    import db
    key = f"aps:stats:{fixture_id}"
    body, hit = _cached(key, 24 * 365, lambda: _get("fixtures/statistics", fixture=fixture_id))
    resp = body.get("response") or []
    if not resp and not hit:
        con = db.connect()
        con.execute("DELETE FROM api_cache WHERE key=?", (key,))
        con.commit()
    return resp


def remaining_today() -> str:
    lim = last_limits.get("x-ratelimit-requests-limit")
    rem = last_limits.get("x-ratelimit-requests-remaining")
    return f"API-Sports requests left today: {rem}/{lim}" if rem else ""



# --- other sports ---------------------------------------------------------------------
# Same key, same response shape, one host (and one 100/day free quota) per sport.
# Endpoints: /games?date= and /odds?game=. Verified on the free plan, Nov 2026.
SPORT_HOSTS = {
    "basketball": "https://v1.basketball.api-sports.io",
    "hockey": "https://v1.hockey.api-sports.io",
    "volleyball": "https://v1.volleyball.api-sports.io",
    "handball": "https://v1.handball.api-sports.io",
    "baseball": "https://v1.baseball.api-sports.io",
    "rugby": "https://v1.rugby.api-sports.io",
    "american-football": "https://v1.american-football.api-sports.io",
}


def get_games_by_date(sport: str, date: str, max_age_hours: float = 1.0) -> tuple[list[dict], bool]:
    """All games of a non-football sport on a UTC date (one request, cached)."""
    base = SPORT_HOSTS[sport]
    body, hit = _cached(f"aps:{sport}:games:{date}", max_age_hours,
                        lambda: _get("games", base=base, date=date, timezone="UTC"))
    return body.get("response") or [], hit


def get_game_odds(sport: str, game_id: int, max_age_hours: float = 3.0) -> tuple[dict | None, bool]:
    """Pre-match odds for one non-football game, all bookmakers (one request, cached)."""
    base = SPORT_HOSTS[sport]
    body, hit = _cached(f"aps:{sport}:odds:{game_id}", max_age_hours,
                        lambda: _get("odds", base=base, game=game_id))
    resp = body.get("response") or []
    return (resp[0] if resp else None), hit


def get_game(sport: str, game_id: int, max_age_hours: float = 0.25) -> dict | None:
    """One non-football game by id (one request, cached); for grading outside the date window."""
    base = SPORT_HOSTS[sport]
    body, _ = _cached(f"aps:{sport}:game:{game_id}", max_age_hours, lambda: _get("games", base=base, id=game_id))
    resp = body.get("response") or []
    return resp[0] if resp else None


def remaining_for(sport: str) -> str | None:
    """'rem/limit' requests left today for a sport's API, if a request was made this run."""
    h = limits_by_base.get(BASE_URL if sport == "football" else SPORT_HOSTS[sport], {})
    rem, lim = h.get("x-ratelimit-requests-remaining"), h.get("x-ratelimit-requests-limit")
    return f"{rem}/{lim}" if rem else None


if __name__ == "__main__":
    print(status_summary())
