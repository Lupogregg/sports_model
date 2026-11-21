"""Client for ParlayAPI (parlay-api.com/v1), an Odds-API-style aggregator.

Key: PARLAY_API_KEY in .env (free tier: 1,000 credits/month, 48 h history).
Used as an extra odds source for football: one /odds call returns every upcoming
fixture of a league for up to 10 books (bet365, Unibet, Pinnacle (delayed feed),
Superbet, BetOnline, US books), costing len(markets) credits. Quotes are converted
to the API-Sports bookmaker shape so daily_picks.consensus / acca.consensus use
them unchanged (see augment()).

Free endpoints (no credits): /sports, /bookmakers, /sports/{key}/events,
/meta/credit-costs. Every paid response carries x-requests-remaining / -last.
"""

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_URL = "https://parlay-api.com/v1"
TIMEOUT = 30
MONTHLY_CREDITS = 1000   # free tier
RESERVE = 50             # never spend the last credits of the month
MARKETS = ("h2h", "totals")
# bookmakers= with <=10 books costs one region-equivalent. pinnacle_delayed is
# Pinnacle's public feed ~15 min late; fine for pre-match fair prices.
# pinnacle_delayed must be requested alone (400 DELAYED_FEED_MUST_BE_ALONE), so it
# would cost a second call per league; it is not in this list.
# polymarket is fetched for logging/grading only, never put into the consensus
# (see EXCLUDE). Live "pinnacle" returned nothing (16 Nov 2026), so it is not listed.
BOOKS = ("polymarket", "bet365", "unibet", "betonline", "superbet",
         "tenbet", "draftkings", "fanduel", "betmgm", "caesars")
EXCLUDE = {"polymarket"}   # books kept out of to_aps_bookmakers (unproven signal)
TITLES = {"pinnacle": "Pinnacle", "pinnacle_delayed": "Pinnacle", "bet365": "Bet365",
          "unibet": "Unibet", "betonline": "BetOnline", "superbet": "Superbet", "tenbet": "10Bet",
          "draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM"}
MAX_QUOTE_AGE_H = 6      # ignore a book's quotes older than this

# api_sports_client league key -> ParlayAPI sport key
SPORT_KEYS = {
    "EPL": "soccer_epl", "CHAMPIONSHIP": "soccer_england_championship",
    "FA_CUP": "soccer_england_fa_cup", "LIGUE_1": "soccer_france_ligue_one",
    "SERIE_A": "soccer_italy_serie_a", "SERIE_B": "soccer_italy_serie_b",
    "LA_LIGA": "soccer_spain_la_liga", "LA_LIGA_2": "soccer_spain_segunda_division",
    "SCOTTISH_PREMIERSHIP": "soccer_scotland_premiership",
    "BUNDESLIGA": "soccer_germany_bundesliga", "BUNDESLIGA_2": "soccer_germany_bundesliga2",
    "AUSTRIA_BUNDESLIGA": "soccer_austria_bundesliga", "EREDIVISIE": "soccer_netherlands_eredivisie",
    "PRIMEIRA_LIGA": "soccer_portugal_primeira_liga", "MLS": "soccer_usa_mls",
    "UEFA_CHAMPIONS_LEAGUE": "soccer_uefa_champs_league",
    # ParlayAPI-only leagues (no API-Sports key), used by alt_markets.py
    "BELGIUM_PRO_LEAGUE": "soccer_belgium_first_div", "TURKEY_SUPER_LIG": "soccer_turkey_super_league",
    "BRAZIL_SERIE_A": "soccer_brazil_campeonato", "ARGENTINA_PRIMERA": "soccer_argentina_primera_division",
}

# API-Sports bet ids used by daily_picks.book_quotes
BET_MATCH_WINNER, BET_GOALS_OU = 1, 5

last_usage: dict[str, str] = {}


class ParlayAPIError(RuntimeError):
    pass


def enabled() -> bool:
    return bool((os.getenv("PARLAY_API_KEY") or "").strip())


def _headers() -> dict:
    key = (os.getenv("PARLAY_API_KEY") or "").strip()
    if not key:
        raise ParlayAPIError("PARLAY_API_KEY is not set. Add it to .env.")
    return {"X-API-Key": key, "User-Agent": "sports-model-client"}


def _get(path: str, retries: int = 3, **params):
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}/{path.lstrip('/')}", headers=_headers(),
                                params=params, timeout=TIMEOUT)
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise ParlayAPIError(f"ParlayAPI request failed after {retries} tries: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if resp.status_code in (429, 503) and attempt < retries - 1:
            time.sleep(5 * (attempt + 1))
            continue
        break
    for h in ("x-requests-used", "x-requests-remaining", "x-requests-last",
              "x-markets-served", "x-markets-unservable"):
        if h in resp.headers:
            last_usage[h] = resp.headers[h]
    if "x-requests-remaining" in resp.headers:
        _save_usage()
    if resp.status_code != 200:
        raise ParlayAPIError(f"ParlayAPI error {resp.status_code}: {resp.text[:300]}")
    return resp.json()


# --- credit budget -----------------------------------------------------------------

def _save_usage() -> None:
    import json

    import db
    con = db.connect()
    con.execute("INSERT OR REPLACE INTO api_cache VALUES (?,?,?)",
                ("pa:usage", db.now(), json.dumps(last_usage)))
    con.commit()


def _stored_usage() -> dict:
    import json

    import db
    row = db.connect().execute("SELECT fetched_at, body FROM api_cache WHERE key='pa:usage'").fetchone()
    if not row:
        return {}
    body = json.loads(row["body"])
    body["_at"] = row["fetched_at"]
    return body


def remaining() -> int | None:
    """Credits left this month per the latest response header (None if never called)."""
    u = last_usage or _stored_usage()
    try:
        return int(float(u["x-requests-remaining"]))
    except (KeyError, TypeError, ValueError):
        return None


def _spent_today() -> int:
    import db
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    row = db.connect().execute("SELECT body FROM api_cache WHERE key=?", (f"pa:spent:{day}",)).fetchone()
    return int(row["body"]) if row else 0


def _add_spent(n: int) -> None:
    import db
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    con = db.connect()
    con.execute("INSERT OR REPLACE INTO api_cache VALUES (?,?,?)",
                (f"pa:spent:{day}", db.now(), str(_spent_today() + n)))
    con.commit()


def daily_allowance(now: datetime | None = None) -> int:
    """Credits we may spend today: what is left (minus RESERVE) spread over the rest of the month."""
    now = now or datetime.now(timezone.utc)
    left = remaining()
    left = MONTHLY_CREDITS if left is None else left
    nxt = (now.replace(day=1) + timedelta(days=32)).replace(day=1)
    days_left = max(1, (nxt.date() - now.date()).days)
    return max(0, (left - RESERVE) // days_left)


def can_spend(cost: int) -> bool:
    return enabled() and _spent_today() + cost <= daily_allowance()


def usage_summary() -> str:
    left = remaining()
    if left is None:
        return "ParlayAPI: no paid call made yet" + ("" if enabled() else " (PARLAY_API_KEY not set)")
    return (f"ParlayAPI: {left} credits left this month; {_spent_today()} spent today "
            f"(allowance {daily_allowance()}/day)")


# --- data ------------------------------------------------------------------------

def get_sports() -> list[dict]:
    return _get("sports")


def get_events(sport_key: str) -> list[dict]:
    """Upcoming events of a sport (free)."""
    return _get(f"sports/{sport_key}/events")


def get_league_odds(league: str, max_age_hours: float = 6.0, markets=MARKETS) -> list[dict] | None:
    """All upcoming events of a league with odds from BOOKS (decimal), cached.

    Returns None when disabled, the league has no ParlayAPI key, or today's credit
    allowance would be exceeded (and nothing is cached).
    """
    import api_sports_client as aps

    sport = SPORT_KEYS.get(league.upper())
    if not sport or not enabled():
        return None
    cost = len(markets)
    key = f"pa:odds:{sport}:{','.join(markets)}:{','.join(BOOKS)}"

    def fetch():
        if not can_spend(cost):
            raise _OverBudget
        body = _get(f"sports/{sport}/odds", markets=",".join(markets), bookmakers=",".join(BOOKS),
                    oddsFormat="decimal", dateFormat="iso")
        try:
            _add_spent(int(last_usage.get("x-requests-last", cost)))
        except ValueError:
            _add_spent(cost)
        return body

    try:
        body, _ = aps._cached(key, max_age_hours, fetch)
    except _OverBudget:
        import db
        row = db.connect().execute("SELECT body FROM api_cache WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        import json
        body = json.loads(row["body"])  # stale but better than nothing; kickoff filter applies later
    return body if isinstance(body, list) else None


class _OverBudget(Exception):
    pass


# --- conversion to API-Sports shape ------------------------------------------------

def _fresh(bk: dict, now: datetime) -> bool:
    ts = bk.get("last_update")
    if not ts:
        return True
    try:
        t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return True
    return now - t <= timedelta(hours=MAX_QUOTE_AGE_H)


def to_aps_bookmakers(event: dict, now: datetime | None = None) -> list[dict]:
    """ParlayAPI event -> API-Sports style [{"name", "bets": [{"id", "values": [{"value", "odd"}]}]}].

    1X2 (h2h with a Draw outcome, or h2h_3_way) -> bet 1 Home/Draw/Away; totals -> bet 5
    'Over 2.5' / 'Under 2.5'. Two-way h2h without a draw is skipped (not a soccer 1X2).
    Pinnacle's live and delayed feeds are collapsed to one book (live preferred).
    """
    now = now or datetime.now(timezone.utc)
    home, away = event.get("home_team"), event.get("away_team")
    books: dict[str, dict] = {}
    for bk in event.get("bookmakers") or []:
        if not _fresh(bk, now):
            continue
        key = bk.get("key", "")
        if key in EXCLUDE:
            continue
        name = TITLES.get(key) or bk.get("title") or key
        if name in books and key == "pinnacle_delayed":
            continue
        bets = []
        for m in bk.get("markets") or []:
            outs = m.get("outcomes") or []
            if m.get("key") in ("h2h", "h2h_3_way"):
                vals = {}
                for o in outs:
                    n = o.get("name")
                    side = "Home" if n == home else "Away" if n == away else "Draw" if str(n).lower() in ("draw", "tie") else None
                    if side and o.get("price"):
                        vals[side] = o["price"]
                if len(vals) == 3:
                    bets.append({"id": BET_MATCH_WINNER,
                                 "values": [{"value": k, "odd": str(v)} for k, v in vals.items()]})
            elif m.get("key") == "totals":
                values = [{"value": f"{o['name']} {float(o['point']):g}", "odd": str(o["price"])}
                          for o in outs if o.get("name") in ("Over", "Under")
                          and o.get("point") is not None and o.get("price")]
                if values:
                    bets.append({"id": BET_GOALS_OU, "values": values})
        if bets:
            books[name] = {"id": f"pa:{key}", "name": name, "bets": bets, "source": "parlayapi"}
    return list(books.values())


def find_event(events: list[dict], home: str, away: str, kickoff: str,
               max_hours: float = 3.0, min_score: float = 0.6) -> dict | None:
    """Best ParlayAPI event for a fixture: kickoff within max_hours, then team-name fit."""
    import football_client as fb

    ko = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
    best, best_score = None, 0.0
    for e in events:
        try:
            t = datetime.fromisoformat(str(e.get("commence_time")).replace("Z", "+00:00"))
        except ValueError:
            continue
        if abs((t - ko).total_seconds()) > max_hours * 3600:
            continue
        score = min(fb._name_score(home, {"long": e.get("home_team")}),
                    fb._name_score(away, {"long": e.get("away_team")}))
        if score > best_score:
            best, best_score = e, score
    return best if best_score >= min_score else None


def _norm_book(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def merge(entry: dict | None, extra: list[dict]) -> dict | None:
    """Add ParlayAPI books to an API-Sports odds entry, skipping books it already has."""
    if not extra:
        return entry
    entry = dict(entry or {})
    have = {_norm_book(b.get("name", "")) for b in entry.get("bookmakers") or []}
    added = [b for b in extra if _norm_book(b["name"]) not in have]
    entry["bookmakers"] = list(entry.get("bookmakers") or []) + added
    return entry


def augment(entry: dict | None, league: str, home: str, away: str, kickoff: str) -> tuple[dict | None, int]:
    """API-Sports odds entry (or None) plus matching ParlayAPI books. Returns (entry, books added).

    Silently returns the entry unchanged if ParlayAPI is disabled, over budget or errors.
    """
    try:
        events = get_league_odds(league)
    except ParlayAPIError:
        return entry, 0
    if not events:
        return entry, 0
    ev = find_event(events, home, away, kickoff)
    if not ev:
        return entry, 0
    before = len((entry or {}).get("bookmakers") or [])
    merged = merge(entry, to_aps_bookmakers(ev))
    return merged, len((merged or {}).get("bookmakers") or []) - before


def polymarket_probs(event: dict) -> dict[str, float] | None:
    """Polymarket's no-vig 1X2 for a ParlayAPI event (power de-vig), or None."""
    import sgo_client as sgo

    home, away = event.get("home_team"), event.get("away_team")
    for bk in event.get("bookmakers") or []:
        if bk.get("key") != "polymarket":
            continue
        for m in bk.get("markets") or []:
            if m.get("key") not in ("h2h", "h2h_3_way"):
                continue
            vals = {}
            for o in m.get("outcomes") or []:
                n = o.get("name")
                k = "home_win" if n == home else "away_win" if n == away else \
                    "draw" if str(n).lower() in ("draw", "tie") else None
                if k and o.get("price") and float(o["price"]) > 1:
                    vals[k] = float(o["price"])
            if len(vals) == 3:
                keys = ["home_win", "draw", "away_win"]
                return dict(zip(keys, sgo.devig_multi([vals[k] for k in keys])))
    return None


def log_polymarket(con, match_key: str, league: str, home: str, away: str, kickoff: str,
                   entry: dict | None, min_books: int = 3) -> int:
    """Record Polymarket's 1X2 (source 'polymarket') next to the bookmaker median no-vig
    (source 'bk_consensus', Polymarket excluded) for one fixture. Returns rows written.

    Uses only cached league odds (no credits). The gap is not used for picks until
    tracker.report shows it predicts outcomes.
    """
    import daily_picks as dp
    import db

    try:
        events = get_league_odds(league)
    except ParlayAPIError:
        return 0
    ev = find_event(events or [], home, away, kickoff)
    poly = polymarket_probs(ev) if ev else None
    if not poly or not entry:
        return 0
    cons = dp.consensus(entry, min_books)
    if not all((k, None) in cons for k in poly):
        return 0
    ko = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    for k, p in poly.items():
        c = cons[(k, None)]
        db.upsert_prediction(con, source="polymarket", match_key=match_key, market=k, prob=p,
                             league=league, kickoff=ko, home=home, away=away)
        db.upsert_prediction(con, source="bk_consensus", match_key=match_key, market=k, prob=c["fair"],
                             league=league, kickoff=ko, home=home, away=away, note=f"{c['n_books']} books")
        n += 2
    return n


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "odds":
        lg = sys.argv[2] if len(sys.argv) > 2 else "EPL"
        evs = get_league_odds(lg) or []
        for e in evs[:20]:
            names = [b["name"] for b in to_aps_bookmakers(e)]
            print(f"{e.get('commence_time', '')[:16]}  {e.get('home_team')} v {e.get('away_team')}: {', '.join(names)}")
        print(f"{len(evs)} events")
    print(usage_summary())
