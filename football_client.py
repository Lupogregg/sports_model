"""Client for APIfootball.com v3 (apiv3.apifootball.com): fixtures, injuries, lineups.

Used for independent team news to set against SGO's market prices. Responses
are reduced to small dicts here so MCP tools can return compact tables.

Key: API_FOOTBALL_KEY in .env (an apifootball.com key, 64 hex chars). Note this
is NOT api-football.com / api-sports.io, a different service.

Data notes (verified against live responses, Nov 2026):
- Injuries come only from get_teams `player_injured` ("Yes"/"No"): a current
  flag with no reason, return date or doubtful status. The per-event
  `missing_players` field was empty for every UCL match checked.
- Starting lineups/formations are embedded in get_events once announced.
- Errors come back as HTTP 200 with {"error": <code>, "message": ...};
  "no event found" is also reported this way.
"""

import difflib
import os
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_URL = "https://apiv3.apifootball.com/"
TIMEOUT = 60

# League key -> APIfootball.com league_id. The first two are also SGO leagueIDs
# on the current plan; the rest are APIfootball-only (SGO returns 400 for them),
# so they get APIfootball predictions / Dixon-Coles but no market prices.
# IDs verified from get_events responses, Nov 2026.
LEAGUES = {
    "UEFA_CHAMPIONS_LEAGUE": 3,
    "MLS": 332,
    "EPL": 152,
    "CHAMPIONSHIP": 153,
    "FA_CUP": 146,
    "LIGUE_1": 168,
    "SERIE_A": 207,
    "LA_LIGA": 302,
    "SCOTTISH_PREMIERSHIP": 279,
    "BUNDESLIGA": 175,
    "AUSTRIA_BUNDESLIGA": 56,
}
SGO_LEAGUES = {"UEFA_CHAMPIONS_LEAGUE", "MLS"}


class FootballAPIError(RuntimeError):
    pass


def _get(action: str, retries: int = 3, **params) -> list:
    key = (os.getenv("API_FOOTBALL_KEY") or "").strip()
    if not key:
        raise FootballAPIError("API_FOOTBALL_KEY is not set. Add it to .env.")
    # Large responses (e.g. all leagues for several days) sometimes drop
    # mid-transfer; retry those with a short backoff.
    for attempt in range(retries):
        try:
            resp = requests.get(
                BASE_URL, params={"action": action, "APIkey": key, **params}, timeout=TIMEOUT
            )
            break
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise FootballAPIError(f"APIfootball request failed after {retries} tries: {e}")
            time.sleep(2 * (attempt + 1))
    if resp.status_code != 200:
        raise FootballAPIError(f"APIfootball error {resp.status_code}: {resp.text[:300]}")
    body = resp.json()
    if isinstance(body, dict):
        msg = str(body.get("message", ""))
        if any(t in msg.lower() for t in ("no event found", "no team found", "no probabilities found")):
            return []
        raise FootballAPIError(f"APIfootball error: {body.get('error')} {msg}")
    return body


def _league_id(league: str | int) -> int:
    """League key ('MLS') or a raw APIfootball league_id ('332' / 332)."""
    if str(league).isdigit():
        return int(league)
    if league.upper() not in LEAGUES:
        raise FootballAPIError(f"Unmapped league {league!r}. Known: {', '.join(LEAGUES)}")
    return LEAGUES[league.upper()]


def _month_chunks(start: str, end: str):
    """Split [start, end] (YYYY-MM-DD) into <=31-day windows: big ranges time out."""
    a, b = datetime.fromisoformat(start), datetime.fromisoformat(end)
    while a <= b:
        c = min(a + timedelta(days=30), b)
        yield a.strftime("%Y-%m-%d"), c.strftime("%Y-%m-%d")
        a = c + timedelta(days=1)


def get_events_range(start: str, end: str, league: str | int | None = None) -> list[dict]:
    """Raw get_events rows for a date range (any league if league is None)."""
    extra = {"league_id": _league_id(league)} if league is not None else {}
    out = []
    for a, b in _month_chunks(start, end):
        out.extend(_get("get_events", **{"from": a, "to": b}, timezone="UTC", **extra))
    return out


def get_predictions_range(start: str, end: str, league: str | int | None = None) -> list[dict]:
    """Raw get_predictions rows for a date range (any league if league is None)."""
    extra = {"league_id": _league_id(league)} if league is not None else {}
    out = []
    for a, b in _month_chunks(start, end):
        out.extend(_get("get_predictions", **{"from": a, "to": b}, timezone="UTC", **extra))
    return out


PRED_KEYS = {"home_win": "prob_HW", "draw": "prob_D", "away_win": "prob_AW",
             "match_over_1.5": "prob_O_1", "match_over_2.5": "prob_O",
             "match_over_3.5": "prob_O_3", "btts": "prob_bts"}


def parse_prediction(p: dict) -> dict[str, float] | None:
    """APIfootball prediction row -> {market: prob 0-1}, or None if it fails sanity checks.

    Rejects rows whose 1X2 doesn't sum to ~100%, whose over lines aren't
    decreasing, or with over 1.5 below 30% (placeholder rows such as 0/0 or
    4%/4% appear in lower leagues).
    """
    out = {}
    for k, src in PRED_KEYS.items():
        try:
            out[k] = float(p.get(src)) / 100
        except (TypeError, ValueError):
            return None
    if not 0.9 < out["home_win"] + out["draw"] + out["away_win"] < 1.1:
        return None
    if not out["match_over_1.5"] > out["match_over_2.5"] > out["match_over_3.5"]:
        return None
    if out["match_over_1.5"] < 0.3:
        return None
    return out


def final_score(e: dict) -> tuple[int, int] | None:
    """90-minute score of a finished get_events row, else None."""
    if e.get("match_status") != "Finished":
        return None
    hs, as_ = _ft(e, "home"), _ft(e, "away")
    return None if hs is None or as_ is None else (hs, as_)


def _lineup(side: dict) -> list[str]:
    return [p.get("lineup_player", "") for p in side.get("starting_lineups") or []]


def get_fixtures(league: str, date: str) -> list[dict]:
    """Fixtures for a league on a UTC date (YYYY-MM-DD), with lineups if announced."""
    out = []
    for e in _get("get_events", **{"from": date, "to": date},
                  league_id=_league_id(league), timezone="UTC"):
        lineup = e.get("lineup") or {}
        out.append({
            "id": e["match_id"],
            "kickoff": f"{e['match_date']}T{e['match_time']}:00+00:00",
            "status": e.get("match_status") or "NS",
            "home": e["match_hometeam_name"],
            "home_id": e["match_hometeam_id"],
            "away": e["match_awayteam_name"],
            "away_id": e["match_awayteam_id"],
            "home_xi": _lineup(lineup.get("home") or {}),
            "away_xi": _lineup(lineup.get("away") or {}),
            "home_formation": e.get("match_hometeam_system") or "",
            "away_formation": e.get("match_awayteam_system") or "",
        })
    return out


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def get_squad(team_id: str) -> list[dict]:
    """A team's players, most appearances first (one request).

    Dicts: player, position, apps, goals, injured (bool).
    """
    teams = _get("get_teams", team_id=team_id)
    players = teams[0].get("players", []) if teams else []
    out = [{
        "player": p.get("player_name", "?"),
        "position": p.get("player_type", ""),
        "apps": _int(p.get("player_match_played")),
        "goals": _int(p.get("player_goals")),
        "injured": p.get("player_injured") == "Yes",
    } for p in players]
    return sorted(out, key=lambda p: -p["apps"])


def get_injured(team_id: str) -> list[dict]:
    """Players flagged injured for a team, most-used first (one request)."""
    teams = _get("get_teams", team_id=team_id)
    players = teams[0].get("players", []) if teams else []
    out = [{
        "player": p.get("player_name", "?"),
        "position": p.get("player_type", ""),
        "apps": _int(p.get("player_match_played")),
        "goals": _int(p.get("player_goals")),
    } for p in players if p.get("player_injured") == "Yes"]
    return sorted(out, key=lambda p: -p["apps"])


def get_predictions(league: str, date: str) -> dict[str, dict]:
    """APIfootball's model probabilities (0-1) per match_id for a league on a date.

    Keys: home, draw, away, over_1_5, over_2_5, over_3_5, btts.
    """
    keys = {"home": "prob_HW", "draw": "prob_D", "away": "prob_AW", "over_1_5": "prob_O_1",
            "over_2_5": "prob_O", "over_3_5": "prob_O_3", "btts": "prob_bts"}
    out = {}
    for p in _get("get_predictions", **{"from": date, "to": date},
                  league_id=_league_id(league), timezone="UTC"):
        row = {}
        for k, src in keys.items():
            try:
                row[k] = float(p.get(src)) / 100
            except (TypeError, ValueError):
                row[k] = None
        out[p["match_id"]] = row
    return out


def _ft(e: dict, side: str) -> int | None:
    v = e.get(f"match_{side}team_ft_score") or e.get(f"match_{side}team_score")
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def get_recent_results(team_id: str, before: str, n: int = 10,
                       lookback_days: int = 150) -> list[dict]:
    """A team's last n finished matches (all competitions) before a date, newest first.

    Scores are full-time (90 min) where APIfootball gives them. One request.
    Returns dicts: date, opponent, home (bool), gf, ga.
    """
    end = datetime.fromisoformat(before) - timedelta(days=1)
    start = end - timedelta(days=lookback_days)
    rows = []
    for e in _get("get_events", **{"from": start.strftime("%Y-%m-%d"),
                                    "to": end.strftime("%Y-%m-%d")},
                  team_id=team_id, timezone="UTC"):
        if e.get("match_status") != "Finished":
            continue
        hs, as_ = _ft(e, "home"), _ft(e, "away")
        if hs is None or as_ is None:
            continue
        home = str(e.get("match_hometeam_id")) == str(team_id)
        rows.append({
            "date": e.get("match_date", ""),
            "opponent": e["match_awayteam_name"] if home else e["match_hometeam_name"],
            "home": home,
            "gf": hs if home else as_,
            "ga": as_ if home else hs,
        })
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:n]


# --- matching fixtures to SGO events --------------------------------------

_NOISE = {"fc", "cf", "sc", "ac", "afc", "kv", "sk", "fk", "cd", "ss", "as", "club", "de", "the"}


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace("/", " ").replace("-", " ").replace(".", " ")
    return " ".join(w for w in s.split() if w not in _NOISE)


def _name_score(a: str, sgo_names: dict) -> float:
    na = _norm(a)
    best = 0.0
    for n in (sgo_names.get("long"), sgo_names.get("medium")):
        if not n:
            continue
        nb = _norm(n)
        score = difflib.SequenceMatcher(None, na, nb).ratio()
        if na and nb and (na in nb or nb in na):  # "inter" vs "inter milan"
            score = max(score, 0.9)
        best = max(best, score)
    return best


def match_sgo_event(fixture: dict, sgo_events: list[dict], max_hours: float = 3.0,
                    min_score: float = 0.6) -> tuple[dict | None, float]:
    """Find the SGO event for a fixture: kickoff within max_hours, then best team-name fit.

    Returns (event, score) where score is the weaker of the two team-name scores,
    or (None, 0.0) if nothing clears min_score.
    """
    ko = datetime.fromisoformat(fixture["kickoff"].replace("Z", "+00:00"))
    best, best_score = None, 0.0
    for e in sgo_events:
        starts = e.get("status", {}).get("startsAt")
        if not starts:
            continue
        if abs((datetime.fromisoformat(starts.replace("Z", "+00:00")) - ko).total_seconds()) > max_hours * 3600:
            continue
        teams = e.get("teams", {})
        score = min(
            _name_score(fixture["home"], teams.get("home", {}).get("names", {})),
            _name_score(fixture["away"], teams.get("away", {}).get("names", {})),
        )
        if score > best_score:
            best, best_score = e, score
    return (best, best_score) if best_score >= min_score else (None, 0.0)
