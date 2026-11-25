"""Per-match xG (FotMob, Understat fallback) and club Elo (ClubElo, own-Elo fallback).

Rows (one per team per finished match), also written as CSV:
    team, fixture_date, home_away, goals_scored, goals_conceded, xg_for, xg_against

Sources (checked 19 Nov 2026):
- FotMob: /api/data/leagues?id=<id>[&season=2025/2026] = all fixtures with scores
  (one request); /api/data/matchDetails?matchId=<id> = per-match xG (one request
  per match, ~380 KB; only the xG is kept). No key. Finished matches are cached for
  good in DB api_cache (`fm:match:<id>`), league lists for 3 h. Paced 1 req/s.
- Understat: down ("We will come back soon") on 19 Nov 2026; its getLeagueData
  JSON is tried only if FotMob fails, and that parser is untested against live data.
- Infogol: closed (redirects to sportinglife.com). eloratings.net: national teams
  only, so not used for clubs.
- ClubElo: api.clubelo.com/<YYYY-MM-DD> CSV (Rank, Club, Country, Level, Elo, From, To),
  returned 502 on 19 Nov 2026. Fallback: elo.Elo run over football-data.co.uk results
  for the last 4 seasons (that scale starts at 1500, ClubElo's is ~1400-2050; only
  the difference matters to match_json).

build_match() fills templates/match_template.json for a fixture, plus extra fields
match_json uses when present (venue-only xG, xG in the last-5 entries, league xG).

CLI:
  python xg_data.py csv EPL [--season=2025/2026] [--out=path.csv]
  python xg_data.py match EPL "Arsenal" "Chelsea" [--odds=2.10,3.40,3.80] [--out=m.json] [--analyse]
  python xg_data.py elo EPL
"""

import csv
import difflib
import io
import json
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

import db

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"}
FOTMOB = "https://www.fotmob.com/api/data"
FOTMOB_LEAGUES = {  # verified 19 Nov 2026
    "EPL": 47, "CHAMPIONSHIP": 48, "LA_LIGA": 87, "BUNDESLIGA": 54, "SERIE_A": 55,
    "LIGUE_1": 53, "EREDIVISIE": 57, "PRIMEIRA_LIGA": 61, "SCOTTISH_PREMIERSHIP": 64,
    "MLS": 130, "UCL": 42,
    # verified 25 Nov 2026 (results fallback for weekend_records.grade)
    "BELGIUM_PRO_LEAGUE": 40, "TURKEY_SUPER_LIG": 71, "ARGENTINA_PRIMERA": 112, "BRAZIL_SERIE_A": 268,
}
UNDERSTAT_LEAGUES = {"EPL": "EPL", "LA_LIGA": "La_liga", "BUNDESLIGA": "Bundesliga",
                     "SERIE_A": "Serie_A", "LIGUE_1": "Ligue_1"}
COLUMNS = ["team", "fixture_date", "home_away", "goals_scored", "goals_conceded", "xg_for", "xg_against"]
OUT_DIR = Path(__file__).resolve().parent / "data" / "xg"

_last_call = 0.0


class SourceUnavailable(RuntimeError):
    pass


# --- cache / http -------------------------------------------------------------

def _cache_get(key: str, max_age_hours: float | None):
    con = db.connect()
    row = con.execute("SELECT fetched_at, body FROM api_cache WHERE key=?", (key,)).fetchone()
    con.close()
    if not row:
        return None
    if max_age_hours is not None:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(row["fetched_at"].replace("Z", "+00:00"))
        if age.total_seconds() > max_age_hours * 3600:
            return None
    return json.loads(row["body"])


def _cache_put(key: str, body) -> None:
    con = db.connect()
    con.execute("INSERT OR REPLACE INTO api_cache VALUES (?,?,?)", (key, db.now(), json.dumps(body)))
    con.commit()
    con.close()


def _http(url: str, params: dict | None = None, headers: dict | None = None, pace: float = 1.0,
          retries: int = 3) -> requests.Response:
    global _last_call
    for attempt in range(retries):
        wait = pace - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            r = requests.get(url, params=params, headers={**UA, **(headers or {})}, timeout=40)
        except requests.RequestException as e:
            err = e
        else:
            if r.status_code == 200:
                return r
            err = RuntimeError(f"HTTP {r.status_code}")
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        time.sleep(3 * (attempt + 1))
    raise SourceUnavailable(f"{url}: {err}")


# --- team names ---------------------------------------------------------------

_NOISE = {"fc", "afc", "cf", "sc", "ac", "ssc", "as", "the", "and", "hotspur", "wanderers",
          "albion", "hove", "united", "utd", "de", "calcio", "1", "club"}
_ALIASES = {  # applied to the lower-cased, accent-free name before noise removal
    "manchester united": "man utd", "man united": "man utd", "manchester city": "man city",
    "nottingham forest": "forest", "nott m forest": "forest", "nottm forest": "forest",
    "wolverhampton": "wolves", "paris saint germain": "paris sg", "psg": "paris sg",
    "internazionale": "inter", "inter milan": "inter", "bayern munchen": "bayern",
    "bayern munich": "bayern", "atletico madrid": "atletico", "atl madrid": "atletico",
    "athletic bilbao": "bilbao", "ath bilbao": "bilbao", "sheffield weds": "sheffield wednesday",
    "borussia dortmund": "dortmund", "borussia monchengladbach": "gladbach", "m gladbach": "gladbach",
}


def norm_team(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    for ch in "/-.'&":
        s = s.replace(ch, " ")
    s = " ".join(s.split())
    for a, b in sorted(_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if s == a or s.startswith(a + " "):
            s = b + s[len(a):]
    if s == "man utd":
        return s
    return " ".join(w for w in s.split() if w not in _NOISE) or s


def match_team(name: str, candidates) -> tuple[str | None, float]:
    """Best candidate for a team name: (candidate, score 0-1)."""
    n = norm_team(name)
    best, best_s = None, 0.0
    for c in candidates:
        m = norm_team(c)
        s = 1.0 if n == m else difflib.SequenceMatcher(None, n, m).ratio()
        if s < 1 and n and m and (f" {n} " in f" {m} " or f" {m} " in f" {n} "):
            s = max(s, 0.9)
        if s > best_s:
            best, best_s = c, s
    return best, best_s


# --- FotMob -------------------------------------------------------------------

def _league_id(league: str) -> int:
    try:
        return FOTMOB_LEAGUES[league.upper()]
    except KeyError:
        raise ValueError(f"unknown league {league}; known: {', '.join(FOTMOB_LEAGUES)}") from None


def fotmob_fixtures(league: str, season: str | None = None, max_age_hours: float = 3) -> list[dict]:
    """All fixtures of a league season: id, kickoff (UTC ISO), home, away, finished, hg, ag."""
    lid = _league_id(league)
    key = f"fm:league:{lid}:{season or 'current'}"
    body = _cache_get(key, max_age_hours)
    if body is None:
        params = {"id": lid, **({"season": season} if season else {})}
        d = _http(f"{FOTMOB}/leagues", params).json()
        body = []
        for m in d.get("fixtures", {}).get("allMatches", []):
            st = m.get("status", {})
            hg = ag = None
            if st.get("finished") and not st.get("cancelled") and " - " in (st.get("scoreStr") or ""):
                hg, ag = (int(x) for x in st["scoreStr"].split(" - "))
            body.append({"id": str(m["id"]), "kickoff": st.get("utcTime"), "home": m["home"]["name"],
                         "away": m["away"]["name"], "finished": hg is not None, "hg": hg, "ag": ag})
        _cache_put(key, body)
    return body


def _find_xg(stats) -> tuple[float, float] | None:
    """First 'expected_goals' pair under content.stats.Periods.All."""
    stack = [stats]
    while stack:
        o = stack.pop(0)
        if isinstance(o, dict):
            if o.get("key") == "expected_goals" and isinstance(o.get("stats"), list) \
                    and len(o["stats"]) == 2 and all(v not in (None, "") for v in o["stats"]):
                try:
                    return float(o["stats"][0]), float(o["stats"][1])
                except (TypeError, ValueError):
                    pass
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    return None


def fotmob_match_xg(match_id: str) -> tuple[float, float] | None:
    key = f"fm:match:{match_id}"
    body = _cache_get(key, None)
    if body is None:
        d = _http(f"{FOTMOB}/matchDetails", {"matchId": match_id}).json()
        all_period = (d.get("content", {}).get("stats") or {}).get("Periods", {}).get("All")
        xg = _find_xg(all_period) if all_period else None
        body = {"xg": list(xg) if xg else None}
        _cache_put(key, body)
    return tuple(body["xg"]) if body.get("xg") else None


def _rows_from_matches(matches: list[dict]) -> list[dict]:
    rows = []
    for m in matches:
        date = (m["kickoff"] or "")[:10]
        for side, opp, gs, gc, xf, xa in (("home", "away", m["hg"], m["ag"], m.get("xg_h"), m.get("xg_a")),
                                          ("away", "home", m["ag"], m["hg"], m.get("xg_a"), m.get("xg_h"))):
            rows.append({"team": m[side], "opponent": m[opp], "fixture_date": date, "home_away": side,
                         "goals_scored": gs, "goals_conceded": gc, "xg_for": xf, "xg_against": xa})
    rows.sort(key=lambda r: (r["fixture_date"], r["team"]))
    return rows


def fotmob_rows(league: str, season: str | None = None, teams: list[str] | None = None,
                progress: bool = True) -> list[dict]:
    """Team-match rows; with teams=, only fetches xG for matches involving those teams."""
    fx = [m for m in fotmob_fixtures(league, season) if m["finished"]]
    if teams:
        names = {m["home"] for m in fx} | {m["away"] for m in fx}
        want = {match_team(t, names)[0] for t in teams}
        fx = [m for m in fx if m["home"] in want or m["away"] in want]
    for i, m in enumerate(fx, 1):
        xg = fotmob_match_xg(m["id"])
        m["xg_h"], m["xg_a"] = xg if xg else (None, None)
        if progress and i % 20 == 0:
            print(f"  FotMob xG {i}/{len(fx)}", file=sys.stderr)
    return _rows_from_matches(fx)


# --- Understat (fallback; untested while the site is down) --------------------

def understat_rows(league: str, season_start_year: int) -> list[dict]:
    code = UNDERSTAT_LEAGUES.get(league.upper())
    if not code:
        raise SourceUnavailable(f"Understat has no {league}")
    r = _http(f"https://understat.com/getLeagueData/{code}/{season_start_year}",
              headers={"X-Requested-With": "XMLHttpRequest",
                       "Referer": f"https://understat.com/league/{code}/{season_start_year}"}, retries=1)
    try:
        d = r.json()
    except ValueError:
        raise SourceUnavailable("Understat returned a non-JSON page (site down?)") from None
    matches = []
    for m in d.get("dates", []):
        if not m.get("isResult"):
            continue
        matches.append({"kickoff": m["datetime"].replace(" ", "T"), "home": m["h"]["title"],
                        "away": m["a"]["title"], "hg": int(m["goals"]["h"]), "ag": int(m["goals"]["a"]),
                        "xg_h": round(float(m["xG"]["h"]), 2), "xg_a": round(float(m["xG"]["a"]), 2)})
    return _rows_from_matches(matches)


def team_rows(league: str, season: str | None = None, teams: list[str] | None = None) -> tuple[list[dict], str]:
    """(rows, source). FotMob first, Understat if FotMob is unreachable."""
    try:
        return fotmob_rows(league, season, teams), "fotmob"
    except SourceUnavailable as e:
        print(f"  FotMob unavailable ({e}); trying Understat", file=sys.stderr)
    year = int(season[:4]) if season else (lambda n: n.year if n.month >= 7 else n.year - 1)(datetime.now())
    return understat_rows(league, year), "understat"


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


# --- Elo ----------------------------------------------------------------------

def clubelo_ratings(date: str | None = None) -> dict[str, float]:
    """ClubElo ratings on a date (default today), cached 12 h."""
    date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    key = f"ce:{date}"
    body = _cache_get(key, 12)
    if body is None:
        text = _http(f"http://api.clubelo.com/{date}", retries=2).text
        body = {r["Club"]: float(r["Elo"]) for r in csv.DictReader(io.StringIO(text)) if r.get("Elo")}
        if not body:
            raise SourceUnavailable("ClubElo returned no ratings")
        _cache_put(key, body)
    return body


def own_elo_ratings(league: str, seasons: int = 4) -> tuple[dict[str, float], dict]:
    """elo.Elo over the last `seasons` seasons of football-data.co.uk results, plus the
    ordered-logit 1X2 map fitted on those matches after the first season (burn-in)."""
    import football_data as fd
    from elo import Elo, OrderedLogit
    if league.upper() not in fd.DIVS:
        raise SourceUnavailable(f"football-data.co.uk has no {league}")
    cur = fd._current_season()
    first = fd.season_code(2000 + int(cur[:2]) - seasons + 1)
    rater, pairs = Elo(), []
    for m in fd.load(league, fd.season_years(first, cur)):
        d = rater.diff(m["home"], m["away"], m["season"])  # also seeds promoted sides
        if m["season"] != first:
            pairs.append((d, 2 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 0))
        rater.update(m["home"], m["away"], m["hg"], m["ag"])
    ol = OrderedLogit().fit(pairs)
    return dict(rater.ratings), {"c1": round(ol.c1, 4), "c2": round(ol.c2, 4), "b": round(ol.b, 4),
                                 "fitted_on": len(pairs)}


def elo_for(teams: list[str], league: str) -> tuple[dict[str, float | None], str, dict | None]:
    """Ratings for the named teams: ({team: elo}, source, fitted 1X2 map or None)."""
    for source, get in (("clubelo", lambda: (clubelo_ratings(), None)),
                        ("own_elo", lambda: own_elo_ratings(league))):
        try:
            ratings, model = get()
        except (SourceUnavailable, RuntimeError) as e:
            print(f"  {source} unavailable: {e}", file=sys.stderr)
            continue
        out = {}
        for t in teams:
            name, score = match_team(t, ratings)
            out[t] = ratings[name] if name and score >= 0.75 else None
        if all(v is not None for v in out.values()):
            return out, source, model
        print(f"  {source}: no rating for {[t for t, v in out.items() if v is None]}", file=sys.stderr)
    return {t: None for t in teams}, "", None


# --- template -----------------------------------------------------------------

def _avg(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def build_match(league: str, home: str, away: str, odds: list[float] | None = None,
                season: str | None = None, n_form: int = 5) -> dict:
    fx = fotmob_fixtures(league, season)
    finished = [m for m in fx if m["finished"]]
    names = {m["home"] for m in fx} | {m["away"] for m in fx}
    (h, hs), (a, as_) = match_team(home, names), match_team(away, names)
    if hs < 0.75 or as_ < 0.75:
        raise ValueError(f"team not found in {league}: {home} -> {h} ({hs:.2f}), {away} -> {a} ({as_:.2f})")
    rows, xg_source = team_rows(league, season, [h, a])
    league_avg_goals = sum(m["hg"] + m["ag"] for m in finished) / len(finished) if finished else None

    def side(team: str, venue: str) -> dict:
        r = [x for x in rows if x["team"] == team]
        v = [x for x in r if x["home_away"] == venue]
        last = v[-n_form:][::-1]  # most recent first
        return {
            f"last_5_{venue}": [{"date": x["fixture_date"], "opponent": x["opponent"],
                                 "scored": x["goals_scored"], "conceded": x["goals_conceded"],
                                 "xg_for": x["xg_for"], "xg_against": x["xg_against"]} for x in last],
            "xg_per_game_attack": _avg(x["xg_for"] for x in r),
            "xg_per_game_defence": _avg(x["xg_against"] for x in r),
            "xg_per_game_attack_venue": _avg(x["xg_for"] for x in v),
            "xg_per_game_defence_venue": _avg(x["xg_against"] for x in v),
            "matches": sum(1 for x in r if x["xg_for"] is not None),
            "matches_venue": sum(1 for x in v if x["xg_for"] is not None),
        }

    elo, elo_source, elo_model = elo_for([h, a], league)
    # league average xG per game, from the matches fetched (both teams' games)
    seen = {(x["fixture_date"], x["team"] if x["home_away"] == "home" else x["opponent"]): x for x in rows}
    xg_games = [x["xg_for"] + x["xg_against"] for x in seen.values() if x["xg_for"] is not None]
    out = {
        "match": {"home_team": h, "away_team": a, "league": league.upper(),
                  "league_avg_goals_per_game": round(league_avg_goals, 3) if league_avg_goals else None,
                  "league_avg_xg_per_game": round(sum(xg_games) / len(xg_games), 3) if xg_games else None,
                  "league_matches": len(finished)},
        "home_team": {**side(h, "home"), "elo_rating": elo[h]},
        "away_team": {**side(a, "away"), "elo_rating": elo[a]},
        **({"elo_model": elo_model} if elo_model else {}),
        "sources": {"xg": xg_source, "elo": elo_source, "results": "fotmob",
                    "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
    }
    if odds:
        out["bookmaker_odds"] = dict(zip(("home_win", "draw", "away_win"), odds))
    return out


# --- CLI ----------------------------------------------------------------------

def _opt(name: str) -> str | None:
    for a in sys.argv:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return None


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cmd = args[0] if args else ""
    season = _opt("season")
    if cmd == "csv" and len(args) >= 2:
        rows, src = team_rows(args[1], season)
        tag = (season or "current").replace("/", "-")
        path = write_csv(rows, Path(_opt("out") or OUT_DIR / f"{args[1].upper()}_{tag}.csv"))
        print(f"{len(rows)} rows from {src} -> {path}")
    elif cmd == "match" and len(args) >= 4:
        odds = [float(x) for x in _opt("odds").split(",")] if _opt("odds") else None
        data = build_match(args[1], args[2], args[3], odds, season)
        text = json.dumps(data, indent=2)
        if _opt("out"):
            Path(_opt("out")).write_text(text, encoding="utf-8")
        if "--analyse" in sys.argv:
            import match_json
            print(match_json.report(match_json.analyse(data)))
        else:
            print(text)
    elif cmd == "elo" and len(args) >= 2:
        try:
            r, src = clubelo_ratings(), "clubelo"
        except SourceUnavailable as e:
            print(f"  ClubElo unavailable: {e}", file=sys.stderr)
            (r, model), src = own_elo_ratings(args[1]), "own_elo"
            print(f"  fitted 1X2 map: {model}", file=sys.stderr)
        for t, v in sorted(r.items(), key=lambda kv: -kv[1])[:40]:
            print(f"{v:7.0f}  {t}")
        print(f"source: {src}")
    else:
        print(__doc__)
