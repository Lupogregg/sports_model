"""football-data.co.uk results + closing odds, and a walk-forward backtest of
Dixon-Coles and Elo against Pinnacle's closing no-vig prices.

CSV per league-season: https://www.football-data.co.uk/mmz4281/{season}/{div}.csv
(season "2425" = 2024/25). Columns used: Date, Time, HomeTeam, AwayTeam, FTHG,
FTAG, Pinnacle closing 1X2 (PSCH/PSCD/PSCA) and over/under 2.5 (PC>2.5/PC<2.5),
falling back to the market-average closing price (AvgC*) when Pinnacle is missing.
Files are cached in data/football_data/; finished seasons are downloaded once.
Free, no key. Team names are consistent within football-data but differ from
API-Sports / APIfootball.

CLI:
  python football_data.py backtest EPL 2122 2526       # one league, seasons 2021/22..2025/26
  python football_data.py backtest TOP5 2122 2526      # EPL, La Liga, Bundesliga, Serie A, Ligue 1
"""

import csv
import io
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

import sgo_client as sgo

BASE_URL = "https://www.football-data.co.uk/mmz4281"
CACHE = Path(__file__).resolve().parent / "data" / "football_data"
DIVS = {
    "EPL": "E0", "CHAMPIONSHIP": "E1", "LA_LIGA": "SP1", "LA_LIGA_2": "SP2",
    "BUNDESLIGA": "D1", "BUNDESLIGA_2": "D2", "SERIE_A": "I1", "SERIE_B": "I2",
    "LIGUE_1": "F1", "EREDIVISIE": "N1", "PRIMEIRA_LIGA": "P1", "SCOTTISH_PREMIERSHIP": "SC0",
    "BELGIUM_PRO_LEAGUE": "B1", "TURKEY_SUPER_LIG": "T1",
}
TOP5 = ["EPL", "LA_LIGA", "BUNDESLIGA", "SERIE_A", "LIGUE_1"]


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_years(first: str, last: str) -> list[str]:
    """'2122', '2526' -> ['2122', '2223', '2324', '2425', '2526']."""
    a, b = 2000 + int(first[:2]), 2000 + int(last[:2])
    return [season_code(y) for y in range(a, b + 1)]


def _current_season(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return season_code(now.year if now.month >= 7 else now.year - 1)


def fetch_csv(league: str, season: str, max_age_hours: float = 24) -> str:
    """CSV text for one league-season; finished seasons are cached for good."""
    div = DIVS[league.upper()]
    path = CACHE / season / f"{div}.csv"
    if path.exists():
        age_h = (datetime.now().timestamp() - path.stat().st_mtime) / 3600
        if season != _current_season() or age_h <= max_age_hours:
            return path.read_text(encoding="utf-8")
    resp = requests.get(f"{BASE_URL}/{season}/{div}.csv", timeout=60,
                        headers={"User-Agent": "sports-model-client"})
    if resp.status_code != 200:
        raise RuntimeError(f"football-data {season}/{div}: HTTP {resp.status_code}")
    raw = resp.content
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v > 1.0 else None


def _date(s: str) -> str | None:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def parse(text: str, league: str = "", season: str = "") -> list[dict]:
    """Rows: date, kickoff, home, away, hg, ag, close {market: no-vig prob},
    book {market: closing decimal}, close_src ('pinnacle' | 'average' | '')."""
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
        d = _date(r.get("Date", ""))
        if not d or not r.get("HomeTeam") or r.get("FTHG", "") == "" or r.get("FTAG", "") == "":
            continue
        try:
            hg, ag = int(float(r["FTHG"])), int(float(r["FTAG"]))
        except ValueError:
            continue
        row = {"league": league, "season": season, "date": d,
               "kickoff": f"{d}T{r.get('Time') or '15:00'}:00+00:00",
               "home": r["HomeTeam"], "away": r["AwayTeam"], "hg": hg, "ag": ag,
               "close": {}, "book": {}, "close_src": ""}
        for src, (h, dr, a, ov, un) in (("pinnacle", ("PSCH", "PSCD", "PSCA", "PC>2.5", "PC<2.5")),
                                        ("average", ("AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5"))):
            three = [_num(r.get(c)) for c in (h, dr, a)]
            if all(three) and "home_win" not in row["close"]:
                ph, pd, pa = sgo.devig_multi(three)
                row["close"].update({"home_win": ph, "draw": pd, "away_win": pa})
                row["book"].update({"home_win": three[0], "draw": three[1], "away_win": three[2]})
                row["close_src"] = row["close_src"] or src
            o, u = _num(r.get(ov)), _num(r.get(un))
            if o and u and "match_over_2.5" not in row["close"]:
                row["close"]["match_over_2.5"] = sgo.devig_pair(o, u)
                row["book"].update({"match_over_2.5": o, "match_under_2.5": u})
        if "home_win" in row["close"]:
            c = row["close"]
            c["dc_1X"], c["dc_X2"] = c["home_win"] + c["draw"], c["draw"] + c["away_win"]
        out.append(row)
    out.sort(key=lambda m: (m["date"], m["home"]))
    return out


def load(league: str, seasons: list[str]) -> list[dict]:
    rows = []
    for s in seasons:
        try:
            rows += parse(fetch_csv(league, s), league.upper(), s)
        except RuntimeError as e:
            print(f"  skipped: {e}", file=sys.stderr)
    return rows


# "Extra leagues" (calendar-year seasons, all seasons in one file, different columns:
# Country,League,Season,Date,Time,Home,Away,HG,AG,Res,...). Current to the previous day
# on 1 Dec 2026.
NEW_BASE_URL = "https://www.football-data.co.uk/new"
NEW_LEAGUES = {"ARGENTINA_PRIMERA": "ARG", "BRAZIL_SERIE_A": "BRA", "MLS": "USA"}


def fetch_new_csv(code: str, max_age_hours: float = 6) -> str:
    path = CACHE / "new" / f"{code}.csv"
    if path.exists() and (datetime.now().timestamp() - path.stat().st_mtime) / 3600 <= max_age_hours:
        return path.read_text(encoding="utf-8")
    resp = requests.get(f"{NEW_BASE_URL}/{code}.csv", timeout=60, headers={"User-Agent": "sports-model-client"})
    if resp.status_code != 200:
        raise RuntimeError(f"football-data new/{code}: HTTP {resp.status_code}")
    try:
        text = resp.content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = resp.content.decode("latin-1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def parse_new(text: str) -> list[dict]:
    """Rows of an extra-league CSV: date, kickoff, home, away, hg, ag (finished games only)."""
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
        d = _date(r.get("Date", ""))
        try:
            hg, ag = int(float(r["HG"])), int(float(r["AG"]))
        except (KeyError, ValueError):
            continue
        if d and r.get("Home") and r.get("Away"):
            out.append({"date": d, "kickoff": f"{d}T{r.get('Time') or '15:00'}:00+00:00",
                        "home": r["Home"], "away": r["Away"], "hg": hg, "ag": ag})
    return out


def recent_results(league: str, since: str, max_age_hours: float = 6) -> list[dict]:
    """Finished games of `league` on or after `since` (YYYY-MM-DD) from the current season's CSV
    (or the extra-league CSV); refreshed every `max_age_hours`. [] if football-data has no file."""
    league = league.upper()
    if league in NEW_LEAGUES:
        rows = parse_new(fetch_new_csv(NEW_LEAGUES[league], max_age_hours))
    elif league in DIVS:
        rows = parse(fetch_csv(league, _current_season(), max_age_hours), league)
    else:
        return []
    return [r for r in rows if r["date"] >= since]


# --- backtest -----------------------------------------------------------------

def _derived(p: dict) -> dict:
    """Add double-chance probabilities to a 1X2 prediction."""
    if all(k in p for k in ("home_win", "draw", "away_win")):
        p = dict(p)
        p["dc_1X"], p["dc_X2"] = p["home_win"] + p["draw"], p["draw"] + p["away_win"]
    return p


def walk_forward(league: str, test_seasons: list[str], burn_in: int = 2, step_days: int = 7,
                 train_days: int | None = None) -> list[dict]:
    """Predict every test-season match from data before its week; burn_in earlier seasons
    seed Elo and the Dixon-Coles training window."""
    import dixon_coles as dc
    import elo

    train_days = train_days or dc.TRAIN_DAYS
    first = 2000 + int(test_seasons[0][:2])
    seasons = [season_code(y) for y in range(first - burn_in, first)] + test_seasons
    hist = load(league, seasons)
    if not hist:
        return []
    test_from = min(m["date"] for m in hist if m["season"] in test_seasons)
    rows: list[dict] = []
    rater = elo.Elo()
    mapper = elo.OrderedLogit()
    train_pairs: list[tuple[float, int]] = []  # (pre-match rating diff, result 0/1/2)
    model = None
    i = 0
    ws = datetime.fromisoformat(hist[0]["date"])
    end = datetime.fromisoformat(hist[-1]["date"]) + timedelta(days=1)
    while ws <= end:
        we = ws + timedelta(days=step_days)
        a, b = ws.strftime("%Y-%m-%d"), we.strftime("%Y-%m-%d")
        week = []
        while i < len(hist) and hist[i]["date"] < b:
            week.append(hist[i])
            i += 1
        if week:
            testing = a >= test_from
            if testing:
                lo = (ws - timedelta(days=train_days)).strftime("%Y-%m-%d")
                model = dc.fit([m for m in hist if lo <= m["date"] < a], a, init=model)
                mapper.fit(train_pairs)
            diffs = []
            for m in week:
                diff = rater.diff(m["home"], m["away"], m["season"])
                diffs.append(diff)
                if testing and m["season"] in test_seasons:
                    row = {"league": league, "season": m["season"], "date": m["date"],
                           "home": m["home"], "away": m["away"], "kickoff": m["kickoff"],
                           "out": dc.outcomes(m["hg"], m["ag"]), "mkt": m["close"] or None,
                           "book": m["book"] or None, "mkt_src": m["close_src"],
                           "elo": _derived(mapper.predict(diff))}
                    row["out"]["dc_1X"] = int(m["hg"] >= m["ag"])
                    row["out"]["dc_X2"] = int(m["ag"] >= m["hg"])
                    if model.knows(m["home"]) and model.knows(m["away"]):
                        row["dc"] = _derived(model.predict(m["home"], m["away"]))
                    rows.append(row)
            for m, diff in zip(week, diffs):
                rater.update(m["home"], m["away"], m["hg"], m["ag"])
                train_pairs.append((diff, 2 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 0))
        ws = we
    return rows


def _ll1x2(p: dict, out: dict) -> float:
    k = next(k for k in ("home_win", "draw", "away_win") if out[k])
    return -np.log(min(max(p[k], 1e-6), 1 - 1e-6))


def paired(rows: list[dict], a: str, b: str = "mkt") -> str:
    """Mean 1X2 log-loss difference a - b on shared matches, with a 95% interval."""
    d = [_ll1x2(r[a], r["out"]) - _ll1x2(r[b], r["out"]) for r in rows
         if r.get(a) and r.get(b) and "home_win" in r[a] and "home_win" in r[b]]
    if len(d) < 30:
        return f"  {a} - {b}: too few matches"
    m, se = float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d)))
    verdict = ("beats" if m + 1.96 * se < 0 else "worse than" if m - 1.96 * se > 0 else "no different from")
    return (f"  {a} - {b}: {m:+.4f} log loss per match (95% CI {m - 1.96 * se:+.4f} .. {m + 1.96 * se:+.4f}, "
            f"n={len(d)}) -> {a} {verdict} {b}")


def filter_check(rows: list[dict], src: str, lo: float = 0.85, hi: float = 0.93,
                 gap: float = 0.06) -> str:
    """The daily_picks rule: among market outcomes at lo..hi, does dropping the ones where
    the model is more than `gap` lower improve the hit rate relative to the market?"""
    keep, drop = [], []
    for r in rows:
        if not r.get(src) or not r.get("mkt"):
            continue
        for mk in ("home_win", "away_win", "dc_1X", "dc_X2", "match_over_2.5"):
            p = r["mkt"].get(mk)
            q = r[src].get(mk)
            if p is None or q is None or not (lo <= p <= hi):
                continue
            (drop if p - q > gap else keep).append((p, r["out"][mk]))
    cells = []
    for name, g in (("kept", keep), ("dropped", drop)):
        if g:
            cells.append(f"{name} n={len(g)} market {np.mean([p for p, _ in g]):.1%} "
                         f"actual {np.mean([o for _, o in g]):.1%}")
    return f"  {src}: " + ("; ".join(cells) if cells else "no outcomes in range")


def bet_sim(rows: list[dict], src: str, edge: float = 0.05) -> str:
    bets = []
    for r in rows:
        if not r.get(src) or not r.get("book"):
            continue
        for mk, price in r["book"].items():
            if mk == "match_under_2.5":
                p = 1 - r[src]["match_over_2.5"] if "match_over_2.5" in r[src] else None
                won = 1 - r["out"]["match_over_2.5"]
            else:
                p, won = r[src].get(mk), r["out"].get(mk)
            if p is not None and won is not None and p * price >= 1 + edge:
                bets.append((price, won))
    if not bets:
        return f"  {src}: no bets"
    profit = sum((pr - 1) if w else -1 for pr, w in bets)
    return (f"  {src}: {len(bets)} bets, won {sum(w for _, w in bets)}, avg price "
            f"{np.mean([p for p, _ in bets]):.2f}, ROI {profit / len(bets):+.1%}")


def report(rows: list[dict], title: str) -> str:
    import dixon_coles as dc

    pin = sum(r["mkt_src"] == "pinnacle" for r in rows)
    out = [f"{title}: {len(rows)} matches (weekly refit; Dixon-Coles {dc.TRAIN_DAYS}-day window, "
           f"xi={dc.XI}; Elo carried from 2 burn-in seasons)",
           f"Closing prices: Pinnacle for {pin}, market average for "
           f"{sum(r['mkt_src'] == 'average' for r in rows)}, none for {sum(not r['mkt_src'] for r in rows)}"]
    out.append("\nAll three sources on the same matches (dc = Dixon-Coles, elo = Elo, "
               "mkt = Pinnacle closing no-vig):")
    out.append(dc.score_rows(rows, ["dc", "elo", "mkt"]))
    out.append("\nDixon-Coles vs market incl. over/under 2.5:")
    out.append(dc.score_rows(rows, ["dc", "mkt"]))
    out.append("\nPaired 1X2 log-loss difference vs the closing market (negative = model better):")
    out.append(paired(rows, "dc"))
    out.append(paired(rows, "elo"))
    out.append(paired(rows, "dc", "elo"))
    for src, mk in (("dc", "home_win"), ("elo", "home_win"), ("dc", "match_over_2.5"), ("mkt", "home_win")):
        out.append(dc.calibration(rows, src, mk))
    out.append("\ndaily_picks filter (market 85-93%; drop when model is >6pp lower):")
    out.append(filter_check(rows, "dc"))
    out.append(filter_check(rows, "elo"))
    out.append("\nBetting simulation vs Pinnacle closing prices (1 unit when model prob x price >= 1.05):")
    out.append(bet_sim(rows, "dc"))
    out.append(bet_sim(rows, "elo"))
    return "\n".join(out)


def backtest(league: str, first: str, last: str) -> str:
    leagues = TOP5 if league.upper() == "TOP5" else [league.upper()]
    tests = season_years(first, last)
    all_rows, parts = [], []
    for lg in leagues:
        rows = walk_forward(lg, tests)
        all_rows += rows
        if len(leagues) > 1 and rows:
            parts.append(f"{lg}: " + paired(rows, "dc").strip() + " | " + paired(rows, "elo").strip())
    if not all_rows:
        return "No test matches."
    text = report(all_rows, f"football-data backtest {'+'.join(leagues)} {tests[0]}..{tests[-1]}")
    if parts:
        text += "\n\nPer league:\n" + "\n".join(parts)
    return text


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "backtest":
        print(backtest(args[0], args[1], args[2]))
    elif cmd == "show":
        for m in load(args[0], [args[1]])[:10]:
            print(m["date"], m["home"], m["away"], m["hg"], m["ag"], m["close_src"],
                  {k: round(v, 3) for k, v in m["close"].items()})
