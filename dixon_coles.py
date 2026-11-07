"""Dixon-Coles goal model fitted on APIfootball results, with a walk-forward backtest.

Model (Dixon & Coles 1997): home goals ~ Poisson(exp(home + att[h] + def[a])),
away goals ~ Poisson(exp(att[a] + def[h])), with a correction (rho) for the
0-0 / 1-0 / 0-1 / 1-1 scores, and matches weighted by exp(-xi * days ago) so
recent form counts more. xi = 0.0019/day gives a half-life of about a year.

Backtest: step through a test period a week at a time; before each week, refit
on the previous `train_days` of results only, then predict that week. Scores
the model against APIfootball's own predictions and, for leagues on the SGO
plan (MLS, UCL), against SGO's closing no-vig prices: the market benchmark.

CLI:
  python dixon_coles.py backtest MLS 2025-03-01 2025-10-31 [--market]
  python dixon_coles.py predict MLS 2026-11-08 [2026-11-09]
"""

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

import db
import football_client as fb
import goal_model as gm

XI = 0.0019
TRAIN_DAYS = 730
MIN_TEAM_MATCHES = 6


# --- history ---------------------------------------------------------------

def load_history(league: str | int, start: str, end: str, refresh_recent_days: int = 3) -> list[dict]:
    """Finished results for a league in [start, end], cached in the matches table.

    A month is fetched from APIfootball only if the cache has nothing for it, or
    it ends within `refresh_recent_days` of today (results still coming in).
    """
    lid = str(fb._league_id(league))
    con = db.connect()
    today = datetime.now(timezone.utc).date()
    for a, b in fb._month_chunks(start, end):
        have = con.execute("SELECT COUNT(*) FROM matches WHERE league_id=? AND date BETWEEN ? AND ?",
                           (lid, a, b)).fetchone()[0]
        recent = datetime.fromisoformat(b).date() >= today - timedelta(days=refresh_recent_days)
        if have and not recent:
            continue
        for e in fb._get("get_events", **{"from": a, "to": b}, league_id=lid, timezone="UTC"):
            sc = fb.final_score(e)
            if sc:
                con.execute("INSERT OR REPLACE INTO matches VALUES (?,?,?,?,?,?,?)",
                            (e["match_id"], lid, e["match_date"], e["match_hometeam_name"],
                             e["match_awayteam_name"], sc[0], sc[1]))
        con.commit()
    rows = con.execute("SELECT * FROM matches WHERE league_id=? AND date BETWEEN ? AND ? ORDER BY date",
                       (lid, start, end)).fetchall()
    return [dict(r) for r in rows]


# --- model -------------------------------------------------------------------

@dataclass
class DCModel:
    teams: list[str]
    attack: np.ndarray
    defence: np.ndarray
    home: float
    rho: float
    n_matches: dict[str, int]

    def rates(self, home: str, away: str) -> tuple[float, float]:
        i, j = self.teams.index(home), self.teams.index(away)
        lh = np.exp(self.home + self.attack[i] + self.defence[j])
        la = np.exp(self.attack[j] + self.defence[i])
        return float(lh), float(la)

    def knows(self, team: str, min_matches: int = MIN_TEAM_MATCHES) -> bool:
        return self.n_matches.get(team, 0) >= min_matches

    def matrix(self, home: str, away: str) -> np.ndarray:
        lh, la = self.rates(home, away)
        m = gm.independent_matrix(lh, la)
        m[0, 0] *= 1 - lh * la * self.rho
        m[0, 1] *= 1 + lh * self.rho
        m[1, 0] *= 1 + la * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum()

    def predict(self, home: str, away: str) -> dict[str, float]:
        out = gm.markets_from_matrix(self.matrix(home, away))
        out["xg_home"], out["xg_away"] = self.rates(home, away)
        return out


def _tau(x, y, lh, la, rho):
    t = np.ones_like(lh)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return np.clip(t, 1e-10, None)


def fit(matches: list[dict], ref_date: str, xi: float = XI, init: DCModel | None = None,
        ridge: float = 1e-3) -> DCModel:
    """Weighted maximum-likelihood fit on matches dated before ref_date."""
    ref = datetime.fromisoformat(ref_date)
    ms = [m for m in matches if m["date"] < ref_date]
    teams = sorted({m["home"] for m in ms} | {m["away"] for m in ms})
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    hi = np.array([idx[m["home"]] for m in ms])
    ai = np.array([idx[m["away"]] for m in ms])
    x = np.array([m["hg"] for m in ms], float)
    y = np.array([m["ag"] for m in ms], float)
    w = np.exp(-xi * np.array([(ref - datetime.fromisoformat(m["date"])).days for m in ms], float))
    const = gammaln(x + 1) + gammaln(y + 1)

    def nll(p):
        att, dfn, home, rho = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
        lh = np.exp(home + att[hi] + dfn[ai])
        la = np.exp(att[ai] + dfn[hi])
        ll = (np.log(_tau(x, y, lh, la, rho)) + x * np.log(lh) - lh + y * np.log(la) - la - const)
        return -(w * ll).sum() + 100 * att.sum() ** 2 + ridge * (att @ att + dfn @ dfn)

    p0 = np.zeros(2 * n + 2)
    p0[2 * n] = 0.25
    if init is not None:  # warm start from the previous week's fit
        for t, k in idx.items():
            if t in init.teams:
                j = init.teams.index(t)
                p0[k], p0[n + k] = init.attack[j], init.defence[j]
        p0[2 * n], p0[2 * n + 1] = init.home, init.rho
    bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-0.3, 0.3)]
    res = minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
    counts: dict[str, int] = {}
    for m in ms:
        counts[m["home"]] = counts.get(m["home"], 0) + 1
        counts[m["away"]] = counts.get(m["away"], 0) + 1
    return DCModel(teams, res.x[:n], res.x[n:2 * n], float(res.x[2 * n]), float(res.x[2 * n + 1]), counts)


# --- outcomes & scoring -----------------------------------------------------

BINARY = ["match_over_1.5", "match_over_2.5", "btts", "home_over_0.5", "home_over_1.5",
          "away_over_0.5", "away_over_1.5"]


def outcomes(hg: int, ag: int) -> dict[str, int]:
    return {
        "home_win": int(hg > ag), "draw": int(hg == ag), "away_win": int(hg < ag),
        "match_over_1.5": int(hg + ag >= 2), "match_over_2.5": int(hg + ag >= 3),
        "match_over_3.5": int(hg + ag >= 4), "btts": int(hg > 0 and ag > 0),
        "home_over_0.5": int(hg >= 1), "home_over_1.5": int(hg >= 2),
        "away_over_0.5": int(ag >= 1), "away_over_1.5": int(ag >= 2),
    }


def _clip(p):
    return min(max(p, 1e-6), 1 - 1e-6)


def score_rows(rows: list[dict], sources: list[str]) -> str:
    """Log loss / Brier per source and market, each on the matches all sources priced."""
    lines = []
    markets = ["1X2"] + BINARY
    lines.append(f"{'market':16} {'n':>5}  " + "  ".join(f"{s:>22}" for s in sources)
                 + "   (log loss / Brier; lower is better)")
    for mk in markets:
        if mk == "1X2":
            keys = ["home_win", "draw", "away_win"]
            common = [r for r in rows if all(r.get(s) and all(k in r[s] for k in keys) for s in sources)]
        else:
            common = [r for r in rows if all(r.get(s) and mk in r[s] for s in sources)]
        if len(common) < 20:
            continue
        cells = []
        for s in sources:
            if mk == "1X2":
                ll = np.mean([-np.log(_clip(r[s][k])) for r in common for k in keys if r["out"][k]])
                br = np.mean([sum((r[s][k] - r["out"][k]) ** 2 for k in keys) for r in common])
            else:
                ll = np.mean([-(r["out"][mk] * np.log(_clip(r[s][mk]))
                                + (1 - r["out"][mk]) * np.log(_clip(1 - r[s][mk]))) for r in common])
                br = np.mean([(r[s][mk] - r["out"][mk]) ** 2 for r in common])
            cells.append(f"{ll:.4f} / {br:.4f}")
        base = ""
        if mk == "1X2":
            freq = {k: np.mean([r["out"][k] for r in common]) for k in keys}
            bll = np.mean([-np.log(_clip(freq[k])) for r in common for k in keys if r["out"][k]])
            bbr = np.mean([sum((freq[k] - r["out"][k]) ** 2 for k in keys) for r in common])
            base = f"   base-rate {bll:.4f} / {bbr:.4f}"
        else:
            rate = np.mean([r["out"][mk] for r in common])
            base = f"   base-rate Brier {rate * (1 - rate):.4f}"
        lines.append(f"{mk:16} {len(common):5d}  " + "  ".join(f"{c:>22}" for c in cells) + base)
    return "\n".join(lines)


def calibration(rows: list[dict], source: str, market: str) -> str:
    pts = [(r[source][market], r["out"][market]) for r in rows if r.get(source) and market in r[source]]
    out = [f"Calibration {source} {market} (n={len(pts)}):"]
    for lo in np.arange(0, 1, 0.1):
        b = [o for p, o in pts if lo <= p < lo + 0.1]
        if len(b) >= 10:
            pm = np.mean([p for p, _ in pts if lo <= p < lo + 0.1])
            out.append(f"  {lo:.0%}-{lo + 0.1:.0%}: n={len(b):4d} predicted {pm:.1%} actual {np.mean(b):.1%}")
    return "\n".join(out)


# --- SGO closing prices -----------------------------------------------------

CLOSE_ODD_IDS = [
    "points-home-reg-ml3way-home", "points-away-reg-ml3way-away", "points-all-reg-ml3way-draw",
    "points-all-reg-ou-over", "points-all-reg-ou-under",
    "points-home-reg-ou-over", "points-home-reg-ou-under",
    "points-away-reg-ou-over", "points-away-reg-ou-under",
]


def sgo_closing(league: str, start: str, end: str) -> list[dict]:
    """Closing no-vig and book prices for finished SGO events, as pseudo-events for matching.

    Each dict: status.startsAt, teams (names), close: {market: prob}, book: {market: decimal}.
    3-way closing fair probs are renormalised to sum to 1. Over/under markets are
    only kept at lines 0.5 / 1.5 / 2.5 (as match_over_X / home_over_X / away_over_X).
    """
    import sgo_client as sgo
    events = sgo.get_events(league, starts_after=f"{start}T00:00:00Z",
                            starts_before=f"{end}T23:59:59Z", ended=True,
                            odd_ids=CLOSE_ODD_IDS, max_events=5000)
    out = []
    for e in events:
        odds = e.get("odds") or {}
        close, book = {}, {}

        def dec(o, k):
            return sgo.american_to_decimal(o.get(k)) if o else None

        three = {"home_win": odds.get("points-home-reg-ml3way-home"),
                 "draw": odds.get("points-all-reg-ml3way-draw"),
                 "away_win": odds.get("points-away-reg-ml3way-away")}
        fair = {k: dec(o, "closeFairOdds") for k, o in three.items()}
        if all(fair.values()):
            s = sum(1 / v for v in fair.values())
            close.update({k: (1 / v) / s for k, v in fair.items()})
        for k, o in three.items():
            if dec(o, "closeBookOdds"):
                book[k] = dec(o, "closeBookOdds")
        for ent in ("all", "home", "away"):
            name = "match" if ent == "all" else ent
            over = odds.get(f"points-{ent}-reg-ou-over")
            under = odds.get(f"points-{ent}-reg-ou-under")
            if not over:
                continue
            fl, f = over.get("closeFairOverUnder"), dec(over, "closeFairOdds")
            if f and fl in ("0.5", "1.5", "2.5"):
                close[f"{name}_over_{fl}"] = 1 / f
            bl = over.get("closeBookOverUnder")
            if bl in ("0.5", "1.5", "2.5"):
                if dec(over, "closeBookOdds"):
                    book[f"{name}_over_{bl}"] = dec(over, "closeBookOdds")
                if under and under.get("closeBookOverUnder") == bl and dec(under, "closeBookOdds"):
                    book[f"{name}_under_{bl}"] = dec(under, "closeBookOdds")
        out.append({"eventID": e.get("eventID"), "status": {"startsAt": e["status"].get("startsAt")},
                    "teams": e.get("teams", {}), "close": close, "book": book})
    return out


# --- backtest ----------------------------------------------------------------

def backtest(league: str, test_from: str, test_to: str, train_days: int = TRAIN_DAYS,
             step_days: int = 7, xi: float = XI, edge: float = 0.05,
             use_market: bool = False) -> str:
    """use_market pulls SGO closing prices: one SGO entity per finished match, out of
    2,500/month on the amateur tier (a full MLS season is ~540)."""
    t0 = datetime.fromisoformat(test_from)
    hist = load_history(league, (t0 - timedelta(days=train_days)).strftime("%Y-%m-%d"), test_to)
    # fixture ids/kickoffs for the test window (needed to join AF predictions and SGO)
    raw = {e["match_id"]: e for e in fb.get_events_range(test_from, test_to, league)}
    rows, model = [], None
    ws = t0
    end = datetime.fromisoformat(test_to)
    while ws <= end:
        we = ws + timedelta(days=step_days)
        a, b = ws.strftime("%Y-%m-%d"), we.strftime("%Y-%m-%d")
        week = [m for m in hist if a <= m["date"] < b]
        if week:
            lo = (ws - timedelta(days=train_days)).strftime("%Y-%m-%d")
            model = fit([m for m in hist if lo <= m["date"] < a], a, xi=xi, init=model)
            for m in week:
                if not (model.knows(m["home"]) and model.knows(m["away"])):
                    continue
                e = raw.get(m["match_id"], {})
                rows.append({"id": m["match_id"], "date": m["date"], "home": m["home"], "away": m["away"],
                             "kickoff": f"{m['date']}T{e.get('match_time', '12:00')}:00+00:00",
                             "out": outcomes(m["hg"], m["ag"]), "dc": model.predict(m["home"], m["away"])})
        ws = we
    if not rows:
        return "No test matches with enough training history."

    preds = {p["match_id"]: fb.parse_prediction(p) for p in fb.get_predictions_range(test_from, test_to, league)}
    for r in rows:
        if preds.get(r["id"]):
            r["af"] = preds[r["id"]]

    sources = ["dc", "af"]
    report = [f"Dixon-Coles backtest {league} {test_from}..{test_to}: {len(rows)} matches "
              f"(weekly refit, {train_days}-day window, xi={xi})"]
    lk = str(league).upper()
    if use_market and lk in fb.SGO_LEAGUES:
        closing = sgo_closing(lk, test_from, test_to)
        matched = 0
        for r in rows:
            ev, _ = fb.match_sgo_event({"kickoff": r["kickoff"], "home": r["home"], "away": r["away"]},
                                       closing, max_hours=12)
            if ev and ev["close"]:
                r["mkt"], r["book"] = ev["close"], ev["book"]
                matched += 1
        report.append(f"SGO closing prices matched for {matched}/{len(rows)} matches")
        sources.append("mkt")

    report.append("\nAll three sources on the same matches (dc = Dixon-Coles, af = APIfootball, "
                  "mkt = SGO closing no-vig):" if "mkt" in sources else "")
    report.append(score_rows(rows, sources))
    report.append("\nDixon-Coles vs APIfootball only (more matches):")
    report.append(score_rows(rows, ["dc", "af"]))
    for mk in ("match_over_1.5", "match_over_2.5", "home_win"):
        report.append(calibration(rows, "dc", mk))

    if "mkt" in sources:
        report.append(f"\nBetting simulation vs SGO closing consensus prices "
                      f"(1 unit when model prob x price >= {1 + edge:.2f}):")
        for s in ("dc", "af"):
            bets = []
            for r in rows:
                if not r.get(s) or not r.get("book"):
                    continue
                for mk, price in r["book"].items():
                    if mk.endswith(("_under_0.5", "_under_1.5", "_under_2.5")):
                        base = mk.replace("_under_", "_over_")
                        p = 1 - r[s][base] if base in r[s] else None
                        won = 1 - r["out"][base] if base in r["out"] else None
                    else:
                        p, won = r[s].get(mk), r["out"].get(mk)
                    if p is None or won is None:
                        continue
                    if p * price >= 1 + edge:
                        bets.append((price, won))
            if bets:
                profit = sum((pr - 1) if w else -1 for pr, w in bets)
                report.append(f"  {s}: {len(bets)} bets, won {sum(w for _, w in bets)}, "
                              f"avg price {np.mean([p for p, _ in bets]):.2f}, ROI {profit / len(bets):+.1%}")
            else:
                report.append(f"  {s}: no bets")
    return "\n".join(x for x in report if x is not None)


# --- live predictions ---------------------------------------------------------

def predict_fixtures(league: str, date_from: str, date_to: str | None = None,
                     train_days: int = TRAIN_DAYS, xi: float = XI) -> tuple[DCModel, list[dict]]:
    """Fit on results up to date_from and predict that league's fixtures in the range."""
    date_to = date_to or date_from
    start = (datetime.fromisoformat(date_from) - timedelta(days=train_days)).strftime("%Y-%m-%d")
    yesterday = (datetime.fromisoformat(date_from) - timedelta(days=1)).strftime("%Y-%m-%d")
    hist = load_history(league, start, yesterday)
    model = fit(hist, date_from, xi=xi)
    out = []
    for e in fb.get_events_range(date_from, date_to, league):
        h, a = e["match_hometeam_name"], e["match_awayteam_name"]
        row = {"id": e["match_id"], "kickoff": f"{e['match_date']}T{e['match_time']}:00+00:00",
               "home": h, "away": a, "league": e.get("league_name", "")}
        if model.knows(h) and model.knows(a):
            row["pred"] = model.predict(h, a)
        out.append(row)
    return model, out


if __name__ == "__main__":
    cmd, league, *dates = sys.argv[1:]
    if cmd == "backtest":
        flags = [d for d in dates if d.startswith("--")]
        dates = [d for d in dates if not d.startswith("--")]
        print(backtest(league, dates[0], dates[1], use_market="--market" in flags))
    elif cmd == "predict":
        _, rows = predict_fixtures(league, dates[0], dates[1] if len(dates) > 1 else None)
        for r in rows:
            p = r.get("pred")
            print(json.dumps({k: r[k] for k in ("kickoff", "home", "away")}),
                  {k: round(v, 3) for k, v in p.items()} if p else "insufficient history")
