"""Analyse one match given as JSON (see templates/match_template.json).

Input: league average goals, each side's last 5 home/away results, xG for/against
per game, Elo ratings and bookmaker 1X2 decimal odds. Output: market no-vig 1X2
(power method), a Poisson goal model, an Elo ordered-logit 1X2, a blend, and the
edge / EV of each bookmaker price against the blend.

Goal rates: lambda = attack x opposing defence / league average per team, from
xG (weight XG_WEIGHT) and from last-5 goals (the rest). Five games are noisy, so
form gets the small weight. xG figures are taken as all-venue season averages;
home advantage comes only through the venue-specific form. The Elo map uses the
untuned OrderedLogit defaults (diff without HFA; the cut points carry it).
Constants are chosen in advance, not fitted. The market is usually the better
forecaster: treat a model edge as a question, not a bet.

CLI: python match_json.py templates/match_template.json [--json]
"""

import json
import sys
from pathlib import Path

import goal_model as gm
import sgo_client as sgo

XG_WEIGHT = 0.75     # xG vs last-5 goals in the goal rates
POISSON_WEIGHT = 0.5  # Poisson vs Elo in the blended 1X2
VENUE_PRIOR = 10      # games of venue-only xG worth as much as the season figure
OUTCOMES = ("home_win", "draw", "away_win")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _strength(t: dict, kind: str) -> float:
    """Season xG per game, pulled toward the venue-only figure by its sample size
    (weight n / (n + VENUE_PRIOR)) when xg_data.build_match supplied one."""
    season = t[f"xg_per_game_{kind}"]
    venue, n = t.get(f"xg_per_game_{kind}_venue"), t.get("matches_venue") or 0
    if venue is None or n == 0:
        return season
    w = n / (n + VENUE_PRIOR)
    return w * venue + (1 - w) * season


def _form(games: list[dict], key: str, xg_key: str) -> float:
    """Last-5 average, using xG when every game has it (less noisy than goals)."""
    if games and all(g.get(xg_key) is not None for g in games):
        return _mean([g[xg_key] for g in games])
    return _mean([g[key] for g in games])


def goal_rates(data: dict) -> dict[str, float]:
    m = data["match"]
    goals_team = m["league_avg_goals_per_game"] / 2
    # xG strengths are relative to the league xG average when known; the result is
    # scaled back to goals so a league that under/over-shoots its xG is respected.
    xg_team = (m.get("league_avg_xg_per_game") or m["league_avg_goals_per_game"]) / 2
    scale = goals_team / xg_team
    h, a = data["home_team"], data["away_team"]
    xg_h = _strength(h, "attack") * _strength(a, "defence") / xg_team * scale
    xg_a = _strength(a, "attack") * _strength(h, "defence") / xg_team * scale
    hf, af = h.get("last_5_home") or [], a.get("last_5_away") or []
    if hf and af:
        hx = all(g.get("xg_for") is not None for g in hf + af)
        avg = xg_team if hx else goals_team
        k = scale if hx else 1.0
        form_h = _form(hf, "scored", "xg_for") * _form(af, "conceded", "xg_against") / avg * k
        form_a = _form(af, "scored", "xg_for") * _form(hf, "conceded", "xg_against") / avg * k
        w = XG_WEIGHT
    else:
        form_h, form_a, w = xg_h, xg_a, 1.0
    return {"xg_home": xg_h, "xg_away": xg_a, "form_home": form_h, "form_away": form_a,
            "home": w * xg_h + (1 - w) * form_h, "away": w * xg_a + (1 - w) * form_a}


def elo_probs(data: dict) -> dict[str, float] | None:
    from elo import OrderedLogit  # scipy import kept lazy
    rh, ra = data["home_team"].get("elo_rating"), data["away_team"].get("elo_rating")
    if rh is None or ra is None:
        return None
    p = data.get("elo_model") or {}  # fitted by xg_data for its own Elo scale
    ol = OrderedLogit(**{k: p[k] for k in ("c1", "c2", "b") if k in p})
    return ol.predict(rh - ra)


def analyse(data: dict) -> dict:
    rates = goal_rates(data)
    poisson = gm.markets_from_matrix(gm.independent_matrix(rates["home"], rates["away"]))
    elo = elo_probs(data)
    blend = {k: POISSON_WEIGHT * poisson[k] + (1 - POISSON_WEIGHT) * elo[k] if elo else poisson[k]
             for k in OUTCOMES}
    out = {"match": data["match"], "rates": rates, "poisson": poisson, "elo": elo, "blend": blend}
    odds = data.get("bookmaker_odds") or {}
    if all(odds.get(k) for k in OUTCOMES):
        dec = [float(odds[k]) for k in OUTCOMES]
        fair = sgo.devig_multi(dec)
        out["market"] = {"margin": sum(1 / d for d in dec) - 1,
                         "fair": dict(zip(OUTCOMES, fair))}
        out["value"] = {k: {"odds": d, "edge": blend[k] - f, "ev": blend[k] * d - 1}
                        for k, d, f in zip(OUTCOMES, dec, fair)}
    return out


def report(r: dict) -> str:
    m, rt = r["match"], r["rates"]
    lines = [f"{m['home_team']} v {m['away_team']} ({m.get('league', '')})",
             f"Expected goals: {rt['home']:.2f} - {rt['away']:.2f} "
             f"(xG {rt['xg_home']:.2f}-{rt['xg_away']:.2f}, form {rt['form_home']:.2f}-{rt['form_away']:.2f})",
             "", f"{'':10}{'Market':>8}{'Poisson':>9}{'Elo':>7}{'Blend':>7}{'Odds':>7}{'EV':>8}"]
    names = {"home_win": "Home", "draw": "Draw", "away_win": "Away"}
    for k in OUTCOMES:
        mk = r.get("market", {}).get("fair", {}).get(k)
        v = r.get("value", {}).get(k)
        lines.append(f"{names[k]:10}{(f'{mk:.1%}' if mk is not None else '-'):>8}"
                     f"{r['poisson'][k]:>9.1%}{(f'{r['elo'][k]:.1%}' if r['elo'] else '-'):>7}"
                     f"{r['blend'][k]:>7.1%}{(f'{v['odds']:.2f}' if v else '-'):>7}"
                     f"{(f'{v['ev']:+.1%}' if v else '-'):>8}")
    if "market" in r:
        lines.append(f"Book margin {r['market']['margin']:.1%}")
    p = r["poisson"]
    lines += ["", f"Poisson: over 2.5 {p['match_over_2.5']:.1%}, over 1.5 {p['match_over_1.5']:.1%}, "
              f"BTTS {p['btts']:.1%}, home 1+ {p['home_over_0.5']:.1%}, away 1+ {p['away_over_0.5']:.1%}"]
    return "\n".join(lines)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = Path(args[0]) if args else Path(__file__).parent / "templates" / "match_template.json"
    result = analyse(json.loads(path.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2) if "--json" in sys.argv else report(result))
