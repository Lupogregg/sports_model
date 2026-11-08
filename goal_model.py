"""Score-matrix helpers shared by the models.

- markets_from_matrix: turn a home x away goal-probability matrix into the
  common market vocabulary (see db.py).
- fit_poisson_to_probs: find the independent-Poisson goal rates (home, away)
  that best reproduce a set of 1X2 / over-under / BTTS probabilities. Used to
  derive team 1+/2+ goals from APIfootball's predictions, which don't give
  team goals directly.
"""

from math import factorial

import numpy as np

MAX_GOALS = 10
_G = np.arange(MAX_GOALS + 1)
_FACT = np.array([factorial(int(k)) for k in _G], float)


def poisson_pmf(lam: float | np.ndarray) -> np.ndarray:
    lam = np.asarray(lam, float)[..., None]
    return np.exp(-lam) * lam ** _G / _FACT


def markets_from_matrix(m: np.ndarray) -> dict[str, float]:
    """Market probabilities from a (home goals x away goals) probability matrix."""
    m = m / m.sum()
    hg, ag = _G[:, None], _G[None, :]
    tot = hg + ag
    home = m.sum(axis=1)
    away = m.sum(axis=0)
    return {
        "home_win": float(m[hg > ag].sum()),
        "draw": float(np.trace(m)),
        "away_win": float(m[hg < ag].sum()),
        "match_over_1.5": float(m[tot >= 2].sum()),
        "match_over_2.5": float(m[tot >= 3].sum()),
        "match_over_3.5": float(m[tot >= 4].sum()),
        "btts": float(m[1:, 1:].sum()),
        "home_over_0.5": float(1 - home[0]),
        "home_over_1.5": float(1 - home[0] - home[1]),
        "away_over_0.5": float(1 - away[0]),
        "away_over_1.5": float(1 - away[0] - away[1]),
    }


# Precomputed grid for fitting: every (home rate, away rate) pair on a 0.05 grid.
_GRID = np.arange(0.1, 5.01, 0.05)
_P = poisson_pmf(_GRID)                                    # (L, 11)
_J = _P[:, None, :, None] * _P[None, :, None, :]           # (Lh, La, 11, 11)
_FEATURES = {
    "home_win": _G[:, None] > _G[None, :],
    "draw": _G[:, None] == _G[None, :],
    "away_win": _G[:, None] < _G[None, :],
    "match_over_1.5": (_G[:, None] + _G[None, :]) >= 2,
    "match_over_2.5": (_G[:, None] + _G[None, :]) >= 3,
    "match_over_3.5": (_G[:, None] + _G[None, :]) >= 4,
    "btts": (_G[:, None] > 0) & (_G[None, :] > 0),
}
_MARKET_GRIDS = {k: (_J * mask).sum(axis=(2, 3)) for k, mask in _FEATURES.items()}


def fit_poisson_to_probs(target: dict[str, float]) -> tuple[float, float] | None:
    """Least-squares fit of (home rate, away rate) to the given market probabilities.

    target keys are any of _FEATURES (values 0-1). Returns None if no usable keys.
    The grid tops out at 5 goals per side, so very lopsided predictions saturate.
    """
    keys = [k for k, v in target.items() if k in _MARKET_GRIDS and v is not None]
    if not keys:
        return None
    err = sum((_MARKET_GRIDS[k] - target[k]) ** 2 for k in keys)
    i, j = np.unravel_index(err.argmin(), err.shape)
    return float(_GRID[i]), float(_GRID[j])


def independent_matrix(lh: float, la: float) -> np.ndarray:
    return poisson_pmf(lh)[:, None] * poisson_pmf(la)[None, :]


def outcome_prob(m: np.ndarray, market: str, line: float | None = None) -> float | None:
    """Probability of a daily-picks market from a (home x away) goal matrix.

    market: home_win, draw, away_win, dc_1X, dc_X2, dc_12, dnb_home, dnb_away
    (draw-no-bet: probability of winning given no draw), btts_yes, btts_no,
    {match,home,away}_{over,under} with a .5 line.
    """
    m = m / m.sum()
    hg, ag = _G[:, None], _G[None, :]
    hw, d, aw = float(m[hg > ag].sum()), float(np.trace(m)), float(m[hg < ag].sum())
    simple = {"home_win": hw, "draw": d, "away_win": aw, "dc_1X": hw + d, "dc_X2": d + aw,
              "dc_12": hw + aw, "dnb_home": hw / (hw + aw), "dnb_away": aw / (hw + aw),
              "btts_yes": float(m[1:, 1:].sum()), "btts_no": 1 - float(m[1:, 1:].sum())}
    if market in simple:
        return simple[market]
    if line is None:
        return None
    who, side = market.rsplit("_", 1)
    goals = {"match": hg + ag, "home": hg + 0 * ag, "away": ag + 0 * hg}.get(who)
    if goals is None or side not in ("over", "under"):
        return None
    over = float(m[goals > line].sum())
    return over if side == "over" else 1 - over
