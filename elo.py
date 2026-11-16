"""Elo ratings for football with a fitted ordered-logit map to 1X2 probabilities.

Ratings: World Football Elo style update R += K * G * (S - E), with
E = 1 / (1 + 10^(-(R_home + HFA - R_away) / 400)), S = 1 / 0.5 / 0 and goal-margin
multiplier G = 1 (margin 0 or 1), 1.5 (2), (11 + margin) / 8 (3+). Draws do move
ratings (S = 0.5), unlike log(|margin| + 1) multipliers that give draws G = 0.
A team first seen after the opening season starts at the mean of the three lowest
ratings (promoted sides replace relegated ones). Constants are fixed in advance,
not tuned on test data.

Probabilities: ordered logit on the pre-match rating difference d (in 100s):
P(away) = s(c1 - b d), P(away or draw) = s(c2 - b d), fitted on earlier matches only.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

K = 20.0
HFA = 60.0
START = 1500.0


def margin_mult(margin: int) -> float:
    m = abs(margin)
    return 1.0 if m <= 1 else 1.5 if m == 2 else (11 + m) / 8


@dataclass
class Elo:
    k: float = K
    hfa: float = HFA
    ratings: dict[str, float] = field(default_factory=dict)
    first_season: str | None = None

    def _rating(self, team: str, season: str | None = None) -> float:
        if team not in self.ratings:
            if self.first_season is None:
                self.first_season = season
            if season is not None and season != self.first_season and len(self.ratings) >= 3:
                self.ratings[team] = float(np.mean(sorted(self.ratings.values())[:3]))
            else:
                self.ratings[team] = START
        return self.ratings[team]

    def diff(self, home: str, away: str, season: str | None = None) -> float:
        """Pre-match rating difference home - away (without home advantage)."""
        return self._rating(home, season) - self._rating(away, season)

    def expected(self, home: str, away: str) -> float:
        d = self._rating(home) + self.hfa - self._rating(away)
        return 1.0 / (1.0 + 10 ** (-d / 400.0))

    def update(self, home: str, away: str, hg: int, ag: int) -> None:
        e = self.expected(home, away)
        s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = self.k * margin_mult(hg - ag) * (s - e)
        self.ratings[home] += delta
        self.ratings[away] -= delta


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class OrderedLogit:
    c1: float = -1.0     # away / draw cut
    c2: float = 0.35     # draw / home cut
    b: float = 0.5       # per 100 rating points

    def fit(self, pairs: list[tuple[float, int]], min_n: int = 200) -> "OrderedLogit":
        """pairs: (rating diff, result 0 = away win, 1 = draw, 2 = home win)."""
        if len(pairs) < min_n:
            return self
        d = np.array([p[0] for p in pairs]) / 100.0
        y = np.array([p[1] for p in pairs])

        def nll(t):
            c1, c2, b = t[0], t[0] + np.exp(t[1]), t[2]
            pa = _sig(c1 - b * d)
            pad = _sig(c2 - b * d)
            p = np.where(y == 0, pa, np.where(y == 1, pad - pa, 1 - pad))
            return -np.log(np.clip(p, 1e-12, None)).sum()

        t0 = np.array([self.c1, np.log(max(self.c2 - self.c1, 1e-3)), self.b])
        res = minimize(nll, t0, method="L-BFGS-B")
        self.c1, self.c2, self.b = float(res.x[0]), float(res.x[0] + np.exp(res.x[1])), float(res.x[2])
        return self

    def predict(self, diff: float) -> dict[str, float]:
        d = diff / 100.0
        pa = float(_sig(self.c1 - self.b * d))
        pad = float(_sig(self.c2 - self.b * d))
        return {"home_win": 1 - pad, "draw": pad - pa, "away_win": pa}
