"""Player finishing skill.

A player's skill is a shift `delta` on the log-odds of the chances they get:
    player_adjusted_xg = sigmoid(logit(xg) + delta)
`delta` has a prior N(mu, skill_sd^2) per level, where mu comes from a rating when one is given
(an FC finishing rating, an amateur coach's 1-5 grade). The posterior mode is found by Newton's
method. Small samples stay near the prior: ten goals from six xG is mostly luck.

Team and match xG always use the plain `xg`; the adjusted value answers a different question
("how likely is *this* player to score this chance").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .levels import PlayerPrior

_EPS = 1e-6


@dataclass(frozen=True)
class Skill:
    delta: float
    sd: float
    prior_mean: float
    shots: int
    goals: int
    xg: float

    def adjust(self, xg: float) -> float:
        p = min(max(xg, _EPS), 1 - _EPS)
        return float(expit(logit(p) + self.delta))


def _prior_mean(prior: PlayerPrior, rating: float | None) -> float:
    if rating is None or prior.rating_coef == 0:
        return 0.0
    return prior.rating_coef * (rating - prior.rating_center)


def _newton(z: np.ndarray, y: np.ndarray, mu: float, sd: float) -> tuple[float, float]:
    inv_var = 1.0 / (sd * sd)
    d = mu
    for _ in range(50):
        p = expit(z + d)
        g = np.sum(y - p) - (d - mu) * inv_var
        h = -np.sum(p * (1 - p)) - inv_var
        step = g / h
        d -= step
        if abs(step) < 1e-9:
            break
    p = expit(z + d)
    return float(d), float(1.0 / math.sqrt(np.sum(p * (1 - p)) + inv_var))


def skill_from_shots(prior: PlayerPrior, xgs, goals, rating: float | None = None) -> Skill:
    """Exact posterior mode from shot-level history."""
    xg = np.clip(np.asarray(xgs, dtype=float), _EPS, 1 - _EPS)
    y = np.asarray(goals, dtype=float)
    mu = _prior_mean(prior, rating)
    d, sd = _newton(logit(xg), y, mu, prior.skill_sd)
    return Skill(d, sd, mu, int(len(xg)), int(y.sum()), float(xg.sum()))


def skill_from_totals(
    prior: PlayerPrior, shots: int, goals: int, xg: float, rating: float | None = None
) -> Skill:
    """Approximation from totals alone: every past shot is taken to be worth the average xG."""
    mu = _prior_mean(prior, rating)
    if shots == 0:
        return Skill(mu, prior.skill_sd, mu, 0, 0, 0.0)
    if goals > shots:
        raise ValueError("goals cannot exceed shots")
    mean = min(max(xg / shots, _EPS), 1 - _EPS)
    z = np.full(shots, logit(mean))
    y = np.zeros(shots)
    y[:goals] = 1.0
    d, sd = _newton(z, y, mu, prior.skill_sd)
    return Skill(d, sd, mu, shots, goals, xg)
