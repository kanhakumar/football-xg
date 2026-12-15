"""Level calibrator: logit(xG) = a + b * z + w . attributes, with z the base model's logit.

Fitted by penalised maximum likelihood with a Gaussian prior centred on (a0, 1, 0...), so with no
data the level gets its prior shift and with plenty of data the fit is driven by its own shots.
This is partial pooling: a level with 200 tagged shots borrows most of its shape from the model
it transfers from and only learns the shift its data clearly supports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass
class Calibrator:
    columns: list[str]
    prior_intercept: float
    prior_strength: float
    theta: np.ndarray = field(default=None)  # type: ignore[assignment]
    n_train: int = 0

    def __post_init__(self):
        if self.theta is None:
            self.theta = self.prior_mean.copy()
        self.theta = np.asarray(self.theta, dtype=float)

    @property
    def prior_mean(self) -> np.ndarray:
        return np.array([self.prior_intercept, 1.0] + [0.0] * len(self.columns))

    @staticmethod
    def _design(z: np.ndarray, attrs: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float).reshape(-1, 1)
        return np.hstack([np.ones_like(z), z, attrs.reshape(len(z), -1)])

    def fit(self, z: np.ndarray, attrs: np.ndarray, y: np.ndarray, weight=None) -> Calibrator:
        X = self._design(z, attrs)
        y = np.asarray(y, dtype=float)
        w = np.ones_like(y) if weight is None else np.asarray(weight, dtype=float)
        m = self.prior_mean
        lam = self.prior_strength

        def objective(th):
            eta = X @ th
            nll = np.sum(w * (np.logaddexp(0.0, eta) - y * eta))
            grad = X.T @ (w * (expit(eta) - y))
            d = th - m
            return nll + 0.5 * lam * d @ d, grad + lam * d

        res = minimize(objective, m.copy(), jac=True, method="L-BFGS-B")
        self.theta = res.x
        self.n_train = int(len(y))
        return self

    def apply(self, z: np.ndarray, attrs: np.ndarray) -> np.ndarray:
        return self._design(z, attrs) @ self.theta

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "prior_intercept": self.prior_intercept,
            "prior_strength": self.prior_strength,
            "theta": self.theta.tolist(),
            "n_train": self.n_train,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Calibrator:
        return cls(
            columns=list(d["columns"]),
            prior_intercept=d["prior_intercept"],
            prior_strength=d["prior_strength"],
            theta=np.array(d["theta"]),
            n_train=d.get("n_train", 0),
        )


def penalty_rate(prior_mean: float, prior_strength: float, goals: int, taken: int) -> float:
    """Beta-binomial posterior mean of a level's penalty conversion."""
    a = prior_mean * prior_strength + goals
    b = (1 - prior_mean) * prior_strength + (taken - goals)
    return a / (a + b)
