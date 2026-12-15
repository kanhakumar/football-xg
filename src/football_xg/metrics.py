"""Evaluation: how good and how honest the probabilities are."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def log_loss(y, p) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def auc(y, p) -> float | None:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def reliability(y, p, bins=(0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0000001)) -> list[dict]:
    """Predicted against observed goal rate in xG bands."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append(
                {
                    "band": f"{lo:.2f}-{min(hi, 1):.2f}",
                    "shots": int(m.sum()),
                    "mean_xg": round(float(p[m].mean()), 4),
                    "goal_rate": round(float(y[m].mean()), 4),
                }
            )
    return out


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(p) == 0:
        return float("nan")
    order = np.argsort(p)
    err = 0.0
    for chunk in np.array_split(order, min(n_bins, len(p))):
        err += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return float(err / len(p))


def report(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    base = np.full_like(p, y.mean()) if len(y) else p
    return {
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": round(float(p.sum()), 2),
        "log_loss": round(log_loss(y, p), 5),
        "log_loss_constant": round(log_loss(y, base), 5),
        "brier": round(brier(y, p), 5),
        "auc": None if (a := auc(y, p)) is None else round(a, 4),
        "ece": round(ece(y, p), 5),
        "reliability": reliability(y, p),
    }
