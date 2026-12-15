"""Moving a shot away from goal never raises its xG (plan Phase 1.1)."""

import math

import numpy as np
import pytest

from football_xg.shot import Shot
from football_xg.train import train

from .conftest import simulate

GOAL = (105.0, 34.0)
TOL = 1e-9


@pytest.fixture(scope="module")
def model(registry):
    m, _ = train(simulate(4000, "pro", seed=11, matches=160), registry, seed=3, test_fraction=0)
    assert "pro" in m.boosters
    return m


def _starts(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return [(float(rng.uniform(70, 104)), float(rng.uniform(5, 63))) for _ in range(n)]


def _xg(model, points):
    return model.predict([Shot(x=x, y=y, level="pro", body_part="right_foot", assist_type="none")
                          for x, y in points])


def test_stepping_away_from_goal_centre_never_raises_xg(model):
    for x0, y0 in _starts():
        ux, uy = x0 - GOAL[0], y0 - GOAL[1]
        norm = math.hypot(ux, uy)
        ux, uy = ux / norm, uy / norm
        path = [(x0 + k * ux, y0 + k * uy) for k in range(11)]
        path = [(x, y) for x, y in path if 0 <= x <= 105 and 0 <= y <= 68]
        p = _xg(model, path)
        assert np.all(np.diff(p) <= TOL), (x0, y0, p)


def test_moving_sideways_at_fixed_depth_never_raises_xg(model):
    for x0, y0 in _starts(seed=1):
        side = 1.0 if y0 >= GOAL[1] else -1.0
        path = [(x0, y0 + side * k) for k in range(11)]
        path = [(x, y) for x, y in path if 0 <= y <= 68]
        p = _xg(model, path)
        assert np.all(np.diff(p) <= TOL), (x0, y0, p)
