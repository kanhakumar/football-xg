import math

import numpy as np
import pytest
from scipy.special import expit

from football_xg.geometry import PitchSpec, shot_geometry
from football_xg.levels import LevelRegistry
from football_xg.shot import FreezePlayer, Shot

PRO = PitchSpec()


def true_logit(shot: Shot, shift: float = 0.0) -> float:
    """The ground truth the simulated shots are drawn from."""
    g = shot_geometry(shot.x, shot.y, PRO)
    z = -1.0 - 0.13 * g.distance_m + 1.5 * g.angle_rad + shift
    if shot.body_part == "head":
        z -= 0.8
    if shot.assist_type == "through_ball":
        z += 0.6
    if shot.freeze_frame:
        cone = sum(1 for p in shot.freeze_frame if not p.teammate and not p.keeper and p.x > shot.x
                   and abs(p.y - shot.y) < 4)
        z -= 0.35 * cone
    return z


def simulate(n: int, level: str = "pro", seed: int = 0, shift: float = 0.0, matches: int = 0,
             freeze: bool = True, attrs=None) -> list[Shot]:
    rng = np.random.default_rng(seed)
    matches = matches or max(10, n // 25)
    shots = []
    for i in range(n):
        x = float(105 - abs(rng.gamma(2.2, 7.0)))
        x = min(max(x, 60.0), 104.5)
        y = float(np.clip(rng.normal(34, 9), 1, 67))
        ff = None
        if freeze and rng.random() < 0.7:
            ff = [FreezePlayer(x=104.0, y=34.0 + rng.normal(0, 1), teammate=False, keeper=True)]
            for _ in range(rng.integers(0, 5)):
                ff.append(FreezePlayer(x=float(np.clip(x + rng.uniform(0, 12), 0, 105)),
                                       y=float(np.clip(y + rng.normal(0, 5), 0, 68)),
                                       teammate=False, keeper=False))
        s = Shot(
            id=f"{level}-{seed}-{i}", match_id=f"{level}-m{i % matches}", level=level, x=x, y=y,
            body_part=rng.choice(["right_foot", "left_foot", "head"], p=[0.5, 0.3, 0.2]),
            situation="open_play",
            assist_type=rng.choice(["none", "ground_pass", "through_ball", "cross"]),
            freeze_frame=ff, attributes=dict(attrs or {}), source="sim",
        )
        s.is_goal = bool(rng.random() < expit(true_logit(s, shift)))
        shots.append(s)
    return shots


@pytest.fixture(scope="session")
def registry() -> LevelRegistry:
    return LevelRegistry.load()


@pytest.fixture
def approx():
    return lambda a, b, tol=1e-6: math.isclose(a, b, abs_tol=tol)
