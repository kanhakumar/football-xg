import numpy as np
import pytest
from scipy.special import expit

from football_xg.calibration import Calibrator, penalty_rate
from football_xg.levels import PlayerPrior
from football_xg.players import skill_from_shots, skill_from_totals


def test_calibrator_with_no_data_is_its_prior():
    c = Calibrator([], prior_intercept=0.3, prior_strength=25)
    assert np.allclose(c.apply(np.array([-2.0, 0.0]), np.zeros((2, 0))), [-1.7, 0.3])


def test_calibrator_learns_a_shift_with_enough_data_and_resists_with_little():
    rng = np.random.default_rng(1)

    def data(n):
        z = rng.normal(-2.2, 1.0, n)
        y = (rng.random(n) < expit(z + 0.8)).astype(float)
        return z, y

    z, y = data(20000)
    big = Calibrator([], 0.0, 25).fit(z, np.zeros((len(z), 0)), y)
    assert abs(big.theta[0] - 0.8) < 0.1 and abs(big.theta[1] - 1.0) < 0.1

    z, y = data(30)
    small = Calibrator([], 0.0, 25).fit(z, np.zeros((len(z), 0)), y)
    assert abs(small.theta[0]) < 0.4  # pulled toward the prior


def test_calibrator_learns_attribute_effect():
    rng = np.random.default_rng(2)
    n = 20000
    z = rng.normal(-2.2, 1.0, n)
    keeper = rng.normal(0, 1, n)
    y = (rng.random(n) < expit(z - 0.5 * keeper)).astype(float)
    c = Calibrator(["keeper_quality"], 0.0, 2).fit(z, keeper.reshape(-1, 1), y)
    assert abs(c.theta[2] + 0.5) < 0.08


def test_penalty_rate_moves_with_data():
    assert penalty_rate(0.76, 200, 0, 0) == pytest.approx(0.76)
    assert penalty_rate(0.76, 30, 90, 100) > 0.85


PRIOR = PlayerPrior(skill_sd=0.3, rating_center=75, rating_coef=0.03)


def test_skill_without_history_is_the_rating_prior():
    s = skill_from_totals(PRIOR, 0, 0, 0.0, rating=85)
    assert s.delta == pytest.approx(0.3)
    assert skill_from_totals(PRIOR, 0, 0, 0.0).adjust(0.2) == pytest.approx(0.2)


def test_overperformer_is_shrunk():
    s = skill_from_totals(PRIOR, shots=20, goals=6, xg=2.0)
    assert 0 < s.delta < np.log((6 / 20) / (1 - 6 / 20)) - np.log(0.1 / 0.9)
    big = skill_from_totals(PRIOR, shots=400, goals=60, xg=40.0)
    assert big.delta > s.delta and big.sd < s.sd


def test_shot_level_and_totals_agree_roughly():
    rng = np.random.default_rng(3)
    xg = rng.uniform(0.03, 0.4, 300)
    goals = rng.random(300) < expit(np.log(xg / (1 - xg)) + 0.3)
    a = skill_from_shots(PRIOR, xg, goals)
    b = skill_from_totals(PRIOR, 300, int(goals.sum()), float(xg.sum()))
    assert abs(a.delta - b.delta) < 0.1
