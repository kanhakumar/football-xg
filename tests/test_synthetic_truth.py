"""The Phase 2 script's copy of football-decipher's goal rule (Actions.scala, `shoot`)."""

import importlib.util
import math
from pathlib import Path

import pytest

from football_xg.shot import Shot

_spec = importlib.util.spec_from_file_location(
    "synthetic_recovery", Path(__file__).parents[1] / "scripts" / "synthetic_recovery.py"
)
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)


def test_open_play_rule():
    s = Shot(x=94, y=34, body_part="right_foot")  # 11 m, central
    assert sr.generator_truth(s) == pytest.approx(0.46 * math.exp(-11 / 7) + 0.02)


def test_header_and_cap():
    head = Shot(x=94, y=34, body_part="head")
    assert sr.generator_truth(head) == pytest.approx((0.46 * math.exp(-11 / 7) + 0.02) * 0.6)
    on_line = Shot(x=105, y=34, body_part="right_foot")
    assert sr.generator_truth(on_line) == pytest.approx(0.48)  # below the 0.9 cap


def test_fixed_situations():
    assert sr.generator_truth(Shot(x=80, y=30, situation="free_kick")) == 0.07
    assert sr.generator_truth(Shot(x=94, y=34, situation="penalty")) == 0.76
