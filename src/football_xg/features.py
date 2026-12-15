"""Shots to model features.

Base features describe the chance itself and mean the same thing at every level. Missing values
stay NaN: LightGBM learns where to send them, so a shot with no freeze frame still gets a fair
score instead of one built on made-up defenders.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .geometry import PitchSpec, distance_point_to_segment, in_triangle, posts, shot_geometry
from .levels import LevelRegistry
from .shot import Shot

ASSISTS = ["through_ball", "cross", "cutback", "high_pass", "set_piece"]  # baseline: none / ground

BASE_FEATURES = [
    "distance_m",
    "angle_rad",
    "dx_m",
    "abs_dy_m",
    "is_header",
    "is_other_body",
    "is_counter",
    "is_set_piece",
    "is_free_kick",
    "is_first_time",
    "under_pressure",
    *[f"assist_{a}" for a in ASSISTS],
    "ff_defenders_in_cone",
    "ff_defenders_within_3m",
    "ff_nearest_defender_m",
    "ff_gk_dist_to_line_m",
    "ff_gk_off_shot_line_m",
    "ff_gk_in_cone",
]

# Further from goal is never better; a wider goal mouth is never worse. Every geometric feature
# is constrained: an unconstrained dx or dy would let trees raise xG for a shot further out.
MONOTONE = {"distance_m": -1, "angle_rad": 1, "dx_m": -1, "abs_dy_m": -1}


def _flag(v: bool | None) -> float:
    return math.nan if v is None else float(v)


def _freeze_features(shot: Shot, pitch: PitchSpec, sx: float, sy: float) -> dict[str, float]:
    keys = [f for f in BASE_FEATURES if f.startswith("ff_")]
    if not shot.freeze_frame:
        return dict.fromkeys(keys, math.nan)
    scale_x = pitch.length_m / 105.0
    scale_y = pitch.width_m / 68.0
    opp = [(p.x * scale_x, p.y * scale_y, p.keeper) for p in shot.freeze_frame if not p.teammate]
    p1, p2 = posts(pitch)
    goal_c = (pitch.length_m, pitch.width_m / 2)

    keeper = next(((x, y) for x, y, k in opp if k), None)
    if keeper is None and not any(k is False for *_, k in opp):
        # No keeper flagged: take the opponent nearest the goal's centre, if one is close to it.
        near = min(opp, key=lambda o: math.dist(o[:2], goal_c), default=None)
        if near is not None and math.dist(near[:2], goal_c) <= 8.0:
            keeper = near[:2]
    outfield = [(x, y) for x, y, _ in opp if keeper is None or (x, y) != keeper]

    shooter = (sx, sy)
    dists = [math.dist(shooter, d) for d in outfield]
    out = {
        "ff_defenders_in_cone": float(sum(in_triangle(d, shooter, p1, p2) for d in outfield)),
        "ff_defenders_within_3m": float(sum(d <= 3.0 for d in dists)),
        "ff_nearest_defender_m": min(dists) if dists else 30.0,
        "ff_gk_dist_to_line_m": math.nan,
        "ff_gk_off_shot_line_m": math.nan,
        "ff_gk_in_cone": math.nan,
    }
    if keeper is not None:
        out["ff_gk_dist_to_line_m"] = max(pitch.length_m - keeper[0], 0.0)
        out["ff_gk_off_shot_line_m"] = distance_point_to_segment(keeper, shooter, goal_c)
        out["ff_gk_in_cone"] = float(in_triangle(keeper, shooter, p1, p2))
    return out


def shot_features(shot: Shot, registry: LevelRegistry) -> dict[str, float]:
    pitch = registry.pitch_for(
        shot.level, shot.attributes, shot.pitch.spec() if shot.pitch else None
    )
    g = shot_geometry(shot.x, shot.y, pitch)
    bp = shot.body_part
    row = {
        "distance_m": g.distance_m,
        "angle_rad": g.angle_rad,
        "dx_m": g.dx_m,
        "abs_dy_m": g.abs_dy_m,
        "is_header": math.nan if bp is None else float(bp == "head"),
        "is_other_body": math.nan if bp is None else float(bp == "other"),
        "is_counter": float(shot.situation == "counter"),
        "is_set_piece": float(shot.situation == "set_piece"),
        "is_free_kick": float(shot.situation == "free_kick"),
        "is_first_time": _flag(shot.is_first_time),
        "under_pressure": _flag(shot.under_pressure),
    }
    for a in ASSISTS:
        row[f"assist_{a}"] = (
            math.nan if shot.assist_type is None else float(shot.assist_type == a)
        )
    sx = shot.x / 105.0 * pitch.length_m
    sy = shot.y / 68.0 * pitch.width_m
    row.update(_freeze_features(shot, pitch, sx, sy))
    return row


def build_frame(shots: list[Shot], registry: LevelRegistry) -> pd.DataFrame:
    """One row per shot: base features plus bookkeeping columns.

    A labelled shot (training) must name its match: an invented id would be a group of one, and
    shots from one game could then land in both the training and the test set. Unlabelled shots
    (prediction) never meet a split, so they get a placeholder.
    """
    rows = []
    for i, s in enumerate(shots):
        if not s.match_id and s.is_goal is not None:
            raise ValueError(f"shot {s.id or i!r} has an outcome but no match_id; training needs one")
        r = shot_features(s, registry)
        r["_idx"] = i
        r["level"] = s.level
        r["match_id"] = s.match_id or f"_unknown_{i}"
        r["source"] = s.source or "unknown"
        r["is_penalty"] = s.situation == "penalty"
        r["is_goal"] = np.nan if s.is_goal is None else float(s.is_goal)
        r["reference_xg"] = np.nan if s.reference_xg is None else s.reference_xg
        rows.append(r)
    cols = [*BASE_FEATURES, "_idx", "level", "match_id", "source", "is_penalty", "is_goal",
            "reference_xg"]
    return pd.DataFrame(rows, columns=cols)


def attribute_matrix(shots: list[Shot], level: str, registry: LevelRegistry) -> np.ndarray:
    lv = registry[level]
    width = len(lv.attribute_columns())
    if width == 0:
        return np.zeros((len(shots), 0))
    return np.array([lv.encode_attributes(s.attributes) for s in shots], dtype=float)
