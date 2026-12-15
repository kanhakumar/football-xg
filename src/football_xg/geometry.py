"""Pitch geometry.

Shots arrive in football-decipher's canonical frame: a 105 x 68 pitch where the shooting team
attacks toward x = 105 and y runs from 0 to 68. That frame is proportional: a youth 7v7 shot
tagged at (95, 34) is 10/105 of the pitch length from goal. Geometry turns it into real metres
on the actual pitch, so distance and angle are measured against the goal that was really there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CANON_LENGTH = 105.0
CANON_WIDTH = 68.0


@dataclass(frozen=True)
class PitchSpec:
    length_m: float = 105.0
    width_m: float = 68.0
    goal_width_m: float = 7.32
    goal_height_m: float = 2.44


def to_metres(x: float, y: float, pitch: PitchSpec) -> tuple[float, float]:
    """Canonical (105 x 68) coordinates to metres on the real pitch."""
    return x / CANON_LENGTH * pitch.length_m, y / CANON_WIDTH * pitch.width_m


@dataclass(frozen=True)
class ShotGeometry:
    distance_m: float
    angle_rad: float
    dx_m: float
    abs_dy_m: float


def goal_angle(dx: float, dy: float, goal_width: float) -> float:
    """Angle the goal mouth subtends at the shooter, in radians (0 to pi).

    dx is the distance to the goal line, dy the lateral offset from the goal's centre.
    """
    half = goal_width / 2
    angle = math.atan2(goal_width * dx, dx * dx + dy * dy - half * half)
    return angle + math.pi if angle < 0 else angle


def shot_geometry(x: float, y: float, pitch: PitchSpec) -> ShotGeometry:
    xm, ym = to_metres(x, y, pitch)
    dx = max(pitch.length_m - xm, 0.0)
    dy = ym - pitch.width_m / 2
    return ShotGeometry(
        distance_m=math.hypot(dx, dy),
        angle_rad=goal_angle(dx, dy, pitch.goal_width_m),
        dx_m=dx,
        abs_dy_m=abs(dy),
    )


def posts(pitch: PitchSpec) -> tuple[tuple[float, float], tuple[float, float]]:
    """The two posts, in metres."""
    c = pitch.width_m / 2
    h = pitch.goal_width_m / 2
    return (pitch.length_m, c - h), (pitch.length_m, c + h)


def in_triangle(p: tuple[float, float], a, b, c) -> bool:
    """Whether p lies inside (or on) triangle abc."""

    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    has_neg = d1 < 0 or d2 < 0 or d3 < 0
    has_pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_neg and has_pos)


def distance_point_to_segment(p, a, b) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    vx, vy = bx - ax, by - ay
    seg2 = vx * vx + vy * vy
    t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))
