"""Hand-tagged shots (amateur, youth, EA Sports FC) from CSV.

See data/templates/tagged_shots.csv. Coordinates are canonical: tag the spot on a 105 x 68
picture of the pitch, attacking right; the real pitch size comes from the level, the youth
`format`, or the optional pitch columns. Any column named after one of the level's attributes
(keeper_quality, surface, difficulty, ...) is passed through as that attribute.
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..levels import LevelRegistry
from ..shot import Pitch, PlayerRecord, Shot

_OUTCOME_GOAL = {"goal", "1", "true", "yes", "y"}
_BOOL = {"1": True, "true": True, "yes": True, "y": True,
         "0": False, "false": False, "no": False, "n": False}


def _opt(v: str | None) -> str | None:
    v = (v or "").strip()
    return v or None


def _bool(v: str | None) -> bool | None:
    v = _opt(v)
    return None if v is None else _BOOL[v.lower()]


def load_csv(path: str | Path, registry: LevelRegistry, default_level: str | None = None,
             source: str = "tagged") -> list[Shot]:
    shots = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            shot_id = _opt(row.get("shot_id")) or f"{Path(path).stem}-{n}"
            if _opt(row.get("match_id")) is None:
                raise ValueError(f"{path}:{n}: shot {shot_id} has no match_id; every shot needs one")
            try:
                level = _opt(row.get("level")) or default_level
                if level is None:
                    raise ValueError("no level column and no default level")
                lv = registry[level]
                attrs = {a.name: _opt(row.get(a.name)) for a in lv.attributes
                         if _opt(row.get(a.name)) is not None}
                pitch = None
                if _opt(row.get("pitch_length_m")):
                    pitch = Pitch(
                        length_m=float(row["pitch_length_m"]),
                        width_m=float(row["pitch_width_m"]),
                        goal_width_m=float(row["goal_width_m"]),
                        goal_height_m=float(_opt(row.get("goal_height_m")) or 2.44),
                    )
                player = None
                if _opt(row.get("player_id")) or _opt(row.get("player_rating")):
                    rating = _opt(row.get("player_rating"))
                    player = PlayerRecord(id=_opt(row.get("player_id")),
                                          rating=None if rating is None else float(rating))
                outcome = _opt(row.get("outcome"))
                shots.append(Shot(
                    id=shot_id,
                    match_id=_opt(row.get("match_id")),
                    level=level,
                    x=float(row["x"]),
                    y=float(row["y"]),
                    body_part=_opt(row.get("body_part")),
                    situation=_opt(row.get("situation")) or "open_play",
                    is_first_time=_bool(row.get("is_first_time")),
                    under_pressure=_bool(row.get("under_pressure")),
                    assist_type=_opt(row.get("assist_type")),
                    pitch=pitch,
                    attributes=attrs,
                    player=player,
                    is_goal=None if outcome is None else outcome.lower() in _OUTCOME_GOAL,
                    source=source,
                ))
            except Exception as e:  # report the line, keep the cause
                raise ValueError(f"{path}:{n}: {e}") from e
    return shots
