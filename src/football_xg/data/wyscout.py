"""Wyscout public dataset (Pappalardo et al., 2019, Scientific Data; CC BY 4.0).

https://figshare.com/collections/Soccer_match_event_dataset/4415000 : every event of the 2017/18
season in England, France, Germany, Italy and Spain, plus the 2018 World Cup and Euro 2016,
about 40,000 shots. There are no freeze frames, so those features stay missing and the model
uses its learned missing-value branch.

Positions are percentages (0-100) of the pitch, the acting team attacking toward x = 100.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..shot import Shot

log = logging.getLogger(__name__)

TAG_GOAL = 101
TAG_LEFT, TAG_RIGHT, TAG_HEAD_BODY = 401, 402, 403
TAG_COUNTER = 1901
TAG_THROUGH = 901
TAG_ASSIST, TAG_KEY_PASS = 301, 302

_SHOT_SUBEVENTS = {"Shot": "open_play", "Free kick shot": "free_kick", "Penalty": "penalty"}


def _tags(e: dict) -> set[int]:
    return {t["id"] for t in e.get("tags", [])}


def _assist(prev: dict | None, shooter_team: int) -> str | None:
    """The pass right before the shot, if it was the same team's key pass or assist."""
    if prev is None or prev.get("teamId") != shooter_team or prev.get("eventName") != "Pass":
        return None
    tags = _tags(prev)
    if not tags & {TAG_ASSIST, TAG_KEY_PASS}:
        return None
    sub = prev.get("subEventName", "")
    if TAG_THROUGH in tags:
        return "through_ball"
    if sub == "Cross":
        return "cross"
    if sub == "High pass":
        return "high_pass"
    return "ground_pass"


def shots_from_events(events: list[dict], level: str = "pro") -> list[Shot]:
    shots = []
    events = sorted(events, key=lambda e: (e["matchId"], e["matchPeriod"], e["eventSec"]))
    prev = None
    for e in events:
        sub = e.get("subEventName")
        if e.get("eventName") in {"Shot", "Free Kick"} and sub in _SHOT_SUBEVENTS and e.get("positions"):
            tags = _tags(e)
            pos = e["positions"][0]
            situation = _SHOT_SUBEVENTS[sub]
            if situation == "open_play" and TAG_COUNTER in tags:
                situation = "counter"
            body = (
                "head" if TAG_HEAD_BODY in tags
                else "left_foot" if TAG_LEFT in tags
                else "right_foot" if TAG_RIGHT in tags
                else None
            )
            shots.append(Shot(
                id=str(e["id"]),
                match_id=f"wy-{e['matchId']}",
                level=level,
                x=min(max(pos["x"], 0.0), 100.0) * 1.05,
                y=min(max(pos["y"], 0.0), 100.0) * 0.68,
                body_part=body,
                situation=situation,
                assist_type=_assist(prev, e["teamId"]) if situation in {"open_play", "counter"} else None,
                is_goal=TAG_GOAL in tags,
                source="wyscout",
            ))
        prev = e
    return shots


def load_files(paths: list[str | Path], level: str = "pro") -> list[Shot]:
    """events_<Competition>.json files from the dataset."""
    shots: list[Shot] = []
    for p in paths:
        events = json.loads(Path(p).read_text("utf-8"))
        got = shots_from_events(events, level)
        log.info("wyscout: %d shots from %s", len(got), p)
        shots.extend(got)
    return shots
