"""football-decipher's canonical feed (NDJSON envelopes, schema/canonical.schema.json).

Creates, updates and deletes are applied in order, so a corrected shot is read in its final form.
Coordinates are already canonical.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..shot import FreezePlayer, Shot

_SITUATION = {
    "open_play": "open_play",
    "counter": "counter",
    "set_piece": "set_piece",
    "free_kick": "free_kick",
    "penalty": "penalty",
}


def _assist(pass_event: dict | None) -> str:
    if pass_event is None:
        return "none"
    d = pass_event.get("details") or {}
    if d.get("is_through_ball"):
        return "through_ball"
    if d.get("is_cross"):
        return "cross"
    if d.get("pass_type") in {"corner", "free_kick", "throw_in"}:
        return "set_piece"
    if d.get("height") == "high":
        return "high_pass"
    return "ground_pass"


def shot_from_event(
    event: dict, events_by_id: dict[str, dict] | None = None, match_id: str | None = None,
    level: str = "pro", source: str = "canonical",
) -> Shot:
    """One canonical `shot` event to a Shot. The assist pass is looked up when it is known."""
    if event.get("type") != "shot":
        raise ValueError(f"event {event.get('event_id')} is a {event.get('type')}, not a shot")
    d = event.get("details") or {}
    team = event.get("team_id")
    ff = None
    if d.get("freeze_frame"):
        ff = [FreezePlayer(x=p["x"], y=p["y"], teammate=p["team_id"] == team)
              for p in d["freeze_frame"]]
    assist_id = d.get("assist_event_id")
    assist = None
    if assist_id is None:
        assist = "none"
    elif events_by_id is not None:
        assist = _assist(events_by_id.get(assist_id))
    outcome = event.get("outcome")
    return Shot(
        id=event.get("event_id"),
        match_id=match_id,
        level=level,
        x=event["x"],
        y=event["y"],
        body_part=d.get("body_part"),
        situation=_SITUATION.get(d.get("situation", "open_play"), "open_play"),
        is_first_time=d.get("is_first_time"),
        under_pressure=event.get("under_pressure"),
        assist_type=assist,
        freeze_frame=ff,
        is_goal=None if outcome is None else outcome == "goal",
        source=source,
    )


def load_ndjson(path: str | Path, level: str = "synthetic", source: str = "synthetic") -> list[Shot]:
    """All shots of one or more matches, after corrections."""
    by_match: dict[str, dict[str, dict]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            env = json.loads(line)
            if env.get("payload_type") not in {"event", "delete"}:
                continue
            store = by_match.setdefault(env["match_id"], {})
            payload = env.get("payload") or {}
            if env.get("op") == "delete" or env.get("payload_type") == "delete":
                store.pop(payload.get("event_id") or payload.get("target_id"), None)
            else:
                store[payload["event_id"]] = payload
    shots = []
    for mid, store in by_match.items():
        for ev in store.values():
            if ev.get("type") == "shot" and ev.get("x") is not None:
                shots.append(shot_from_event(ev, store, mid, level, source))
    return shots
