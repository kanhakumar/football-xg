"""StatsBomb open data (https://github.com/statsbomb/open-data).

Licence: free for non-commercial use with attribution to StatsBomb (Hudl). Shots carry a
freeze frame (every visible player's position at the strike) and StatsBomb's own xG, which is
kept only as `reference_xg` for comparison and never used as a feature.

StatsBomb's pitch is 120 x 80 yards, the shooting team attacking toward x = 120, y = 0 at the
top. Canonical is 105 x 68 metres toward x = 105; y keeps its direction (the features are
symmetric in y).
"""

from __future__ import annotations

import json
import logging
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from ..shot import FreezePlayer, Shot

log = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SB_LENGTH, SB_WIDTH = 120.0, 80.0

_BODY = {"Right Foot": "right_foot", "Left Foot": "left_foot", "Head": "head"}
_SET_PIECE_PATTERNS = {"From Corner", "From Free Kick", "From Throw In"}


def _xy(loc) -> tuple[float, float]:
    x = min(max(loc[0] * 105.0 / SB_LENGTH, 0.0), 105.0)
    y = min(max(loc[1] * 68.0 / SB_WIDTH, 0.0), 68.0)
    return x, y


def _situation(event: dict) -> str:
    kind = event["shot"]["type"]["name"]
    if kind == "Penalty":
        return "penalty"
    if kind == "Free Kick":
        return "free_kick"
    if kind == "Corner":
        return "set_piece"
    pattern = event.get("play_pattern", {}).get("name", "")
    if pattern == "From Counter":
        return "counter"
    if pattern in _SET_PIECE_PATTERNS:
        return "set_piece"
    return "open_play"


def _assist(event: dict, by_id: dict) -> str:
    key = event["shot"].get("key_pass_id")
    if not key or key not in by_id:
        return "none"
    p = by_id[key].get("pass", {})
    if p.get("through_ball") or p.get("technique", {}).get("name") == "Through Ball":
        return "through_ball"
    if p.get("cut_back"):
        return "cutback"
    if p.get("cross"):
        return "cross"
    if p.get("type", {}).get("name") in {"Corner", "Free Kick", "Throw-in"}:
        return "set_piece"
    if p.get("height", {}).get("name") == "Ground Pass":
        return "ground_pass"
    return "high_pass"


def shots_from_events(events: list[dict], match_id: str, level: str = "pro") -> list[Shot]:
    by_id = {e["id"]: e for e in events}
    shots = []
    for e in events:
        if e.get("type", {}).get("name") != "Shot" or "location" not in e:
            continue
        s = e["shot"]
        x, y = _xy(e["location"])
        ff = None
        if s.get("freeze_frame"):
            ff = []
            for p in s["freeze_frame"]:
                px, py = _xy(p["location"])
                ff.append(FreezePlayer(
                    x=px, y=py, teammate=bool(p["teammate"]),
                    keeper=p.get("position", {}).get("name") == "Goalkeeper",
                ))
        shots.append(Shot(
            id=e["id"],
            match_id=str(match_id),
            level=level,
            x=x,
            y=y,
            body_part=_BODY.get(s.get("body_part", {}).get("name"), "other"),
            situation=_situation(e),
            # StatsBomb omits false booleans.
            is_first_time=bool(s.get("first_time", False)),
            under_pressure=bool(e.get("under_pressure", False)),
            assist_type=_assist(e, by_id),
            freeze_frame=ff,
            is_goal=s["outcome"]["name"] == "Goal",
            source="statsbomb",
            reference_xg=s.get("statsbomb_xg"),
            player=None,
        ))
    return shots


def load_dir(root: str | Path, level: str = "pro") -> list[Shot]:
    """Every events/<match_id>.json under root (the layout of the open-data repo's data/)."""
    root = Path(root)
    files = sorted((root / "events").glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no events/*.json under {root}")
    shots: list[Shot] = []
    for f in files:
        shots.extend(shots_from_events(json.loads(f.read_text("utf-8")), f.stem, level))
    log.info("statsbomb: %d shots from %d matches", len(shots), len(files))
    return shots


def _get(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https host)
            dest.write_bytes(r.read())
    return dest


def fetch(
    dest: str | Path,
    competitions: Iterable[tuple[int, int]] | None = None,
    max_matches: int | None = None,
) -> int:
    """Download competitions, matches and events into dest, mirroring the repo's data/ layout.

    `competitions` is a list of (competition_id, season_id); None means every one listed.
    Files already present are skipped, so an interrupted fetch resumes.
    """
    dest = Path(dest)
    comps = json.loads(_get(f"{BASE_URL}/competitions.json", dest / "competitions.json").read_text("utf-8"))
    wanted = set(competitions) if competitions else None
    count = 0
    for c in comps:
        key = (c["competition_id"], c["season_id"])
        if wanted is not None and key not in wanted:
            continue
        mpath = dest / "matches" / str(key[0]) / f"{key[1]}.json"
        matches = json.loads(_get(f"{BASE_URL}/matches/{key[0]}/{key[1]}.json", mpath).read_text("utf-8"))
        for m in matches:
            if max_matches is not None and count >= max_matches:
                return count
            mid = m["match_id"]
            _get(f"{BASE_URL}/events/{mid}.json", dest / "events" / f"{mid}.json")
            count += 1
        log.info("statsbomb: %s %s done (%d matches so far)",
                 c["competition_name"], c["season_name"], count)
    return count
