import json
import math

from football_xg.data import canonical, statsbomb, tagged, wyscout


def test_statsbomb_shot_conversion():
    events = [
        {"id": "p1", "type": {"name": "Pass"},
         "pass": {"through_ball": True, "height": {"name": "Ground Pass"}}},
        {"id": "s1", "type": {"name": "Shot"}, "location": [108.0, 40.0],
         "play_pattern": {"name": "Regular Play"}, "under_pressure": True,
         "shot": {"type": {"name": "Open Play"}, "body_part": {"name": "Left Foot"},
                  "outcome": {"name": "Goal"}, "key_pass_id": "p1", "statsbomb_xg": 0.31,
                  "freeze_frame": [
                      {"location": [118, 40], "teammate": False, "position": {"name": "Goalkeeper"}},
                      {"location": [112, 41], "teammate": False, "position": {"name": "Center Back"}},
                  ]}},
        {"id": "s2", "type": {"name": "Shot"}, "location": [108.0, 40.0],
         "play_pattern": {"name": "Other"},
         "shot": {"type": {"name": "Penalty"}, "body_part": {"name": "Right Foot"},
                  "outcome": {"name": "Saved"}}},
    ]
    a, b = statsbomb.shots_from_events(events, "m1")
    assert math.isclose(a.x, 94.5) and math.isclose(a.y, 34.0)
    assert a.body_part == "left_foot" and a.assist_type == "through_ball"
    assert a.is_goal and a.under_pressure and a.is_first_time is False
    assert a.reference_xg == 0.31
    assert a.freeze_frame[0].keeper and not a.freeze_frame[1].keeper
    assert b.situation == "penalty" and not b.is_goal and b.assist_type == "none"


def test_wyscout_shot_conversion():
    events = [
        {"id": 1, "matchId": 9, "matchPeriod": "1H", "eventSec": 10.0, "teamId": 5,
         "eventName": "Pass", "subEventName": "Cross", "tags": [{"id": 302}],
         "positions": [{"x": 80, "y": 10}]},
        {"id": 2, "matchId": 9, "matchPeriod": "1H", "eventSec": 12.0, "teamId": 5,
         "eventName": "Shot", "subEventName": "Shot", "tags": [{"id": 101}, {"id": 403}],
         "positions": [{"x": 90, "y": 50}, {"x": 100, "y": 50}]},
    ]
    (s,) = wyscout.shots_from_events(events)
    assert math.isclose(s.x, 94.5) and math.isclose(s.y, 34.0)
    assert s.body_part == "head" and s.assist_type == "cross" and s.is_goal
    assert s.match_id == "wy-9"


def _env(seq, op, payload):
    return json.dumps({"schema_version": "1.0", "seq": seq, "match_id": "M1", "source": "synthetic",
                       "op": op, "emitted_at": "2026-10-18T15:00:00.000Z",
                       "payload_type": "event", "payload": payload})


def test_canonical_applies_corrections(tmp_path):
    shot = {"event_id": "E2", "type": "shot", "team_id": "T_HOM", "x": 95.0, "y": 30.0,
            "outcome": "saved",
            "details": {"situation": "open_play", "body_part": "head", "assist_event_id": "E1",
                        "freeze_frame": [{"player_id": "P9", "team_id": "T_AWY", "x": 104, "y": 34}]}}
    pas = {"event_id": "E1", "type": "pass", "team_id": "T_HOM", "x": 80.0, "y": 10.0,
           "details": {"end_x": 95, "end_y": 30, "length_m": 25, "is_cross": True}}
    gone = {"event_id": "E3", "type": "shot", "team_id": "T_HOM", "x": 90.0, "y": 34.0,
            "outcome": "off_target", "details": {"situation": "open_play"}}
    lines = [_env(1, "create", pas), _env(2, "create", shot), _env(3, "create", gone),
             _env(4, "update", {**shot, "outcome": "goal"}), _env(5, "delete", {"event_id": "E3"})]
    f = tmp_path / "m.ndjson"
    f.write_text("\n".join(lines), "utf-8")
    (s,) = canonical.load_ndjson(f)
    assert s.is_goal and s.assist_type == "cross" and s.body_part == "head"
    assert s.freeze_frame[0].teammate is False and s.level == "synthetic"


def test_the_template_loads(registry):
    from pathlib import Path

    path = Path(__file__).parents[1] / "data" / "templates" / "tagged_shots.csv"
    shots = tagged.load_csv(path, registry)
    assert {s.level for s in shots} == {"amateur", "youth", "fc"}
    assert shots[-1].pitch.goal_width_m == 4.88


def test_tagged_row_without_match_id_is_rejected(tmp_path, registry):
    import pytest

    f = tmp_path / "t.csv"
    f.write_text("shot_id,match_id,level,x,y,outcome\nam-17,,amateur,92,30,goal\n", "utf-8")
    with pytest.raises(ValueError, match="am-17"):
        tagged.load_csv(f, registry)


def test_training_frame_refuses_labelled_shots_without_a_match(registry):
    import pytest

    from football_xg.features import build_frame
    from football_xg.shot import Shot

    with pytest.raises(ValueError, match="no match_id"):
        build_frame([Shot(id="s1", x=90, y=30, is_goal=True)], registry)
    # Prediction (no outcome) still works without one.
    assert len(build_frame([Shot(x=90, y=30)], registry)) == 1


def test_tagged_csv(tmp_path, registry):
    f = tmp_path / "t.csv"
    f.write_text(
        "match_id,level,x,y,body_part,situation,outcome,keeper_quality,surface,format\n"
        "a1,amateur,92,30,right_foot,open_play,goal,2,artificial,\n"
        "y1,youth,95,34,head,open_play,saved,,,7v7\n",
        "utf-8",
    )
    a, y = tagged.load_csv(f, registry)
    assert a.is_goal and a.attributes == {"keeper_quality": "2", "surface": "artificial"}
    assert not y.is_goal and y.attributes == {"format": "7v7"}
