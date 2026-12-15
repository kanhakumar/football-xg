import math

from football_xg.features import BASE_FEATURES, build_frame, shot_features
from football_xg.geometry import PitchSpec, goal_angle, shot_geometry
from football_xg.shot import FreezePlayer, Shot


def test_penalty_spot_geometry():
    g = shot_geometry(105 - 11, 34, PitchSpec())
    assert math.isclose(g.distance_m, 11.0)
    assert math.isclose(g.angle_rad, 2 * math.atan(3.66 / 11), rel_tol=1e-9)


def test_angle_on_the_goal_line():
    assert math.isclose(goal_angle(0.0, 1.0, 7.32), math.pi)  # between the posts
    assert goal_angle(0.0, 6.0, 7.32) == 0.0  # beside the goal


def test_youth_format_shrinks_the_pitch_and_goal(registry):
    s = Shot(level="youth", x=95, y=34, attributes={"format": "7v7"})
    f = shot_features(s, registry)
    assert math.isclose(f["distance_m"], 10 / 105 * 55)
    pro = shot_features(Shot(level="youth", x=95, y=34), registry)
    assert pro["distance_m"] > f["distance_m"]


def test_missing_inputs_stay_missing(registry):
    f = shot_features(Shot(x=90, y=30), registry)
    for k in ["is_header", "is_first_time", "under_pressure", "assist_through_ball",
              "ff_defenders_in_cone", "ff_gk_dist_to_line_m"]:
        assert math.isnan(f[k]), k


def test_freeze_frame_cone_and_keeper(registry):
    ff = [
        FreezePlayer(x=103, y=34, teammate=False),  # unflagged: taken as keeper (near goal)
        FreezePlayer(x=95, y=34, teammate=False),  # in the cone
        FreezePlayer(x=95, y=60, teammate=False),  # outside it
        FreezePlayer(x=95, y=34.5, teammate=True),  # teammates never count
    ]
    f = shot_features(Shot(x=88, y=34, freeze_frame=ff), registry)
    assert f["ff_defenders_in_cone"] == 1
    assert math.isclose(f["ff_gk_dist_to_line_m"], 2.0)
    assert f["ff_gk_in_cone"] == 1
    assert math.isclose(f["ff_nearest_defender_m"], 7.0)


def test_frame_has_every_feature(registry):
    df = build_frame([Shot(x=90, y=30, match_id="m1", is_goal=True)], registry)
    assert set(BASE_FEATURES) <= set(df.columns)
    assert df.loc[0, "is_goal"] == 1.0
