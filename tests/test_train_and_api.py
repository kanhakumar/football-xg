import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

from football_xg.api import create_app
from football_xg.model import XgModel
from football_xg.shot import Shot
from football_xg.train import train

from .conftest import simulate, true_logit


@pytest.fixture(scope="module")
def trained(registry):
    pro = simulate(8000, "pro", seed=1, matches=320)
    amateur = simulate(800, "amateur", seed=2, shift=0.6, matches=40)
    fc = simulate(4000, "fc", seed=3, shift=1.0, matches=160, attrs={"difficulty": "world_class"})
    pens = [Shot(id=f"pen{i}", match_id=f"pro-m{i}", x=94, y=34, situation="penalty",
                 is_goal=i % 10 < 8) for i in range(50)]
    return train(pro + amateur + fc + pens, registry, seed=7)


def test_each_level_gets_the_right_strategy(trained):
    model, rep = trained
    assert rep["levels"]["pro"]["strategy"] == "independent"
    assert rep["levels"]["fc"]["strategy"] == "independent"  # enough shots of its own
    assert rep["levels"]["amateur"]["strategy"] == "transfer"
    assert rep["levels"]["amateur"]["base"] == "pro"
    assert rep["levels"]["youth"]["strategy"] == "prior"
    assert set(model.boosters) == {"pro", "fc"}


def test_model_beats_formula_and_constant_on_held_out_matches(trained):
    _, rep = trained
    t = rep["levels"]["pro"]["test"]
    assert t["model"]["log_loss"] < t["model"]["log_loss_constant"]
    assert t["model"]["log_loss"] < t["formula"]["log_loss"]
    assert t["model"]["auc"] > 0.75
    assert t["model"]["ece"] < 0.03


def test_amateur_shift_is_learned_with_partial_pooling(trained):
    _, rep = trained
    shift = rep["levels"]["amateur"]["calibrator"]["intercept"]
    assert 0.25 < shift < 1.0  # true shift 0.6, prior 0.3


def test_predictions_track_the_truth(trained):
    model, _ = trained
    shots = simulate(3000, "pro", seed=99)
    p = model.predict(shots)
    truth = expit(np.array([true_logit(s) for s in shots]))
    assert np.corrcoef(p, truth)[0, 1] > 0.9
    assert abs(p.mean() - truth.mean()) < 0.015


def test_penalties_use_the_level_rate(trained):
    model, _ = trained
    (p,) = model.predict([Shot(x=94, y=34, situation="penalty")])
    assert 0.76 < p < 0.8


def test_save_and_load_give_identical_predictions(trained, registry, tmp_path):
    model, _ = trained
    model.save(tmp_path)
    again = XgModel.load(tmp_path, registry)
    shots = simulate(200, "amateur", seed=5) + simulate(200, "youth", seed=6, attrs={"format": "7v7"})
    assert np.allclose(model.predict(shots), again.predict(shots))


def test_untrained_service_answers_with_the_formula(registry):
    client = TestClient(create_app(XgModel.untrained(registry)))
    r = client.post("/v1/xg", json={"shots": [{"x": 94, "y": 34, "level": "pro"}]})
    assert r.status_code == 200
    item = r.json()["shots"][0]
    assert item["basis"] == "prior/fallback_formula"
    assert 0.05 < item["xg"] < 0.3


def test_api(trained):
    model, _ = trained
    client = TestClient(create_app(model))
    assert client.get("/health").json()["status"] == "ok"
    assert "fc" in client.get("/v1/levels").json()
    assert client.get("/v1/model").json()["levels"]["amateur"]["strategy"] == "transfer"

    r = client.post("/v1/xg", json={"shots": [
        {"id": "a", "x": 95, "y": 34, "level": "fc", "attributes": {"difficulty": "legendary"},
         "player": {"shots": 120, "goals": 40, "xg": 25, "rating": 90}},
    ]})
    item = r.json()["shots"][0]
    assert item["player_adjusted_xg"] > item["xg"]

    assert client.post("/v1/xg", json={"shots": [{"x": 95, "y": 34, "level": "nope"}]}).status_code == 400

    r = client.post("/v1/xg/canonical", json={"level": "pro", "events": [
        {"event_id": "E1", "type": "shot", "team_id": "T", "x": 95.0, "y": 34.0,
         "details": {"situation": "open_play", "body_part": "right_foot"}}]})
    assert r.status_code == 200 and r.json()["shots"][0]["event_id"] == "E1"

    r = client.post("/v1/players/skill", json={"level": "pro",
                                               "player": {"shots": 100, "goals": 18, "xg": 11}})
    assert r.json()["delta"] > 0
