"""HTTP API.

GET  /health
GET  /v1/levels                 levels, their attributes and pitch
GET  /v1/model                  model version and, per level, its strategy and training size
POST /v1/xg                     shots in this service's format
POST /v1/xg/canonical           football-decipher canonical shot events, unchanged
POST /v1/players/skill          a player's finishing skill from their record
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .data.canonical import shot_from_event
from .levels import LevelRegistry
from .model import XgModel
from .players import skill_from_totals
from .shot import PlayerRecord, Shot

log = logging.getLogger(__name__)

MAX_SHOTS = 5000


class XgRequest(BaseModel):
    shots: list[Shot] = Field(max_length=MAX_SHOTS)


class CanonicalRequest(BaseModel):
    level: str = "pro"
    events: list[dict] = Field(max_length=MAX_SHOTS, description="Canonical shot events")
    context: list[dict] = Field(
        default_factory=list, description="Other events (e.g. assist passes) the shots refer to"
    )


class SkillRequest(BaseModel):
    level: str = "pro"
    player: PlayerRecord


def load_model(registry: LevelRegistry, model_dir: str | None) -> XgModel:
    if model_dir and (Path(model_dir) / "model.json").exists():
        log.info("loading model from %s", model_dir)
        return XgModel.load(model_dir, registry)
    log.warning("no trained model at %r: serving the fallback formula with level priors", model_dir)
    return XgModel.untrained(registry)


def create_app(model: XgModel | None = None, registry: LevelRegistry | None = None) -> FastAPI:
    registry = registry or (model.registry if model else LevelRegistry.load())
    model = model or load_model(registry, os.environ.get("XG_MODEL_DIR", "models/latest"))
    app = FastAPI(title="football-xg", version=__version__)

    def check_level(level: str):
        if level not in registry:
            raise HTTPException(400, f"unknown level '{level}'; known: {registry.names()}")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model.meta.get("version")}

    @app.get("/v1/levels")
    def levels():
        return {
            name: {
                "description": lv.description,
                "pitch": vars(lv.pitch),
                "attributes": [
                    {k: v for k, v in vars(a).items() if v not in (None, (), "")}
                    for a in lv.attributes
                ],
            }
            for name, lv in registry.levels.items()
        }

    @app.get("/v1/model")
    def model_info():
        return {
            "meta": model.meta,
            "levels": {
                n: {"strategy": lm.strategy, "basis": model.basis(n), "train_shots": lm.train_shots,
                    "penalty_rate": round(lm.penalty_rate, 4)}
                for n, lm in model.levels.items()
            },
        }

    @app.post("/v1/xg")
    def xg(req: XgRequest):
        for s in req.shots:
            check_level(s.level)
        return {"model": model.meta.get("version"), "shots": model.explain(req.shots)}

    @app.post("/v1/xg/canonical")
    def xg_canonical(req: CanonicalRequest):
        check_level(req.level)
        by_id = {e["event_id"]: e for e in [*req.context, *req.events] if "event_id" in e}
        try:
            shots = [shot_from_event(e, by_id, level=req.level) for e in req.events]
        except (KeyError, ValueError) as e:
            raise HTTPException(422, f"bad canonical event: {e}") from e
        out = model.explain(shots)
        return {"model": model.meta.get("version"),
                "shots": [{"event_id": s.id, **{k: v for k, v in o.items() if k != "id"}}
                          for s, o in zip(shots, out, strict=True)]}

    @app.post("/v1/players/skill")
    def player_skill(req: SkillRequest):
        check_level(req.level)
        p = req.player
        if p.goals > p.shots:
            raise HTTPException(422, "goals cannot exceed shots")
        s = skill_from_totals(registry[req.level].player, p.shots, p.goals, p.xg, p.rating)
        return {
            "id": p.id,
            "delta": round(s.delta, 4),
            "sd": round(s.sd, 4),
            "prior_mean": round(s.prior_mean, 4),
            "example": {"xg_0.10": round(s.adjust(0.10), 4), "xg_0.30": round(s.adjust(0.30), 4)},
        }

    return app
