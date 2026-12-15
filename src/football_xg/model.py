"""The xG model: one component per level.

Each level has a strategy, decided at training time from its own data:
- independent: a LightGBM model trained only on this level's shots, plus a light calibrator that
  learns the level's attributes;
- transfer: the model of the level it transfers from (pro), corrected by a calibrator fitted on
  this level's shots with partial pooling;
- prior: no data yet, so the transferred model shifted by the level's prior.
If no model at all is trained, the analytic formula football-decipher uses today is the base.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit

from . import __version__
from .calibration import Calibrator
from .features import BASE_FEATURES, attribute_matrix, build_frame
from .levels import LevelRegistry
from .players import skill_from_totals
from .shot import Shot


def fallback_logit(frame) -> np.ndarray:
    """football-decipher's hand-set formula (core Enrich.xg), as a logit."""
    d = frame["distance_m"].to_numpy(dtype=float)
    a = frame["angle_rad"].to_numpy(dtype=float)
    p = expit(-1.75 - 0.11 * d + 1.3 * a)
    header = np.where(frame["is_header"].to_numpy(dtype=float) == 1.0, 0.6, 1.0)
    fk = np.where(frame["is_free_kick"].to_numpy(dtype=float) == 1.0, 0.8, 1.0)
    return logit(np.clip(p * header * fk, 1e-6, 1 - 1e-6))


@dataclass
class LevelModel:
    level: str
    strategy: str  # independent | transfer | prior
    base: str | None  # level whose booster supplies z; None means the analytic fallback
    calibrator: Calibrator
    penalty_rate: float
    train_shots: int = 0


@dataclass
class XgModel:
    registry: LevelRegistry
    levels: dict[str, LevelModel]
    boosters: dict[str, lgb.Booster] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ---- construction -------------------------------------------------------------------

    @classmethod
    def untrained(cls, registry: LevelRegistry) -> XgModel:
        """Fallback formula plus each level's prior; what the service runs before training."""
        levels = {
            name: LevelModel(
                level=name,
                strategy="prior",
                base=None,
                calibrator=Calibrator(lv.attribute_columns(), lv.prior_intercept, lv.prior_strength),
                penalty_rate=lv.penalty_mean,
            )
            for name, lv in registry.levels.items()
        }
        return cls(registry, levels, {}, {"version": "untrained", "package": __version__})

    # ---- prediction ---------------------------------------------------------------------

    def basis(self, level: str) -> str:
        lm = self.levels[level]
        base = "fallback_formula" if lm.base is None else f"lightgbm:{lm.base}"
        return f"{lm.strategy}/{base}"

    def base_logit(self, base: str | None, frame) -> np.ndarray:
        if base is None or base not in self.boosters:
            return fallback_logit(frame)
        return self.boosters[base].predict(frame[BASE_FEATURES], raw_score=True)

    def predict(self, shots: list[Shot]) -> np.ndarray:
        if not shots:
            return np.zeros(0)
        for s in shots:
            self.registry[s.level]  # raises on an unknown level
        frame = build_frame(shots, self.registry)
        out = np.zeros(len(shots))
        for level, idx in frame.groupby("level").groups.items():
            lm = self.levels[level]
            rows = frame.loc[idx]
            pos = rows["_idx"].to_numpy()
            pen = rows["is_penalty"].to_numpy(dtype=bool)
            out[pos[pen]] = lm.penalty_rate
            if (~pen).any():
                open_rows = rows[~pen]
                z = self.base_logit(lm.base, open_rows)
                attrs = attribute_matrix([shots[i] for i in pos[~pen]], level, self.registry)
                out[pos[~pen]] = expit(lm.calibrator.apply(z, attrs))
        return out

    def explain(self, shots: list[Shot]) -> list[dict]:
        """xG, the player-adjusted xG when a player record is given, and how it was computed."""
        xg = self.predict(shots)
        result = []
        for s, p in zip(shots, xg, strict=True):
            item = {
                "id": s.id,
                "level": s.level,
                "xg": round(float(p), 4),
                "basis": "penalty_rate" if s.situation == "penalty" else self.basis(s.level),
            }
            if s.player is not None:
                prior = self.registry[s.level].player
                r = s.player
                skill = skill_from_totals(prior, r.shots, r.goals, r.xg, r.rating)
                item["player_adjusted_xg"] = round(skill.adjust(float(p)), 4)
                item["player_skill"] = {"delta": round(skill.delta, 4), "sd": round(skill.sd, 4)}
            result.append(item)
        return result

    # ---- persistence --------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for name, booster in self.boosters.items():
            booster.save_model(str(d / f"booster_{name}.txt"))
        doc = {
            "meta": self.meta,
            "features": BASE_FEATURES,
            "levels": {
                name: {
                    "strategy": lm.strategy,
                    "base": lm.base,
                    "calibrator": lm.calibrator.to_dict(),
                    "penalty_rate": lm.penalty_rate,
                    "train_shots": lm.train_shots,
                }
                for name, lm in self.levels.items()
            },
        }
        (d / "model.json").write_text(json.dumps(doc, indent=2), "utf-8")

    @classmethod
    def load(cls, directory: str | Path, registry: LevelRegistry) -> XgModel:
        d = Path(directory)
        doc = json.loads((d / "model.json").read_text("utf-8"))
        if doc["features"] != BASE_FEATURES:
            raise ValueError("model was trained on a different feature set; retrain it")
        model = cls.untrained(registry)
        model.meta = doc["meta"]
        for name, ld in doc["levels"].items():
            if name not in registry:
                continue
            cal = Calibrator.from_dict(ld["calibrator"])
            if cal.columns != registry[name].attribute_columns():
                raise ValueError(f"level '{name}' attributes changed since training; retrain")
            model.levels[name] = LevelModel(
                name, ld["strategy"], ld["base"], cal, ld["penalty_rate"], ld["train_shots"]
            )
        for f in d.glob("booster_*.txt"):
            model.boosters[f.stem.removeprefix("booster_")] = lgb.Booster(model_file=str(f))
        return model


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def isfinite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))
