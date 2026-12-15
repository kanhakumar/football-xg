"""Level registry: what each level of football looks like and how it is trained."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .geometry import PitchSpec


@dataclass(frozen=True)
class Attribute:
    name: str
    type: str  # "numeric" | "categorical"
    center: float = 0.0
    scale: float = 1.0
    values: tuple[str, ...] = ()
    baseline: str | None = None

    def columns(self) -> list[str]:
        if self.type == "numeric":
            return [self.name]
        return [f"{self.name}={v}" for v in self.values if v != self.baseline]

    def encode(self, value: Any) -> list[float]:
        """Encode one value; missing or unknown means typical (all zeros)."""
        if self.type == "numeric":
            if value is None or value == "":
                return [0.0]
            return [(float(value) - self.center) / self.scale]
        v = None if value is None else str(value)
        return [1.0 if v == c else 0.0 for c in self.values if c != self.baseline]


@dataclass(frozen=True)
class PlayerPrior:
    skill_sd: float
    rating_center: float
    rating_coef: float


@dataclass(frozen=True)
class Level:
    name: str
    description: str
    pitch: PitchSpec
    pitch_attribute: str | None
    independent_min_shots: int
    transfer_from: str | None
    prior_intercept: float
    prior_strength: float
    penalty_mean: float
    penalty_strength: float
    player: PlayerPrior
    attributes: tuple[Attribute, ...] = field(default_factory=tuple)

    def attribute_columns(self) -> list[str]:
        return [c for a in self.attributes for c in a.columns()]

    def encode_attributes(self, attrs: dict[str, Any]) -> list[float]:
        return [x for a in self.attributes for x in a.encode(attrs.get(a.name))]


class LevelRegistry:
    def __init__(self, levels: dict[str, Level], presets: dict[str, PitchSpec]):
        self.levels = levels
        self.presets = presets

    def __getitem__(self, name: str) -> Level:
        try:
            return self.levels[name]
        except KeyError:
            raise KeyError(f"unknown level '{name}'; known: {sorted(self.levels)}") from None

    def __contains__(self, name: str) -> bool:
        return name in self.levels

    def names(self) -> list[str]:
        return list(self.levels)

    def pitch_for(self, level: str, attrs: dict[str, Any], override: PitchSpec | None) -> PitchSpec:
        """Explicit pitch, else the preset an attribute names (youth format), else the level's."""
        if override is not None:
            return override
        lv = self[level]
        if lv.pitch_attribute and attrs.get(lv.pitch_attribute) in self.presets:
            return self.presets[attrs[lv.pitch_attribute]]
        return lv.pitch

    @classmethod
    def load(cls, path: str | Path | None = None) -> LevelRegistry:
        if path is None:
            text = resources.files("football_xg").joinpath("levels.yaml").read_text("utf-8")
        else:
            text = Path(path).read_text("utf-8")
        raw = yaml.safe_load(text)
        presets = {k: PitchSpec(**v) for k, v in raw["pitch_presets"].items()}
        levels = {}
        for name, d in raw["levels"].items():
            pitch = d.get("pitch", "11v11")
            levels[name] = Level(
                name=name,
                description=d.get("description", ""),
                pitch=presets[pitch] if isinstance(pitch, str) else PitchSpec(**pitch),
                pitch_attribute=d.get("pitch_attribute"),
                independent_min_shots=int(d.get("independent_min_shots", 3000)),
                transfer_from=d.get("transfer_from"),
                prior_intercept=float(d["prior"]["intercept"]),
                prior_strength=float(d["prior"]["strength"]),
                penalty_mean=float(d["penalty"]["mean"]),
                penalty_strength=float(d["penalty"]["strength"]),
                player=PlayerPrior(**d["player"]),
                attributes=tuple(
                    Attribute(
                        name=a["name"],
                        type=a["type"],
                        center=float(a.get("center", 0.0)),
                        scale=float(a.get("scale", 1.0)),
                        values=tuple(str(v) for v in a.get("values", [])),
                        baseline=None if a.get("baseline") is None else str(a["baseline"]),
                    )
                    for a in d.get("attributes", [])
                ),
            )
        for lv in levels.values():
            if lv.transfer_from and lv.transfer_from not in levels:
                raise ValueError(f"{lv.name}: transfer_from '{lv.transfer_from}' is not a level")
        return cls(levels, presets)
