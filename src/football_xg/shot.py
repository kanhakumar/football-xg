"""The shot record every loader produces and the API accepts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .geometry import PitchSpec

BodyPart = Literal["right_foot", "left_foot", "head", "other"]
Situation = Literal["open_play", "counter", "set_piece", "free_kick", "penalty"]
AssistType = Literal[
    "none", "ground_pass", "high_pass", "through_ball", "cross", "cutback", "set_piece"
]


class FreezePlayer(BaseModel):
    """A player's position when the shot was struck (canonical frame)."""

    x: float = Field(ge=0, le=105)
    y: float = Field(ge=0, le=68)
    teammate: bool
    keeper: bool | None = None


class Pitch(BaseModel):
    length_m: float = Field(gt=0, le=130)
    width_m: float = Field(gt=0, le=100)
    goal_width_m: float = Field(gt=0, le=10)
    goal_height_m: float = Field(default=2.44, gt=0, le=4)

    def spec(self) -> PitchSpec:
        return PitchSpec(self.length_m, self.width_m, self.goal_width_m, self.goal_height_m)


class PlayerRecord(BaseModel):
    """What is known about the shooter. Totals are over past shots (excluding this one)."""

    id: str | None = None
    shots: int = Field(default=0, ge=0)
    goals: int = Field(default=0, ge=0)
    xg: float = Field(default=0.0, ge=0)
    rating: float | None = None


class Shot(BaseModel):
    """One shot. Coordinates are canonical: 105 x 68, attacking toward x = 105.

    Only `x`, `y` and `level` are required; anything else that is missing is treated as unknown
    and the model uses what it has.
    """

    id: str | None = None
    match_id: str | None = None
    level: str = "pro"
    x: float = Field(ge=0, le=105)
    y: float = Field(ge=0, le=68)
    body_part: BodyPart | None = None
    situation: Situation = "open_play"
    is_first_time: bool | None = None
    under_pressure: bool | None = None
    assist_type: AssistType | None = None
    freeze_frame: list[FreezePlayer] | None = None
    pitch: Pitch | None = None
    attributes: dict[str, float | str | None] = Field(default_factory=dict)
    player: PlayerRecord | None = None
    # Training and evaluation only.
    is_goal: bool | None = None
    source: str | None = None
    reference_xg: float | None = Field(default=None, description="A provider's own xG, for comparison")
