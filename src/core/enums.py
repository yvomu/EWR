from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


PhaseType = Literal["front3", "receive", "late"]
PlayerMode = Literal["role", "player_id"]
ExperimentMode = Literal["self_player"]


PHASE_TO_ID = {
    "front": 0,
    "front3": 0,
    "receive": 2,
    "late": 1,
}

ID_TO_PHASE = {v: k for k, v in PHASE_TO_ID.items()}


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    mode: ExperimentMode
    description: str = ""