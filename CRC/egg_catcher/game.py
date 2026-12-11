"""Discrete three-lane or five-lane egg-catching game and controller helpers."""
from __future__ import annotations

from dataclasses import dataclass
import random

LANES_3 = ("left", "center", "right")
LANES_5 = ("far_left", "mid_left", "center", "mid_right", "far_right")
LANES = LANES_5  # Default to 5 lanes for enhanced chemical separability
ACTIONS = ("left", "stay", "right")


@dataclass
class GameState:
    egg_number: int
    egg_lane: int
    basket_lane: int
    fall_step: int
    steps_to_impact: int
    caught: int
    missed: int
    total_eggs: int
    finished: bool
    last_action: str = "—"
    last_result: str = ""
    lanes: tuple[str, ...] = LANES_5


class EggCatcherGame:
    """A vertical egg drop with 3 or 5 lanes and one basket move per decision."""

    def __init__(
        self,
        total_eggs: int = 10,
        steps_to_impact: int | None = None,
        seed: int = 53,
        hen_lane: int | None = None,
        basket_start: int | None = None,
        lanes: tuple[str, ...] = LANES_5,
    ) -> None:
        self.lanes = tuple(lanes)
        if len(self.lanes) < 2:
            raise ValueError("The game requires at least two lanes")
        if total_eggs < 1:
            raise ValueError("total_eggs must be positive")
        if steps_to_impact is None:
            steps_to_impact = len(self.lanes) - 1
        if steps_to_impact < len(self.lanes) - 1:
            raise ValueError(
                f"steps_to_impact must be at least {len(self.lanes) - 1} to allow an edge-to-edge catch"
            )
        if hen_lane is not None and hen_lane not in range(len(self.lanes)):
            raise ValueError(f"hen_lane must be in range 0..{len(self.lanes) - 1}")
        if basket_start is not None and basket_start not in range(len(self.lanes)):
            raise ValueError(f"basket_start must be in range 0..{len(self.lanes) - 1}")
        self.rng = random.Random(seed)
        self.seed = seed
        self.total_eggs = total_eggs
        self.steps_to_impact = steps_to_impact
        self.fixed_hen_lane = hen_lane
        self.basket_start = basket_start
        self.caught = 0
        self.missed = 0
        self.egg_number = 1
        edge_choices = (0, len(self.lanes) - 1)
        self.basket_lane = basket_start if basket_start is not None else self.rng.choice(edge_choices)
        self.egg_lane = self._next_egg_lane()
        self.fall_step = 0
        self.finished = False
        self.last_action = "—"
        self.last_result = ""

    def _next_egg_lane(self) -> int:
        return self.fixed_hen_lane if self.fixed_hen_lane is not None else self.rng.randrange(len(self.lanes))

    def state(self) -> GameState:
        return GameState(
            egg_number=self.egg_number,
            egg_lane=self.egg_lane,
            basket_lane=self.basket_lane,
            fall_step=self.fall_step,
            steps_to_impact=self.steps_to_impact,
            caught=self.caught,
            missed=self.missed,
            total_eggs=self.total_eggs,
            finished=self.finished,
            last_action=self.last_action,
            last_result=self.last_result,
            lanes=self.lanes,
        )

    def step(self, action: str) -> GameState:
        """Apply left/stay/right, move at most one lane, and advance the egg one step."""
        if self.finished:
            return self.state()
        action = str(action).strip().lower()
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}; expected one of {ACTIONS}")
        delta = {"left": -1, "stay": 0, "right": 1}[action]
        self.basket_lane = min(len(self.lanes) - 1, max(0, self.basket_lane + delta))
        self.fall_step += 1
        self.last_action = action
        self.last_result = ""
        if self.fall_step >= self.steps_to_impact:
            if self.basket_lane == self.egg_lane:
                self.caught += 1
                self.last_result = "caught"
            else:
                self.missed += 1
                self.last_result = "missed"
            if self.egg_number >= self.total_eggs:
                self.finished = True
            else:
                self.egg_number += 1
                self.egg_lane = self._next_egg_lane()
                self.fall_step = 0
        return self.state()


def target_action(egg_lane: int, basket_lane: int) -> str:
    """Geometric reference policy: move one lane toward the egg or stay aligned."""
    if egg_lane < basket_lane:
        return "left"
    if egg_lane > basket_lane:
        return "right"
    return "stay"
