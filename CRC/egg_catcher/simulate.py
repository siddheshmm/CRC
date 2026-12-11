#!/usr/bin/env python3
"""Run the egg-catching game with a software, random, or legacy-readout controller (3 or 5 lanes)."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import random
import sys
import time

from game import ACTIONS, LANES_3, LANES_5, LANES, EggCatcherGame, GameState, target_action
from legacy_frozen_replay import frozen_action_stream
from ui_renderer import UIRenderer

ROOT = Path(__file__).resolve().parents[2]
Controller = Callable[[GameState], str]


def make_controller(name: str, seed: int, deadband: float, features: str | None) -> tuple[Controller, str]:
    rng = random.Random(seed)
    if name == "heuristic":
        return lambda state: target_action(state.egg_lane, state.basket_lane), "Rule-based reference"
    if name == "random":
        return lambda _state: rng.choice(ACTIONS), "Random-action baseline"
    frozen_seed = int(name.removeprefix("frozen"))
    actions, metadata = frozen_action_stream(
        ROOT, frozen_seed, Path(features) if features else None, deadband
    )
    index = 0

    def replay(_state: GameState) -> str:
        nonlocal index
        action = actions[index % len(actions)]
        index += 1
        return action

    provenance = "zero-shot" if frozen_seed == 45 else "same-seed replay"
    return replay, f"Legacy NARMA-2 seed {frozen_seed} ({provenance}, exploratory playback)"


def play_headless(game: EggCatcherGame, controller: Controller) -> None:
    while not game.finished:
        game.step(controller(game.state()))


def play_graphical(game: EggCatcherGame, controller: Controller, label: str, tick_s: float) -> None:
    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError("Pygame is required for --show; install it with `pip install pygame`.") from exc

    pygame.init()
    width, height = 900, 540
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Reservoir Egg Catcher")
    clock = pygame.time.Clock()
    renderer = UIRenderer(width, height)
    floor_y = height - 90
    running = True
    last_turn = time.monotonic()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False

        if not game.finished and time.monotonic() - last_turn >= tick_s:
            game.step(controller(game.state()))
            last_turn = time.monotonic()

        state = game.state()
        lanes = state.lanes
        num_l = len(lanes)
        lane_x = [width * (i + 1) / (num_l + 1) for i in range(num_l)]
        basket_w = min(42, int((width / (num_l + 1)) * 0.40))

        renderer.draw_arena(
            screen, lane_x, floor_y, lanes,
            highlight_egg_lane=state.egg_lane,
            highlight_basket_lane=state.basket_lane,
        )

        renderer.draw_hen(screen, lane_x[state.egg_lane], y=75)

        egg_y = 95 + (floor_y - 120) * (state.fall_step / state.steps_to_impact)
        renderer.draw_egg(screen, lane_x[state.egg_lane], egg_y, trail=True)

        renderer.draw_basket(screen, lane_x[state.basket_lane], floor_y, bw=basket_w)

        renderer.draw_header(
            screen,
            state.egg_number,
            state.total_eggs,
            state.caught,
            state.missed,
            title="Reservoir Egg Catcher",
        )

        renderer.draw_footer_telemetry(
            screen,
            hen_lane_name=lanes[state.egg_lane],
            basket_before=lanes[state.basket_lane],
            basket_after=lanes[state.basket_lane],
            action=state.last_action,
            phase="SIMULATION",
            ratio_val=None,
            acid_ml=0.0,
            base_ml=0.0,
            egg_result=state.last_result,
        )

        if game.finished:
            overlay = renderer.font_title.render("Game Complete! Press Q to close", True, (35, 65, 95))
            screen.blit(overlay, (width / 2 - overlay.get_width() / 2, height / 2 - 20))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, choices=(3, 5), default=5, help="Number of lanes (default: 5)")
    parser.add_argument("--controller", choices=("heuristic", "random", "frozen45", "frozen46"), default="heuristic")
    parser.add_argument("--eggs", type=int, default=10)
    parser.add_argument("--steps-to-impact", type=int, default=None,
                        help="Decisions per egg (default: lane_count - 1, enough for an edge-to-edge catch)")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--hen-lane", default=None, help="Fixed hen lane (e.g. center, far_left, etc.)")
    parser.add_argument("--basket-start", default=None, help="Initial basket lane")
    parser.add_argument("--readout-deadband", type=float, default=0.005)
    parser.add_argument("--legacy-features", default=None, help="Aligned feature CSV for historical readout replay.")
    parser.add_argument("--show", action="store_true", help="Open the Pygame simulation window.")
    parser.add_argument("--tick-s", type=float, default=0.55, help="Seconds per simulated controller decision.")
    args = parser.parse_args()

    active_lanes = LANES_5 if args.lanes == 5 else LANES_3
    lane_index = {name: i for i, name in enumerate(active_lanes)}
    hen_lane = lane_index[args.hen_lane] if args.hen_lane in lane_index else None
    basket_start = lane_index[args.basket_start] if args.basket_start in lane_index else None

    controller, label = make_controller(args.controller, args.seed, args.readout_deadband, args.legacy_features)
    steps_to_impact = (
        len(active_lanes) - 1 if args.steps_to_impact is None else args.steps_to_impact
    )
    game = EggCatcherGame(
        total_eggs=args.eggs,
        steps_to_impact=steps_to_impact,
        seed=args.seed,
        hen_lane=hen_lane,
        basket_start=basket_start,
        lanes=active_lanes,
    )

    if args.show:
        play_graphical(game, controller, f"{label} ({args.lanes} lanes)", args.tick_s)
    else:
        play_headless(game, controller)

    print(f"Controller: {label} ({args.lanes} lanes)")
    print(f"Seed: {args.seed} | Eggs: {args.eggs} | Decisions per egg: {steps_to_impact}")
    print(f"Caught: {game.caught}/{args.eggs} | Missed: {game.missed}/{args.eggs} | Catch rate: {game.caught / args.eggs:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
