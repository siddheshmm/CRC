#!/usr/bin/env python3
"""Pygame simulator and MQTT display for Reservoir Egg Catcher (3 or 5 lanes)."""
from __future__ import annotations

import argparse
import json
import threading

from game import LANES_3, LANES_5, LANES, EggCatcherGame
from simulate import make_controller, play_graphical
from ui_renderer import UIRenderer


class Telemetry:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest: dict | None = None

    def update(self, payload: dict) -> None:
        with self.lock:
            self.latest = payload

    def snapshot(self) -> dict | None:
        with self.lock:
            return None if self.latest is None else dict(self.latest)


def run_live(args) -> int:
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise SystemExit("paho-mqtt is required for live display; install it with `pip install paho-mqtt pygame`.") from exc
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("pygame is required for the graphical display; install it with `pip install pygame`.") from exc

    telemetry = Telemetry()
    topic = f"pioreactor/{args.unit}/{args.experiment}/reservoir_egg_catcher/last_slot"
    client = mqtt.Client()

    def on_connect(mqtt_client, _userdata, _flags, rc, *_extra):
        if int(rc) == 0:
            print(f"Connected to MQTT at {args.host}:{args.port}; waiting for {topic}")
            mqtt_client.subscribe(topic)
        else:
            print(f"MQTT connection failed (code {rc}); simulation is not started automatically.")

    def on_message(_client, _userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
            telemetry.update(payload)
            print(
                f"Egg {payload.get('egg_number')} | egg={payload.get('egg_lane')} "
                f"basket={payload.get('basket_before')} -> {payload.get('action')} -> "
                f"{payload.get('basket_lane')} | {payload.get('egg_result') or payload.get('readout_status')} | "
                f"score {payload.get('caught', 0)}:{payload.get('missed', 0)}"
            )
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            print(f"Ignored malformed telemetry: {exc}")

    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(args.host, args.port, keepalive=45)
    except OSError as exc:
        raise SystemExit(f"MQTT connect failed for {args.host}:{args.port}: {exc}") from exc
    client.loop_start()

    pygame.init()
    width, height = 900, 540
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Reservoir Egg Catcher")
    clock = pygame.time.Clock()
    renderer = UIRenderer(width, height)
    floor_y = height - 90
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False

        data = telemetry.snapshot()
        active_lanes = tuple(data.get("lanes", LANES_5)) if data else (LANES_5 if args.lanes == 5 else LANES_3)
        num_l = len(active_lanes)
        lane_x = [width * (i + 1) / (num_l + 1) for i in range(num_l)]
        basket_w = min(42, int((width / (num_l + 1)) * 0.40))

        egg_lane = None
        basket_lane = None
        if data:
            egg_str = data.get("egg_lane", active_lanes[num_l // 2])
            basket_str = data.get("basket_lane", active_lanes[0])
            egg_lane = active_lanes.index(egg_str) if egg_str in active_lanes else 0
            basket_lane = active_lanes.index(basket_str) if basket_str in active_lanes else 0

        renderer.draw_arena(
            screen, lane_x, floor_y, active_lanes,
            highlight_egg_lane=egg_lane,
            highlight_basket_lane=basket_lane,
        )

        if data:
            steps = max(1, int(data.get("steps_per_egg", 4)))
            step = int(data.get("fall_step", 0))

            renderer.draw_hen(screen, lane_x[egg_lane], y=75)

            egg_y = 95 + (floor_y - 120) * min(1.0, step / steps)
            renderer.draw_egg(screen, lane_x[egg_lane], egg_y, trail=True)

            renderer.draw_basket(screen, lane_x[basket_lane], floor_y, bw=basket_w)

            renderer.draw_header(
                screen,
                data.get("egg_number", 0),
                data.get("max_eggs", 0),
                data.get("caught", 0),
                data.get("missed", 0),
                title="Reservoir Egg Catcher",
            )

            ratio_val = float(data["second_ratio"]) if data.get("second_ratio") is not None else None
            renderer.draw_footer_telemetry(
                screen,
                hen_lane_name=str(data.get("egg_lane", "—")),
                basket_before=str(data.get("basket_before", "—")),
                basket_after=str(data.get("basket_lane", "—")),
                action=str(data.get("action", "")),
                phase=str(data.get("phase", data.get("readout_status", "waiting"))),
                ratio_val=ratio_val,
                acid_ml=float(data.get("dose_acid_ml", 0)),
                base_ml=float(data.get("dose_base_ml", 0)),
                egg_result=str(data.get("egg_result", "")),
            )
        else:
            renderer.draw_header(screen, 0, args.eggs, 0, 0, title="RESERVOIR EGG CATCHER (OFFLINE)")
            wait_msg = renderer.font_main.render("Waiting for Pioreactor game job to publish telemetry…", True, (230, 240, 250))
            sub_msg = renderer.font_small.render("Start 'pio run reservoir_egg_catcher' on the unit, or run locally with '--sim'", True, (139, 212, 227))
            screen.blit(wait_msg, (width / 2 - wait_msg.get_width() / 2, height / 2 - 20))
            screen.blit(sub_msg, (width / 2 - sub_msg.get_width() / 2, height / 2 + 10))

        pygame.display.flip()
        clock.tick(30)

    client.loop_stop()
    client.disconnect()
    pygame.quit()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", action="store_true", help="Run a local game; otherwise connect to live MQTT telemetry.")
    parser.add_argument("--lanes", type=int, choices=(3, 5), default=5, help="Number of lanes (default: 5)")
    parser.add_argument("--controller", choices=("heuristic", "random", "frozen45", "frozen46"), default="heuristic")
    parser.add_argument("--eggs", type=int, default=10)
    parser.add_argument("--steps-to-impact", type=int, default=None,
                        help="Simulation decisions per egg (default: lane_count - 1)")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--hen-lane", default=None)
    parser.add_argument("--basket-start", default=None)
    parser.add_argument("--readout-deadband", type=float, default=0.005)
    parser.add_argument("--legacy-features", default=None)
    parser.add_argument("--tick-s", type=float, default=0.55)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--unit", default="pioreactor01")
    parser.add_argument("--experiment", default="Egg Catcher")
    args = parser.parse_args()

    if not args.sim:
        return run_live(args)

    active_lanes = LANES_5 if args.lanes == 5 else LANES_3
    steps_to_impact = (
        len(active_lanes) - 1 if args.steps_to_impact is None else args.steps_to_impact
    )
    controller, label = make_controller(args.controller, args.seed, args.readout_deadband, args.legacy_features)
    hen_idx = active_lanes.index(args.hen_lane) if args.hen_lane in active_lanes else None
    basket_idx = active_lanes.index(args.basket_start) if args.basket_start in active_lanes else None

    game = EggCatcherGame(
        total_eggs=args.eggs,
        steps_to_impact=steps_to_impact,
        seed=args.seed,
        hen_lane=hen_idx,
        basket_start=basket_idx,
        lanes=active_lanes,
    )
    play_graphical(game, controller, f"{label} ({args.lanes} lanes)", args.tick_s)
    print(f"Caught {game.caught}/{args.eggs}; missed {game.missed}/{args.eggs}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
