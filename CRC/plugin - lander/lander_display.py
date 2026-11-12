#!/usr/bin/env python3
"""
lander_display.py — 2D Lunar Lander Flight Simulator & Real-Time HUD.
Supports both Live Pioreactor Chemical Autopilot (MQTT) and Interactive Simulator.

Controls:
  - [A] Toggle Autopilot (Chemical Reservoir Autopilot vs. Manual Pilot)
  - [Up Arrow] / [W] Manual Thruster Burn
  - [Left / Right Arrow] / [A / D] Manual Attitude Steering
  - [R] Restart Mission
  - [Esc] / [Q] Quit
"""

import argparse
import json
import math
import random
import sys
import threading
import time
import numpy as np

try:
    import pygame
except ImportError:
    pygame = None

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None


class Particle:
    def __init__(self, x, y, vx, vy, color, radius, lifetime, p_type="fire"):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.color = color
        self.radius = radius
        self.lifetime = lifetime
        self.age = 0
        self.p_type = p_type

    def update(self):
        self.x += self.vx
        self.y += self.vy
        if self.p_type == "debris":
            self.vy += 0.15 # gravity on debris
        self.age += 1
        return self.age < self.lifetime

    def draw(self, surface):
        alpha = max(0, 1.0 - (self.age / self.lifetime))
        r = max(1, int(self.radius * alpha))
        if self.p_type == "fire":
            # fade from yellow to orange/red
            c = (
                min(255, int(self.color[0])),
                max(0, int(self.color[1] * alpha)),
                max(0, int(self.color[2] * alpha * 0.5))
            )
            pygame.draw.circle(surface, c, (int(self.x), int(self.y)), r)
        elif self.p_type == "smoke":
            c = (int(100 * alpha), int(100 * alpha), int(110 * alpha))
            pygame.draw.circle(surface, c, (int(self.x), int(self.y)), r)
        else:
            pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), r)


class LunarLanderGame:
    def __init__(self, width=960, height=640, is_sim=True):
        self.width = width
        self.height = height
        self.is_sim = is_sim
        self.autopilot = True

        # Lunar surface height profile
        self.terrain = []
        self.pad_x = 480
        self.pad_w = 120
        self.pad_y = 520
        self._generate_terrain()

        # Spacecraft 2D Physics
        self.mission = 1
        self.safe_landings = 0
        self.crashes = 0
        self.x = 200.0
        self.y = 80.0
        self.target_x = 200.0
        self.target_y = 80.0
        self.live_alt = 100.0
        self.vx = 0.0
        self.vy = 0.0
        self.angle = 0.0 # degrees from vertical
        self.thrust = 0.0 # m/s^2
        self.fuel = 100.0
        self.status = "STANDBY" if not is_sim else "FLYING" # STANDBY, FLYING, LANDED_SAFE, CRASHED
        self.v_safe_y = 2.2 # max safe vertical touchdown speed (m/s)
        self.v_safe_x = 1.8 # max safe lateral skid speed (m/s)
        self.angle_safe = 22.0 # max safe touchdown tilt angle (deg)
        self.crash_reason = ""
        self.screen_shake = 0

        # Chemical Reservoir Telemetry
        self.r555_480 = 1.48
        self.dose_pump = "none"
        self.dose_vol = 0.0
        self.r_history = [1.48] * 40
        self.slot_counter = 0
        self.chem_timer = 0.0

        # Visuals
        self.particles = []
        self.stars = [(random.randint(0, width), random.randint(0, height - 150)) for _ in range(100)]
        self.flag_deployed = False

    def _generate_terrain(self, target_pad_x=None, target_pad_w=115.0):
        """Generates rugged lunar craters with one flat landing pad at a new location each mission."""
        if target_pad_x is not None:
            self.pad_x = float(target_pad_x)
            self.pad_w = float(target_pad_w)
        else:
            self.pad_x = float(random.randint(220, self.width - 340))
            self.pad_w = float(target_pad_w)
        self.pad_y = 520

        points = []
        n_pts = 60
        dx = self.width / (n_pts - 1)
        for i in range(n_pts):
            px = i * dx
            # If within pad region (with 6px blending margin), make perfectly flat shelf
            if (self.pad_x - 6.0) <= px <= (self.pad_x + self.pad_w + 6.0):
                py = self.pad_y
            else:
                base_y = 515.0 + 26.0 * math.sin(i * 0.35) + 15.0 * math.cos(i * 0.72 + 1.2)
                py = min(self.height - 30.0, max(460.0, base_y))
            points.append((px, py))
        self.terrain = points

    def reset_mission(self, pad_x=None, pad_w=115.0):
        self.mission += 1
        self._generate_terrain(target_pad_x=pad_x, target_pad_w=pad_w)
        # Spawn lander offset from pad
        if self.pad_x > self.width // 2:
            self.x = float(random.randint(120, 260))
            self.vx = random.uniform(0.8, 1.4) # drift right toward pad
        else:
            self.x = float(random.randint(self.width - 260, self.width - 120))
            self.vx = random.uniform(-1.4, -0.8) # drift left toward pad

        self.y = 146.0 # 100m altitude
        self.target_y = 146.0
        self.target_x = self.x
        self.live_alt = 100.0
        self.vy = 0.65
        self.angle = 0.0
        self.thrust = 0.0
        self.fuel = 100.0
        self.status = "FLYING"
        self.crash_reason = ""
        self.chem_timer = 0.0
        self.flag_deployed = False
        self.screen_shake = 0

    def trigger_explosion(self):
        """Explodes the lander into fireballs, smoke, and bouncing debris."""
        self.screen_shake = 25
        # Fire and sparks
        for _ in range(80):
            ang = random.uniform(0, 2 * math.pi)
            spd = random.uniform(2.0, 9.0)
            col = random.choice([(255, 230, 80), (255, 120, 20), (255, 50, 20), (200, 200, 200)])
            p = Particle(self.x, self.y, spd * math.cos(ang), spd * math.sin(ang), col, random.randint(3, 7), random.randint(25, 60), "fire")
            self.particles.append(p)
        # Debris chunks
        for _ in range(18):
            ang = random.uniform(-math.pi, 0) # fly upwards
            spd = random.uniform(3.0, 8.0)
            p = Particle(self.x, self.y, spd * math.cos(ang), spd * math.sin(ang), (180, 180, 190), random.randint(3, 6), random.randint(45, 90), "debris")
            self.particles.append(p)

    def trigger_safe_touchdown(self):
        """Celebratory touchdown effects: beacon lights and dust cloud."""
        self.flag_deployed = True
        # Surface dust plume
        for _ in range(35):
            spd = random.uniform(1.0, 4.0)
            ang = random.uniform(0.1, math.pi - 0.1)
            p = Particle(self.x + random.randint(-15, 15), self.pad_y, spd * math.cos(ang), -spd * math.sin(ang) * 0.4, (160, 160, 175), random.randint(3, 6), random.randint(30, 55), "smoke")
            self.particles.append(p)

    def update_physics(self, dt=1.0/60.0):
        # Update particles
        self.particles = [p for p in self.particles if p.update()]
        if self.screen_shake > 0:
            self.screen_shake -= 1

        if not self.is_sim:
            # Live Pioreactor telemetry tracking
            if self.status in ("FLYING", "STANDBY"):
                self.y += (self.target_y - self.y) * min(1.0, dt * 1.8)
                self.x += (self.target_x - self.x) * min(1.0, dt * 1.8)
                target_ang = float(np.clip(-self.vx * 10.0, -18.0, 18.0))
                self.angle += (target_ang - self.angle) * min(1.0, dt * 2.0)
                if self.thrust > 0.0:
                    rad = math.radians(self.angle)
                    flame_x = self.x - 14 * math.sin(rad)
                    flame_y = self.y + 14 * math.cos(rad)
                    for _ in range(2):
                        spread = random.uniform(-0.3, 0.3)
                        p_spd = random.uniform(3.0, 7.0)
                        pvx = -p_spd * math.sin(rad + spread)
                        pvy = p_spd * math.cos(rad + spread)
                        col = (255, random.randint(140, 240), random.randint(20, 60))
                        self.particles.append(Particle(flame_x, flame_y, pvx, pvy, col, random.randint(3, 5), 18, "fire"))
            elif self.status == "LANDED_SAFE":
                self.y = self.pad_y - 14
                self.x = self.pad_x + self.pad_w / 2.0
                self.angle = 0.0
                self.thrust = 0.0
            return

        if self.status != "FLYING":
            return

        # Lunar Gravity
        g = 1.4 # simulated m/s^2 for smooth 60fps dynamics
        
        # Apply Thruster Forces
        ax = 0.0
        ay = g

        if self.thrust > 0.0 and self.fuel > 0.0:
            rad = math.radians(self.angle)
            t_acc = self.thrust * 4.5
            ax += t_acc * math.sin(rad)
            ay -= t_acc * math.cos(rad)
            self.fuel = max(0.0, self.fuel - self.thrust * dt * 3.5)

            # Spawn Thruster Flame & Smoke Particles
            flame_x = self.x - 14 * math.sin(rad)
            flame_y = self.y + 14 * math.cos(rad)
            for _ in range(2):
                spread = random.uniform(-0.3, 0.3)
                p_spd = random.uniform(3.0, 7.0)
                pvx = -p_spd * math.sin(rad + spread) + self.vx * 0.2
                pvy = p_spd * math.cos(rad + spread) + self.vy * 0.2
                col = (255, random.randint(140, 240), random.randint(20, 60))
                self.particles.append(Particle(flame_x, flame_y, pvx, pvy, col, random.randint(3, 5), 18, "fire"))

        # Integrate Velocities
        self.vx += ax * dt
        self.vy += ay * dt
        self.x += self.vx * dt * 25.0
        self.y += self.vy * dt * 25.0

        # Boundary checks
        self.x = max(20, min(self.width - 20, self.x))

        # Collision Detection against Terrain
        # Find terrain elevation at current x
        terrain_y = self.pad_y
        for i in range(len(self.terrain) - 1):
            x1, y1 = self.terrain[i]
            x2, y2 = self.terrain[i + 1]
            if x1 <= self.x <= x2:
                # Linear interpolation
                t = (self.x - x1) / (x2 - x1)
                terrain_y = y1 + t * (y2 - y1)
                break

        # Check touchdown
        if self.y >= terrain_y - 14:
            self.y = terrain_y - 14
            on_pad = (self.pad_x - 14 <= self.x <= self.pad_x + self.pad_w + 14)
            safe_vy = (abs(self.vy) <= self.v_safe_y)
            safe_vx = (abs(self.vx) <= self.v_safe_x)
            upright = (abs(self.angle) <= self.angle_safe)

            if on_pad and safe_vy and safe_vx and upright:
                self.status = "LANDED_SAFE"
                self.safe_landings += 1
                self.vx = 0.0
                self.vy = 0.0
                self.thrust = 0.0
                self.trigger_safe_touchdown()
            else:
                self.status = "CRASHED"
                self.crashes += 1
                self.thrust = 0.0
                if not on_pad:
                    pad_dist = min(abs(self.x - self.pad_x), abs(self.x - (self.pad_x + self.pad_w)))
                    self.crash_reason = f"Touchdown outside landing zone (Missed pad by {pad_dist:.0f}px)"
                elif not safe_vy:
                    self.crash_reason = f"Vertical impact {abs(self.vy):.2f} m/s exceeded landing gear limit ({self.v_safe_y:.1f} m/s)"
                elif not safe_vx:
                    self.crash_reason = f"Lateral skid {abs(self.vx):.2f} m/s exceeded surface traction limit ({self.v_safe_x:.1f} m/s)"
                elif not upright:
                    self.crash_reason = f"Lander tipped over ({abs(self.angle):.1f} deg tilt exceeded {self.angle_safe:.0f} deg limit)"
                else:
                    self.crash_reason = "Hard touchdown impact"
                self.trigger_explosion()

    def update_chemical_autopilot(self, dt=1.0/60.0):
        """Simulates or applies the Chemical Reservoir continuous flight controller."""
        if not self.autopilot or self.status != "FLYING":
            return

        self.chem_timer += dt
        alt_m = max(0.0, (self.pad_y - self.y) / 25.0)
        pad_center = self.pad_x + self.pad_w / 2.0
        dist_x = (pad_center - self.x) / 25.0

        # Periodic Chemical Control Decision (every 0.15s in simulation for smooth 60fps HUD response)
        if self.chem_timer >= 0.15:
            self.chem_timer = 0.0
            self.slot_counter += 1

            # Desired vertical descent rate (m/s)
            dist_to_pad_y = max(0.1, alt_m)
            v_target_y = math.sqrt(2.0 * 0.40 * dist_to_pad_y)
            # If horizontally far from pad, loiter (descend slowly) to allow lateral navigation
            if abs(dist_x) > 2.0:
                v_target_y = min(0.75, v_target_y)
            v_target_y = min(2.5, max(0.6, v_target_y))
            v_err_y = self.vy - v_target_y

            # Horizontal guidance: navigate briskly toward pad when far, smoothly brake to 0 at pad
            target_vx = float(np.clip(dist_x * 0.85, -2.5, 2.5))
            v_err_x = self.vx - target_vx

            # Chemical Dosing: Acid pulse if falling too fast; Base pulse if falling too slow
            if v_err_y > 0.10:
                self.dose_pump = "Media (Acid HCl)"
                self.dose_vol = min(0.08, v_err_y * 0.04)
                self.r555_480 += self.dose_vol * 0.50
            elif v_err_y < -0.10:
                self.dose_pump = "Alt_Media (Base NH4OH)"
                self.dose_vol = min(0.08 / 2.87, abs(v_err_y) * 0.02)
                self.r555_480 -= self.dose_vol * 0.90
            else:
                self.dose_pump = "None (Idle)"
                self.dose_vol = 0.0

            # Fluid washout relaxation toward 1.48 baseline
            self.r555_480 += (1.48 - self.r555_480) * 0.08
            self.r_history.append(self.r555_480)
            if len(self.r_history) > 40:
                self.r_history.pop(0)

            # Reservoir Readout computes Thrust & Steering
            norm_r = (self.r555_480 - 1.45) / 0.05
            self.thrust = float(np.clip(0.32 + 0.38 * norm_r, 0.0, 0.92))

            # Attitude steering proportional to lateral drift error
            target_ang = float(np.clip(-v_err_x * 20.0, -25.0, 25.0))
            self.angle += (target_ang - self.angle) * 0.45

        # Continuous Terminal Flare & Ground Cushioning (alt < 3.2 m)
        if alt_m < 3.2:
            # Retro-thrust flare cushions vertical sink rate to ~0.8 m/s
            if self.vy > 1.1:
                self.thrust = min(0.95, self.thrust + 0.35)
            elif self.vy < 0.5:
                self.thrust = max(0.10, self.thrust - 0.20)

            # Arrest lateral drift once centered over pad
            if abs(dist_x) < 2.0:
                target_ang = float(np.clip(-self.vx * 22.0, -15.0, 15.0))
                self.angle += (target_ang - self.angle) * 0.45
            else:
                self.angle += (0.0 - self.angle) * 0.30

        # Final Wings-Level flare right at touchdown (alt < 0.8 m)
        if alt_m < 0.8:
            self.angle += (0.0 - self.angle) * 0.50
            if self.vy > 1.3:
                self.thrust = 0.95


def main():
    parser = argparse.ArgumentParser(description="2D Lunar Lander Flight Simulator & Visualizer")
    parser.add_argument("--host", default="localhost", help="Pioreactor IP address or hostname")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--unit", default="pioreactor01", help="Pioreactor unit name")
    parser.add_argument("--experiment", default="Lander", help="Experiment name")
    parser.add_argument("--sim", action="store_true", help="Run in local interactive simulator mode")
    parser.add_argument("--text", action="store_true", help="Terminal text mode")
    args = parser.parse_args()

    if args.text or pygame is None:
        if pygame is None and not args.text:
            print("pygame is not installed. Falling back to terminal text HUD.")
        # Terminal HUD
        game = LunarLanderGame()
        print("\nStarting Terminal Flight HUD... Press Ctrl+C to stop.")
        while True:
            game.update_physics(dt=0.1)
            game.update_chemical_autopilot(dt=0.1)
            safe_v = (abs(game.vy) <= game.v_safe_y and abs(game.vx) <= game.v_safe_x)
            v_stat = "SAFE" if safe_v else "DANGER"
            print(f"Mission #{game.mission} | Alt: {max(0, (game.pad_y - game.y)/25):5.1f}m | VelY: {game.vy:+5.2f}m/s | VelX: {game.vx:+5.2f}m/s [{v_stat}] | Pad X: {int(game.pad_x)} | Ship X: {int(game.x)} | Status: {game.status}")
            if game.status != "FLYING":
                time.sleep(2.0)
                game.reset_mission()
            time.sleep(0.1)
        return

    # Graphical Pygame HUD
    pygame.init()
    width, height = 960, 640
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Chemical Reservoir Lunar Lander Autopilot — Live Flight Mission")
    clock = pygame.time.Clock()

    font_title = pygame.font.SysFont("consolas", 20, bold=True)
    font_hud = pygame.font.SysFont("consolas", 15, bold=True)
    font_small = pygame.font.SysFont("consolas", 12)
    font_badge = pygame.font.SysFont("consolas", 24, bold=True)

    game = LunarLanderGame(width=width, height=height, is_sim=args.sim)

    # Telemetry connection for live hardware
    if not args.sim and mqtt is not None:
        def on_msg(_c, _u, msg):
            try:
                if msg.topic.endswith("/last_slot") or "reservoir_lander/last_slot" in msg.topic:
                    d = json.loads(msg.payload.decode())
                    slot = d.get("slot", 0)
                    mission_no = int(d.get("mission", game.mission))
                    alt = float(d.get("altitude_m", 100.0))
                    vel = float(d.get("velocity_mps", 0.0))
                    thrust_val = float(d.get("thrust_burn", 0.0))
                    pump = str(d.get("dose_pump", "none"))
                    vol = float(d.get("dose_vol_ml", d.get("dose_volume_ml", 0.0)))
                    stat = str(d.get("status", d.get("flight_status", "FLYING")))

                    # Target pad coordinates (pad_x is center in meters: 0..1000)
                    pad_center_m = float(d.get("pad_x", 500.0))
                    pad_center_px = (pad_center_m / 1000.0) * game.width
                    pad_w_px = (float(d.get("pad_w", 120.0)) / 1000.0) * game.width # ~115.2 px
                    expected_pad_left = pad_center_px - pad_w_px / 2.0

                    # Spacecraft position (pos_x in meters: 0..1000)
                    pos_x_m = float(d.get("pos_x", pad_center_m))
                    pos_x_px = (pos_x_m / 1000.0) * game.width

                    print(f"--> [PIOREACTOR] Slot {slot} (M{mission_no}) | Alt: {alt:5.1f}m | Vel: {vel:+5.2f}m/s | X: {pos_x_m:.0f}m (Pad: {pad_center_m:.0f}m) | Thrust: {thrust_val:.3f} | Dose: {vol:.4f}mL ({pump}) | Status: {stat}")

                    # Detect new mission lifecycle:
                    new_mission = (mission_no != game.mission) or (game.status in ("LANDED_SAFE", "CRASHED") and stat == "FLYING")
                    if new_mission or len(game.terrain) == 0:
                        game.mission = mission_no
                        game.status = "FLYING"
                        game.flag_deployed = False
                        game.crash_reason = ""
                        game._generate_terrain(target_pad_x=expected_pad_left, target_pad_w=pad_w_px)
                        # Set initial coordinates on new mission
                        game.x = pos_x_px
                        game.target_x = pos_x_px
                        game.target_y = (game.pad_y - 14) - (min(100.0, max(0.0, alt)) / 100.0) * 360.0
                        game.y = game.target_y
                    elif abs(game.pad_x - expected_pad_left) > 8.0:
                        # Pad aligned with hardware telemetry
                        game._generate_terrain(target_pad_x=expected_pad_left, target_pad_w=pad_w_px)

                    game.slot_counter = int(slot)
                    game.thrust = min(0.95, thrust_val * 4.0) # visual thruster flame
                    game.r555_480 = float(d.get("r555_480", d.get("obs_r555_480", 1.48)))
                    game.dose_pump = pump
                    game.dose_vol = vol
                    game.safe_landings = int(d.get("safe_landings", game.safe_landings))
                    game.crashes = int(d.get("crashes", game.crashes))
                    game.fuel = float(d.get("fuel_kg", d.get("fuel_remaining", game.fuel)))

                    game.r_history.append(game.r555_480)
                    if len(game.r_history) > 40:
                        game.r_history.pop(0)

                    # Update flight target positions
                    game.live_alt = alt
                    alt_clamped = min(100.0, max(0.0, alt))
                    game.target_y = (game.pad_y - 14) - (alt_clamped / 100.0) * 360.0
                    game.target_x = pos_x_px
                    game.vy = vel
                    game.vx = float(d.get("vel_x", 0.0))

                    if stat != game.status:
                        if stat == "CRASHED":
                            game.crash_reason = f"Touchdown velocity {abs(vel):.2f} m/s exceeded landing limit"
                            game.target_y = game.pad_y - 14
                            game.y = game.target_y
                            game.trigger_explosion()
                        elif stat == "LANDED_SAFE":
                            game.target_y = game.pad_y - 14
                            game.target_x = expected_pad_left + pad_w_px / 2.0
                            game.y = game.target_y
                            game.x = game.target_x
                            game.vy = 0.0
                            game.vx = 0.0
                            game.angle = 0.0
                            game.thrust = 0.0
                            game.trigger_safe_touchdown()
                        game.status = stat
            except Exception as e:
                print("Error parsing MQTT telemetry:", e)

        def on_connect(c, userdata, flags, rc, *args_):
            if rc == 0:
                print(f"Connected to MQTT broker at {args.host}:{args.port} (Auth OK)!")
                c.subscribe(f"pioreactor/{args.unit}/{args.experiment}/reservoir_lander/last_slot")
                c.subscribe("pioreactor/+/+/reservoir_lander/last_slot")
            else:
                print(f"MQTT connection refused by broker: rc={rc}")

        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
        except AttributeError:
            client = mqtt.Client()

        if hasattr(args, "user") and args.user and hasattr(args, "password") and args.password:
            client.username_pw_set(args.user, args.password)
        else:
            client.username_pw_set("pioreactor", "raspberry")

        client.on_connect = on_connect
        client.on_message = on_msg
        try:
            client.connect(args.host, args.port, 60)
            client.loop_start()
        except Exception as e:
            print(f"MQTT connect failed: {e}. Running local simulation.")
            game.is_sim = True

    status_timer = 0
    running = True

    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_a:
                    game.autopilot = not game.autopilot # Toggle Autopilot vs Manual
                elif event.key == pygame.K_r:
                    game.reset_mission()

        # Keyboard Manual Controls (if Autopilot is OFF)
        keys = pygame.key.get_pressed()
        if not game.autopilot and game.status == "FLYING":
            if keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]:
                game.thrust = 0.75
            else:
                game.thrust = 0.0

            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                game.angle = max(-35.0, game.angle - 1.5)
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                game.angle = min(35.0, game.angle + 1.5)
        elif game.is_sim:
            game.update_chemical_autopilot(dt)

        # Update Physics
        game.update_physics(dt)

        # Automatic restart after crash or landing (SIMULATION ONLY)
        if game.is_sim:
            if game.status != "FLYING":
                status_timer += dt
                if status_timer >= 3.5:
                    status_timer = 0
                    game.reset_mission()
            else:
                status_timer = 0

        # --- RENDERING ---
        # Screen Shake on Crash
        shake_ox, shake_oy = 0, 0
        if game.screen_shake > 0:
            shake_ox = random.randint(-game.screen_shake, game.screen_shake)
            shake_oy = random.randint(-game.screen_shake, game.screen_shake)

        # 1. Dark Lunar Sky, Altitude Reference Lines & Stars
        screen.fill((8, 12, 22))
        for sx, sy in game.stars:
            screen.set_at((sx, sy), (180, 190, 215))

        # Dynamic Altitude Flight Guides in Background
        for h_lvl, y_lvl in [(100, 146), (75, 236), (50, 326), (25, 416)]:
            pygame.draw.line(screen, (22, 28, 42), (20, y_lvl), (width - 20, y_lvl), 1)
            screen.blit(font_small.render(f"{h_lvl}m", True, (65, 80, 105)), (25, y_lvl - 14))

        # 2. Lunar Terrain
        terrain_poly = [(0, height)] + game.terrain + [(width, height)]
        shifted_poly = [(px + shake_ox, py + shake_oy) for px, py in terrain_poly]
        pygame.draw.polygon(screen, (45, 48, 58), shifted_poly)
        pygame.draw.lines(screen, (120, 125, 138), False, [(px + shake_ox, py + shake_oy) for px, py in game.terrain], 3)

        # 3. Dynamic Landing Pad (Target Zone)
        pad_rect = pygame.Rect(game.pad_x + shake_ox, game.pad_y + shake_oy, game.pad_w, 10)
        pygame.draw.rect(screen, (30, 160, 80), pad_rect)
        pygame.draw.rect(screen, (80, 240, 140), (game.pad_x + 6 + shake_ox, game.pad_y + 2 + shake_oy, game.pad_w - 12, 6))

        # Flashing Pad Approach Beacon Lights
        beacon_color = (100, 255, 160) if int(time.time() * 3) % 2 == 0 else (20, 100, 50)
        pygame.draw.circle(screen, beacon_color, (game.pad_x + shake_ox, game.pad_y + 4 + shake_oy), 5)
        pygame.draw.circle(screen, beacon_color, (game.pad_x + game.pad_w + shake_ox, game.pad_y + 4 + shake_oy), 5)

        # Target Pad Label
        pad_lbl = font_small.render("TARGET LANDING PAD", True, (120, 240, 160))
        screen.blit(pad_lbl, (game.pad_x + game.pad_w // 2 - pad_lbl.get_width() // 2 + shake_ox, game.pad_y + 16 + shake_oy))

        # 4. Scanning Radar Altimeter Beam (from spacecraft down to pad level)
        if game.status != "CRASHED":
            radar_surf = pygame.Surface((width, height), pygame.SRCALPHA)
            beam_pts = [
                (game.x - 10 + shake_ox, game.y + 14 + shake_oy),
                (game.x + 10 + shake_ox, game.y + 14 + shake_oy),
                (game.x + 36 + shake_ox, game.pad_y + shake_oy),
                (game.x - 36 + shake_ox, game.pad_y + shake_oy)
            ]
            pygame.draw.polygon(radar_surf, (0, 220, 255, 18), beam_pts)
            pygame.draw.line(radar_surf, (0, 240, 255, 55), (game.x + shake_ox, game.y + 14 + shake_oy), (game.x + shake_ox, game.pad_y + shake_oy), 1)
            screen.blit(radar_surf, (0, 0))

        # 5. Particles (Explosion, Smoke, Flame)
        for p in game.particles:
            p.draw(screen)

        # 6. Spacecraft (Only if not destroyed in a crash)
        if game.status != "CRASHED":
            ship_surf = pygame.Surface((44, 44), pygame.SRCALPHA)
            cx, cy = 22, 22
            # Lunar Module Body (Gold hexagon)
            pygame.draw.polygon(ship_surf, (225, 195, 80), [
                (cx - 14, cy - 8), (cx - 8, cy - 18),
                (cx + 8, cy - 18), (cx + 14, cy - 8),
                (cx + 10, cy + 10), (cx - 10, cy + 10)
            ])
            # Cockpit Window
            pygame.draw.rect(ship_surf, (30, 190, 255), (cx - 6, cy - 13, 12, 6))
            # Landing Legs & Footpads
            pygame.draw.line(ship_surf, (180, 185, 195), (cx - 10, cy + 10), (cx - 18, cy + 20), 2)
            pygame.draw.line(ship_surf, (180, 185, 195), (cx + 10, cy + 10), (cx + 18, cy + 20), 2)
            pygame.draw.line(ship_surf, (180, 185, 195), (cx - 21, cy + 20), (cx - 15, cy + 20), 3)
            pygame.draw.line(ship_surf, (180, 185, 195), (cx + 15, cy + 20), (cx + 21, cy + 20), 3)

            # Rotate spacecraft
            rotated_ship = pygame.transform.rotate(ship_surf, -game.angle)
            new_rect = rotated_ship.get_rect(center=(int(game.x + shake_ox), int(game.y + shake_oy)))
            screen.blit(rotated_ship, new_rect.topleft)

        # Flag planted on Safe Landing
        if game.flag_deployed:
            flag_x = game.x + 28
            flag_y = game.pad_y - 28
            pygame.draw.line(screen, (220, 220, 220), (flag_x, flag_y), (flag_x, flag_y + 28), 2)
            pygame.draw.rect(screen, (230, 40, 40), (flag_x, flag_y, 18, 12))
            pygame.draw.circle(screen, (255, 255, 255), (flag_x + 9, flag_y + 6), 3)

        # 7. Big Win / Loss / Standby Banners
        if game.status == "STANDBY":
            badge_bg = pygame.Surface((640, 64))
            badge_bg.set_alpha(235)
            badge_bg.fill((18, 32, 50))
            screen.blit(badge_bg, (width // 2 - 320, 168))
            pygame.draw.rect(screen, (80, 200, 255), (width // 2 - 320, 168, 640, 64), 2)

            t1 = font_badge.render("STANDBY: CONNECTED TO PIOREACTOR", True, (100, 220, 255))
            t2 = font_hud.render(f"Waiting for telemetry from '{args.experiment}' on {args.unit}...", True, (200, 230, 255))
            screen.blit(t1, (width // 2 - t1.get_width() // 2, 175))
            screen.blit(t2, (width // 2 - t2.get_width() // 2, 204))

        elif game.status == "LANDED_SAFE":
            badge_bg = pygame.Surface((620, 64))
            badge_bg.set_alpha(235)
            badge_bg.fill((20, 55, 30))
            screen.blit(badge_bg, (width // 2 - 310, 168))
            pygame.draw.rect(screen, (80, 255, 140), (width // 2 - 310, 168, 620, 64), 2)

            t1 = font_badge.render("MISSION SUCCESS: SOFT TOUCHDOWN!", True, (90, 255, 140))
            t2 = font_hud.render(f"Sink: {abs(game.vy):.2f} m/s | Drift: {abs(game.vx):.2f} m/s | Pad Centered (+1000 PTS)", True, (220, 255, 220))
            screen.blit(t1, (width // 2 - t1.get_width() // 2, 175))
            screen.blit(t2, (width // 2 - t2.get_width() // 2, 204))

        elif game.status == "CRASHED":
            badge_bg = pygame.Surface((640, 64))
            badge_bg.set_alpha(235)
            badge_bg.fill((65, 18, 18))
            screen.blit(badge_bg, (width // 2 - 320, 168))
            pygame.draw.rect(screen, (255, 75, 75), (width // 2 - 320, 168, 640, 64), 2)

            t1 = font_badge.render("CATASTROPHIC CRASH LANDING!", True, (255, 80, 80))
            t2 = font_hud.render(f"{game.crash_reason}", True, (255, 205, 205))
            screen.blit(t1, (width // 2 - t1.get_width() // 2, 175))
            screen.blit(t2, (width // 2 - t2.get_width() // 2, 204))

        # 8. Professional Triple-Console Aerospace HUD Dashboard
        hud_h = 108
        p1_x, p1_w = 15, 295
        p2_x, p2_w = 320, 325
        p3_x, p3_w = 655, 290

        # Draw 3 distinct console panels with glowing borders
        for px, pw, border_col in [
            (p1_x, p1_w, (0, 190, 220)),   # Flight Telemetry: Cyan
            (p2_x, p2_w, (110, 150, 250)), # Chemical Brain: Neon Blue
            (p3_x, p3_w, (120, 160, 190))  # Score & Fuel: Slate
        ]:
            surf = pygame.Surface((pw, hud_h))
            surf.set_alpha(230)
            surf.fill((12, 16, 26))
            screen.blit(surf, (px, 12))
            pygame.draw.rect(screen, border_col, (px, 12, pw, hud_h), 1)

        # Panel 1: Flight Telemetry
        if not game.is_sim:
            badge_text = f"LIVE: {args.unit.upper()}"
            badge_col = (80, 255, 140)
        elif game.autopilot:
            badge_text = "SIM: AUTOPILOT"
            badge_col = (100, 210, 255)
        else:
            badge_text = "MANUAL PILOT"
            badge_col = (255, 200, 80)
        
        screen.blit(font_hud.render(badge_text, True, badge_col), (p1_x + 10, 18))
        screen.blit(font_small.render(f"MISSION #{game.mission}", True, (160, 180, 200)), (p1_x + p1_w - 90, 20))

        alt_m = max(0.0, (game.pad_y - game.y) / 25.0) if game.is_sim else game.live_alt
        alt_str = f"ALT: {alt_m:5.1f}m" if alt_m <= 105.0 else f"ALT: {alt_m:5.0f}m [HIGH]"
        screen.blit(font_title.render(alt_str, True, (255, 255, 255)), (p1_x + 10, 42))

        speed_v = game.vy
        v_col = (80, 255, 120) if abs(speed_v) <= game.v_safe_y else (255, 200, 50) if abs(speed_v) <= 3.0 else (255, 70, 70)
        h_col = (80, 255, 120) if abs(game.vx) <= game.v_safe_x else (255, 200, 50) if abs(game.vx) <= 2.5 else (255, 70, 70)
        screen.blit(font_hud.render(f"DESCENT: {speed_v:+5.2f} m/s", True, v_col), (p1_x + 10, 70))
        screen.blit(font_hud.render(f"DRIFT:   {game.vx:+5.2f} m/s", True, h_col), (p1_x + 10, 92))

        # Panel 2: Chemical Reservoir Autopilot
        screen.blit(font_hud.render("CHEMICAL CSTR AUTOPILOT", True, (120, 200, 255)), (p2_x + 10, 18))
        screen.blit(font_hud.render(f"Thrust: {game.thrust:.3f} m/s²", True, (255, 185, 60)), (p2_x + 10, 42))
        t_bar_w = 115
        pygame.draw.rect(screen, (35, 45, 60), (p2_x + p2_w - t_bar_w - 12, 44, t_bar_w, 14))
        fill_t = int(min(1.0, max(0.0, game.thrust / 0.09 if not game.is_sim else game.thrust / 0.90)) * t_bar_w)
        if fill_t > 0:
            pygame.draw.rect(screen, (255, 160, 40), (p2_x + p2_w - t_bar_w - 12, 44, fill_t, 14))
        pygame.draw.rect(screen, (100, 130, 160), (p2_x + p2_w - t_bar_w - 12, 44, t_bar_w, 14), 1)

        screen.blit(font_small.render(f"Optical Ratio (r555/480): {game.r555_480:.4f}", True, (210, 225, 245)), (p2_x + 10, 68))
        screen.blit(font_small.render(f"Active Dosing: {game.dose_vol:.4f} mL on {game.dose_pump}", True, (180, 195, 210)), (p2_x + 10, 90))

        # Panel 3: Scoreboard & Propellant
        screen.blit(font_hud.render("MISSION STATS", True, (200, 220, 240)), (p3_x + 10, 18))
        screen.blit(font_hud.render(f"Touchdowns: {game.safe_landings}", True, (80, 255, 140)), (p3_x + 10, 42))
        screen.blit(font_hud.render(f"Crashes:    {game.crashes}", True, (255, 80, 80)), (p3_x + 10, 64))

        # Fuel Bar
        screen.blit(font_small.render(f"Fuel: {game.fuel:.0f}%", True, (200, 200, 210)), (p3_x + 10, 88))
        fuel_bar_w = 135
        pygame.draw.rect(screen, (40, 45, 55), (p3_x + 95, 88, fuel_bar_w, 14))
        fuel_w = int((game.fuel / 100.0) * fuel_bar_w)
        fuel_col = (80, 230, 140) if game.fuel > 30 else (255, 80, 60)
        pygame.draw.rect(screen, fuel_col, (p3_x + 95, 88, fuel_w, 14))
        pygame.draw.rect(screen, (90, 110, 130), (p3_x + 95, 88, fuel_bar_w, 14), 1)

        # Controls Hint (Bottom Left)
        hint = font_small.render("[A] Toggle Autopilot/Manual | [Up/W] Thrust | [Left/Right] Steer | [R] Restart", True, (130, 140, 160))
        screen.blit(hint, (20, height - 22))

        # 8. Mini Real-Time Optical Absorbance Strip (Bottom Right)
        chart_w, chart_h = 220, 65
        chart_x, chart_y = width - chart_w - 20, height - chart_h - 20
        pygame.draw.rect(screen, (15, 20, 32), (chart_x, chart_y, chart_w, chart_h))
        pygame.draw.rect(screen, (55, 75, 105), (chart_x, chart_y, chart_w, chart_h), 1)
        screen.blit(font_small.render("Vial Absorbance (r555/480)", True, (160, 175, 200)), (chart_x + 6, chart_y + 3))

        r_min = min(game.r_history) - 0.005
        r_max = max(game.r_history) + 0.005
        span = max(0.01, r_max - r_min)
        pts = []
        for i, r in enumerate(game.r_history):
            px = chart_x + int((i / max(1, len(game.r_history) - 1)) * (chart_w - 16)) + 8
            py = chart_y + chart_h - 8 - int(((r - r_min) / span) * (chart_h - 24))
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.lines(screen, (80, 200, 255), False, pts, 2)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
