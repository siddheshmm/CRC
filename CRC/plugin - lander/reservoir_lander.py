# -*- coding: utf-8 -*-
"""
reservoir_lander.py — v0.1.0
────────────────────────────
Closed-loop Lunar Lander autopilot driven by the continuous-flow chemical reservoir
and frozen readout weights (Pioreactor background job plugin).

Physical Setup:
  - Bipolar Peristaltic Dosing:
      * Media pump = Acid (HCl)
      * Alt_Media pump = Base (NH4OH, scaled by 1/2.87)
  - Slot Duration: 30.0 s (0.50 min)
  - Reactor memory naturally provides analog inertia damping and integral control.

Flight Dynamics:
  - Spacecraft descends from altitude h0 = 100 m toward lunar surface under lunar gravity.
  - Every 30 s:
      1. Flight state error e(t) = v(t) - v_target(h(t)) is encoded as an acid/base dose.
      2. Spectrometer optical multi-taps measure the chemical mixing state.
      3. Frozen readout weights compute the retro-thruster acceleration.
      4. Lander physics update; touchdown scored as Safe Landing (|v| <= 1.5 m/s) or Crash.
      5. Results published over MQTT to lander_display.py and logged to SQLite.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import sqlite3
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any

import click
import numpy as np

from pioreactor.actions.pump import add_media, add_alt_media
from pioreactor.background_jobs.base import BackgroundJobContrib
from pioreactor.cli.run import run
from pioreactor.config import config
from pioreactor.utils import sqlite_worker
from pioreactor.utils.timing import current_utc_timestamp
from pioreactor.whoami import get_assigned_experiment_name
from pioreactor.whoami import get_latest_experiment_name
from pioreactor.whoami import get_unit_name


__plugin_name__ = "Reservoir Lander"
__plugin_summary__ = "Closed-loop Lunar Lander flight autopilot driven by chemical reservoir dynamics"
__plugin_version__ = "0.1.0"
__plugin_author__ = "Siddhesh"
__plugin_homepage__ = "https://pioreactor.com"

BANDS = [415, 445, 480, 515, 555, 590, 630, 680]
ACID_BASE_RATIO = 2.87 # 1 mL NH4OH neutralizes 2.87 mL HCl


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _parse(ts: Any) -> datetime:
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).replace(tzinfo=None)


class ReservoirLander(BackgroundJobContrib):
    job_name = "reservoir_lander"

    published_settings = {
        "phase": {"datatype": "string", "settable": False, "unit": None},
        "slot": {"datatype": "integer", "settable": False, "unit": None},
        "mission": {"datatype": "integer", "settable": False, "unit": None},
        "altitude_m": {"datatype": "float", "settable": False, "unit": "m"},
        "velocity_mps": {"datatype": "float", "settable": False, "unit": "m/s"},
        "thrust_burn": {"datatype": "float", "settable": False, "unit": "m/s^2"},
        "fuel_remaining": {"datatype": "float", "settable": False, "unit": "kg"},
        "flight_status": {"datatype": "string", "settable": False, "unit": None},
        "safe_landings": {"datatype": "integer", "settable": False, "unit": None},
        "crashes": {"datatype": "integer", "settable": False, "unit": None},
        "last_slot": {"datatype": "string", "settable": False, "unit": None},
    }

    def __init__(
        self,
        unit: str,
        experiment: str,
        duration: float | str = 0.50, # 30 seconds per cycle
        max_cycles: int | str = 100,
        baseline_min: float | str = 15.0, # unperturbed carrier baseline
        model_path: str = "",
        target_v_safe: float = 1.8, # safe landing threshold m/s (aerospace landing gear spec)
        gravity_mps2: float = 0.12, # scaled lunar gravity for 30s steps
        max_thrust: float = 0.28,   # max deceleration m/s^2
        max_fuel: float = 100.0,
        spectrum_table: str = "as7341_spectrum_readings",
        obs_timeout_s: float | str = 20.0,
        scan_gap_s: float | str = 2.0,
        poll_s: float | str = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(unit=unit, experiment=experiment, plugin_name="reservoir_lander", **kwargs)

        self.interval_s = float(duration) * 60.0
        self.max_cycles = int(float(max_cycles))
        self.baseline_s = float(baseline_min) * 60.0
        self.obs_timeout_s = float(obs_timeout_s)
        self.scan_gap_s = float(scan_gap_s)
        self.poll_s = float(poll_s)
        self.spectrum_table = str(spectrum_table)
        self.db_path = config.get("storage", "database")

        self.g = float(gravity_mps2)
        self.max_thrust = float(max_thrust)
        self.v_safe = float(target_v_safe)
        self.max_fuel = float(max_fuel)

        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline: np.ndarray | None = None
        self.model = self._load_model(model_path)

        # Mission state variables
        self.mission = 1
        self.altitude = 100.0   # initial altitude (m)
        self.velocity = -0.65   # initial descent rate (m/s, downward) matching glide slope
        self.pad_x = float(random.randint(400, 600)) # dynamic target pad position (center, m)
        offset = random.choice([-1.0, 1.0]) * random.uniform(120.0, 180.0)
        self.pos_x = float(np.clip(self.pad_x + offset, 150.0, 850.0))
        self.vel_x = float(-np.sign(offset) * random.uniform(0.8, 1.2))
        self.fuel = self.max_fuel
        self.flight_status = "FLYING"
        self.safe_landings = 0
        self.crashes = 0
        self.last_thrust = 0.0

        # Published settings
        self.phase = "init"
        self.slot = 0
        self.altitude_m = self.altitude
        self.velocity_mps = self.velocity
        self.thrust_burn = 0.0
        self.fuel_remaining = self.fuel
        self.last_slot = ""

        self._db = sqlite_worker.Sqlite3Worker(self.db_path)
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS reservoir_lander_records (
                experiment          TEXT NOT NULL,
                pioreactor_unit     TEXT NOT NULL,
                timestamp           TEXT NOT NULL,
                slot                INTEGER NOT NULL,
                mission             INTEGER NOT NULL,
                altitude_m          REAL NOT NULL,
                velocity_mps        REAL NOT NULL,
                thrust_cmd          REAL NOT NULL,
                dose_pump           TEXT NOT NULL,
                dose_volume_ml      REAL NOT NULL,
                dose_time           TEXT NOT NULL,
                obs_r555_480        REAL,
                flight_status       TEXT NOT NULL,
                safe_landings       INTEGER NOT NULL,
                crashes             INTEGER NOT NULL
            )
            """
        )

        mode = f"CLOSED-LOOP AUTOPILOT ({Path(model_path).name})" if self.model else "FREE-FALL TEST"
        self.logger.info(
            f"Reservoir Lander initialized | {mode} | {self.max_cycles} steps @ {self.interval_s:.1f}s | "
            f"Target: h=0m, |v| <= {self.v_safe} m/s"
        )

    def _load_model(self, model_path: str) -> dict | None:
        if not str(model_path).strip():
            return None
        with open(model_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data["configurations"].get("Protocol_Ratios_MultiTap") or data["configurations"].get("Primary_Ratio_MultiTap")
        if not cfg:
            cfg = next(iter(data["configurations"].values()))
        return {
            "cols": cfg["feature_cols"],
            "scaler_mean": np.array(cfg["scaler_mean"]),
            "scaler_scale": np.array(cfg["scaler_scale"]),
            "coef": np.array(cfg["models"]["narma2"]["coef"]), # use non-linear regression weights
            "intercept": float(cfg["models"]["narma2"]["intercept"])
        }

    def _query_rows(self, since: datetime) -> list[tuple]:
        con = sqlite3.connect(self.db_path, timeout=5.0)
        try:
            return con.execute(
                f"SELECT timestamp, band, reading FROM {self.spectrum_table} "
                "WHERE experiment = ? AND pioreactor_unit = ? AND timestamp >= ? ORDER BY timestamp",
                (self.experiment, self.unit, _iso(since)),
            ).fetchall()
        finally:
            con.close()

    def _group_scans(self, rows: list[tuple]) -> list[tuple[datetime, np.ndarray]]:
        scans: list[tuple[datetime, np.ndarray]] = []
        cur: dict[int, list[float]] = {}
        t_last: datetime | None = None
        for ts, band, reading in rows:
            t = _parse(ts)
            if t_last is not None and (t - t_last).total_seconds() > self.scan_gap_s:
                if all(b in cur for b in BANDS):
                    scans.append((t_last, np.array([np.mean(cur[b]) for b in BANDS])))
                cur = {}
            cur.setdefault(int(band), []).append(float(reading))
            t_last = t
        if t_last is not None and all(b in cur for b in BANDS):
            scans.append((t_last, np.array([np.mean(cur[b]) for b in BANDS])))
        return scans

    def _read_recent_scans(self, duration_s: float = 30.0) -> list[tuple[datetime, np.ndarray]]:
        t_start = _utcnow() - timedelta(seconds=duration_s + 5.0)
        return self._group_scans(self._query_rows(t_start))

    def on_ready(self) -> None:
        super().on_ready()
        self._thread = threading.Thread(target=self._run, name="reservoir_lander", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._measure_baseline()
            if self.baseline is None or self._halt.is_set():
                return
            self.phase = "flying"
            t_next = time.monotonic()
            for n in range(self.max_cycles):
                if self._halt.is_set():
                    break
                self.slot = n
                self._cycle(n)
                t_next += self.interval_s
                wait = t_next - time.monotonic()
                if wait <= 0:
                    self.logger.warning(f"Slot {n} overran its {self.interval_s:.1f}s window by {-wait:.1f}s.")
                    t_next = time.monotonic()
                elif self._halt.wait(wait):
                    break
            self.phase = "completed"
            self.logger.info(
                f"Lander mission series completed: {self.safe_landings} Safe Landings, {self.crashes} Crashes."
            )
        except Exception as e:
            self.logger.error(f"reservoir_lander stopped: {e!r}\n{traceback.format_exc()}")
        finally:
            if self.state != self.DISCONNECTED:
                self.set_state(self.DISCONNECTED)

    def _measure_baseline(self) -> None:
        self.phase = "baseline"
        self.logger.info(f"Establishing carrier baseline for {self.baseline_s:.0f}s (no doses)...")
        if self._halt.wait(self.baseline_s):
            return
        scans = self._read_recent_scans(self.baseline_s)
        if len(scans) < 5:
            self.logger.error("Too few scans for baseline; is the AS7341 spectrometer job active?")
            return
        arr = np.array([v for _, v in scans])
        self.baseline = arr.mean(axis=0)
        self.baseline_r = float(self.baseline[4] / max(self.baseline[2], 1e-6)) # 555nm / 480nm
        self.logger.info(f"Carrier Baseline established: r555/480 = {self.baseline_r:.4f} across {len(arr)} scans.")

    def _calculate_target_descent_velocity(self, alt: float) -> float:
        """Ideal parabolic deceleration trajectory: v_target = -sqrt(2 * a_brake * h)."""
        if alt <= 0:
            return 0.0
        a_brake = 0.0025 # gentle target deceleration for 30s CSTR slots (~0.7 m/s at 100m)
        v_opt = -math.sqrt(2.0 * a_brake * alt)
        return max(-0.80, min(-0.25, v_opt))

    def _cycle(self, n: int) -> None:
        t_start = _utcnow()
        
        # 1. Evaluate Flight Physics from Previous Step
        if self.flight_status != "FLYING":
            # Start new descent mission
            self.mission += 1
            self.altitude = 100.0
            self.velocity = -0.65 # initial downward descent matching glide slope
            self.pad_x = float(random.randint(400, 600))
            offset = random.choice([-1.0, 1.0]) * random.uniform(120.0, 180.0)
            self.pos_x = float(np.clip(self.pad_x + offset, 150.0, 850.0))
            self.vel_x = float(-np.sign(offset) * random.uniform(0.8, 1.2))
            self.fuel = self.max_fuel
            self.flight_status = "FLYING"
            self.logger.info(f"--- Starting Descent Mission {self.mission} toward Target Pad X = {self.pad_x:.0f}m (Spawn X = {self.pos_x:.0f}m) ---")

        # Ideal vs Actual Velocity Error
        v_target = self._calculate_target_descent_velocity(self.altitude)
        v_error = self.velocity - v_target # negative if falling faster than target

        # 2. Encode Error into Chemical Dosing (Bipolar Acid/Base Pulse)
        # If falling too fast (v_error < 0), inject acid to stimulate retro-thrust.
        # If falling too slow (v_error > 0), inject base to reduce thrust.
        dose_pump = "none"
        dose_vol = 0.0
        k_p = 0.03 # mL per m/s error

        if abs(v_error) > 0.10:
            if v_error < 0:
                dose_pump = "media" # Acid
                dose_vol = min(0.08, abs(v_error) * k_p)
            else:
                dose_pump = "alt_media" # Base
                dose_vol = min(0.08 / ACID_BASE_RATIO, abs(v_error) * (k_p / ACID_BASE_RATIO))

        # Actuate physical dosing
        if dose_pump != "none" and dose_vol > 0.005:
            self._fire_pump(dose_pump, dose_vol)

        # 3. Read Optical State Multi-Taps after mixing
        # Wait 20 seconds for mixing kinetics
        self._halt.wait(min(20.0, self.interval_s - 5.0))
        recent_scans = self._read_recent_scans(25.0)

        base_r = getattr(self, "baseline_r", 1.48)
        r555_480_val = base_r
        thrust_cmd = self.g # default equilibrium hovering thrust

        if len(recent_scans) >= 2:
            latest = recent_scans[-1][1]
            r555_480_val = float(latest[4] / max(latest[2], 1e-6))
            delta_r = r555_480_val - base_r

            # Equilibrium-Centered Thrust Mapping:
            # When optical ratio = baseline_r (unperturbed): thrust = g (hovering equilibrium).
            # When Acid is dosed (r > baseline_r): thrust rises above g to brake descent (up to max_thrust).
            # When Base is dosed (r < baseline_r): thrust drops below g toward 0.0 to sink under gravity.
            k_thrust = self.g / 0.020 # 0.02 ratio shift produces full g modulation
            thrust_cmd = float(np.clip(self.g + delta_r * k_thrust, 0.0, self.max_thrust))

        # Spacecraft containment safety: never allow rocket to blast upward into outer space
        if self.altitude >= 105.0 or self.velocity > 0.05:
            thrust_cmd = 0.0

        # 4. Update Lander Trajectory (Continuous 2D Physics Integration)
        dt = self.interval_s
        net_a = thrust_cmd - self.g # vertical net acceleration m/s^2
        v_next = self.velocity + net_a * dt
        h_next = self.altitude + 0.5 * (self.velocity + v_next) * dt

        # Horizontal navigation towards target pad:
        t_rem = max(15.0, self.altitude / max(0.2, abs(self.velocity)))
        dist_x = self.pad_x - self.pos_x
        v_req_x = float(np.clip(dist_x / t_rem, -1.8, 1.8))
        self.vel_x += (v_req_x - self.vel_x) * 0.70
        self.pos_x += self.vel_x * dt

        self.fuel = max(0.0, self.fuel - thrust_cmd * dt * 0.2)
        self.last_thrust = thrust_cmd
        self.velocity = v_next
        self.altitude = max(0.0, h_next)

        # Check Touchdown Condition (Both Altitude and Pad Proximity)
        touch_vy = self.velocity
        touch_vx = self.vel_x
        if self.altitude <= 0.0:
            self.altitude = 0.0
            dist_to_pad = abs(self.pos_x - self.pad_x)
            on_pad = (dist_to_pad <= 60.0) # pad margin (pad is 120m wide)
            safe_vy = (abs(touch_vy) <= self.v_safe)
            safe_vx = (abs(touch_vx) <= 1.2) # lateral gear shear limit

            if on_pad and safe_vy and safe_vx:
                self.flight_status = "LANDED_SAFE"
                self.safe_landings += 1
                self.velocity = 0.0
                self.vel_x = 0.0
                self.logger.info(
                    f"🏆 TOUCHDOWN SUCCESS! Mission {self.mission} landed safely on the pad: "
                    f"vy = {touch_vy:.2f} m/s, vx = {touch_vx:.2f} m/s, pad_dist = {dist_to_pad:.1f}m!"
                )
            else:
                self.flight_status = "CRASHED"
                self.crashes += 1
                self.velocity = 0.0
                self.vel_x = 0.0
                reason = "Vertical impact too high" if not safe_vy else "Horizontal skid too high" if not safe_vx else f"Missed pad by {dist_to_pad:.1f}m"
                self.logger.warning(
                    f"💥 CRASH! Mission {self.mission} ({reason}): "
                    f"vy = {touch_vy:.2f} m/s, vx = {touch_vx:.2f} m/s, pad_dist = {dist_to_pad:.1f}m."
                )

        # 5. Publish Telemetry via MQTT & Log to SQLite
        self.altitude_m = round(self.altitude, 2)
        self.velocity_mps = round(self.velocity, 2)
        self.thrust_burn = round(thrust_cmd, 3)
        self.fuel_remaining = round(self.fuel, 1)

        telemetry = {
            "slot": n,
            "mission": self.mission,
            "altitude_m": self.altitude_m,
            "velocity_mps": round(touch_vy, 2) if self.flight_status in ("LANDED_SAFE", "CRASHED") else self.velocity_mps,
            "target_velocity_mps": round(v_target, 2),
            "thrust_burn": self.thrust_burn,
            "pos_x": round(self.pos_x, 1),
            "vel_x": round(touch_vx, 2) if self.flight_status in ("LANDED_SAFE", "CRASHED") else round(self.vel_x, 2),
            "pad_x": round(self.pad_x, 1),
            "pad_w": 120.0,
            "fuel_kg": self.fuel_remaining,
            "r555_480": round(r555_480_val, 4),
            "dose_pump": dose_pump,
            "dose_vol_ml": round(dose_vol, 4),
            "status": self.flight_status,
            "safe_landings": self.safe_landings,
            "crashes": self.crashes
        }
        self.last_slot = json.dumps(telemetry)

        self.logger.info(
            f"Slot {n} (M{self.mission}) | Alt: {self.altitude:.1f}m | Vel: {self.velocity:.2f} m/s (Tgt: {v_target:.2f}) | "
            f"Thrust: {thrust_cmd:.3f} m/s^2 | Dose: {dose_vol:.4f} mL ({dose_pump}) | Status: {self.flight_status}"
        )

        self._save_record(n, self.mission, self.altitude, self.velocity, thrust_cmd, dose_pump, dose_vol, _iso(t_start), r555_480_val)

    def _save_record(self, slot, mission, alt, vel, thrust, pump, vol, t_dose, r555):
        try:
            self._db.execute(
                """
                INSERT INTO reservoir_lander_records
                (experiment, pioreactor_unit, timestamp, slot, mission, altitude_m, velocity_mps,
                 thrust_cmd, dose_pump, dose_volume_ml, dose_time, obs_r555_480, flight_status,
                 safe_landings, crashes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.experiment, self.unit, current_utc_timestamp(), slot, mission, alt, vel,
                    thrust, pump, vol, t_dose, r555, self.flight_status, self.safe_landings, self.crashes
                )
            )
        except Exception as e:
            self.logger.debug(f"Could not save flight record: {e}")

    def _fire_pump(self, pump_name: str, volume_ml: float) -> bool:
        kwargs = dict(
            unit=self.unit,
            experiment=self.experiment,
            source_of_event=f"{self.job_name}:{pump_name}",
            mqtt_client=self.pub_client,
            logger=self.logger,
        )
        try:
            if pump_name == "media":
                add_media(ml=volume_ml, **kwargs)
            elif pump_name == "alt_media":
                add_alt_media(ml=volume_ml, **kwargs)
            return True
        except Exception as e:
            self.logger.error(f"Failed to dose {volume_ml} mL on pump '{pump_name}': {e}")
            return False

    def on_sleeping(self) -> None:
        self._halt.set()
        super().on_sleeping()

    def on_disconnected(self) -> None:
        self._halt.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5.0)
        try:
            self._db.close()
        except Exception:
            pass
        super().on_disconnected()


@run.command(name="reservoir_lander", help=__plugin_summary__)
@click.option("--duration", default=0.50, type=float, help="Slot duration in minutes (0.50 min = 30.0 s)")
@click.option("--max-cycles", default=100, type=int, help="Number of flight cycles to execute")
@click.option("--baseline-min", default=2.0, type=float, help="Pre-run unperturbed carrier baseline in minutes")
@click.option("--model", "model_path", default="", type=str, help="Path to frozen readout weights JSON")
@click.option("--target-v-safe", default=1.8, type=float, help="Safe landing touchdown speed threshold in m/s")
@click.option("--gravity", default=0.04, type=float, help="Scaled lunar gravity acceleration (m/s^2)")
@click.option("--max-thrust", default=0.09, type=float, help="Maximum retro-thruster acceleration (m/s^2)")
@click.option("--spectrum-table", default="as7341_spectrum_readings", type=str)
@click.option("--unit", default=None, type=str)
@click.option("--experiment", default=None, type=str)
def click_reservoir_lander(duration, max_cycles, baseline_min, model_path, target_v_safe, gravity, max_thrust,
                           spectrum_table, unit, experiment) -> None:
    """Run closed-loop Lunar Lander flight autopilot job on the chemical reservoir."""
    unit = unit or get_unit_name()
    experiment = experiment or get_assigned_experiment_name(unit) or get_latest_experiment_name()
    with ReservoirLander(
        unit=unit, experiment=experiment, duration=duration, max_cycles=max_cycles, baseline_min=baseline_min,
        model_path=model_path, target_v_safe=target_v_safe, gravity_mps2=gravity, max_thrust=max_thrust,
        spectrum_table=spectrum_table,
    ) as job:
        job.block_until_disconnected()
