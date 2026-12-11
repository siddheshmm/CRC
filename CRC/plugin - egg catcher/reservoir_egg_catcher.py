"""Three-lane or five-lane egg-catching game controlled by AS7341 reservoir states."""
from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import threading
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import click
import numpy as np

from pioreactor.actions.pump import add_alt_media, add_media
from pioreactor.background_jobs.base import BackgroundJobContrib
from pioreactor.cli.run import run
from pioreactor.config import config
from pioreactor.utils.timing import current_utc_timestamp
from pioreactor.whoami import get_assigned_experiment_name, get_latest_experiment_name, get_unit_name

__plugin_name__ = "Reservoir Egg Catcher"
__plugin_summary__ = "Reservoir readout chooses basket movement from chemical state encodings"
__plugin_version__ = "0.2.0"
__plugin_author__ = "Siddhesh"
__plugin_homepage__ = "https://pioreactor.com"

BANDS = (415, 445, 480, 515, 555, 590, 630, 680)
LANES_3 = ("left", "center", "right")
LANES_5 = ("far_left", "mid_left", "center", "mid_right", "far_right")
LANES = LANES_5
ACTIONS = ("left", "stay", "right")

def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _parse_time(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _group_scans(rows: list[tuple], gap_s: float) -> list[tuple[datetime, np.ndarray]]:
    scans = []
    bands: dict[int, list[float]] = {}
    last_time = None
    for timestamp, band, reading in rows:
        current = _parse_time(timestamp)
        try:
            value = float(reading)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        if last_time is not None and (current - last_time).total_seconds() > gap_s:
            if all(b in bands for b in BANDS):
                scans.append((last_time, np.array([np.mean(bands[b]) for b in BANDS], dtype=float)))
            bands = {}
        bands.setdefault(int(band), []).append(value)
        last_time = current
    if last_time is not None and all(b in bands for b in BANDS):
        scans.append((last_time, np.array([np.mean(bands[b]) for b in BANDS], dtype=float)))
    return scans


class ReservoirEggCatcher(BackgroundJobContrib):
    job_name = "reservoir_egg_catcher"

    published_settings = {
        "phase": {"datatype": "string", "settable": False, "unit": None},
        "last_slot": {"datatype": "string", "settable": False, "unit": None},
        "egg_number": {"datatype": "integer", "settable": False, "unit": "eggs"},
        "caught": {"datatype": "integer", "settable": False, "unit": "eggs"},
        "missed": {"datatype": "integer", "settable": False, "unit": "eggs"},
    }

    def __init__(
        self,
        unit: str,
        experiment: str,
        model_path: str = "",
        num_lanes: int = 5,
        max_eggs: int = 10,
        steps_per_egg: int = 4,
        hen_mode: str = "random",
        hen_lane: str = "center",
        basket_start: int | None = None,
        seed: int = 53,
        baseline_min: float = 2.0,
        observe_delay_s: float = 5.0,
        observe_scans: int = 3,
        inter_dose_s: float = 30.0,
        scan_timeout_s: float = 60.0,
        washout_timeout_s: float = 600.0,
        baseline_tolerance: float = 0.005,
        recovery_scans: int = 3,
        pre_dose_scans: int = 3,
        scan_gap_s: float = 2.0,
        poll_s: float = 0.5,
        spectrum_table: str = "as7341_spectrum_readings",
        **kwargs: Any,
    ) -> None:
        super().__init__(unit=unit, experiment=experiment, plugin_name=self.job_name, **kwargs)
        if max_eggs < 1:
            raise ValueError("max_eggs must be positive")
        self.num_lanes = int(num_lanes)
        if self.num_lanes not in (3, 5):
            raise ValueError("num_lanes must be 3 or 5")
        self.lanes = LANES_5 if self.num_lanes == 5 else LANES_3
        if steps_per_egg < len(self.lanes) - 1:
            raise ValueError(
                f"steps_per_egg must be at least {len(self.lanes) - 1} for {self.num_lanes} lanes "
                "so an edge-to-edge catch is possible"
            )
        if hen_mode not in {"random", "fixed"} or hen_lane not in self.lanes:
            raise ValueError(f"hen_mode must be random/fixed and hen_lane must be one of {self.lanes}")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", spectrum_table):
            raise ValueError("spectrum_table must be a plain SQLite table name")
        if baseline_min <= 0 or observe_delay_s < 0:
            raise ValueError("Require baseline_min > 0 and observe_delay_s >= 0")
        if (min(scan_timeout_s, washout_timeout_s, baseline_tolerance, scan_gap_s, poll_s) <= 0
                or recovery_scans < 1 or pre_dose_scans < 1 or observe_scans < 1):
            raise ValueError("Scan and recovery settings must be positive")

        self.model_path = str(model_path).strip()
        self.model: dict | None = None
        if self.model_path and Path(self.model_path).is_file():
            self.model = self._load_model(self.model_path)
        else:
            raise FileNotFoundError(
                f"A valid readout model JSON is required (provided: '{self.model_path}'). "
                "Specify --model <path> to a fitted readout model JSON."
            )

        if self.num_lanes == 5:
            lane_doses = self.model.get("lane_dose_mapping_ml")
            if not isinstance(lane_doses, dict) or set(lane_doses) != set(self.lanes):
                raise ValueError(
                    "Five-lane model must include lane_dose_mapping_ml for every lane; "
                    "refit/export it with the current calibration records"
                )
            self.hen_doses = {}
            for lane in self.lanes:
                dose = lane_doses[lane]
                if not isinstance(dose, dict) or not {"acid_ml", "base_ml"}.issubset(dose):
                    raise ValueError(f"Invalid dose mapping for lane {lane!r}")
                pair = {reagent: float(dose[f"{reagent}_ml"]) for reagent in ("acid", "base")}
                if any(not math.isfinite(volume) or volume < 0 for volume in pair.values()):
                    raise ValueError(f"Dose volumes for lane {lane!r} must be finite and nonnegative")
                self.hen_doses[lane] = pair
        else:
            self.hen_doses = {}
        self.max_eggs = int(max_eggs)
        self.steps_per_egg = int(steps_per_egg)
        self.hen_mode = hen_mode
        self.fixed_hen_lane = self.lanes.index(hen_lane)
        self.rng = random.Random(int(seed))
        self.baseline_s = float(baseline_min) * 60.0
        self.observe_delay_s = float(observe_delay_s)
        self.observe_scans = int(observe_scans)
        self.inter_dose_s = float(inter_dose_s)
        self.scan_timeout_s = float(scan_timeout_s)
        self.washout_timeout_s = float(washout_timeout_s)
        self.baseline_tolerance = float(baseline_tolerance)
        self.recovery_scans = int(recovery_scans)
        self.pre_dose_scans = int(pre_dose_scans)
        self.scan_gap_s = float(scan_gap_s)
        self.poll_s = float(poll_s)
        self.spectrum_table = spectrum_table
        self.db_path = config.get("storage", "database")
        self.run_id = uuid.uuid4().hex
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline: np.ndarray | None = None
        self.baseline_ratio: float | None = None
        self.baseline_started = _utcnow()
        self.phase = "init"
        self.egg_number = 1
        self.tick = 0
        self.caught = 0
        self.missed = 0
        edge_lanes = (0, len(self.lanes) - 1)
        self.basket_lane = basket_start if basket_start is not None else self.rng.choice(edge_lanes)
        self.egg_lane = self._new_egg_lane()
        self.fall_step = 0
        self.last_slot = ""

        with sqlite3.connect(self.db_path, timeout=5.0) as con:
            columns = {r[1] for r in con.execute(f'PRAGMA table_info("{self.spectrum_table}")')}
            required = {"experiment", "pioreactor_unit", "timestamp", "band", "reading"}
            if not required.issubset(columns):
                raise RuntimeError("AS7341 readings table is missing; start the spectrometer job first")
            con.execute(
                """CREATE TABLE IF NOT EXISTS egg_catcher_records (
                    experiment TEXT NOT NULL, pioreactor_unit TEXT NOT NULL, run_id TEXT NOT NULL,
                    tick INTEGER NOT NULL, egg_number INTEGER NOT NULL, egg_lane TEXT NOT NULL,
                    basket_before TEXT NOT NULL, basket_after TEXT, action TEXT, probabilities_json TEXT,
                    acid_ml REAL NOT NULL, base_ml REAL NOT NULL, first_dose_time TEXT,
                    second_dose_time TEXT, first_scan_time TEXT, second_scan_time TEXT,
                    baseline_ratio REAL, first_ratio REAL, second_ratio REAL,
                    baseline_spectrum_json TEXT, first_spectrum_json TEXT, second_spectrum_json TEXT,
                    fall_step INTEGER NOT NULL, caught INTEGER NOT NULL, missed INTEGER NOT NULL,
                    recovery_duration_s REAL, status TEXT NOT NULL,
                    PRIMARY KEY (experiment, pioreactor_unit, run_id, tick)
                )"""
            )

        model_name = Path(self.model_path).name if self.model else "calibrated_optical_classifier"
        self.logger.info(
            f"Egg Catcher initialized ({self.num_lanes} lanes) | model={model_name} | {self.max_eggs} eggs, "
            f"{self.steps_per_egg} decisions/egg"
        )
        self.logger.info(f"Run ID: {self.run_id}")

    def _load_model(self, path: str) -> dict:
        with open(path, encoding="utf-8") as stream:
            model = json.load(stream)
        if tuple(model.get("bands_nm", [])) != BANDS:
            raise ValueError("Model AS7341 band order does not match this plugin")
        required_keys = ("coef", "intercept", "feature_mean", "feature_scale", "classes")
        missing = [k for k in required_keys if k not in model]
        if missing:
            raise ValueError(f"Model JSON missing required readout parameters: {missing}")
        expected_classes = set(self.lanes if self.num_lanes == 5 else ACTIONS)
        if set(model["classes"]) != expected_classes:
            raise ValueError(
                f"Model classes {model['classes']} do not match the selected {self.num_lanes}-lane game"
            )
        coef = np.asarray(model["coef"], dtype=float)
        intercept = np.asarray(model["intercept"], dtype=float)
        mean = np.asarray(model["feature_mean"], dtype=float)
        scale = np.asarray(model["feature_scale"], dtype=float)
        if (coef.shape != (len(model["classes"]), 2 * len(BANDS))
                or intercept.shape != (len(model["classes"]),)
                or mean.shape != (2 * len(BANDS),) or scale.shape != (2 * len(BANDS),)
                or not all(np.isfinite(values).all() for values in (coef, intercept, mean, scale))):
            raise ValueError("Model readout weights have invalid dimensions or non-finite values")
        return model

    def _new_egg_lane(self) -> int:
        return self.rng.randrange(len(self.lanes)) if self.hen_mode == "random" else self.fixed_hen_lane

    def _query_rows(self, since: datetime) -> list[tuple]:
        with sqlite3.connect(self.db_path, timeout=5.0) as con:
            return con.execute(
                f'SELECT timestamp,band,reading FROM "{self.spectrum_table}" '
                "WHERE experiment=? AND pioreactor_unit=? AND timestamp>=? ORDER BY timestamp",
                (self.experiment, self.unit, _iso(since),),
            ).fetchall()

    def _scans_since(self, since: datetime) -> list[tuple[datetime, np.ndarray]]:
        start = since - timedelta(seconds=2 * self.scan_gap_s)
        return _group_scans(self._query_rows(start), self.scan_gap_s)

    @staticmethod
    def _ratio(values: np.ndarray) -> float:
        return float(values[BANDS.index(555)] / max(values[BANDS.index(480)], 1e-12))

    def _wait(self, seconds: float) -> bool:
        return self._halt.wait(max(0.0, seconds))

    def _measure_baseline(self) -> bool:
        self.phase = "baseline"
        self.baseline_started = _utcnow()
        self.logger.info(f"Measuring carrier baseline for {self.baseline_s:.0f}s; no game doses.")
        if self._wait(self.baseline_s):
            return False
        end = self.baseline_started + timedelta(seconds=self.baseline_s)
        scans = [(t, x) for t, x in self._scans_since(self.baseline_started)
                 if self.baseline_started <= t <= end]
        if len(scans) < 5:
            self.logger.error(f"Only {len(scans)} complete baseline scans found; need at least five.")
            return False
        self.baseline = np.mean([values for _, values in scans], axis=0)
        ratios = [self._ratio(values) for _, values in scans]
        self.baseline_ratio = float(np.mean(ratios))
        if not math.isfinite(self.baseline_ratio):
            self.logger.error("Carrier baseline R555/480 is not finite; stopping before dosing.")
            return False
        self.logger.info(f"Carrier baseline R555/480={self.baseline_ratio:.5f} from {len(scans)} scans.")
        return True

    def _dose(self, lane: int, reagent: str, volume: float, position: str) -> datetime | None:
        if volume <= 0:
            return None
        pump = add_media if reagent == "acid" else add_alt_media
        source = f"{self.job_name}:egg_{self.egg_number}:tick_{self.tick}:{position}:{reagent}:{self.lanes[lane]}"
        dose_time = _utcnow()
        try:
            pump(ml=volume, unit=self.unit, experiment=self.experiment,
                 source_of_event=source, mqtt_client=self.pub_client, logger=self.logger)
        except Exception as exc:
            self.logger.error(f"Dose failed for {reagent} {volume:.4f} mL: {exc}")
            return None
        return dose_time

    def _wait_for_scan(
        self, target: datetime, n_scans: int | None = None
    ) -> tuple[datetime, np.ndarray] | None:
        num_scans = int(n_scans or self.observe_scans)
        deadline = time.monotonic() + self.scan_timeout_s
        scans: list[tuple[datetime, np.ndarray]] = []
        last_seen: datetime | None = None
        while time.monotonic() < deadline and not self._halt.is_set():
            for timestamp, values in self._scans_since(target):
                if timestamp < target or (last_seen is not None and timestamp <= last_seen):
                    continue
                last_seen = timestamp
                scans.append((timestamp, values))
                if len(scans) >= num_scans:
                    return scans[-1][0], np.mean([s for _, s in scans], axis=0)
            self._halt.wait(self.poll_s)
        return None

    def _capture_pre_dose_baseline(self, after: datetime) -> tuple[datetime, np.ndarray] | None:
        deadline = time.monotonic() + self.scan_timeout_s
        scans: list[tuple[datetime, np.ndarray]] = []
        last_seen: datetime | None = None
        fresh_after = after + timedelta(seconds=self.scan_gap_s)
        while time.monotonic() < deadline and not self._halt.is_set():
            for timestamp, values in self._scans_since(after):
                if timestamp < fresh_after or (last_seen is not None and timestamp <= last_seen):
                    continue
                last_seen = timestamp
                scans.append((timestamp, values))
                if len(scans) >= self.pre_dose_scans:
                    return scans[-1][0], np.mean([spectrum for _, spectrum in scans], axis=0)
            self._halt.wait(self.poll_s)
        return None

    def _predict_action(
        self, first: np.ndarray, second: np.ndarray, trial_baseline: np.ndarray
    ) -> tuple[str, dict[str, float]]:
        if self.model is None or "coef" not in self.model:
            raise RuntimeError("Readout model weights are not loaded. A valid readout model JSON is required.")

        features = np.concatenate((first - trial_baseline, second - trial_baseline))
        mean = np.asarray(self.model["feature_mean"], dtype=float)
        scale = np.clip(np.asarray(self.model["feature_scale"], dtype=float), 1e-12, None)
        coefficients = np.asarray(self.model["coef"], dtype=float)
        intercept = np.asarray(self.model["intercept"], dtype=float)
        logits = ((features - mean) / scale) @ coefficients.T + intercept
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        classes = list(self.model["classes"])
        probabilities = {label: float(prob) for label, prob in zip(classes, probs)}
        best_class = classes[int(np.argmax(probs))]

        # Three-lane readouts classify actions; five-lane readouts classify egg positions.
        if self.num_lanes == 3:
            if best_class not in ACTIONS:
                raise ValueError(f"Unknown three-lane action class: {best_class}")
            return best_class, probabilities

        # Convert the predicted five-lane egg position into one basket step.
        if best_class in self.lanes:
            detected_lane = self.lanes.index(best_class)
            if detected_lane < self.basket_lane:
                action = "left"
            elif detected_lane > self.basket_lane:
                action = "right"
            else:
                action = "stay"
            probabilities["detected_lane"] = best_class
            probabilities["detected_lane_idx"] = float(detected_lane)
            return action, probabilities

        raise ValueError(f"Unknown predicted class from model: {best_class}")

    def _wait_for_recovery(self, started: datetime) -> tuple[bool, datetime | None, float]:
        assert self.baseline_ratio is not None
        deadline = time.monotonic() + self.washout_timeout_s
        consecutive = 0
        last_seen = None
        while time.monotonic() < deadline and not self._halt.is_set():
            for timestamp, values in self._scans_since(started):
                if timestamp < started or (last_seen is not None and timestamp <= last_seen):
                    continue
                last_seen = timestamp
                if abs(self._ratio(values) - self.baseline_ratio) <= self.baseline_tolerance:
                    consecutive += 1
                    if consecutive >= self.recovery_scans:
                        return True, timestamp, (timestamp - started).total_seconds()
                else:
                    consecutive = 0
            self._halt.wait(self.poll_s)
        return False, None, (_utcnow() - started).total_seconds()

    def _stop_after_incomplete(self, record: dict, status: str, recovery_started: datetime) -> bool:
        if self._halt.is_set():
            record["status"] = status
            self._save_record(record)
            self._publish(record)
            return False
        self.phase = "recovery"
        recovered, _recovered_at, duration = self._wait_for_recovery(recovery_started)
        record["recovery_duration_s"] = duration
        record["status"] = f"{status}_recovered" if recovered else f"{status}_recovery_timeout"
        self._save_record(record)
        self._publish(record)
        return False

    def _save_record(self, record: dict) -> None:
        with sqlite3.connect(self.db_path, timeout=5.0) as con:
            con.execute(
                """INSERT OR REPLACE INTO egg_catcher_records
                (experiment,pioreactor_unit,run_id,tick,egg_number,egg_lane,basket_before,basket_after,
                 action,probabilities_json,acid_ml,base_ml,first_dose_time,second_dose_time,
                 first_scan_time,second_scan_time,baseline_ratio,first_ratio,second_ratio,
                 baseline_spectrum_json,first_spectrum_json,second_spectrum_json,fall_step,caught,missed,
                 recovery_duration_s,status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.experiment, self.unit, self.run_id, record["tick"], record["egg_number"],
                    record["egg_lane"], record["basket_before"], record.get("basket_after"),
                    record.get("action"), json.dumps(record.get("probabilities")),
                    record["acid_ml"], record["base_ml"], record.get("first_dose_time"),
                    record.get("second_dose_time"), record.get("first_scan_time"),
                    record.get("second_scan_time"), self.baseline_ratio,
                    record.get("first_ratio"), record.get("second_ratio"),
                    None if record.get("trial_baseline") is None
                    else json.dumps(record["trial_baseline"].tolist()),
                    None if record.get("first_spectrum") is None else json.dumps(record["first_spectrum"].tolist()),
                    None if record.get("second_spectrum") is None else json.dumps(record["second_spectrum"].tolist()),
                    record["fall_step"], self.caught, self.missed,
                    record.get("recovery_duration_s"), record["status"],
                ),
            )

    def _publish(self, record: dict) -> None:
        telemetry = {
            "run_id": self.run_id, "tick": record["tick"], "egg_number": record["egg_number"],
            "max_eggs": self.max_eggs, "lanes": list(self.lanes), "egg_lane": record["egg_lane"],
            "basket_before": record["basket_before"],
            "basket_lane": record.get("basket_after", self.lanes[self.basket_lane]),
            "fall_step": record["fall_step"],
            "steps_per_egg": self.steps_per_egg, "action": record.get("action"),
            "probabilities": record.get("probabilities"), "readout_status": record["status"],
            "caught": self.caught, "missed": self.missed, "phase": self.phase,
            "baseline_ratio": self.baseline_ratio, "first_ratio": record.get("first_ratio"),
            "second_ratio": record.get("second_ratio"), "dose_acid_ml": record["acid_ml"],
            "dose_base_ml": record["base_ml"], "egg_result": record.get("egg_result", ""),
        }
        self.last_slot = json.dumps(telemetry)

    def _one_decision(self) -> bool:
        self.tick += 1
        egg_name = self.lanes[self.egg_lane]
        basket_name = self.lanes[self.basket_lane]

        if self.num_lanes == 5:
            dose_info = self.hen_doses[egg_name]
            acid_ml = float(dose_info["acid_ml"])
            base_ml = float(dose_info["base_ml"])
        else:
            volumes = self.model["lane_dose_mapping_ml"]
            acid_ml = float(volumes["egg_acid"][egg_name])
            base_ml = float(volumes["basket_base"][basket_name])

        record = {
            "tick": self.tick, "egg_number": self.egg_number, "egg_lane": egg_name,
            "basket_before": basket_name, "acid_ml": acid_ml, "base_ml": base_ml,
            "fall_step": self.fall_step + 1, "status": "dose_failed",
        }

        baseline_scan = self._capture_pre_dose_baseline(_utcnow())
        if baseline_scan is None:
            record["status"] = "pretrial_baseline_missing"
            self._save_record(record)
            self._publish(record)
            self.logger.error(
                f"No {self.pre_dose_scans}-scan pre-dose baseline for tick {self.tick}; stopping without dosing."
            )
            return False
        record["trial_baseline_time"] = _iso(baseline_scan[0])
        record["trial_baseline"] = baseline_scan[1]

        first_dose = None
        first = None
        if acid_ml > 0:
            self.phase = "dose_acid"
            first_dose = self._dose(self.egg_lane, "acid", acid_ml, "egg")
            if first_dose is None:
                self._save_record(record)
                self._publish(record)
                return False
            record["first_dose_time"] = _iso(first_dose)
            first = self._wait_for_scan(first_dose + timedelta(seconds=self.observe_delay_s))
            if first is None:
                return self._stop_after_incomplete(record, "first_scan_missing", first_dose)
            record["first_scan_time"], record["first_spectrum"] = _iso(first[0]), first[1]
            record["first_ratio"] = self._ratio(first[1])

        second_dose = None
        second = None
        if base_ml > 0:
            if acid_ml > 0:
                second_target = first_dose + timedelta(seconds=self.inter_dose_s)
                self.phase = "wait_inter_dose"
                if self._wait((second_target - _utcnow()).total_seconds()):
                    record["status"] = "interrupted_before_base"
                    self._save_record(record)
                    self._publish(record)
                    return False
            self.phase = "dose_base"
            second_dose = self._dose(
                self.basket_lane if self.num_lanes == 3 else self.egg_lane,
                "base", base_ml,
                "basket" if self.num_lanes == 3 else "egg"
            )
            if second_dose is None:
                return self._stop_after_incomplete(record, "base_dose_failed", _utcnow())
            record["second_dose_time"] = _iso(second_dose)
            second = self._wait_for_scan(second_dose + timedelta(seconds=self.observe_delay_s))
            if second is None:
                return self._stop_after_incomplete(record, "second_scan_missing", second_dose)
            record["second_scan_time"], record["second_spectrum"] = _iso(second[0]), second[1]
            record["second_ratio"] = self._ratio(second[1])
        else:
            second = first
            record["second_dose_time"] = record.get("first_dose_time")
            record["second_scan_time"] = record.get("first_scan_time")
            record["second_spectrum"] = record.get("first_spectrum")
            record["second_ratio"] = record.get("first_ratio")

        if first is None:
            first = second
            record["first_scan_time"] = record.get("second_scan_time")
            record["first_spectrum"] = record.get("second_spectrum")
            record["first_ratio"] = record.get("second_ratio")

        action, probabilities = self._predict_action(first[1], second[1], record["trial_baseline"])
        record["action"] = action
        record["probabilities"] = probabilities

        self.phase = "recovery"
        recovery_start = _utcnow()
        recovered, recovered_at, recovery_duration = self._wait_for_recovery(recovery_start)
        record["recovery_duration_s"] = recovery_duration
        if not recovered:
            record["status"] = "recovery_timeout" if not self._halt.is_set() else "interrupted"
            self._save_record(record)
            self._publish(record)
            return False

        self.phase = "playing"
        delta = {"left": -1, "stay": 0, "right": 1}[action]
        self.basket_lane = min(len(self.lanes) - 1, max(0, self.basket_lane + delta))
        self.fall_step += 1
        record["fall_step"] = self.fall_step
        record["status"] = "complete_recovered"
        record["recovered_at"] = None if recovered_at is None else _iso(recovered_at)
        if self.fall_step >= self.steps_per_egg:
            if self.basket_lane == self.egg_lane:
                self.caught += 1
                record["egg_result"] = "caught"
            else:
                self.missed += 1
                record["egg_result"] = "missed"
            self.fall_step = 0
            if self.egg_number < self.max_eggs:
                self.egg_number += 1
                self.egg_lane = self._new_egg_lane()
        record["basket_after"] = self.lanes[self.basket_lane]
        self._save_record(record)
        self._publish(record)
        return True

    def run(self) -> None:
        try:
            if not self._measure_baseline():
                self.phase = "error"
                return
            while not self._halt.is_set() and self.egg_number <= self.max_eggs:
                if not self._one_decision():
                    break
            self.phase = "completed" if self.caught + self.missed == self.max_eggs else "stopped"
            self.logger.info(
                f"Game completed: {self.caught} caught, {self.missed} missed "
                f"({self.caught + self.missed}/{self.max_eggs} eggs scored)."
            )
        except Exception as exc:
            self.phase = "error"
            self.logger.error(f"Egg Catcher failed: {exc!r}\n{traceback.format_exc()}")
        finally:
            if self.state != self.DISCONNECTED:
                self.set_state(self.DISCONNECTED)

    def on_sleeping(self) -> None:
        self._halt.set()
        super().on_sleeping()

    def on_disconnected(self) -> None:
        self._halt.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        super().on_disconnected()


@run.command(name="reservoir_egg_catcher", help=__plugin_summary__)
@click.option("--model", "model_path", required=True, type=str, help="Path to fitted reservoir readout model JSON")
@click.option("--lanes", "num_lanes", default=5, type=int, help="Number of lanes (5 or 3)")
@click.option("--max-eggs", default=10, type=int)
@click.option("--steps-per-egg", default=4, type=int)
@click.option("--hen-mode", type=click.Choice(["random", "fixed"]), default="random")
@click.option("--hen-lane", default="center", type=str)
@click.option("--seed", default=53, type=int)
@click.option("--baseline-min", default=2.0, type=float)
@click.option("--observe-delay-s", default=5.0, type=float)
@click.option("--observe-scans", default=3, type=int)
@click.option("--inter-dose-s", default=30.0, type=float)
@click.option("--scan-timeout-s", default=60.0, type=float)
@click.option("--washout-timeout-s", default=600.0, type=float)
@click.option("--baseline-tolerance", default=0.005, type=float)
@click.option("--recovery-scans", default=3, type=int)
@click.option("--pre-dose-scans", default=3, type=int)
@click.option("--scan-gap-s", default=2.0, type=float)
@click.option("--poll-s", default=0.5, type=float)
@click.option("--spectrum-table", default="as7341_spectrum_readings", type=str)
@click.option("--unit", default=None, type=str)
@click.option("--experiment", default=None, type=str)
def click_reservoir_egg_catcher(
    model_path, num_lanes, max_eggs, steps_per_egg, hen_mode, hen_lane, seed,
    baseline_min, observe_delay_s, observe_scans, inter_dose_s, scan_timeout_s,
    washout_timeout_s, baseline_tolerance, recovery_scans, pre_dose_scans, scan_gap_s,
    poll_s, spectrum_table, unit, experiment,
) -> None:
    unit = unit or get_unit_name()
    experiment = experiment or get_assigned_experiment_name(unit) or get_latest_experiment_name()
    with ReservoirEggCatcher(
        unit=unit, experiment=experiment, model_path=model_path, num_lanes=num_lanes,
        max_eggs=max_eggs, steps_per_egg=steps_per_egg,
        hen_mode=hen_mode, hen_lane=hen_lane, seed=seed,
        baseline_min=baseline_min, observe_delay_s=observe_delay_s,
        observe_scans=observe_scans,
        inter_dose_s=inter_dose_s, scan_timeout_s=scan_timeout_s,
        washout_timeout_s=washout_timeout_s, baseline_tolerance=baseline_tolerance,
        recovery_scans=recovery_scans, scan_gap_s=scan_gap_s, poll_s=poll_s,
        pre_dose_scans=pre_dose_scans,
        spectrum_table=spectrum_table,
    ) as job:
        job.block_until_disconnected()
