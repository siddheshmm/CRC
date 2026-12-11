"""Exploratory action replay from the legacy NARMA-2 frozen readouts.

These weights predict the NARMA-2 benchmark target, not egg-catching actions.
The signed-output-to-direction mapping here only exercises the game software.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def frozen_action_stream(
    repository_root: Path,
    model_seed: int,
    features_path: Path | None = None,
    deadband: float = 0.005,
) -> tuple[list[str], dict[str, Any]]:
    if deadband < 0:
        raise ValueError("deadband must be nonnegative")
    model_path = repository_root / "CRC" / "results" / f"frozen_weights_seed{model_seed}" / f"frozen_readout_weights_seed{model_seed}.json"
    if features_path is None:
        features_path = repository_root / "CRC" / "results" / "stage04_600_seed46" / "stage4_600_aligned_features.csv"
    with model_path.open(encoding="utf-8") as stream:
        model_json = json.load(stream)
    config = model_json["configurations"]["Protocol_Ratios_MultiTap"]
    if "narma2" not in config["models"]:
        raise ValueError(f"No NARMA-2 model found in {model_path}")
    model = config["models"]["narma2"]
    columns = config["feature_cols"]
    mean = [float(x) for x in config["scaler_mean"]]
    scale = [float(x) if abs(float(x)) > 1e-12 else 1.0 for x in config["scaler_scale"]]
    coef = [float(x) for x in model["coef"]]
    if not (len(columns) == len(mean) == len(scale) == len(coef)):
        raise ValueError("Frozen model feature, scaler, and coefficient lengths differ")

    with Path(features_path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No feature rows found in {features_path}")
    washout = [row for row in rows if row.get("segment") == "washout"]
    test_rows = [row for row in rows if row.get("segment") == "test"]
    if not washout or not test_rows:
        raise ValueError("Feature CSV must contain washout and test segments")

    def predict(row: dict[str, str]) -> float:
        x = [float(row[name]) for name in columns]
        return sum(((value - mu) / sigma) * weight for value, mu, sigma, weight in zip(x, mean, scale, coef)) + float(model["intercept"])

    baseline_output = sum(predict(row) for row in washout) / len(washout)
    deltas = [predict(row) - baseline_output for row in test_rows]
    actions = [
        "left" if delta < -deadband else "right" if delta > deadband else "stay"
        for delta in deltas
    ]
    metadata = {
        "model_seed": model_seed,
        "model_path": str(model_path),
        "features_path": str(features_path),
        "model_target": "NARMA-2 benchmark prediction; not a trained game action",
        "action_rule": f"delta_y < -{deadband:g}: left; delta_y > {deadband:g}: right; otherwise stay",
        "baseline_output": baseline_output,
        "test_rows": len(test_rows),
        "action_counts": {action: actions.count(action) for action in ("left", "stay", "right")},
    }
    return actions, metadata
