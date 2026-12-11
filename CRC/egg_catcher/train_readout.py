#!/usr/bin/env python3
"""Fit and validate a linear egg-action readout from calibration records."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LANES_3 = ("left", "center", "right")
CLASSES_3 = ("left", "stay", "right")
STATE_PATTERN_3 = re.compile(r"^egg_(left|center|right)_basket_(left|center|right)$")

LANES_5 = ("far_left", "mid_left", "center", "mid_right", "far_right")
CLASSES_5 = LANES_5
STATE_PATTERN_5 = re.compile(r"^(?:egg_)?(far_left|mid_left|center|mid_right|far_right)$")

BANDS = (415, 445, 480, 515, 555, 590, 630, 680)
RECORD_COLUMNS = (
    "run_id,trial,target_id,replicate,acid_ml,base_ml,dosing_order,"
    "trial_baseline_spectrum_json,first_spectrum_json,second_spectrum_json,status"
)


def load_records(path: Path, run_id: str | None) -> list[dict]:
    if path.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
        if not run_id:
            raise ValueError("--run-id is required when reading a Pioreactor SQLite database")
        with sqlite3.connect(path) as con:
            con.row_factory = sqlite3.Row
            return [dict(row) for row in con.execute(
                f"SELECT {RECORD_COLUMNS} FROM specified_pump_calibration_records WHERE run_id=? ORDER BY trial",
                (run_id,),
            ).fetchall()]
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    return [row for row in rows if not run_id or row.get("run_id") == run_id]


def parse_spectrum(value: str | list | tuple) -> np.ndarray:
    spectrum = np.asarray(json.loads(value) if isinstance(value, str) else value, dtype=float)
    if spectrum.shape != (len(BANDS),) or not np.isfinite(spectrum).all():
        raise ValueError(f"Expected {len(BANDS)} finite AS7341 values, got shape {spectrum.shape}")
    return spectrum


def action_for(egg_lane: int, basket_lane: int) -> str:
    if egg_lane < basket_lane:
        return "left"
    if egg_lane > basket_lane:
        return "right"
    return "stay"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path, help="Calibration CSV export or SQLite DB")
    parser.add_argument("--lanes", type=int, choices=(3, 5), default=5, help="Game lane configuration (3 or 5, default: 5)")
    parser.add_argument("--run-id", default=None, help="Required for SQLite; optional CSV filter")
    parser.add_argument("--out", type=Path, default=Path("egg_action_readout.json"))
    parser.add_argument("--c", type=float, default=1.0, help="Fixed L2 logistic-regression C; no tuning")
    args = parser.parse_args()
    if args.c <= 0:
        parser.error("--c must be positive")

    rows = load_records(args.records, args.run_id)
    valid = [row for row in rows if row.get("status") == "complete_recovered"]
    if not valid:
        raise SystemExit("No complete_recovered calibration records were found.")

    active_classes = list(CLASSES_5 if args.lanes == 5 else CLASSES_3)
    pattern = STATE_PATTERN_5 if args.lanes == 5 else STATE_PATTERN_3
    expected_states = 5 if args.lanes == 5 else 9

    features, labels, groups = [], [], []
    state_counts: dict[str, int] = {}
    lane_doses: dict[str, set[tuple[float, float]]] = {}
    egg_volumes: dict[str, set[float]] = {lane: set() for lane in LANES_3}
    basket_volumes: dict[str, set[float]] = {lane: set() for lane in LANES_3}

    for row in valid:
        match = pattern.fullmatch(str(row["target_id"]))
        if not match:
            raise ValueError(f"Unexpected target_id {row['target_id']!r}")
        if not row.get("trial_baseline_spectrum_json"):
            raise ValueError(
                "Calibration record lacks a per-trial baseline. Rerun with the updated "
                "specified_pump_dosing plugin before fitting this controller."
            )
        baseline = parse_spectrum(row["trial_baseline_spectrum_json"])
        first = parse_spectrum(row["first_spectrum_json"])
        second = parse_spectrum(row["second_spectrum_json"])
        features.append(np.concatenate((first - baseline, second - baseline)))
        groups.append(f"replicate_{int(row['replicate'])}")

        if args.lanes == 5:
            lane = match.group(1)
            labels.append(lane)
            state_counts[lane] = state_counts.get(lane, 0) + 1
            lane_doses.setdefault(lane, set()).add((
                round(float(row["acid_ml"]), 4), round(float(row["base_ml"]), 4)
            ))
        else:
            egg, basket = match.groups()
            labels.append(action_for(LANES_3.index(egg), LANES_3.index(basket)))
            egg_volumes[egg].add(round(float(row["acid_ml"]), 5))
            basket_volumes[basket].add(round(float(row["base_ml"]), 5))
            state_counts[str(row["target_id"])] = state_counts.get(str(row["target_id"]), 0) + 1

    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=str)
    group_ids = np.asarray(groups)
    if len(state_counts) != expected_states:
        raise ValueError(f"Expected all {expected_states} states; found {len(state_counts)}: {list(state_counts.keys())}")
    if any(count < 2 for count in state_counts.values()):
        raise ValueError(f"Each state needs at least two complete replicates for validation (found: {state_counts}).")
    if args.lanes == 3 and any(len(values) != 1 for values in (*egg_volumes.values(), *basket_volumes.values())):
        raise ValueError("Dose-to-lane mapping varies across calibration records.")
    if args.lanes == 5 and any(len(values) != 1 for values in lane_doses.values()):
        raise ValueError("Dose mapping varies within a five-lane class; use one fixed dose pair per lane.")

    cv_predictions = np.full(len(y), "", dtype=object)
    fold_rows = []
    for train_idx, test_idx in LeaveOneGroupOut().split(x, y, groups=group_ids):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=args.c, max_iter=3000, random_state=0),
        )
        model.fit(x[train_idx], y[train_idx])
        cv_predictions[test_idx] = model.predict(x[test_idx])
        fold_rows.append({
            "held_out_replicate_block": str(group_ids[test_idx][0]),
            "n": len(test_idx),
            "accuracy": accuracy_score(y[test_idx], cv_predictions[test_idx]),
            "balanced_accuracy": balanced_accuracy_score(y[test_idx], cv_predictions[test_idx]),
        })
    cv_bacc = balanced_accuracy_score(y, cv_predictions)
    cv_acc = accuracy_score(y, cv_predictions)
    cm = confusion_matrix(y, cv_predictions, labels=active_classes)

    final_model = make_pipeline(
        StandardScaler(), LogisticRegression(C=args.c, max_iter=3000, random_state=0)
    ).fit(x, y)
    scaler = final_model.named_steps["standardscaler"]
    classifier = final_model.named_steps["logisticregression"]
    lane_dose_mapping = {
        lane: {"acid_ml": next(iter(lane_doses[lane]))[0], "base_ml": next(iter(lane_doses[lane]))[1]}
        for lane in LANES_5
    } if args.lanes == 5 else {
        "egg_acid": {lane: next(iter(egg_volumes[lane])) for lane in LANES_3},
        "basket_base": {lane: next(iter(basket_volumes[lane])) for lane in LANES_3},
    }
    output = {
        "model_type": "standardized_multiclass_logistic_regression",
        "game": f"egg_catcher_{args.lanes}_lane",
        "source_records": str(args.records),
        "run_id": args.run_id,
        "n_records": int(len(y)),
        "bands_nm": list(BANDS),
        "feature_definition": "first and second post-dose scans minus the mean pre-dose spectrum captured for that trial",
        "feature_mean": scaler.mean_.tolist(),
        "feature_scale": scaler.scale_.tolist(),
        "classes": classifier.classes_.tolist(),
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "lane_dose_mapping_ml": lane_dose_mapping,
        "dosing_order": "acid_base",
        "recovery_criterion": "3 complete AS7341 scans within baseline R555/480 tolerance",
        "validation": {
            "method": "leave-one-replicate-block-out",
            "C": args.c,
            "accuracy": float(cv_acc),
            "balanced_accuracy": float(cv_bacc),
            "folds": fold_rows,
            "confusion_matrix_labels": active_classes,
            "confusion_matrix": cm.tolist(),
            "state_counts": state_counts,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Accepted records: {len(y)} of {len(rows)}; {expected_states} state conditions.")
    print(f"Leave-one-replicate-block-out accuracy: {cv_acc:.3f}")
    print(f"Leave-one-replicate-block-out balanced accuracy: {cv_bacc:.3f}")
    print("Fold results:")
    for row in fold_rows:
        print(
            f"  {row['held_out_replicate_block']}: n={row['n']}, "
            f"accuracy={row['accuracy']:.3f}, balanced_accuracy={row['balanced_accuracy']:.3f}"
        )
    print(f"Saved fitted readout to {args.out}")
    print("The JSON is not a deployable controller unless the held-out validation is acceptable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
