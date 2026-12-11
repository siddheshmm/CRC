#!/usr/bin/env python3
"""
analyze_session.py
==================
Comprehensive analysis and validation for 5-lane reservoir calibration records.

Evaluates:
  1. Dataset sanity audit (completed trials, per-lane balance).
  2. Full Dataset In-Sample Training Accuracy.
  3. Leave-One-Replicate-Out Cross-Validation (LOGO-CV) — Exact & Directional (±1 lane).
  4. Temporal Forward-Chaining (Train on Blocks 1–5, Test zero-shot on Blocks 6–10).
  5. Expanding-Window Sequential Accuracy (Train 1..k -> Test k+1).
  6. 16-Feature Full Spectrum vs. 2D Ratio-Only (d1, d2) Comparison.
  7. Confusion Matrices and Classification Reports.
  8. Final Readout Model Export (JSON) for reservoir_egg_catcher.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LANES = ["far_left", "mid_left", "center", "mid_right", "far_right"]
LANE_ALIASES = {
    "egg_far_left": "far_left", "egg_mid_left": "mid_left", "egg_center": "center",
    "egg_mid_right": "mid_right", "egg_far_right": "far_right",
}
BANDS = (415, 445, 480, 515, 555, 590, 630, 680)
BAND_555_IDX = 4
BAND_480_IDX = 2


def clean_target(target: str) -> str:
    t = str(target).strip()
    return LANE_ALIASES.get(t, t.replace("egg_", ""))


def is_directional_hit(true_lane: str, pred_lane: str) -> bool:
    if true_lane not in LANES or pred_lane not in LANES:
        return False
    return abs(LANES.index(true_lane) - LANES.index(pred_lane)) <= 1


def load_dataset(csv_path: str | Path):
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    valid = [r for r in rows if r.get("status") == "complete_recovered"]
    if not valid:
        raise ValueError(f"No complete_recovered records found in {csv_path}")

    y = []
    reps = []
    X_16 = []
    X_2d = []
    trials = []
    lane_doses: dict[str, set[tuple[float, float]]] = {}

    for r in valid:
        lane = clean_target(r["target_id"])
        if lane not in LANES:
            continue

        b = np.asarray(json.loads(r["trial_baseline_spectrum_json"]), dtype=float)
        f1 = np.asarray(json.loads(r["first_spectrum_json"]), dtype=float)
        f2 = np.asarray(json.loads(r["second_spectrum_json"]), dtype=float)

        # 16-band difference
        diff_16 = np.concatenate([f1 - b, f2 - b])
        X_16.append(diff_16)

        # 2D ratio difference: d1 = R(f1) - R(b), d2 = R(f2) - R(b)
        r_b = b[BAND_555_IDX] / b[BAND_480_IDX]
        r_f1 = f1[BAND_555_IDX] / f1[BAND_480_IDX]
        r_f2 = f2[BAND_555_IDX] / f2[BAND_480_IDX]
        X_2d.append([r_f1 - r_b, r_f2 - r_b])

        y.append(lane)
        reps.append(int(r["replicate"]))
        trials.append(int(r["trial"]))

        lane_doses.setdefault(lane, set()).add((
            round(float(r["acid_ml"]), 4), round(float(r["base_ml"]), 4)
        ))

    inconsistent = {lane: sorted(pairs) for lane, pairs in lane_doses.items() if len(pairs) != 1}
    if inconsistent:
        raise ValueError(f"Dose mapping varies within a lane; cannot export one live input mapping: {inconsistent}")
    lane_dose_mapping = {
        lane: {"acid_ml": next(iter(lane_doses[lane]))[0], "base_ml": next(iter(lane_doses[lane]))[1]}
        for lane in LANES
    }

    return (
        np.asarray(X_16, dtype=float),
        np.asarray(X_2d, dtype=float),
        np.asarray(y, dtype=str),
        np.asarray(reps, dtype=int),
        np.asarray(trials, dtype=int),
        len(rows),
        len(valid),
        lane_dose_mapping,
    )


def evaluate_model(name: str, X: np.ndarray, y: np.ndarray, reps: np.ndarray, c_reg: float = 1.0):
    print(f"\n{'='*70}")
    print(f" EVALUATING: {name} (N = {len(y)}, C = {c_reg})")
    print(f"{'='*70}")

    # 1. Full Dataset Training (In-Sample)
    full_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=3000, random_state=0))
    full_pipe.fit(X, y)
    full_pred = full_pipe.predict(X)
    train_acc = accuracy_score(y, full_pred)
    train_dir = np.mean([is_directional_hit(t, p) for t, p in zip(y, full_pred)])
    print(f"1. In-Sample Training Fit: Exact = {train_acc*100:.1f}% ({np.sum(y == full_pred)}/{len(y)}) | Directional (±1 lane) = {train_dir*100:.1f}%")

    # 2. Leave-One-Replicate-Out CV (LOGO-CV)
    logo = LeaveOneGroupOut()
    cv_pred = np.full(len(y), "", dtype=object)
    for train_idx, test_idx in logo.split(X, y, groups=reps):
        fold_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=3000, random_state=0))
        fold_pipe.fit(X[train_idx], y[train_idx])
        cv_pred[test_idx] = fold_pipe.predict(X[test_idx])

    cv_acc = accuracy_score(y, cv_pred)
    cv_bacc = balanced_accuracy_score(y, cv_pred)
    cv_dir = np.mean([is_directional_hit(t, p) for t, p in zip(y, cv_pred)])
    print(f"2. Leave-One-Replicate-Out CV: Exact = {cv_acc*100:.1f}% ({np.sum(y == cv_pred)}/{len(y)}) | Balanced = {cv_bacc*100:.1f}% | Directional = {cv_dir*100:.1f}%")

    # 3. Temporal Forward-Chaining Split (Train Blocks 1-5, Test Blocks 6-10)
    train_mask = reps <= 5
    test_mask = reps > 5
    if np.sum(train_mask) > 0 and np.sum(test_mask) > 0:
        fc_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=3000, random_state=0))
        fc_pipe.fit(X[train_mask], y[train_mask])
        fc_pred = fc_pipe.predict(X[test_mask])
        fc_acc = accuracy_score(y[test_mask], fc_pred)
        fc_bacc = balanced_accuracy_score(y[test_mask], fc_pred)
        fc_dir = np.mean([is_directional_hit(t, p) for t, p in zip(y[test_mask], fc_pred)])
        print(f"3. Forward-Chaining (Train 1-5 -> Test 6-10):")
        print(f"   Train Acc = {accuracy_score(y[train_mask], fc_pipe.predict(X[train_mask]))*100:.1f}%")
        print(f"   Test Exact Acc       = {fc_acc*100:.1f}% ({np.sum(y[test_mask] == fc_pred)}/{len(fc_pred)})")
        print(f"   Test Balanced Acc    = {fc_bacc*100:.1f}%")
        print(f"   Test Directional (±1)= {fc_dir*100:.1f}%")

    # 4. Expanding Window Forward Chaining
    unique_reps = sorted(set(reps))
    if len(unique_reps) >= 4:
        print("\n4. Expanding-Window Forward Progression:")
        print("   " + "-"*55)
        for k in range(3, max(unique_reps)):
            tr_m = reps <= k
            te_m = reps == (k + 1)
            if np.sum(tr_m) == 0 or np.sum(te_m) == 0:
                continue
            ew_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=3000, random_state=0))
            ew_pipe.fit(X[tr_m], y[tr_m])
            ew_pred = ew_pipe.predict(X[te_m])
            acc_k = accuracy_score(y[te_m], ew_pred)
            dir_k = np.mean([is_directional_hit(t, p) for t, p in zip(y[te_m], ew_pred)])
            print(f"   Train Blocks 1-{k:2d} ({len(X[tr_m]):2d} trials) -> Test Block {k+1:2d} ({len(X[te_m]):1d} trials): Exact={acc_k*100:5.1f}% | Dir={dir_k*100:5.1f}%")

    # 5. Confusion Matrix (LOGO-CV)
    print("\n5. LOGO-CV Confusion Matrix (Rows=True, Cols=Predicted):")
    cm = confusion_matrix(y, cv_pred, labels=LANES)
    cm_df = pd.DataFrame(cm, index=[f"True_{l}" for l in LANES], columns=[f"Pred_{l}" for l in LANES])
    print(cm_df.to_string())

    print("\n6. LOGO-CV Classification Report:")
    print(classification_report(y, cv_pred, labels=LANES, target_names=LANES, zero_division=0))

    return full_pipe, cv_acc, train_acc


def export_model_json(pipe: any, out_path: Path, lane_dose_mapping: dict[str, dict[str, float]]):
    scaler = pipe.named_steps["standardscaler"]
    clf = pipe.named_steps["logisticregression"]
    model_dict = {
        "classes": list(clf.classes_),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "feature_mean": scaler.mean_.tolist(),
        "feature_scale": scaler.scale_.tolist(),
        "bands_nm": list(BANDS),
        "BANDS": list(BANDS),
        "lane_dose_mapping_ml": lane_dose_mapping,
        "dosing_order": "acid_base",
        "feature_definition": "first and second post-dose scans minus the mean pre-dose spectrum captured for that trial",
        "note": "Fitted on 5-lane reservoir calibration records with AS7341 spectral features",
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(model_dict, f, indent=2)
    print(f"\nSaved final readout weights -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze 5-lane reservoir calibration data.")
    parser.add_argument("--records", type=Path, default=Path("CRC/egg_catcher/egg_5lane_calibration_records.csv"),
                        help="Path to calibration CSV export")
    parser.add_argument("--c", type=float, default=1.0, help="L2 regularization parameter C")
    parser.add_argument("--out", type=Path, default=Path("CRC/egg_catcher/egg_action_readout.json"),
                        help="Path to export final fitted model JSON")
    args = parser.parse_args()

    if not args.records.exists():
        raise SystemExit(f"Records file not found: {args.records}")

    X_16, X_2d, y, reps, trials, n_total, n_valid, lane_dose_mapping = load_dataset(args.records)

    print(f"\n=======================================================")
    print(f" DATASET AUDIT: {args.records.name}")
    print(f"=======================================================")
    print(f"Total Rows Logged    : {n_total}")
    print(f"Complete & Recovered : {n_valid}")
    print(f"Replicates Found     : {sorted(set(reps))} ({len(set(reps))} total)")
    print(f"Class Balance        :")
    for lane in LANES:
        cnt = np.sum(y == lane)
        print(f"  {lane:10s} : {cnt:2d} trials ({cnt/len(y)*100:.1f}%)")

    # Evaluate 16-feature model
    pipe_16, acc_16, tr_16 = evaluate_model("16-Feature Full AS7341 Vector", X_16, y, reps, c_reg=args.c)

    # Evaluate 2D ratio model
    pipe_2d, acc_2d, tr_2d = evaluate_model("2D Ratio-Only Model (d1, d2)", X_2d, y, reps, c_reg=args.c)

    # Summary Comparison
    print(f"\n{'='*70}")
    print(f" SUMMARY COMPARISON")
    print(f"{'='*70}")
    print(f"Model Architecture       | In-Sample Fit | LOGO-CV Generalization")
    print(f"-------------------------+---------------+------------------------")
    print(f"16-Feature Full AS7341   | {tr_16*100:11.1f}% | {acc_16*100:20.1f}%")
    print(f"2D Ratio-Only (d1, d2)   | {tr_2d*100:11.1f}% | {acc_2d*100:20.1f}%")

    # Save the 16-feature model as default
    export_model_json(pipe_16, args.out, lane_dose_mapping)


if __name__ == "__main__":
    main()
