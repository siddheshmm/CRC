#!/usr/bin/env python3
"""Replay online supervised readout updates using labeled egg-catcher calibration trials.

This tests teacher-label adaptation from known egg/basket coordinates. It does not simulate
learning from delayed catch/miss rewards because calibration records contain no game outcomes.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LANES = ("left", "center", "right")
CLASSES = ("left", "right", "stay")
BANDS = (415, 445, 480, 515, 555, 590, 630, 680)
STATE_PATTERN = re.compile(r"^egg_(left|center|right)_basket_(left|center|right)$")


def read_spectrum(value: str) -> np.ndarray:
    spectrum = np.asarray(json.loads(value), dtype=float)
    if spectrum.shape != (len(BANDS),) or not np.isfinite(spectrum).all():
        raise ValueError(f"Expected {len(BANDS)} finite spectrum values, got {spectrum.shape}")
    return spectrum


def target_action(target_id: str) -> str:
    match = STATE_PATTERN.fullmatch(target_id)
    if match is None:
        raise ValueError(f"Unexpected calibration target_id: {target_id!r}")
    egg, basket = match.groups()
    egg_index, basket_index = LANES.index(egg), LANES.index(basket)
    return "left" if egg_index < basket_index else "right" if egg_index > basket_index else "stay"


def load_records(path: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("status") == "complete_recovered"]
    if not rows:
        raise ValueError(f"No complete_recovered records in {path}")
    features, labels = [], []
    for row in rows:
        if row.get("dosing_order") != "acid_base":
            raise ValueError(f"Expected acid_base dosing order in {path}")
        baseline = read_spectrum(row["trial_baseline_spectrum_json"])
        first = read_spectrum(row["first_spectrum_json"])
        second = read_spectrum(row["second_spectrum_json"])
        features.append(np.concatenate((first - baseline, second - baseline)))
        labels.append(target_action(row["target_id"]))
    return rows, np.asarray(features), np.asarray(labels)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    values = np.exp(shifted)
    return values / values.sum()


def replay_online_update(
    x: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray,
    initial_weights: np.ndarray,
    initial_bias: np.ndarray,
    rng: np.random.Generator,
    learning_rate: float,
    l2: float,
    order: np.ndarray | None = None,
) -> tuple[float, float]:
    """Predict, receive the known label, update; return pre-update accuracy metrics."""
    weights = initial_weights.copy()
    bias = initial_bias.copy()
    order = rng.permutation(len(y)) if order is None else order
    predictions: list[str] = []
    labels: list[str] = []
    class_index = {str(label): i for i, label in enumerate(classes)}

    for sample_index in order:
        vector = x[sample_index]
        probabilities = softmax(weights @ vector + bias)
        predicted = str(classes[int(np.argmax(probabilities))])
        target = str(y[sample_index])
        predictions.append(predicted)
        labels.append(target)

        error = probabilities.copy()
        error[class_index[target]] -= 1.0
        weights -= learning_rate * (error[:, None] * vector[None, :] + l2 * weights)
        bias -= learning_rate * error

    return accuracy_score(labels, predictions), balanced_accuracy_score(labels, predictions)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Single CSV for leave-one-replicate replay")
    parser.add_argument("--train-records", type=Path, help="CSV used only to fit the initial readout")
    parser.add_argument("--stream-records", type=Path, help="Untouched CSV replayed in trial order")
    parser.add_argument("--permutations", type=int, default=100, help="Random held-out trial orders per fold")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Fixed online softmax-gradient step")
    parser.add_argument("--l2", type=float, default=0.001, help="L2 shrinkage during online updates")
    parser.add_argument("--seed", type=int, default=2026, help="Seed for replay order only")
    args = parser.parse_args()
    if args.permutations < 1 or args.learning_rate <= 0 or args.l2 < 0:
        parser.error("permutations and learning-rate must be positive; l2 must be nonnegative")

    external_mode = args.train_records is not None or args.stream_records is not None
    if external_mode:
        if args.records is not None or args.train_records is None or args.stream_records is None:
            parser.error("Use --train-records and --stream-records together, without --records")
        train_rows, x_train, y_train = load_records(args.train_records)
        stream_rows, x_stream, y_stream = load_records(args.stream_records)
        if set(y_train) != set(CLASSES) or set(y_stream) != set(CLASSES):
            raise ValueError("Both training and untouched stream data must contain all three actions")
        trial_numbers = [int(row["trial"]) for row in stream_rows]
        if len(set(trial_numbers)) != len(trial_numbers):
            raise ValueError(
                "Stream trial numbers repeat across runs, so order is ambiguous. Export first_dose_time "
                "and sort by it, or provide one resumed campaign with unique trial numbers."
            )
        # Resumed calibration jobs can produce several run_ids while retaining the original
        # schedule's unique trial numbers. Sort by those schedule indices to reconstruct order.
        stream_order = np.argsort(trial_numbers, kind="stable")
        x_stream, y_stream = x_stream[stream_order], y_stream[stream_order]
        stream_rows = [stream_rows[int(i)] for i in stream_order]
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, random_state=0)
        ).fit(x_train, y_train)
        scaler = model.named_steps["standardscaler"]
        classifier = model.named_steps["logisticregression"]
        x_stream = scaler.transform(x_stream)
        frozen_prediction = classifier.predict(x_stream)
        frozen_acc = accuracy_score(y_stream, frozen_prediction)
        frozen_bacc = balanced_accuracy_score(y_stream, frozen_prediction)
        online_acc, online_bacc = replay_online_update(
            x_stream, y_stream, classifier.classes_, classifier.coef_, classifier.intercept_,
            np.random.default_rng(args.seed), args.learning_rate, args.l2,
            order=np.arange(len(y_stream)),
        )
        print(f"Initial training records: {len(train_rows)} from {args.train_records}")
        print(
            f"Untouched stream records: {len(stream_rows)} from {args.stream_records} "
            f"across {len({row.get('run_id') for row in stream_rows})} resumed run(s)"
        )
        print("Stream sorted by unique schedule trial; each true action label is revealed only after prediction.")
        print(f"Frozen readout: accuracy={frozen_acc:.3f}, balanced_accuracy={frozen_bacc:.3f}")
        print(f"Online supervised update: accuracy={online_acc:.3f}, balanced_accuracy={online_bacc:.3f}")
        print("This evaluates teacher-label adaptation, not catch/miss reinforcement learning.")
        return 0

    if args.records is None:
        parser.error("Provide --records or the pair --train-records and --stream-records")
    rows, x, y = load_records(args.records)
    group_ids = np.asarray([int(row["replicate"]) for row in rows])
    if set(y) != set(CLASSES):
        raise ValueError(f"Need all three action labels; found {sorted(set(y))}")
    if len(np.unique(group_ids)) < 2:
        raise ValueError("Need at least two replicate blocks for held-out replay")

    rng = np.random.default_rng(args.seed)
    frozen_rows = []
    adaptive_rows = []
    for fold_number, (train_idx, test_idx) in enumerate(
        LeaveOneGroupOut().split(x, y, groups=group_ids), start=1
    ):
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, random_state=0)
        ).fit(x[train_idx], y[train_idx])
        scaler = model.named_steps["standardscaler"]
        classifier = model.named_steps["logisticregression"]
        x_test = scaler.transform(x[test_idx])
        y_test = y[test_idx]
        frozen_prediction = classifier.predict(x_test)
        frozen_rows.append((
            int(group_ids[test_idx][0]), len(test_idx),
            accuracy_score(y_test, frozen_prediction),
            balanced_accuracy_score(y_test, frozen_prediction),
        ))

        fold_trials = []
        for _ in range(args.permutations):
            fold_trials.append(replay_online_update(
                x_test, y_test, classifier.classes_, classifier.coef_, classifier.intercept_,
                rng, args.learning_rate, args.l2,
            ))
        adaptive_rows.append((
            int(group_ids[test_idx][0]), len(test_idx),
            float(np.mean([score[0] for score in fold_trials])),
            float(np.mean([score[1] for score in fold_trials])),
            float(np.std([score[1] for score in fold_trials], ddof=1)) if args.permutations > 1 else 0.0,
        ))

    print(f"Complete calibration records: {len(rows)}")
    print("Feedback simulated: after each prediction, reveal the coordinate-derived correct action and update.")
    print("This is supervised teacher feedback, not catch/miss reinforcement learning.")
    print("Held-out replicate results (frozen vs online-updated prequential replay):")
    for frozen, adaptive in zip(frozen_rows, adaptive_rows):
        rep, count, acc, bacc = frozen
        _, _, online_acc, online_bacc, online_sd = adaptive
        print(
            f"  rep {rep}: n={count}; frozen bAcc={bacc:.3f}, online bAcc="
            f"{online_bacc:.3f} +/- {online_sd:.3f}; frozen acc={acc:.3f}, "
            f"online acc={online_acc:.3f}"
        )
    print(
        "Mean fold balanced accuracy: frozen="
        f"{np.mean([row[3] for row in frozen_rows]):.3f}, online="
        f"{np.mean([row[3] for row in adaptive_rows]):.3f}"
    )
    print("Replay orders are randomized; their SD describes order sensitivity, not a confidence interval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
