#!/usr/bin/env python3
"""
stage4_500_frozen_eval.py
=========================
Evaluates pre-trained, frozen readout weights (from Seed 43) ZERO-SHOT on an
unseen experimental run (e.g., Seed 44) without any refitting or adaptation.
Strictly zero data leakage: uses frozen scalers and frozen model parameters.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAX_LAG = 15

def generate_targets(u: np.ndarray):
    N = len(u)
    mc_targets = {f"mc_lag{k}": np.pad(u[:-k], (k, 0)) for k in range(1, MAX_LAG + 1)}
    
    u_min, u_max = u.min(), u.max()
    denom = (u_max - u_min) if (u_max != u_min) else 1.0
    v = ((u - u_min) / denom) * 0.5
    
    narma2_target = np.zeros(N)
    for t in range(1, N - 1):
        narma2_target[t + 1] = 0.4 * narma2_target[t] + 0.4 * narma2_target[t] * narma2_target[t - 1] + 0.6 * (v[t] ** 3) + 0.1
        
    narma10_target = np.zeros(N)
    for t in range(9, N - 1):
        past_sum = narma10_target[t - 9 : t + 1].sum()
        narma10_target[t + 1] = 0.3 * narma10_target[t] + 0.05 * narma10_target[t] * past_sum + 1.5 * v[t - 9] * v[t] + 0.1
        
    return pd.DataFrame({**mc_targets, "narma2": narma2_target, "narma10": narma10_target})

def main():
    parser = argparse.ArgumentParser(description="Zero-Shot Frozen Readout Evaluation")
    parser.add_argument("--features", required=True, help="Path to aligned features CSV of the target run (e.g. Seed 44)")
    parser.add_argument("--frozen-weights", default="CRC/results/frozen_weights_seed43/frozen_readout_weights_seed43.json", help="Path to frozen readout weights JSON")
    parser.add_argument("--out", default="CRC/results/frozen_eval_seed44", help="Output results directory")
    args = parser.parse_args()

    feat_path = Path(args.features)
    frozen_path = Path(args.frozen_weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("ZERO-SHOT FROZEN READOUT EVALUATION (STAGE 6 GENERALIZATION)")
    print(f"Target Features:  {feat_path}")
    print(f"Frozen Weights:   {frozen_path}")
    print(f"Output Directory: {out_dir}")
    print("=" * 75)

    df_target = pd.read_csv(feat_path)
    with open(frozen_path, "r", encoding="utf-8") as f:
        frozen_data = json.load(f)

    # Filter post-washout rows
    post_wash = df_target[df_target["segment"] != "washout"].copy().reset_index(drop=True)
    u_eval = post_wash["u"].values
    targets_eval = generate_targets(u_eval)

    results_zero_shot = {}

    for cfg_name, cfg_info in frozen_data["configurations"].items():
        cols = cfg_info["feature_cols"]
        X_raw = post_wash[cols].values

        # Apply FROZEN standardization (mean & scale from source run)
        mu = np.array(cfg_info["scaler_mean"])
        scale = np.array(cfg_info["scaler_scale"])
        X_scaled = (X_raw - mu) / np.clip(scale, 1e-12, None)

        # 1. Zero-Shot Memory Capacity
        mc_r2 = []
        mc_r = []
        for k in range(1, MAX_LAG + 1):
            m_info = cfg_info["models"][f"mc_lag{k}"]
            w = np.array(m_info["coef"])
            b = m_info["intercept"]
            y_pred = X_scaled @ w + b
            y_true = targets_eval[f"mc_lag{k}"].values

            if np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12:
                corr = np.corrcoef(y_true, y_pred)[0, 1]
            else:
                corr = 0.0
            r2 = max(0.0, float(corr ** 2))
            mc_r.append(float(corr))
            mc_r2.append(r2)

        total_mc = float(np.sum(mc_r2))

        # 2. Zero-Shot NARMA-2
        m_n2 = cfg_info["models"]["narma2"]
        w_n2 = np.array(m_n2["coef"])
        b_n2 = m_n2["intercept"]
        pred_n2 = X_scaled @ w_n2 + b_n2
        true_n2 = targets_eval["narma2"].values
        nmse_n2 = float(np.mean((true_n2 - pred_n2) ** 2) / np.var(true_n2))

        # 3. Zero-Shot NARMA-10
        m_n10 = cfg_info["models"]["narma10"]
        w_n10 = np.array(m_n10["coef"])
        b_n10 = m_n10["intercept"]
        pred_n10 = X_scaled @ w_n10 + b_n10
        true_n10 = targets_eval["narma10"].values
        nmse_n10 = float(np.mean((true_n10 - pred_n10) ** 2) / np.var(true_n10))

        results_zero_shot[cfg_name] = {
            "total_mc": total_mc,
            "mc_lags_r2": mc_r2,
            "mc_lags_r": mc_r,
            "narma2_nmse": nmse_n2,
            "narma10_nmse": nmse_n10
        }
        print(f"Evaluated {cfg_name}: Zero-Shot Total MC = {total_mc:.4f}, NARMA-2 NMSE = {nmse_n2:.4f}")

    # Save summary
    out_json = out_dir / "zero_shot_holdout_summary.json"
    out_json.write_text(json.dumps(results_zero_shot, indent=2), encoding="utf-8")
    print(f"\nZero-shot evaluation results saved to: {out_json}")

if __name__ == "__main__":
    main()
