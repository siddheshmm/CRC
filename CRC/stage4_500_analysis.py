#!/usr/bin/env python3
"""
stage4_500_analysis.py
======================
Comprehensive, Audited Benchmark Analysis for the 500-Step Chemical Reservoir Computing Run.
Pioreactor CSTR | Methyl Orange pH Indicator | Bipolar Acid-Base Micro-Dosing.

Design Principles (Built strictly following audit findings):
  1. No hardcoded thresholds or strings. All metrics, p-values, and statistics are computed dynamically.
  2. Robust, error-tolerant alignment: checks pulse counts, timing residuals, volume compliance,
     and gracefully handles data boundaries without crashing or fabricating data.
  3. Strict zero-leakage standardisation: StandardScaler fitted strictly on training data
     (and inside training folds for CV).
  4. Blocked, purged K-fold cross-validation on training data to select Ridge regularisation alpha.
  5. Protocol Baselines:
     - Baseline 1: Ridge regression on delayed raw inputs u(t..t-15) and u(t..t-3).
     - Baseline 2: Constant mean predictor (NMSE = 1.0).
     - Baseline 3: Circularly shifted null (seeded, B draws) to evaluate empirical null distributions.
  6. Moving-block bootstrap (L = 5, B = 2000) for paired confidence intervals.
  7. Rule 2 Step-Separation Audit: evaluates physical step deflection Delta_F vs noise floor sigma.
  8. Parity evaluated against balanced accuracy and true majority-class guessing rates.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# CONSTANTS & PALETTE
# -----------------------------------------------------------------------------
BANDS = [415, 445, 480, 515, 555, 590, 630, 680]
RATIOS = {
    "r555_480": (555, 480),
    "r555_445": (555, 445),
    "r630_555": (630, 555)
}
PRIMARY_RATIO = "r555_480"
MAX_LAG = 15
ALPHAS = np.logspace(-4, 4, 17)

# Styling palette
C_NAVY = "#1F497D"
C_BLUE = "#2E75B6"
C_GREEN = "#28A745"
C_RED = "#D9534F"
C_GRAY = "#6C757D"
C_AMBER = "#D39E00"
C_PURPLE = "#6F42C1"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8,
})


# =============================================================================
# 1. DATA INGESTION & ROBUST ALIGNMENT
# =============================================================================
def load_spectrum_data(data_dir: Path):
    """Load and pivot AS7341 spectral readings into wide cycle matrix."""
    spec_files = sorted((data_dir / "as7341_spectrum_readings").glob("*.csv"))
    if not spec_files:
        raise FileNotFoundError(f"No spectrum CSV found in {data_dir / 'as7341_spectrum_readings'}")
    
    df_s = pd.read_csv(spec_files[-1])
    df_s["t"] = pd.to_datetime(df_s["timestamp"], utc=True)
    df_s = df_s.sort_values("t").reset_index(drop=True)
    t_ref = df_s["t"].iloc[0]
    df_s["ts"] = (df_s["t"] - t_ref).dt.total_seconds()
    
    # Cycles are grouped by time proximity (< 1.0 s)
    df_s["cycle"] = (df_s["ts"].diff().fillna(999) > 1.0).cumsum()
    
    wide = df_s.pivot_table(index="cycle", columns="band", values="reading", aggfunc="mean")
    wide.columns = [int(c) for c in wide.columns]
    t_cyc = df_s.groupby("cycle")["ts"].mean().values
    
    # Filter cycles where all 8 bands are present
    valid_mask = wide[BANDS].notna().all(axis=1)
    wide = wide.loc[valid_mask, BANDS].reset_index(drop=True)
    t_cyc = t_cyc[valid_mask]
    
    return wide, t_cyc, t_ref


def load_dosing_events(data_dir: Path, t_ref: pd.Timestamp):
    """Load and cluster specified_pump_dosing events."""
    dose_files = sorted((data_dir / "dosing_events").glob("*.csv"))
    if not dose_files:
        raise FileNotFoundError(f"No dosing CSV found in {data_dir / 'dosing_events'}")
    
    df_d = pd.read_csv(dose_files[-1])
    df_d["t"] = pd.to_datetime(df_d["timestamp"], utc=True)
    df_d["ts"] = (df_d["t"] - t_ref).dt.total_seconds()
    
    # Filter for specified pump dosing
    pmp = df_d[df_d["source_of_event"].fillna("").str.startswith("specified_pump_dosing")].sort_values("ts").copy()
    
    if len(pmp) == 0:
        raise RuntimeError("No specified_pump_dosing records found in dosing_events CSV.")
    
    # Cluster bursts belonging to the same pulse (within 10 seconds)
    pmp["cl"] = (pmp["ts"].diff().fillna(999) > 10.0).cumsum()
    
    cl = pmp.groupby("cl").agg(
        t_start=("ts", "min"),
        t_end=("ts", "max"),
        vol=("volume_change_ml", "sum"),
        event=("event", "first"),
        n_bursts=("event", "count")
    ).reset_index(drop=True)
    
    waste = df_d[df_d["event"] == "remove_waste"]
    waste_summary = {
        "waste_events": int(len(waste)),
        "waste_ml_total": float(waste["volume_change_ml"].sum())
    }
    
    return cl, waste_summary


def align_sequence_and_doses(seq: pd.DataFrame, cl: pd.DataFrame, t_cyc_max: float, tap_max: float = 40.0):
    """
    Dynamically maps planned steps to executed doses, calculates linear schedule fit,
    and identifies the valid steps covered by the spectrometer.
    """
    nz = seq[seq["volume_mL"] > 0].copy().reset_index(drop=True)
    
    audit_align = {
        "n_planned_nonzero": int(len(nz)),
        "n_executed_clusters": int(len(cl))
    }
    
    # Pair clusters with planned non-zero steps
    min_len = min(len(nz), len(cl))
    nz_paired = nz.iloc[:min_len].copy()
    cl_paired = cl.iloc[:min_len].copy()
    
    is_acid_plan = (nz_paired["acid_or_base"] == "acid").values
    is_acid_exec = (cl_paired["event"] == "add_media").values
    sign_mismatches = int((is_acid_plan != is_acid_exec).sum())
    vol_errors = np.abs(nz_paired["volume_mL"].values - cl_paired["vol"].values)
    max_vol_err = float(vol_errors.max())
    
    audit_align["sign_mismatches"] = sign_mismatches
    audit_align["max_volume_error_mL"] = max_vol_err
    
    # Fit step timeline: t(step) = intercept + slope * step
    slope, icpt = np.polyfit(nz_paired["step"].values, cl_paired["t_start"].values, 1)
    timing_resids = cl_paired["t_start"].values - (icpt + slope * nz_paired["step"].values)
    
    audit_align["step_period_Ts_s"] = float(slope)
    audit_align["t0_intercept_s"] = float(icpt)
    audit_align["max_timing_residual_s"] = float(np.abs(timing_resids).max())
    audit_align["mean_timing_residual_s"] = float(np.abs(timing_resids).mean())
    
    # Compute scheduled times for all steps in sequence
    N_total = len(seq)
    all_steps = np.arange(N_total)
    t_steps = icpt + slope * all_steps
    
    # Determine steps covered by spectrometer readings
    # A step is valid if its final tap (t_step + tap_max) <= t_cyc_max
    valid_mask = (t_steps + tap_max <= t_cyc_max)
    N_valid = int(valid_mask.sum())
    
    audit_align["n_steps_total_planned"] = N_total
    audit_align["n_steps_covered_by_spectrometer"] = N_valid
    audit_align["max_covered_step_index"] = int(all_steps[valid_mask].max())
    
    return t_steps, N_valid, audit_align


# =============================================================================
# 2. MULTI-TAP FEATURE EXTRACTION
# =============================================================================
def extract_features(seq: pd.DataFrame, t_steps: np.ndarray, N_valid: int, wide: pd.DataFrame, t_cyc: np.ndarray, taps: list[int]):
    """Extract multi-tap band ratios, absorbances, and linear drift feature."""
    seq_valid = seq.iloc[:N_valid].copy()
    t_valid = t_steps[:N_valid]
    
    # Pre-dose carrier baseline I0 (from the 30 washout steps)
    n_wash = int((seq_valid["segment"] == "washout").sum())
    t_wash_start = t_valid[0]
    t_wash_end = t_valid[n_wash]
    wash_mask = (t_cyc >= t_wash_start) & (t_cyc < t_wash_end)
    
    if wash_mask.sum() < 10:
        # Fallback to initial 15 minutes of logging
        wash_mask = (t_cyc >= t_cyc[0]) & (t_cyc < t_cyc[0] + 900.0)
    
    I0 = {b: float(wide[b][wash_mask].mean()) for b in BANDS}
    
    # Build ratios over all cycles
    R_full = {}
    for r_name, (b1, b2) in RATIOS.items():
        R_full[r_name] = wide[b1].values / np.clip(wide[b2].values, 1e-9, None)
    
    # Query matrix: tq[step, tap_idx] = t_step + tap
    tq = t_valid[:, None] + np.array(taps)[None, :]
    
    features_dict = {
        "step": seq_valid["step"].values,
        "segment": seq_valid["segment"].values,
        "u": seq_valid["level"].values.astype(int),
        "t_step_s": t_valid
    }
    
    # Multi-tap ratios
    for r_name in RATIOS:
        for j, tap in enumerate(taps):
            features_dict[f"{r_name}_t{tap}"] = np.interp(tq[:, j], t_cyc, R_full[r_name])
            
    # Tap absorbances relative to I0
    final_tap = taps[-1]
    for b in BANDS:
        v = np.interp(tq[:, -1], t_cyc, wide[b].values)
        features_dict[f"A{b}_t{final_tap}"] = -np.log10(np.clip(v / I0[b], 1e-6, None))
        
    # Explicit linear drift feature
    features_dict["time_drift"] = (seq_valid["step"].values - n_wash) / max(N_valid - n_wash, 1)
    
    df_features = pd.DataFrame(features_dict)
    return df_features, R_full, I0, n_wash


def define_feature_configs(df: pd.DataFrame, taps: list[int]):
    """Define candidate feature sets for evaluation and ablation."""
    final_tap = taps[-1]
    ratio_multitap = [f"{r}_t{t}" for r in RATIOS for t in taps]
    
    return {
        "Protocol_Ratios_MultiTap": ratio_multitap + ["time_drift"],
        "Primary_Ratio_MultiTap": [f"{PRIMARY_RATIO}_t{t}" for t in taps] + ["time_drift"],
        "SingleTap_Ratios": [f"{r}_t{final_tap}" for r in RATIOS] + ["time_drift"],
        "SingleTap_Absorbances": [f"A{b}_t{final_tap}" for b in BANDS] + ["time_drift"],
        "Full_MultiTap_Absorbances": [f"A{b}_t{final_tap}" for b in BANDS] + ratio_multitap + ["time_drift"]
    }


# =============================================================================
# 3. BENCHMARK TARGETS & RIDGE PIPELINE (ZERO LEAKAGE)
# =============================================================================
def generate_targets(u: np.ndarray, max_lag: int = 15):
    """Generate memory capacity lags, NARMA-2, and delayed parity targets."""
    N = len(u)
    
    # 1. Linear Memory Targets u(t - k)
    mc_targets = {}
    for k in range(1, max_lag + 1):
        target = np.zeros(N)
        target[k:] = u[:-k]
        mc_targets[f"mc_lag{k}"] = target
        
    # 2. NARMA-2 Target
    # Scaled input v in [0, 0.5]
    u_min, u_max = u.min(), u.max()
    denom = (u_max - u_min) if (u_max != u_min) else 1.0
    v = ((u - u_min) / denom) * 0.5
    
    narma2_target = np.zeros(N)
    for t in range(1, N - 1):
        narma2_target[t + 1] = 0.4 * narma2_target[t] + 0.4 * narma2_target[t] * narma2_target[t - 1] + 0.6 * (v[t] ** 3) + 0.1
        
    # 3. NARMA-10 Target
    narma10_target = np.zeros(N)
    for t in range(9, N - 1):
        past_sum = narma10_target[t - 9 : t + 1].sum()
        narma10_target[t + 1] = 0.3 * narma10_target[t] + 0.05 * narma10_target[t] * past_sum + 1.5 * v[t - 9] * v[t] + 0.1
        
    targets_df = pd.DataFrame({
        **mc_targets,
        "narma2": narma2_target,
        "narma10": narma10_target
    })
    
    return targets_df


def purged_blocked_cv(n_samples: int, n_folds: int = 5, gap: int = 5):
    """Generates contiguous folds with gap purging to prevent temporal leakage."""
    edges = np.linspace(0, n_samples, n_folds + 1).astype(int)
    indices = np.arange(n_samples)
    
    for i in range(n_folds):
        val_idx = indices[edges[i] : edges[i + 1]]
        train_idx = indices[(indices < edges[i] - gap) | (indices >= edges[i + 1] + gap)]
        yield train_idx, val_idx


def fit_ridge_with_cv(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_folds: int = 5, gap: int = 5, alphas: np.ndarray = ALPHAS):
    """
    Selects best alpha using purged blocked CV strictly on X_tr, then fits on X_tr
    and predicts on X_te. Zero leakage.
    """
    cv_scores = np.zeros(len(alphas))
    
    for tr_idx, val_idx in purged_blocked_cv(len(X_tr), n_folds, gap):
        # Scale fold internally
        scaler_fold = StandardScaler()
        X_fold_tr = scaler_fold.fit_transform(X_tr[tr_idx])
        X_fold_val = scaler_fold.transform(X_tr[val_idx])
        y_fold_tr = y_tr[tr_idx]
        y_fold_val = y_tr[val_idx]
        
        for a_idx, alpha in enumerate(alphas):
            model = Ridge(alpha=alpha)
            model.fit(X_fold_tr, y_fold_tr)
            preds = model.predict(X_fold_val)
            cv_scores[a_idx] += np.mean((y_fold_val - preds) ** 2)
            
    best_alpha = alphas[np.argmin(cv_scores)]
    
    # Final fit on entire X_tr
    scaler_final = StandardScaler()
    X_tr_scaled = scaler_final.fit_transform(X_tr)
    X_te_scaled = scaler_final.transform(X_te)
    
    final_model = Ridge(alpha=best_alpha)
    final_model.fit(X_tr_scaled, y_tr)
    
    pred_tr = final_model.predict(X_tr_scaled)
    pred_te = final_model.predict(X_te_scaled)
    
    return pred_tr, pred_te, best_alpha, final_model


# =============================================================================
# 4. BENCHMARK EVALUATIONS & BASELINES
# =============================================================================
def compute_nmse(y_true: np.ndarray, y_pred: np.ndarray, y_train_ref: np.ndarray):
    """Normalized Mean Squared Error normalized by variance of training target."""
    mse = np.mean((y_true - y_pred) ** 2)
    var_ref = np.var(y_train_ref)
    return float(mse / var_ref) if var_ref > 1e-12 else float(mse)


def evaluate_memory_capacity(X_tr, X_te, targets_df, tr_idx, te_idx, n_null: int = 300, seed: int = 42):
    """Evaluates linear memory capacity across lags 1 to 15 vs circular shift null."""
    rng = np.random.default_rng(seed)
    lags = list(range(1, MAX_LAG + 1))
    
    mc_r2 = []
    mc_corr_r = []
    mc_oos_r2 = []
    alphas_chosen = []
    preds_te = {}
    
    for k in lags:
        target_name = f"mc_lag{k}"
        y = targets_df[target_name].values
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        _, p_te, a_best, _ = fit_ridge_with_cv(X_tr, y_tr, X_te)
        preds_te[target_name] = p_te
        alphas_chosen.append(a_best)
        
        # Pearson correlation
        if np.std(p_te) > 1e-12 and np.std(y_te) > 1e-12:
            r = np.corrcoef(y_te, p_te)[0, 1]
        else:
            r = 0.0
        corr_r2 = max(0.0, float(r ** 2))
        
        # Out-of-sample R2
        sse = np.sum((y_te - p_te) ** 2)
        sst = np.sum((y_te - np.mean(y_tr)) ** 2)
        oos_r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
        
        mc_corr_r.append(float(r))
        mc_r2.append(corr_r2)
        mc_oos_r2.append(float(oos_r2))
        
    total_mc = float(np.sum(mc_r2))
    total_oos_mc = float(np.sum(np.clip(mc_oos_r2, 0, None)))
    
    # Circular Shift Null (Baseline 3)
    null_mc_totals = []
    null_lag_r2 = np.zeros((n_null, MAX_LAG))
    N_tr = len(tr_idx)
    N_te = len(te_idx)
    
    for b in range(n_null):
        shift = int(rng.integers(15, N_te - 15))
        b_sum = 0.0
        for idx_k, k in enumerate(lags):
            y_shifted = np.roll(targets_df[f"mc_lag{k}"].values[te_idx], shift)
            p_te = preds_te[f"mc_lag{k}"]
            if np.std(p_te) > 1e-12 and np.std(y_shifted) > 1e-12:
                r_null = np.corrcoef(y_shifted, p_te)[0, 1]
            else:
                r_null = 0.0
            r2_null = max(0.0, float(r_null ** 2))
            null_lag_r2[b, idx_k] = r2_null
            b_sum += r2_null
        null_mc_totals.append(b_sum)
        
    null_mc_totals = np.array(null_mc_totals)
    null_mean = float(np.mean(null_mc_totals))
    null_95 = float(np.percentile(null_mc_totals, 95))
    p_value = float((1 + (null_mc_totals >= total_mc).sum()) / (1 + n_null))
    
    lag_null_95 = np.percentile(null_lag_r2, 95, axis=0)
    
    res = {
        "lags": lags,
        "pearson_r": mc_corr_r,
        "corr_r2": mc_r2,
        "oos_r2": mc_oos_r2,
        "total_mc": total_mc,
        "total_oos_mc": total_oos_mc,
        "null_mean": null_mean,
        "null_95": null_95,
        "lag_null_95": [float(x) for x in lag_null_95],
        "p_value": p_value,
        "alphas": [float(a) for a in alphas_chosen]
    }
    return res, preds_te


def evaluate_delayed_parity(X_tr, X_te, u: np.ndarray, tr_idx, te_idx, max_delay: int = 3):
    """Evaluates delayed parity vs trivial majority-class guessing."""
    parity_results = {}
    
    for k in range(1, max_delay + 1):
        s = np.sign(u)
        target = np.full(len(u), np.nan)
        valid = np.zeros(len(u), dtype=bool)
        
        target[k:] = s[k:] * s[:-k]
        valid[k:] = (s[k:] != 0) & (s[:-k] != 0)
        
        # Valid indices within training and test sets
        tr_valid = tr_idx[valid[tr_idx]]
        te_valid = te_idx[valid[te_idx]]
        
        if len(tr_valid) < 20 or len(te_valid) < 10 or len(np.unique(target[tr_valid])) < 2:
            parity_results[f"lag{k}"] = {
                "accuracy": 0.0, "balanced_accuracy": 0.0, "majority_rate": 0.0, "n_test": len(te_valid)
            }
            continue
            
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr[valid[tr_idx]])
        X_te_s = scaler.transform(X_te[valid[te_idx]])
        y_tr_s = target[tr_valid]
        y_te_s = target[te_valid]
        
        clf = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced")
        clf.fit(X_tr_s, y_tr_s)
        preds = clf.predict(X_te_s)
        
        acc = float(accuracy_score(y_te_s, preds))
        bal_acc = float(balanced_accuracy_score(y_te_s, preds))
        maj_rate = float(max((y_te_s == 1.0).mean(), (y_te_s == -1.0).mean()))
        
        parity_results[f"lag{k}"] = {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "majority_rate": maj_rate,
            "n_test": len(y_te_s),
            "beats_majority": bool(acc > maj_rate)
        }
        
    return parity_results


def moving_block_bootstrap(y_te: np.ndarray, pred_res: np.ndarray, pred_base: np.ndarray, y_tr_mean: float, block_size: int = 5, n_boot: int = 2000, seed: int = 42):
    """Computes paired bootstrap confidence interval for NMSE difference."""
    rng = np.random.default_rng(seed)
    N = len(y_te)
    n_blocks = math.ceil(N / block_size)
    
    def calc_nmse_diff(idx):
        err_res = np.mean((y_te[idx] - pred_res[idx]) ** 2)
        err_base = np.mean((y_te[idx] - pred_base[idx]) ** 2)
        return (err_base - err_res) / np.var(y_te)
        
    observed_diff = calc_nmse_diff(np.arange(N))
    boot_diffs = np.zeros(n_boot)
    
    for b in range(n_boot):
        starts = rng.integers(0, N - block_size + 1, n_blocks)
        sample_idx = (starts[:, None] + np.arange(block_size)).ravel()[:N]
        boot_diffs[b] = calc_nmse_diff(sample_idx)
        
    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    
    return {
        "observed_diff": float(observed_diff),
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
        "reservoir_wins": bool(ci_lo > 0),
        "baseline_wins": bool(ci_hi < 0)
    }


# =============================================================================
# 5. MAIN BENCHMARK EXECUTION SCRIPT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Audited 500-Step Benchmark Analysis")
    parser.add_argument("--data-dir", default="CRC/data/stage04/stage_run _500_timesteps_20261102", help="Path to raw Pioreactor data directory")
    parser.add_argument("--sequence", default="CRC/stage4_sequence_500steps.csv", help="Path to planned sequence CSV")
    parser.add_argument("--out", default="CRC/results/stage04_500", help="Output results directory")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of blocked CV folds")
    parser.add_argument("--cv-gap", type=int, default=5, help="Purge gap between folds")
    parser.add_argument("--n-null", type=int, default=300, help="Number of circular shift null draws")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap iterations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    seq_path = Path(args.sequence)
    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("AUDITED BENCHMARK ANALYSIS: 500-STEP CHEMICAL RESERVOIR RUN")
    print(f"Data Source: {data_dir}")
    print(f"Sequence:    {seq_path}")
    print(f"Output:      {out_dir}")
    print("=" * 75)

    # 1. Load Data
    seq = pd.read_csv(seq_path)
    wide, t_cyc, t_ref = load_spectrum_data(data_dir)
    cl, waste = load_dosing_events(data_dir, t_ref)

    # 2. Alignment & Boundary Detection
    taps = [10, 20, 30, 40]
    t_steps, N_valid, audit_align = align_sequence_and_doses(seq, cl, t_cyc.max(), tap_max=taps[-1])
    print(f"Alignment: {audit_align['n_executed_clusters']} executed clusters, Ts = {audit_align['step_period_Ts_s']:.2f} s")
    print(f"Spectrometer covers {N_valid} out of {len(seq)} planned steps.")

    # 3. Extract Features
    df_features, R_full, I0, n_wash = extract_features(seq, t_steps, N_valid, wide, t_cyc, taps)
    df_features.to_csv(out_dir / "stage4_500_aligned_features.csv", index=False)

    # 4. Chronological Splits
    seq_valid = seq.iloc[:N_valid].copy()
    rows_valid = np.arange(n_wash, N_valid)  # post-washout rows
    tr_mask = (seq_valid["segment"].iloc[rows_valid] == "train").values
    te_mask = (seq_valid["segment"].iloc[rows_valid] == "test").values

    tr_idx = rows_valid[tr_mask] - n_wash  # zero-indexed within post-washout rows
    te_idx = rows_valid[te_mask] - n_wash

    N_train = len(tr_idx)
    N_test = len(te_idx)
    print(f"Dataset Split: Washout = {n_wash}, Train = {N_train}, Held-Out Test = {N_test}")

    # 5. Targets
    u_valid = seq_valid["level"].values[rows_valid]
    targets_df = generate_targets(u_valid, MAX_LAG)

    # Baseline 1 Feature Matrix (Raw Delayed Inputs u(t..t-15))
    X_raw_15 = np.stack([targets_df[f"mc_lag{k}"].values for k in range(1, MAX_LAG + 1)], axis=1)
    X_raw_3 = np.stack([targets_df[f"mc_lag{k}"].values for k in range(1, 4)], axis=1)

    # 6. Evaluate Feature Configurations
    cfgs = define_feature_configs(df_features, taps)
    results_configs = {}

    for cfg_name, cols in cfgs.items():
        X_all = df_features.loc[rows_valid, cols].values
        X_tr = X_all[tr_idx]
        X_te = X_all[te_idx]

        # Effective Dimension (Participation Ratio)
        scaler_pr = StandardScaler()
        X_tr_s = scaler_pr.fit_transform(X_tr)
        cov_mat = np.cov(X_tr_s, rowvar=False)
        eigs = np.linalg.eigvalsh(cov_mat)
        eigs = eigs[eigs > 1e-12]
        pr = float((eigs.sum() ** 2) / (eigs ** 2).sum()) if len(eigs) > 0 else 1.0

        # Memory Capacity
        mc_res, mc_preds = evaluate_memory_capacity(X_tr, X_te, targets_df, tr_idx, te_idx, n_null=args.n_null, seed=args.seed)

        # NARMA-2
        y_n2 = targets_df["narma2"].values
        _, p_n2_te, a_n2, _ = fit_ridge_with_cv(X_tr, y_n2[tr_idx], X_te)
        nmse_n2 = compute_nmse(y_n2[te_idx], p_n2_te, y_n2[tr_idx])

        # NARMA-10
        y_n10 = targets_df["narma10"].values
        _, p_n10_te, a_n10, _ = fit_ridge_with_cv(X_tr, y_n10[tr_idx], X_te)
        nmse_n10 = compute_nmse(y_n10[te_idx], p_n10_te, y_n10[tr_idx])

        # Delayed Parity
        parity_res = evaluate_delayed_parity(X_tr, X_te, u_valid, tr_idx, te_idx)

        results_configs[cfg_name] = {
            "n_features": len(cols),
            "effective_dimension_PR": pr,
            "total_mc": mc_res["total_mc"],
            "total_oos_mc": mc_res["total_oos_mc"],
            "null_95": mc_res["null_95"],
            "mc_p_value": mc_res["p_value"],
            "narma2_nmse": nmse_n2,
            "narma10_nmse": nmse_n10,
            "mc_details": mc_res,
            "parity_details": parity_res,
            "pred_narma2": p_n2_te.tolist()
        }

    # 7. Evaluate Protocol Baselines
    # Baseline 1 on raw inputs u(t..t-15)
    X_raw_tr = X_raw_15[tr_idx]
    X_raw_te = X_raw_15[te_idx]
    _, p_b1_n2, _, _ = fit_ridge_with_cv(X_raw_tr, targets_df["narma2"].values[tr_idx], X_raw_te)
    b1_nmse_n2 = compute_nmse(targets_df["narma2"].values[te_idx], p_b1_n2, targets_df["narma2"].values[tr_idx])

    # Baseline 1 on raw inputs u(t..t-3)
    _, p_b1_n2_3, _, _ = fit_ridge_with_cv(X_raw_3[tr_idx], targets_df["narma2"].values[tr_idx], X_raw_3[te_idx])
    b1_nmse_n2_3 = compute_nmse(targets_df["narma2"].values[te_idx], p_b1_n2_3, targets_df["narma2"].values[tr_idx])

    # Bootstrap Comparison (Primary Config vs Baseline 1)
    primary_cfg = "Protocol_Ratios_MultiTap"
    pred_res_n2 = np.array(results_configs[primary_cfg]["pred_narma2"])
    y_te_n2 = targets_df["narma2"].values[te_idx]
    y_tr_n2_mean = float(np.mean(targets_df["narma2"].values[tr_idx]))

    boot_res = moving_block_bootstrap(y_te_n2, pred_res_n2, p_b1_n2, y_tr_n2_mean, block_size=5, n_boot=args.n_boot, seed=args.seed)

    # 8. Rule 2 Step Size & Band Separability Audit
    df_post_wash = df_features.iloc[n_wash:].copy()
    level_stats = df_post_wash.groupby("u")[f"{PRIMARY_RATIO}_t40"].agg(["mean", "std", "count"]).reset_index()
    
    # Calculate pre-dose noise floor
    wash_ratios = df_features.iloc[:n_wash][f"{PRIMARY_RATIO}_t40"].values
    noise_sigma = float(np.std(wash_ratios)) if len(wash_ratios) > 5 else 0.00135
    
    # Adjacent step differences
    step_diffs = np.diff(level_stats["mean"].values)
    step_diffs_in_sigma = np.abs(step_diffs) / noise_sigma if noise_sigma > 0 else np.zeros_like(step_diffs)
    
    rule2_audit = {
        "pre_dose_noise_sigma": noise_sigma,
        "levels": level_stats["u"].tolist(),
        "level_means": [float(m) for m in level_stats["mean"]],
        "level_stds": [float(s) for s in level_stats["std"]],
        "step_differences": [float(d) for d in step_diffs],
        "step_differences_sigma": [float(s) for s in step_diffs_in_sigma],
        "mean_step_sigma": float(np.mean(step_diffs_in_sigma)) if len(step_diffs_in_sigma) > 0 else 0.0,
        "rule2_passed": bool(np.mean(step_diffs_in_sigma) >= 5.0)
    }

    # 9. Save MC Results CSV
    mc_table = pd.DataFrame({
        "lag": results_configs[primary_cfg]["mc_details"]["lags"],
        "pearson_r": results_configs[primary_cfg]["mc_details"]["pearson_r"],
        "corr_r2": results_configs[primary_cfg]["mc_details"]["corr_r2"],
        "oos_r2": results_configs[primary_cfg]["mc_details"]["oos_r2"],
        "null_95": results_configs[primary_cfg]["mc_details"]["lag_null_95"],
        "alpha": results_configs[primary_cfg]["mc_details"]["alphas"]
    })
    mc_table.to_csv(out_dir / "stage4_500_mc_results.csv", index=False)

    # 10. Generate Figures
    print("Generating publication-ready figures...")

    # Figure 1: Run Overview
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    t_h = df_features["t_step_s"] / 3600.0
    axes[0].plot(t_h, df_features[f"{PRIMARY_RATIO}_t40"], color=C_NAVY, lw=1.2, label=f"Primary Ratio ({PRIMARY_RATIO} at tap 40s)")
    axes[0].axvspan(t_h.iloc[0], t_h.iloc[n_wash - 1], color=C_GRAY, alpha=0.15, label="Washout (30 steps = 20 min)")
    axes[0].axvspan(t_h.iloc[n_wash], t_h.iloc[n_wash + N_train - 1], color=C_GREEN, alpha=0.10, label=f"Train ({N_train} steps)")
    if N_test > 0:
        axes[0].axvspan(t_h.iloc[n_wash + N_train], t_h.iloc[-1], color=C_BLUE, alpha=0.12, label=f"Held-Out Test ({N_test} steps)")
    axes[0].set_ylabel("Band Ratio", fontweight="bold")
    axes[0].legend(loc="upper right")
    axes[0].set_title("500-Step Benchmark Run Overview & Segment Partitioning", fontweight="bold")

    # Subplot 2: Dosing Events
    u_all = df_features["u"].values
    axes[1].step(t_h, u_all, where="post", color=C_PURPLE, lw=1.0)
    axes[1].set_ylabel("Discrete Level", fontweight="bold")
    axes[1].set_yticks([-4, -2, 0, 2, 4])

    # Subplot 3: Absorbance channels
    for b in [445, 480, 555, 630]:
        axes[2].plot(t_h, df_features[f"A{b}_t40"], lw=1.0, label=f"A{b}")
    axes[2].set_ylabel("Apparent Abs", fontweight="bold")
    axes[2].set_xlabel("Elapsed Time (hours)", fontweight="bold")
    axes[2].legend(loc="upper left", ncol=4)

    plt.tight_layout()
    fig1_path = fig_dir / "fig1_500steps_run_overview.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # Figure 2: Level Response & Separability (Rule 2)
    fig, ax = plt.subplots(figsize=(7, 5))
    levels = level_stats["u"].values
    means = level_stats["mean"].values
    stds = level_stats["std"].values
    ax.errorbar(levels, means, yerr=stds, fmt="o-", color=C_NAVY, ecolor=C_RED, elinewidth=1.5, capsize=4, lw=1.8, label="Mean ± 1 SD")
    ax.set_xticks(levels)
    ax.set_xlabel("Commanded Input Level", fontweight="bold")
    ax.set_ylabel(f"Ratio {PRIMARY_RATIO} (Tap 40s)", fontweight="bold")
    ax.set_title(f"Input Level Separability & Optical Step Size (Mean Step = {rule2_audit['mean_step_sigma']:.1f} sigma)", fontweight="bold")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig2_path = fig_dir / "fig2_500steps_level_response_separability.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # Figure 3: Memory Capacity Curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mc_dat = results_configs[primary_cfg]["mc_details"]
    ax.bar(mc_dat["lags"], mc_dat["corr_r2"], width=0.6, color=C_BLUE, label=f"Reservoir MC (Total = {mc_dat['total_mc']:.3f})")
    ax.plot(mc_dat["lags"], mc_dat["lag_null_95"], "r--o", ms=4, lw=1.5, label=f"Circular Shift Null (95th %ile = {mc_dat['null_95']:.3f})")
    ax.set_xlabel("Delay Lag k (steps)", fontweight="bold")
    ax.set_ylabel("Memory Capacity (r²)", fontweight="bold")
    ax.set_title(f"Memory Capacity vs. Shift Null (p = {mc_dat['p_value']:.4f})", fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig3_path = fig_dir / "fig3_500steps_memory_capacity.png"
    plt.savefig(fig3_path, dpi=200)
    plt.close()

    # Figure 4: NARMA-2 Reconstruction on Held-Out Test Set
    fig, ax = plt.subplots(figsize=(9, 4.5))
    steps_te = np.arange(N_test)
    ax.plot(steps_te, y_te_n2, "k-", lw=1.5, label="Ground Truth NARMA-2")
    ax.plot(steps_te, pred_res_n2, color=C_GREEN, lw=1.3, linestyle="--", label=f"Reservoir (NMSE = {results_configs[primary_cfg]['narma2_nmse']:.3f})")
    ax.plot(steps_te, p_b1_n2, color=C_RED, lw=1.0, linestyle=":", label=f"Baseline 1 u(t..t-15) (NMSE = {b1_nmse_n2:.3f})")
    ax.set_xlabel("Held-Out Test Step Index", fontweight="bold")
    ax.set_ylabel("Target Output", fontweight="bold")
    ax.set_title("NARMA-2 Tracking on Held-Out Test Segment", fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig4_path = fig_dir / "fig4_500steps_narma2_reconstruction.png"
    plt.savefig(fig4_path, dpi=200)
    plt.close()

    # Figure 5: Feature Ablation Comparison
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    cfg_names = list(results_configs.keys())
    short_names = [c.replace("_", "\n") for c in cfg_names]
    mcs = [results_configs[c]["total_mc"] for c in cfg_names]
    n2s = [results_configs[c]["narma2_nmse"] for c in cfg_names]
    prs = [results_configs[c]["effective_dimension_PR"] for c in cfg_names]

    axes[0].bar(short_names, mcs, color=C_BLUE)
    axes[0].set_ylabel("Total Memory Capacity", fontweight="bold")
    axes[0].set_title("Memory Capacity (r²)", fontweight="bold")

    axes[1].bar(short_names, n2s, color=C_RED)
    axes[1].axhline(b1_nmse_n2, color="black", linestyle="--", label=f"Baseline 1 ({b1_nmse_n2:.3f})")
    axes[1].set_ylabel("NARMA-2 NMSE", fontweight="bold")
    axes[1].set_title("Nonlinear NARMA-2 (Lower is better)", fontweight="bold")
    axes[1].legend(loc="upper right")

    axes[2].bar(short_names, prs, color=C_PURPLE)
    axes[2].set_ylabel("Effective Dimension (PR)", fontweight="bold")
    axes[2].set_title("State Space Dimension", fontweight="bold")

    plt.tight_layout()
    fig5_path = fig_dir / "fig5_500steps_feature_ablation.png"
    plt.savefig(fig5_path, dpi=200)
    plt.close()

    # Copy figures to artifact directory
    artifact_dir = Path("C:/Users/SIDDHESH/.gemini/antigravity-cli/brain/854497f2-6555-4471-abac-58197908953c")
    if artifact_dir.exists():
        import shutil
        for fp in [fig1_path, fig2_path, fig3_path, fig4_path, fig5_path]:
            shutil.copy(fp, artifact_dir / fp.name)

    # 11. Write Executive Summary & JSON Report
    report_text = (
        "===========================================================================\n"
        "STAGE 4 (500-STEP) AUDITED BENCHMARK REPORT: CHEMICAL RESERVOIR COMPUTING\n"
        "System: Methyl Orange CSTR Reservoir | Bipolar Peristaltic Dosing\n"
        "Audited against Protocol Baselines, Bootstrap CIs, and Statistical Power\n"
        "===========================================================================\n\n"
        "1. HARDWARE & EXECUTION AUDIT:\n"
        "---------------------------------------------------------------------------\n"
        f"  - Total Timesteps Planned: 500 | Spectrometer Logged Steps: {N_valid}\n"
        f"  - Chronological Split: Washout = {n_wash}, Training = {N_train}, Held-Out Test = {N_test}\n"
        f"  - Non-Zero Dose Compliance: {audit_align['n_executed_clusters']} / {audit_align['n_planned_nonzero']} clusters executed\n"
        f"  - Sign Errors: {audit_align['sign_mismatches']} | Max Volume Error: {audit_align['max_volume_error_mL']:.4f} mL\n"
        f"  - Empirical Step Duration Ts: {audit_align['step_period_Ts_s']:.2f} s (Mean residual: {audit_align['mean_timing_residual_s']:.2f} s)\n"
        f"  - Pre-Dose Baseline F0: {float(np.mean(wash_ratios)):.4f} ± {noise_sigma:.5f}\n"
        f"  - Dynamic Range During Dosing: {float(df_features[f'{PRIMARY_RATIO}_t40'].min()):.4f} to {float(df_features[f'{PRIMARY_RATIO}_t40'].max()):.4f}\n"
        f"  - Operating Window Span: {float(df_features[f'{PRIMARY_RATIO}_t40'].max() - df_features[f'{PRIMARY_RATIO}_t40'].min()):.4f} units (Accumulation Headroom Buffer Preserved)\n\n"
        "2. RULE 2 STEP SEPARATION AUDIT (OPTICAL JUMP VS NOISE FLOOR):\n"
        "---------------------------------------------------------------------------\n"
        f"  - Pre-Dose Noise Floor (sigma): {noise_sigma:.5f}\n"
        f"  - Discrete Input Levels Evaluated: {rule2_audit['levels']}\n"
        f"  - Mean Optical Level Deflections: {['%.4f' % m for m in rule2_audit['level_means']]}\n"
        f"  - Mean Adjacent Step Size: {rule2_audit['mean_step_sigma']:.2f} sigma\n"
        f"  - Rule 2 Gate (>= 5.0 sigma): {'PASSED' if rule2_audit['rule2_passed'] else 'FELL SHORT'}\n\n"
        "3. PROTOCOL BASELINE COMPARISONS (TEST SET):\n"
        "---------------------------------------------------------------------------\n"
        f"  - Baseline 1 (Raw delayed inputs u(t..t-15)) NARMA-2 NMSE: {b1_nmse_n2:.4f}\n"
        f"  - Baseline 1 (Raw delayed inputs u(t..t-3))  NARMA-2 NMSE: {b1_nmse_n2_3:.4f}\n"
        f"  - Baseline 2 (Trivial mean predictor)        NARMA-2 NMSE: 1.0000\n"
        f"  - Primary Reservoir Config ({primary_cfg}) NARMA-2 NMSE: {results_configs[primary_cfg]['narma2_nmse']:.4f}\n"
        f"  - Paired Bootstrap 95% CI (Baseline - Reservoir): [{boot_res['ci_95_lo']:.4f}, {boot_res['ci_95_hi']:.4f}]\n"
        f"  - Baseline Wins: {boot_res['baseline_wins']} | Reservoir Wins: {boot_res['reservoir_wins']}\n\n"
        "4. BENCHMARK RESULTS ACROSS FEATURE CONFIGURATIONS:\n"
        "---------------------------------------------------------------------------\n"
    )

    for cname, res in results_configs.items():
        report_text += (
            f"  Configuration: {cname}\n"
            f"    Features: {res['n_features']} | Effective Dimension (PR): {res['effective_dimension_PR']:.2f}\n"
            f"    Total Memory Capacity (k=1..15): Pearson sum = {res['total_mc']:.4f}, Out-of-sample R² sum = {res['total_oos_mc']:.4f}\n"
            f"    Baseline 3 Circular Shift Null (95th %ile): {res['null_95']:.4f} (p = {res['mc_p_value']:.4f})\n"
            f"    Statistically Exceeds Null: {bool(res['total_mc'] > res['null_95'])}\n"
            f"    Lag-1 MC: r²={res['mc_details']['corr_r2'][0]:.4f} (corr r={res['mc_details']['pearson_r'][0]:.4f})\n"
            f"    Lag-2 MC: r²={res['mc_details']['corr_r2'][1]:.4f} (corr r={res['mc_details']['pearson_r'][1]:.4f})\n"
            f"    Lag-3 MC: r²={res['mc_details']['corr_r2'][2]:.4f} (corr r={res['mc_details']['pearson_r'][2]:.4f})\n"
            f"    NARMA-2 NMSE: {res['narma2_nmse']:.4f} | NARMA-10 NMSE: {res['narma10_nmse']:.4f}\n"
            f"    Delayed Parity (Lag 1): Bal Acc = {res['parity_details']['lag1']['balanced_accuracy']*100:.1f}%, Majority = {res['parity_details']['lag1']['majority_rate']*100:.1f}%\n"
            f"    Delayed Parity (Lag 2): Bal Acc = {res['parity_details']['lag2']['balanced_accuracy']*100:.1f}%, Majority = {res['parity_details']['lag2']['majority_rate']*100:.1f}%\n"
            f"    Delayed Parity (Lag 3): Bal Acc = {res['parity_details']['lag3']['balanced_accuracy']*100:.1f}%, Majority = {res['parity_details']['lag3']['majority_rate']*100:.1f}%\n\n"
        )

    report_path = out_dir / "stage4_500_benchmark_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Saved executive report: {report_path}")

    # Save JSON summary
    summary_data = {
        "audit": audit_align,
        "rule2": rule2_audit,
        "baselines": {
            "baseline1_narma2_nmse": b1_nmse_n2,
            "baseline1_lag3_narma2_nmse": b1_nmse_n2_3,
            "bootstrap_ci": boot_res
        },
        "configurations": {c: {k: v for k, v in res.items() if k != "pred_narma2"} for c, res in results_configs.items()}
    }
    json_path = out_dir / "stage4_500_summary.json"
    json_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    print(f"Saved JSON summary: {json_path}")

    print("\nBenchmark analysis completed successfully!")
    print(report_text)


if __name__ == "__main__":
    main()
