#!/usr/bin/env python3
"""
stage4_450_analysis.py
======================
Benchmark analysis of the 450-step methyl orange reservoir run (Pioreactor CSTR,
AS7341 readout), written against the chemical reservoir benchmarking plan (Sec. 7, 10).

Usage
-----
    python stage4_450_analysis.py \
        --data-dir  path/to/run_folder \          # has as7341_spectrum_readings/, dosing_events/, od_readings/
        --sequence  stage4_sequence_450steps.csv \ # columns: step, segment, level, volume_mL, acid_or_base
        --out       results_stage4_450

Design choices (differences from the earlier Stage 4/6 scripts, on purpose)
---------------------------------------------------------------------------
* Everything reported is computed; no verdict text is hard-coded. Thresholds that come
  from the plan are listed in PLAN and every gate prints "plan value vs measured".
* Dose <-> step alignment is asserted (count, sign, volume, timing residual), not assumed.
* Feature standardisation uses TRAIN statistics only (also inside every CV fold).
* Ridge alpha is chosen by purged, blocked K-fold CV on the training segment only.
* Memory capacity uses out-of-sample R^2 = 1 - SSE/SST (SST about the train mean),
  with squared Pearson r reported alongside. Negative R^2 is clipped at 0 only when summing.
* Null = circular shift of the input sequence relative to the features (plan baseline 3),
  with the full pipeline (incl. alpha CV) re-run for every shift.
* Baseline 1 = ridge on raw delayed inputs u(t)..u(t-15) (plan), same CV, same split.
* Parity is scored only where u(t) and u(t-k) are both non-zero (otherwise the majority
  class is ~60%, not 50%), with balanced accuracy, the majority rate and a shift-null.
* A reservoir "win" needs a moving-block-bootstrap CI (paired, test steps) that excludes 0.
* Sensitivity: the same benchmarks pooled over a purged blocked CV of all post-washout steps,
  which has more power than the 120-step test segment.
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
from matplotlib.gridspec import GridSpec
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- constants
BANDS = [415, 445, 480, 515, 555, 590, 630, 680]
TAPS = [10, 20, 30, 40, 50, 60]                       # seconds after the step's dose
RATIOS = {"r555_480": (555, 480), "r555_445": (555, 445), "r630_555": (630, 555)}
PRIMARY_RATIO = "r555_480"
MAX_LAG = 15
N_DELAYS_NL = 6                                       # delays 0..5 for degree-1/2 capacity
ALPHAS = np.logspace(-3, 4, 15)

PLAN = dict(                                          # numbers taken from the plan document
    window=(1.40, 1.58), gate_window=(1.47, 1.51), noise_sd_max=0.002,
    drift_pct_10min=0.2, level_step_sigma=5.0, decay_tol=0.20,
    expected_mc=(2.0, 4.0), expected_ed=(2.0, 4.0), plan_steps=600,
)

C_ACID, C_BASE, C_RES = "#D55E00", "#0072B2", "#009E73"
C_BASELINE, C_NULL, C_ACC, C_GRAY = "#555555", "#CC79A7", "#E69F00", "#999999"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.labelsize": 9, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "figure.constrained_layout.use": True,
})


# ============================================================================= I/O
def read_one(data_dir: Path, sub: str) -> pd.DataFrame:
    files = sorted((Path(data_dir) / sub).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV in {Path(data_dir) / sub}")
    return pd.read_csv(files[-1])


def load_spectra(data_dir):
    s = read_one(data_dir, "as7341_spectrum_readings")
    s["t"] = pd.to_datetime(s["timestamp"], utc=True)
    s = s.sort_values("t").reset_index(drop=True)
    t_ref = s["t"].iloc[0]
    s["ts"] = (s["t"] - t_ref).dt.total_seconds()
    # the 8 bands of one cycle are stamped a few ms apart; cycles are ~5 s apart
    s["cycle"] = (s["ts"].diff().fillna(9.0) > 1.0).cumsum()
    wide = s.pivot_table(index="cycle", columns="band", values="reading", aggfunc="mean")
    wide.columns = [int(c) for c in wide.columns]
    t_cyc = s.groupby("cycle")["ts"].mean()
    ok = wide[BANDS].notna().all(axis=1)
    wide, t_cyc = wide.loc[ok, BANDS], t_cyc.loc[ok]
    return wide, t_cyc.values, t_ref


def load_doses(data_dir, t_ref):
    d = read_one(data_dir, "dosing_events")
    d["t"] = pd.to_datetime(d["timestamp"], utc=True)
    d["ts"] = (d["t"] - t_ref).dt.total_seconds()
    x = d[d["source_of_event"].fillna("").str.startswith("specified_pump_dosing")].sort_values("ts").copy()
    x["cl"] = (x["ts"].diff().fillna(999) > 10).cumsum()
    cl = x.groupby("cl").agg(t=("ts", "min"), vol=("volume_change_ml", "sum"),
                             event=("event", "first")).reset_index(drop=True)
    waste = d[d["event"] == "remove_waste"]
    return cl, dict(waste_events=int(len(waste)), waste_ml=float(waste["volume_change_ml"].sum()))


def load_od(data_dir, t_ref):
    try:
        o = read_one(data_dir, "od_readings")
    except FileNotFoundError:
        return None
    o["ts"] = (pd.to_datetime(o["timestamp"], utc=True) - t_ref).dt.total_seconds()
    return o


# ============================================================================= alignment
def align_steps(seq: pd.DataFrame, cl: pd.DataFrame, n_wash: int):
    """Map dose clusters to planned non-zero steps and derive a start time for every step."""
    nz = seq[seq["volume_mL"] > 0].reset_index(drop=True)
    q = {"n_planned_nonzero": int(len(nz)), "n_clusters": int(len(cl))}
    if len(nz) != len(cl):
        raise RuntimeError(f"dose count mismatch: planned {len(nz)} vs logged {len(cl)}")
    is_acid_plan = (nz["acid_or_base"] == "acid").values
    is_acid_log = (cl["event"] == "add_media").values
    q["sign_mismatches"] = int((is_acid_plan != is_acid_log).sum())
    q["max_volume_error_mL"] = float(np.abs(nz["volume_mL"].values - cl["vol"].values).max())
    slope, icpt = np.polyfit(nz["step"].values, cl["t"].values, 1)
    resid = cl["t"].values - (icpt + slope * nz["step"].values)
    q["step_period_fit_s"] = float(slope)
    q["max_timing_residual_s"] = float(np.abs(resid).max())
    if q["sign_mismatches"] or q["max_volume_error_mL"] > 2e-3 or q["max_timing_residual_s"] > 0.5 * slope:
        raise RuntimeError(f"dose alignment failed: {q}")
    steps = np.arange(len(seq))
    known = nz["step"].values
    t_step = np.interp(steps, known, cl["t"].values)
    lo, hi = steps < known.min(), steps > known.max()
    t_step[lo] = cl["t"].values[0] - (known.min() - steps[lo]) * slope
    t_step[hi] = cl["t"].values[-1] + (steps[hi] - known.max()) * slope
    return t_step, q


# ============================================================================= features
def build_features(seq, t_step, wide, t_cyc, n_wash):
    N = len(seq)
    I = {b: wide[b].values for b in BANDS}
    R = {k: I[a] / I[b] for k, (a, b) in RATIOS.items()}
    # carrier-only reference for apparent absorbance: the 20 steps before the first dose
    m0 = (t_cyc >= t_step[n_wash - 20]) & (t_cyc < t_step[n_wash])
    I0 = {b: I[b][m0].mean() for b in BANDS}
    tq = t_step[:, None] + np.array(TAPS)[None, :]
    nearest = np.abs(t_cyc[np.clip(np.searchsorted(t_cyc, tq), 1, len(t_cyc) - 1)] - tq)
    df = pd.DataFrame({"step": np.arange(N), "segment": seq["segment"].values,
                       "u": seq["level"].values.astype(int), "t_s": t_step})
    for k in RATIOS:
        for j, tap in enumerate(TAPS):
            df[f"{k}_t{tap}"] = np.interp(tq[:, j], t_cyc, R[k])
    for b in BANDS:
        v = np.interp(tq[:, -1], t_cyc, I[b])
        df[f"A{b}_t60"] = -np.log10(np.clip(v / I0[b], 1e-6, None))
    df["time"] = (df["step"] - n_wash) / (N - n_wash)
    return df, R, I0, int((nearest > 8).sum())


def feature_configs(df):
    p18 = [f"{k}_t{t}" for k in RATIOS for t in TAPS]
    return {
        "Protocol18 (plan)": p18 + ["time"],
        "Protocol18, no time term": p18,
        "555/480, 6 taps": [f"r555_480_t{t}" for t in TAPS] + ["time"],
        "3 ratios, tap 60": [f"{k}_t60" for k in RATIOS] + ["time"],
        "8-band absorbance, tap 60": [f"A{b}_t60" for b in BANDS] + ["time"],
    }


# ============================================================================= targets
def narma2(v):
    y = np.zeros(len(v))
    for t in range(1, len(v) - 1):
        y[t + 1] = 0.4 * y[t] + 0.4 * y[t] * y[t - 1] + 0.6 * v[t] ** 3 + 0.1
    return y


def narma10(v):
    y = np.zeros(len(v))
    for t in range(9, len(v) - 1):
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * y[:t + 1][-10:].sum() + 1.5 * v[t - 9] * v[t] + 0.1
    return y


def shift_series(u, k):
    out = np.zeros(len(u))
    out[k:] = u[:len(u) - k] if k else u
    return out


def build_targets(u):
    """Stack every ridge target as columns. Returns (Y, names, groups)."""
    x = u / 4.0
    P1 = lambda z: z
    P2 = lambda z: 0.5 * (3 * z ** 2 - 1)
    cols, names, groups = [], [], {}

    def add(name, col, grp):
        cols.append(col); names.append(name); groups.setdefault(grp, []).append(len(names) - 1)

    for k in range(0, MAX_LAG + 1):
        add(f"mc{k}", shift_series(u, k), "mc0" if k == 0 else "mc")
    xs = [shift_series(x, i) for i in range(N_DELAYS_NL)]
    for i in range(N_DELAYS_NL):
        add(f"deg1_d{i}", P1(xs[i]), "deg1")
    for i in range(N_DELAYS_NL):
        add(f"deg2sq_d{i}", P2(xs[i]), "deg2")
    for i in range(N_DELAYS_NL):
        for j in range(i + 1, N_DELAYS_NL):
            add(f"deg2x_d{i}_{j}", P1(xs[i]) * P1(xs[j]), "deg2")
    v = (u + 4.0) / 8.0 * 0.5
    add("narma2", narma2(v), "narma2")
    add("narma10", narma10(v), "narma10")
    return np.stack(cols, 1), names, groups


def lag_matrix(u, K=MAX_LAG):
    return np.stack([shift_series(u, k) for k in range(K + 1)], 1)


# ============================================================================= ridge core
def _std(Xtr, others):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (Xtr - mu) / sd, [(o - mu) / sd for o in others]


def _ridge_path(Xc, Yc, Xv, alphas):
    s, V = np.linalg.eigh(Xc.T @ Xc)
    B = V.T @ (Xc.T @ Yc)
    XV = Xv @ V
    return [XV @ (B / (s + a)[:, None]) for a in alphas]


def blocked_folds(n, k, gap):
    edges = np.linspace(0, n, k + 1).astype(int)
    idx = np.arange(n)
    for i in range(k):
        va = idx[edges[i]:edges[i + 1]]
        tr = idx[(idx < edges[i] - gap) | (idx >= edges[i + 1] + gap)]
        yield tr, va


def ridge_cv_predict(Xtr, Ytr, Xte, nfold=5, gap=5, alphas=ALPHAS):
    """Per-target alpha chosen by purged blocked CV on the training rows only."""
    T = Ytr.shape[1]
    mse = np.zeros((len(alphas), T))
    for tr, va in blocked_folds(len(Xtr), nfold, gap):
        Xs, (Xv,) = _std(Xtr[tr], [Xtr[va]])
        ym = Ytr[tr].mean(0)
        for i, p in enumerate(_ridge_path(Xs, Ytr[tr] - ym, Xv, alphas)):
            mse[i] += ((Ytr[va] - ym - p) ** 2).sum(0)
    best = mse.argmin(0)
    Xs, (Xt,) = _std(Xtr, [Xte])
    ym = Ytr.mean(0)
    P = np.stack(_ridge_path(Xs, Ytr - ym, Xt, alphas), 0)
    return P[best, :, np.arange(T)].T + ym, alphas[best]


def oos_scores(Y, P, ybar):
    sse = ((Y - P) ** 2).sum(0)
    sst = ((Y - ybar) ** 2).sum(0)
    r = np.array([np.corrcoef(Y[:, j], P[:, j])[0, 1] if P[:, j].std() > 1e-12 else 0.0
                  for j in range(Y.shape[1])])
    return 1 - sse / sst, r


def primary_fit(X, Y, tr, te, nfold, gap):
    P, al = ridge_cv_predict(X[tr], Y[tr], X[te], nfold, gap)
    ybar = np.broadcast_to(Y[tr].mean(0), P.shape)
    r2, r = oos_scores(Y[te], P, ybar)
    return dict(P=P, ybar=ybar, r2=r2, r=r, alpha=al)


def outer_cv_fit(X, Y, k_outer, purge, nfold, gap):
    P, YB = np.zeros_like(Y), np.zeros_like(Y)
    for tr, te in blocked_folds(len(X), k_outer, purge):
        P[te], _ = ridge_cv_predict(X[tr], Y[tr], X[te], nfold, gap)
        YB[te] = Y[tr].mean(0)
    r2, r = oos_scores(Y, P, YB)
    return dict(P=P, ybar=YB, r2=r2, r=r)


def null_r2(X, Y, tr, te, n_null, rng, nfold, gap, outer=None):
    """Circular-shift null: roll the targets against the features, re-run the whole pipeline."""
    n = len(Y)
    out = np.zeros((n_null, Y.shape[1]))
    for b in range(n_null):
        Yn = np.roll(Y, int(rng.integers(40, n - 40)), axis=0)
        out[b] = (outer_cv_fit(X, Yn, *outer, nfold, gap)["r2"] if outer
                  else primary_fit(X, Yn, tr, te, nfold, gap)["r2"])
    return out


def cap(r2):  # clipped capacity sum
    return float(np.clip(r2, 0, None).sum())


# ============================================================================= bootstrap
def block_idx(n, block, rng):
    nb = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, nb)
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def paired_boot(Yte, Pres, Pbase, ybar, cols, kind, rng, n_boot, block):
    """Positive difference = reservoir better. kind: 'capacity' (sum clipped R2) or 'nmse'."""
    Er, Eb, V = (Yte - Pres) ** 2, (Yte - Pbase) ** 2, (Yte - ybar) ** 2

    def stat(E, idx):
        sse, sst = E[idx][:, cols].sum(0), V[idx][:, cols].sum(0)
        return np.clip(1 - sse / sst, 0, None).sum() if kind == "capacity" else (sse / sst).mean()

    full = np.arange(len(Yte))
    sr, sb = stat(Er, full), stat(Eb, full)
    d = (sr - sb) if kind == "capacity" else (sb - sr)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        ix = block_idx(len(Yte), block, rng)
        a, b = stat(Er, ix), stat(Eb, ix)
        bs[i] = (a - b) if kind == "capacity" else (b - a)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(reservoir=float(sr), baseline=float(sb), diff=float(d), ci_lo=float(lo), ci_hi=float(hi),
                reservoir_wins=bool(lo > 0), baseline_wins=bool(hi < 0))


# ============================================================================= parity
def parity_xy(u, k):
    s = np.sign(u)
    y, valid = np.full(len(u), np.nan), np.zeros(len(u), bool)
    y[k:] = s[k:] * s[:-k]
    valid[k:] = (s[k:] != 0) & (s[:-k] != 0)
    return y, valid


def parity_select_C(X, y, rows, gap, grid=(0.003, 0.03, 0.3, 3.0)):
    best, bs = grid[0], -1
    for C in grid:
        pr, tr_ = [], []
        for tr, va in blocked_folds(len(rows), 5, gap):
            a, b = rows[tr], rows[va]
            if len(np.unique(y[a])) < 2 or len(b) == 0:
                continue
            Xs, (Xv,) = _std(X[a], [X[b]])
            m = LogisticRegression(C=C, max_iter=300, class_weight="balanced").fit(Xs, y[a])
            pr.append(m.predict(Xv)); tr_.append(y[b])
        if pr:
            s = balanced_accuracy_score(np.concatenate(tr_), np.concatenate(pr))
            if s > bs:
                best, bs = C, s
    return best


def parity_eval(X, u, k, splits, C):
    y, valid = parity_xy(u, k)
    P, T = [], []
    for tr, te in splits:
        a, b = tr[valid[tr]], te[valid[te]]
        if len(a) < 20 or len(b) == 0 or len(np.unique(y[a])) < 2:
            continue
        Xs, (Xt,) = _std(X[a], [X[b]])
        m = LogisticRegression(C=C, max_iter=300, class_weight="balanced").fit(Xs, y[a])
        P.append(m.predict(Xt)); T.append(y[b])
    p, t = np.concatenate(P), np.concatenate(T)
    return dict(bal_acc=float(balanced_accuracy_score(t, p)), acc=float((p == t).mean()),
                majority=float(max((t == 1).mean(), (t == -1).mean())), n=int(len(t)))


# ============================================================================= characterisation
def fir_response(df, ratio, vol_acid, vol_base, n_wash, step_s, n_lag=13, train_rows=None):
    """Per-tap linear impulse response of the ratio to acid and base volumes (mL)."""
    N = len(df)
    L = np.stack([shift_series(vol_acid, j) for j in range(n_lag)] +
                 [shift_series(vol_base, j) for j in range(n_lag)], 1)
    rows = np.arange(n_wash, N)
    fit_rows = rows if train_rows is None else train_rows
    out = []
    for tap in TAPS:
        y = df[f"{ratio}_t{tap}"].values
        D = np.c_[np.ones(len(fit_rows)), L[fit_rows]]
        beta, *_ = np.linalg.lstsq(D, y[fit_rows], rcond=None)
        res = y[fit_rows] - D @ beta
        dof = max(len(fit_rows) - D.shape[1], 1)
        cov = (res @ res / dof) * np.linalg.pinv(D.T @ D)
        se = np.sqrt(np.diag(cov))
        for j in range(n_lag):
            out.append(dict(lag_s=j * step_s + tap, tap=tap, j=j,
                            acid=beta[1 + j], acid_se=se[1 + j],
                            base=beta[1 + n_lag + j], base_se=se[1 + n_lag + j]))
    fir = pd.DataFrame(out).sort_values("lag_s").reset_index(drop=True)
    return fir


def fit_decay(fir, col):
    h, se, l = fir[col].values, fir[col + "_se"].values, fir["lag_s"].values
    ip = int(np.argmax(np.abs(h)))
    m = l >= l[ip]
    f = lambda x, A, tau: A * np.exp(-(x - l[ip]) / tau)
    try:
        p, cv = optimize.curve_fit(f, l[m], h[m], p0=[h[ip], 150.0], sigma=np.maximum(se[m], 1e-9),
                                   bounds=([-np.inf, 20.0], [np.inf, 3000.0]), maxfev=5000)
        return dict(tau_min=float(p[1] / 60), tau_se_min=float(np.sqrt(cv[1, 1]) / 60),
                    peak_gain_per_mL=float(h[ip]), peak_lag_s=float(l[ip]), A=float(p[0]), l0=float(l[ip]))
    except Exception:
        return dict(tau_min=float("nan"), tau_se_min=float("nan"), peak_gain_per_mL=float(h[ip]),
                    peak_lag_s=float(l[ip]), A=float("nan"), l0=float(l[ip]))


def window_stats(t, y):
    sl, ic, *_ = stats.linregress(t / 60.0, y)
    res = y - (ic + sl * t / 60.0)
    return dict(mean=float(y.mean()), sd=float(res.std(ddof=2)), drift_pct_10min=float(sl * 10 / y.mean() * 100),
                n=int(len(y)))


# ============================================================================= plotting helpers
def seg_shade(ax, t_h, seq, n_wash, alpha=0.08):
    seg = seq["segment"].values
    for name, c in [("washout", C_GRAY), ("train", C_RES), ("test", C_ACC)]:
        idx = np.where(seg == name)[0]
        if len(idx):
            ax.axvspan(t_h[idx[0]], t_h[min(idx[-1] + 1, len(t_h) - 1)], color=c, alpha=alpha, lw=0)


def panel(ax, s):
    ax.text(-0.09, 1.06, s, transform=ax.transAxes, fontsize=11, fontweight="bold")


def savefig(fig, out, name):
    p = Path(out) / "figures" / name
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return str(p)


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--out", default="results_stage4_450")
    ap.add_argument("--n-null", type=int, default=300, help="circular-shift null draws (primary config)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-block", type=int, default=10)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-gap", type=int, default=5, help="purge (steps) around validation folds")
    ap.add_argument("--outer-folds", type=int, default=6)
    ap.add_argument("--q-ml-min", type=float, default=4.0, help="measured inflow (Stage 1: 4.0 mL/min)")
    ap.add_argument("--volume-ml", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    R_ = {}                                                         # results container

    # ---------------------------------------------------------------- load & align
    seq = pd.read_csv(a.sequence)
    N = len(seq)
    n_wash = int((seq["segment"] == "washout").sum())
    u = seq["level"].values.astype(int)
    wide, t_cyc, t_ref = load_spectra(a.data_dir)
    cl, waste = load_doses(a.data_dir, t_ref)
    od = load_od(a.data_dir, t_ref)
    t_step, q_align = align_steps(seq, cl, n_wash)
    df, Rser, I0, n_gap_taps = build_features(seq, t_step, wide, t_cyc, n_wash)
    tau_theory_min = a.volume_ml / a.q_ml_min
    t_h = (t_step - t_step[0]) / 3600.0
    dts = np.diff(t_step)
    ts_nom = float(np.median(dts))
    drift_s = t_step - (t_step[n_wash] + (np.arange(N) - n_wash) * ts_nom)

    sig_df = seq.set_index("step")
    vol_acid = np.where(seq["acid_or_base"] == "acid", seq["volume_mL"], 0.0)
    vol_base = np.where(seq["acid_or_base"] == "base", seq["volume_mL"], 0.0)
    dv_acid = float(seq.loc[seq.level == 1, "volume_mL"].iloc[0]) if (seq.level == 1).any() else float("nan")
    dv_base = float(seq.loc[seq.level == -1, "volume_mL"].iloc[0]) if (seq.level == -1).any() else float("nan")

    # ---------------------------------------------------------------- baselines / audit
    F = Rser[PRIMARY_RATIO]
    pre_m = (t_cyc >= t_step[n_wash - 20]) & (t_cyc < t_step[n_wash])
    t_last = t_step[-1]
    post_m = (t_cyc >= t_last + 15 * 60) & (t_cyc < t_last + 35 * 60)
    if post_m.sum() < 100:
        post_m = t_cyc >= t_cyc[-1] - 20 * 60
    pre = window_stats(t_cyc[pre_m], F[pre_m])
    post = window_stats(t_cyc[post_m], F[post_m])
    dose_m = (t_cyc >= t_step[n_wash]) & (t_cyc <= t_last + ts_nom)
    F_min, F_max = float(F[dose_m].min()), float(F[dose_m].max())
    used = (F_max - F_min) / (PLAN["window"][1] - PLAN["window"][0])
    F0, sigma = pre["mean"], pre["sd"]
    audit = dict(
        n_steps=N, n_wash=n_wash, n_train=int((seq.segment == "train").sum()), n_test=int((seq.segment == "test").sum()),
        run_hours=float((t_cyc[-1] - t_cyc[0]) / 3600), step_mean_s=float(dts.mean()), step_sd_s=float(dts.std()),
        step_min_s=float(dts.min()), step_max_s=float(dts.max()), cum_drift_end_s=float(drift_s[-1]),
        pre=pre, post=post, F_min=F_min, F_max=F_max, window_used_frac=float(used),
        post_minus_pre=float(post["mean"] - pre["mean"]), tau_theory_min=tau_theory_min,
        taps_in_data_gaps=n_gap_taps, align=q_align, n_acid_pulses=int((seq.level > 0).sum()),
        n_base_pulses=int((seq.level < 0).sum()), acid_ml=float(vol_acid.sum()), base_ml=float(vol_base.sum()),
        **waste)
    R_["audit"] = audit

    # ---------------------------------------------------------------- characterisation (FIR)
    tr_g = np.where(seq.segment == "train")[0]
    te_g = np.where(seq.segment == "test")[0]
    fir_all = fir_response(df, PRIMARY_RATIO, vol_acid, vol_base, n_wash, ts_nom)
    dec_acid, dec_base = fit_decay(fir_all, "acid"), fit_decay(fir_all, "base")
    step_dF_acid = abs(dec_acid["peak_gain_per_mL"]) * dv_acid
    step_dF_base = abs(dec_base["peak_gain_per_mL"]) * dv_base
    # linear (FIR, tap 60) model fitted on train rows, scored on test rows
    fir_tr = fir_response(df, PRIMARY_RATIO, vol_acid, vol_base, n_wash, ts_nom, train_rows=tr_g)
    n_lag = 13
    L = np.stack([shift_series(vol_acid, j) for j in range(n_lag)] + [shift_series(vol_base, j) for j in range(n_lag)], 1)
    y60 = df[f"{PRIMARY_RATIO}_t60"].values
    D = np.c_[np.ones(N), L]
    beta60, *_ = np.linalg.lstsq(D[tr_g], y60[tr_g], rcond=None)
    pred60 = D @ beta60
    lin_r2_test = float(1 - ((y60[te_g] - pred60[te_g]) ** 2).sum() / ((y60[te_g] - y60[tr_g].mean()) ** 2).sum())
    lin_r2_train = float(1 - ((y60[tr_g] - pred60[tr_g]) ** 2).sum() / ((y60[tr_g] - y60[tr_g].mean()) ** 2).sum())
    R_["response"] = dict(acid=dec_acid, base=dec_base, step_dF_acid=step_dF_acid, step_dF_base=step_dF_base,
                          sigma=sigma, five_sigma=5 * sigma, linear_fir_r2_train=lin_r2_train,
                          linear_fir_r2_test=lin_r2_test)

    # ---------------------------------------------------------------- targets, split, primary evaluation
    Y_full, tnames, groups = build_targets(u.astype(float))
    cfgs = feature_configs(df)
    rows = np.arange(n_wash, N)
    Yp = Y_full[rows]
    tr = np.where(seq.segment.values[rows] == "train")[0]
    te = np.where(seq.segment.values[rows] == "test")[0]
    Xraw = lag_matrix(u.astype(float))[rows]
    gmc, gmc0, gd1, gd2 = groups["mc"], groups["mc0"][0], groups["deg1"], groups["deg2"]
    i_n2, i_n10 = groups["narma2"][0], groups["narma10"][0]
    nl_outer = (a.outer_folds, MAX_LAG)

    cfg_res = {}
    for ci, (cname, cols) in enumerate(cfgs.items()):
        X = df.loc[rows, cols].values
        fit = primary_fit(X, Yp, tr, te, a.cv_folds, a.cv_gap)
        nn = a.n_null if ci == 0 else max(100, a.n_null // 3)
        nul = null_r2(X, Yp, tr, te, nn, rng, a.cv_folds, a.cv_gap)
        cfg_res[cname] = dict(X=X, fit=fit, null=nul)
    prim_name = list(cfgs)[0]
    X = cfg_res[prim_name]["X"]
    fit, nul = cfg_res[prim_name]["fit"], cfg_res[prim_name]["null"]

    base_fit = primary_fit(Xraw, Yp, tr, te, a.cv_folds, a.cv_gap)             # plan baseline 1

    # outer blocked CV on all post-washout steps (sensitivity, more power)
    outer = outer_cv_fit(X, Yp, a.outer_folds, MAX_LAG, a.cv_folds, a.cv_gap)
    nul_outer = null_r2(X, Yp, tr, te, max(100, a.n_null // 3), rng, a.cv_folds, a.cv_gap, outer=nl_outer)

    # ---------------------------------------------------------------- memory capacity summary
    r2 = fit["r2"]
    mc_obs = cap(r2[gmc])
    mc_null_tot = np.clip(nul[:, gmc], 0, None).sum(1)
    pval = lambda obs, nl_: float((1 + (nl_ >= obs).sum()) / (1 + len(nl_)))
    lag_p = np.array([pval(r2[j], nul[:, j]) for j in gmc])
    lag_null95 = np.percentile(nul[:, gmc], 95, axis=0)
    mc_o = cap(outer["r2"][gmc])
    mc_o_null = np.clip(nul_outer[:, gmc], 0, None).sum(1)
    # effective dimension (participation ratio) on ratio features only, train stats
    ratio_cols = [c for c in cfgs[prim_name] if c != "time"]
    Xr = df.loc[rows[tr], ratio_cols].values
    Xs, _ = _std(Xr, [])
    ev = np.sort(np.linalg.eigvalsh(np.cov(Xs, rowvar=False)))[::-1]
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    perm_ev = np.array([np.sort(np.linalg.eigvalsh(np.cov(np.apply_along_axis(rng.permutation, 0, Xs), rowvar=False)))[::-1]
                        for _ in range(200)])
    n_sig_pc = int((ev > np.percentile(perm_ev, 95, axis=0)).sum())
    R_["memory"] = dict(
        total_mc=mc_obs, null_mean=float(mc_null_tot.mean()), null_95=float(np.percentile(mc_null_tot, 95)),
        p_total=pval(mc_obs, mc_null_tot),
        lags=[dict(k=k + 1, r2=float(r2[j]), pearson_r=float(fit["r"][j]), null95=float(lag_null95[k]), p=float(lag_p[k]))
              for k, j in enumerate(gmc)],
        k0=dict(r2=float(r2[gmc0]), pearson_r=float(fit["r"][gmc0]), null95=float(np.percentile(nul[:, gmc0], 95)),
                p=pval(r2[gmc0], nul[:, gmc0])),
        significant_lags=[k + 1 for k in range(MAX_LAG) if lag_p[k] < 0.05],
        outer_total_mc=mc_o, outer_null_95=float(np.percentile(mc_o_null, 95)), outer_p=pval(mc_o, mc_o_null),
        effective_dimension_PR=pr, n_significant_PCs=n_sig_pc,
        n_test=int(len(te)), n_train=int(len(tr)), expected_mc=PLAN["expected_mc"], expected_ed=PLAN["expected_ed"])

    # ---------------------------------------------------------------- nonlinear benchmarks + bootstrap
    Pr, Pb, ybar = fit["P"], base_fit["P"], fit["ybar"]
    Yte = Yp[te]
    boots = {
        "Degree-2 capacity": paired_boot(Yte, Pr, Pb, ybar, gd2, "capacity", rng, a.n_boot, a.boot_block),
        "NARMA-2": paired_boot(Yte, Pr, Pb, ybar, [i_n2], "nmse", rng, a.n_boot, a.boot_block),
        "NARMA-10": paired_boot(Yte, Pr, Pb, ybar, [i_n10], "nmse", rng, a.n_boot, a.boot_block),
    }
    def nmse_t(f, j):
        return float(1 - f["r2"][j])
    def nl_p(j_list, kind):
        if kind == "cap":
            obs = cap(r2[j_list]); nl_ = np.clip(nul[:, j_list], 0, None).sum(1)
            return pval(obs, nl_), float(np.percentile(nl_, 95))
        nm = -(r2[j_list[0]]); nl_ = -nul[:, j_list[0]]                       # lower NMSE is better
        return float((1 + (nl_ <= nm).sum()) / (1 + len(nl_))), float(np.percentile(nl_, 5))
    p_d2, n95_d2 = nl_p(gd2, "cap")
    p_n2, n05_n2 = nl_p([i_n2], "nmse")
    p_n10, n05_n10 = nl_p([i_n10], "nmse")
    R_["nonlinear"] = dict(
        deg1=dict(reservoir=cap(r2[gd1]), baseline=cap(base_fit["r2"][gd1]),
                  null95=float(np.percentile(np.clip(nul[:, gd1], 0, None).sum(1), 95))),
        deg2=dict(reservoir=cap(r2[gd2]), baseline=cap(base_fit["r2"][gd2]), null95=n95_d2, p=p_d2),
        narma2=dict(reservoir_nmse=nmse_t(fit, i_n2), baseline_nmse=nmse_t(base_fit, i_n2), null_nmse_5th=n05_n2, p=p_n2),
        narma10=dict(reservoir_nmse=nmse_t(fit, i_n10), baseline_nmse=nmse_t(base_fit, i_n10), null_nmse_5th=n05_n10, p=p_n10),
        bootstrap=boots)

    # parity (only where both signs are defined)
    all_idx = np.arange(N)
    split_primary = [(tr_g, te_g)]
    split_outer = [(rows[t_], rows[v_]) for t_, v_ in blocked_folds(len(rows), a.outer_folds, MAX_LAG)]
    Xfull = df[cfgs[prim_name]].values
    Xraw_full = lag_matrix(u.astype(float))
    n_par_null = min(a.n_null, 200)
    parity = {}
    for k in (1, 2, 3):
        y_, v_ = parity_xy(u.astype(float), k)
        C = parity_select_C(Xfull, y_, tr_g[v_[tr_g]], a.cv_gap)
        row = dict(C=C)
        for tag, splits in (("primary", split_primary), ("outer", split_outer)):
            res = parity_eval(Xfull, u.astype(float), k, splits, C)
            base = parity_eval(Xraw_full[:, :k + 1], u.astype(float), k, splits, C)
            nb = np.empty(n_par_null)
            for b in range(n_par_null):
                un = u.astype(float).copy()
                un[n_wash:] = np.roll(un[n_wash:], int(rng.integers(40, N - n_wash - 40)))
                nb[b] = parity_eval(Xfull, un, k, splits, C)["bal_acc"]
            res.update(null95=float(np.percentile(nb, 95)), p=float((1 + (nb >= res["bal_acc"]).sum()) / (1 + len(nb))),
                       raw_linear_bal_acc=base["bal_acc"])
            row[tag] = res
        parity[f"k={k}"] = row
    R_["parity"] = parity

    # ---------------------------------------------------------------- config ablation table
    abl = []
    for cname, cr in cfg_res.items():
        f_, n_ = cr["fit"], cr["null"]
        tot = np.clip(n_[:, gmc], 0, None).sum(1)
        abl.append(dict(config=cname, n_features=int(cr["X"].shape[1]), total_mc=cap(f_["r2"][gmc]),
                        mc_null95=float(np.percentile(tot, 95)), deg2=cap(f_["r2"][gd2]),
                        narma2_nmse=float(1 - f_["r2"][i_n2]), narma10_nmse=float(1 - f_["r2"][i_n10])))
    abl = pd.DataFrame(abl)
    R_["ablation"] = abl.to_dict("records")

    # ================================================================== plan gates
    G = []
    def gate(name, plan, meas, ok): G.append(dict(gate=name, plan=plan, measured=meas, status=ok))
    gate("Run length", f"N={PLAN['plan_steps']} (30/400/170)", f"N={N} ({n_wash}/{audit['n_train']}/{audit['n_test']})", "DEVIATION")
    gate("Dose compliance", "all pulses, correct pump",
         f"{q_align['n_clusters']}/{q_align['n_planned_nonzero']} pulses, {q_align['sign_mismatches']} sign errors, "
         f"max vol err {q_align['max_volume_error_mL']:.4f} mL", "PASS")
    gate("Step timing", f"Ts = {ts_nom:.0f} s nominal", f"mean {dts.mean():.2f} s (SD {dts.std():.2f}); end drift {drift_s[-1]:.0f} s", "INFO")
    gate("Pre-run carrier in gate window", f"{PLAN['gate_window']}", f"{pre['mean']:.4f}",
         "PASS" if PLAN["gate_window"][0] <= pre["mean"] <= PLAN["gate_window"][1] else "FAIL")
    gate("Noise SD (pre-run)", f"<= {PLAN['noise_sd_max']}", f"{sigma:.4f}", "PASS" if sigma <= PLAN["noise_sd_max"] else "FAIL")
    gate("Pre-run drift", f"<= {PLAN['drift_pct_10min']} %/10 min", f"{pre['drift_pct_10min']:+.3f}",
         "PASS" if abs(pre["drift_pct_10min"]) <= PLAN["drift_pct_10min"] else "FAIL")
    gate("End-of-run drift", f"<= {PLAN['drift_pct_10min']} %/10 min", f"{post['drift_pct_10min']:+.3f}",
         "PASS" if abs(post["drift_pct_10min"]) <= PLAN["drift_pct_10min"] else "FAIL")
    gate("Pre -> post baseline shift", "small vs noise", f"{audit['post_minus_pre']:+.4f} ({audit['post_minus_pre'] / sigma:+.1f} sigma)", "INFO")
    gate("Responses inside operating window", f"{PLAN['window']}", f"{F_min:.4f} to {F_max:.4f}",
         "PASS" if F_min >= PLAN["window"][0] and F_max <= PLAN["window"][1] else "FAIL")
    gate("Window utilisation", "informative", f"{used * 100:.0f}% of the allowed range", "INFO")
    gate("Level step >= 5 sigma (acid)", f">= {5 * sigma:.4f}", f"{step_dF_acid:.4f}", "PASS" if step_dF_acid >= 5 * sigma else "FAIL")
    gate("Level step >= 5 sigma (base)", f">= {5 * sigma:.4f}", f"{step_dF_base:.4f}", "PASS" if step_dF_base >= 5 * sigma else "FAIL")
    for nm, d in (("acid", dec_acid), ("base", dec_base)):
        rel = (d["tau_min"] - tau_theory_min) / tau_theory_min
        gate(f"Decay constant vs V/Q ({nm})", f"within {PLAN['decay_tol'] * 100:.0f}% of {tau_theory_min:.2f} min",
             f"{d['tau_min']:.2f} min ({rel * 100:+.0f}%)", "PASS" if abs(rel) <= PLAN["decay_tol"] else "FAIL")
    M = R_["memory"]
    gate("Total MC above shift null (test)", "> null 95th", f"{M['total_mc']:.3f} vs {M['null_95']:.3f} (p={M['p_total']:.3f})",
         "PASS" if M["total_mc"] > M["null_95"] else "FAIL")
    gate("Total MC vs plan ballpark", f"{PLAN['expected_mc']}", f"{M['total_mc']:.2f}",
         "IN RANGE" if PLAN["expected_mc"][0] <= M["total_mc"] <= PLAN["expected_mc"][1] else "BELOW" if M["total_mc"] < PLAN["expected_mc"][0] else "ABOVE")
    gate("Effective dimension vs plan ballpark", f"{PLAN['expected_ed']}", f"PR {pr:.2f}; {n_sig_pc} significant PCs",
         "IN RANGE" if PLAN["expected_ed"][0] <= pr <= PLAN["expected_ed"][1] else "BELOW" if pr < PLAN["expected_ed"][0] else "ABOVE")
    for k_, bt in boots.items():
        gate(f"Beats raw-input linear baseline: {k_}", "block-bootstrap CI > 0",
             f"diff {bt['diff']:+.3f} [{bt['ci_lo']:+.3f}, {bt['ci_hi']:+.3f}]",
             "PASS" if bt["reservoir_wins"] else ("BASELINE BETTER" if bt["baseline_wins"] else "NOT SEPARABLE"))
    for k_, pr_ in parity.items():
        pp = pr_["primary"]
        gate(f"Delayed parity {k_} above shift null", "bal. acc > null 95th",
             f"{pp['bal_acc']:.3f} vs {pp['null95']:.3f} (p={pp['p']:.3f}, n={pp['n']})",
             "PASS" if pp["bal_acc"] > pp["null95"] else "FAIL")
    R_["gates"] = G

    # ================================================================== tables
    pd.DataFrame(R_["memory"]["lags"]).to_csv(out / "tables" / "memory_capacity_by_lag.csv", index=False)
    abl.to_csv(out / "tables" / "feature_config_ablation.csv", index=False)
    pd.DataFrame(G).to_csv(out / "tables" / "plan_gates.csv", index=False)
    fir_all.to_csv(out / "tables" / "impulse_response.csv", index=False)
    df.to_csv(out / "tables" / "aligned_features.csv", index=False)
    pd.DataFrame({"name": tnames, "r2_test": r2, "pearson_r_test": fit["r"], "r2_baseline_raw": base_fit["r2"],
                  "r2_outerCV": outer["r2"]}).to_csv(out / "tables" / "all_targets.csv", index=False)

    # ================================================================== FIGURES
    figs = []
    seq_tz = seq
    # ---- Fig 1: run overview
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.6, 1.0, 0.9]))
    t_all_h = (t_cyc - t_step[0]) / 3600.0
    for x in ax:
        seg_shade(x, t_h, seq, n_wash)
    nzp = seq["volume_mL"] > 0
    sgn = np.where(seq["acid_or_base"] == "acid", 1, -1)
    ax[0].vlines(t_h[nzp], 0, (sgn * seq["volume_mL"])[nzp], colors=np.where(sgn[nzp] > 0, C_ACID, C_BASE), lw=1.1)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("dose (mL)\n+ acid / − base")
    ax[0].set_title("Stage 4 run, 450 steps: input, optical state, optics health and timing")
    ax[0].text(t_h[n_wash // 2], ax[0].get_ylim()[1] * 0.6, "washout", ha="center", color=C_GRAY)
    mid_tr = t_h[tr_g].mean(); mid_te = t_h[te_g].mean()
    ax[0].text(mid_tr, ax[0].get_ylim()[1] * 0.75, "train (300)", ha="center", color=C_RES)
    ax[0].text(mid_te, ax[0].get_ylim()[1] * 0.75, "test (120)", ha="center", color=C_ACC)
    ax[1].plot(t_all_h, F, color=C_GRAY, lw=0.4, alpha=0.8, label="raw (5 s)")
    sm = pd.Series(F).rolling(12, center=True, min_periods=1).median().values
    ax[1].plot(t_all_h, sm, color="k", lw=0.9, label="1-min rolling median")
    ax[1].axhspan(F0 - 3 * sigma, F0 + 3 * sigma, color=C_RES, alpha=0.18, label=f"pre-run baseline ±3σ (σ={sigma:.4f})")
    ax[1].set_ylabel("555 / 480 ratio")
    ax[1].legend(loc="upper right", ncol=3)
    ax[1].text(0.01, 0.04, f"dosing range {F_min:.3f}–{F_max:.3f} = {used * 100:.0f}% of the 1.40–1.58 operating window",
               transform=ax[1].transAxes, fontsize=8)
    if od is not None:
        for ch, ang, c in ((3, 45, C_ACID), (4, 135, C_BASE)):
            o = od[od["channel"] == ch]
            ax[2].plot((o["ts"] - t_step[0]) / 3600, o["od_reading"], color=c, lw=0.6, label=f"OD {ang}°")
        ax[2].legend(loc="upper right", ncol=2)
    ax[2].set_ylabel("OD (a.u.)")
    ax[3].plot(t_h, drift_s, color="k", lw=1.0)
    ax[3].set_ylabel("cumulative step\ntiming drift (s)")
    ax[3].set_xlabel("time since step 0 (h)")
    ax[3].text(0.01, 0.8, f"step period {dts.mean():.2f} ± {dts.std():.2f} s (nominal 60)", transform=ax[3].transAxes)
    figs.append(savefig(fig, out, "fig1_run_overview.png"))

    # ---- Fig 2: system characterisation
    fig = plt.figure(figsize=(11, 8))
    gs = GridSpec(2, 2, figure=fig)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    resp = df[f"{PRIMARY_RATIO}_t30"].values - F0
    levels = np.arange(-4, 5)
    data = [resp[n_wash:][u[n_wash:] == l] for l in levels]
    bp = ax.boxplot(data, positions=levels, widths=0.6, patch_artist=True, showfliers=False)
    for patch, l in zip(bp["boxes"], levels):
        patch.set_facecolor(C_BASE if l < 0 else C_ACID if l > 0 else C_GRAY); patch.set_alpha(0.45)
    prev0 = np.r_[False, u[:-1] == 0]
    iso = [resp[n_wash:][(u[n_wash:] == l) & prev0[n_wash:]] for l in levels]
    ax.plot(levels, [np.mean(v) if len(v) else np.nan for v in iso], "kD", ms=4, label="isolated pulses (previous step = 0)")
    ax.axhspan(-3 * sigma, 3 * sigma, color=C_RES, alpha=0.15, label="±3σ noise")
    ax.set_xlabel("input level u(t)"); ax.set_ylabel("Δ ratio at tap 30 s")
    ax.set_title("Response vs input level"); ax.legend(loc="upper right")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
    for col, c, lab, d in (("acid", C_ACID, "acid", dec_acid), ("base", C_BASE, "base", dec_base)):
        ax.errorbar(fir_all["lag_s"] / 60, fir_all[col], yerr=fir_all[col + "_se"], fmt="o", ms=2.5, lw=0.7, color=c, alpha=0.8,
                    label=f"{lab}: τ = {d['tau_min']:.2f} ± {d['tau_se_min']:.2f} min")
        if np.isfinite(d["A"]):
            xx = np.linspace(d["l0"], fir_all["lag_s"].max(), 100)
            ax.plot(xx / 60, d["A"] * np.exp(-(xx - d["l0"]) / (d["tau_min"] * 60)), color=c, lw=1.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(tau_theory_min, color="k", ls=":", lw=1, label=f"V/Q = {tau_theory_min:.2f} min")
    ax.set_xlabel("time after pulse (min)"); ax.set_ylabel("Δ ratio per mL dosed")
    ax.set_title("Linear impulse response (FIR fit)"); ax.legend()
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c")
    ax.scatter(pred60[n_wash:] - F0, y60[n_wash:] - F0, s=8, alpha=0.4, color=C_GRAY)
    ax.scatter(pred60[te_g] - F0, y60[te_g] - F0, s=10, alpha=0.8, color=C_ACC, label="test steps")
    lim = [min(pred60[n_wash:].min(), y60[n_wash:].min()) - F0, max(pred60[n_wash:].max(), y60[n_wash:].max()) - F0]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("linear-FIR prediction of Δ ratio (tap 60)"); ax.set_ylabel("observed Δ ratio (tap 60)")
    ax.set_title(f"Linearity check: R² train {lin_r2_train:.2f}, test {lin_r2_test:.2f}"); ax.legend()
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d")
    bins = np.linspace(min(F[pre_m].min(), F[post_m].min()), max(F[pre_m].max(), F[post_m].max()), 40)
    ax.hist(F[pre_m], bins=bins, alpha=0.6, color=C_RES, label=f"pre-run  μ={pre['mean']:.4f}, σ={pre['sd']:.4f}")
    ax.hist(F[post_m], bins=bins, alpha=0.6, color=C_ACC, label=f"end-of-run  μ={post['mean']:.4f}, σ={post['sd']:.4f}")
    ax.set_xlabel("555/480 ratio"); ax.set_ylabel("count")
    ax.set_title(f"Carrier baseline: shift {audit['post_minus_pre']:+.4f} ({audit['post_minus_pre'] / sigma:+.1f}σ)"); ax.legend()
    figs.append(savefig(fig, out, "fig2_system_characterisation.png"))

    # ---- Fig 3: memory capacity
    fig = plt.figure(figsize=(12, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.7, 1, 1])
    ax = fig.add_subplot(gs[0]); panel(ax, "a")
    ks = np.arange(0, MAX_LAG + 1)
    allj = [gmc0] + gmc
    ax.bar(ks, np.clip(r2[allj], 0, None), color=[C_ACC] + [C_RES] * MAX_LAG, alpha=0.85, label="out-of-sample R² (test, 120 steps)")
    ax.plot(ks, fit["r"][allj] ** 2, "ko", ms=3.5, label="Pearson r²")
    ax.step(ks, np.r_[np.percentile(nul[:, gmc0], 95), lag_null95], where="mid", color=C_NULL, lw=1.4, label="shift-null 95th pct")
    ax.plot(ks, outer["r2"][allj], "s", mfc="none", color=C_BASELINE, ms=4, label="pooled blocked CV (420 steps)")
    for k_, j in zip(ks, allj):
        pv = pval(r2[j], nul[:, j])
        if pv < 0.05:
            ax.text(k_, max(r2[j], 0) + 0.02, "*", ha="center", fontsize=12)
    ax.set_xlabel("lag k  (target u(t−k); k=0 is the current pulse)"); ax.set_ylabel("capacity")
    ax.set_title("Linear memory capacity by lag (* p<0.05)"); ax.legend(loc="upper right")
    ax = fig.add_subplot(gs[1]); panel(ax, "b")
    ax.hist(mc_null_tot, bins=25, color=C_NULL, alpha=0.7, label="shift null")
    ax.axvline(mc_obs, color=C_RES, lw=2, label=f"observed {mc_obs:.2f} (p={M['p_total']:.3f})")
    ax.set_xlabel("total MC, k = 1..15"); ax.set_ylabel("null draws"); ax.set_title("Total MC vs null"); ax.legend()
    ax = fig.add_subplot(gs[2]); panel(ax, "c")
    cum_obs = np.cumsum(np.clip(r2[gmc], 0, None))
    cum_null = np.cumsum(np.clip(nul[:, gmc], 0, None), axis=1)
    ax.fill_between(np.arange(1, MAX_LAG + 1), np.percentile(cum_null, 5, 0), np.percentile(cum_null, 95, 0), color=C_NULL, alpha=0.3, label="null 5–95%")
    ax.plot(np.arange(1, MAX_LAG + 1), cum_obs, "-o", ms=3, color=C_RES, label="observed")
    ax.axhspan(*PLAN["expected_mc"], color=C_ACC, alpha=0.12, label="plan ballpark 2–4")
    ax.set_xlabel("maximum lag"); ax.set_ylabel("cumulative MC"); ax.set_title("Cumulative capacity"); ax.legend()
    figs.append(savefig(fig, out, "fig3_memory_capacity.png"))

    # ---- Fig 4: test-segment reconstructions
    fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    xs_ = rows[te]
    for r_, k in enumerate((0, 1, 2, 3)):
        j = gmc0 if k == 0 else gmc[k - 1]
        ax[r_].step(xs_, Yp[te, j], where="mid", color="k", lw=1.0, label=f"true u(t−{k})")
        ax[r_].plot(xs_, Pr[:, j], color=C_RES, lw=1.3, label="reservoir readout")
        ax[r_].set_ylabel("level")
        ax[r_].set_title(f"k = {k}:  R² = {r2[j]:.2f}   r = {fit['r'][j]:+.2f}   (null 95th R² = {np.percentile(nul[:, j], 95):.2f})", fontsize=9, loc="left")
        if r_ == 0:
            ax[r_].legend(loc="upper right", ncol=2)
    ax[-1].set_xlabel("step")
    fig.suptitle("Held-out test segment: readout vs input history", fontweight="bold")
    figs.append(savefig(fig, out, "fig4_test_reconstructions.png"))

    # ---- Fig 5: state space and level separability
    fig = plt.figure(figsize=(11, 8))
    gs = GridSpec(2, 2, figure=fig)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    ax.bar(np.arange(1, len(ev) + 1), ev / ev.sum(), color=C_RES, alpha=0.85, label="observed")
    ax.plot(np.arange(1, len(ev) + 1), np.percentile(perm_ev, 95, 0) / ev.sum(), color=C_NULL, marker="o", ms=3, label="column-shuffle 95th pct")
    ax.set_yscale("log"); ax.set_xlabel("principal component"); ax.set_ylabel("variance fraction")
    ax.set_title(f"Feature spectrum: participation ratio {pr:.2f}, {n_sig_pc} PCs above shuffle"); ax.legend()
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
    Xs_all, _ = _std(Xr, [])
    mu_, sd_ = Xr.mean(0), Xr.std(0)
    Zall = (df.loc[rows, ratio_cols].values - mu_) / np.where(sd_ < 1e-12, 1, sd_)
    U_, S_, Vt = np.linalg.svd(Xs_all, full_matrices=False)
    pc = Zall @ Vt[:2].T
    sc = ax.scatter(pc[:, 0], pc[:, 1], c=u[rows], cmap="RdBu_r", vmin=-4, vmax=4, s=12, alpha=0.8)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("State space coloured by current level")
    cb = fig.colorbar(sc, ax=ax, label="u(t)  (blue = base, red = acid)"); cb.ax.grid(False)
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c")
    pk0 = outer["P"][:, gmc0]
    d0 = [pk0[u[rows] == l] for l in levels]
    bp = ax.boxplot(d0, positions=levels, widths=0.6, patch_artist=True, showfliers=False)
    for patch, l in zip(bp["boxes"], levels):
        patch.set_facecolor(C_BASE if l < 0 else C_ACID if l > 0 else C_GRAY); patch.set_alpha(0.5)
    ax.plot(levels, levels, "k--", lw=0.8, label="ideal")
    ax.set_xlabel("true level u(t)"); ax.set_ylabel("decoded level (k=0, blocked-CV)")
    ax.set_title(f"Level decoding, R² = {outer['r2'][gmc0]:.2f}"); ax.legend()
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d")
    dm = np.full((9, 9), np.nan)
    for i, a_ in enumerate(d0):
        for j, b_ in enumerate(d0):
            if i != j and len(a_) > 2 and len(b_) > 2:
                dm[i, j] = abs(a_.mean() - b_.mean()) / math.sqrt(0.5 * (a_.var(ddof=1) + b_.var(ddof=1)))
    im = ax.imshow(dm, cmap="viridis", origin="lower", extent=[-4.5, 4.5, -4.5, 4.5], vmin=0, vmax=3)
    ax.grid(False); ax.set_xlabel("level"); ax.set_ylabel("level")
    ax.set_title("Pairwise separability d′ of decoded level")
    cb = fig.colorbar(im, ax=ax, label="d′ (≥ 2 ≈ reliably separable)"); cb.ax.grid(False)
    figs.append(savefig(fig, out, "fig5_state_space_and_separability.png"))

    # ---- Fig 6: nonlinear benchmarks
    fig = plt.figure(figsize=(12, 8))
    gs = GridSpec(2, 2, figure=fig)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    xk = np.arange(3); w = 0.26
    ba = [parity[f"k={k}"]["primary"]["bal_acc"] for k in (1, 2, 3)]
    bo = [parity[f"k={k}"]["outer"]["bal_acc"] for k in (1, 2, 3)]
    br = [parity[f"k={k}"]["primary"]["raw_linear_bal_acc"] for k in (1, 2, 3)]
    n95 = [parity[f"k={k}"]["primary"]["null95"] for k in (1, 2, 3)]
    ax.bar(xk - w, ba, w, color=C_RES, label="reservoir (test)")
    ax.bar(xk, bo, w, color=C_RES, alpha=0.5, label="reservoir (blocked CV)")
    ax.bar(xk + w, br, w, color=C_BASELINE, alpha=0.7, label="raw inputs, linear")
    ax.plot(xk - w, n95, "_", color=C_NULL, ms=22, mew=2, label="shift-null 95th (test)")
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    for i, k in enumerate((1, 2, 3)):
        ax.text(i - w, ba[i] + 0.015, f"n={parity[f'k={k}']['primary']['n']}", ha="center", fontsize=7)
    ax.set_xticks(xk); ax.set_xticklabels([f"lag {k}" for k in (1, 2, 3)]); ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("balanced accuracy"); ax.set_title("Delayed parity (non-zero pairs only)"); ax.legend(loc="upper right", ncol=2)
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
    nlr = R_["nonlinear"]
    labels = ["degree-1", "degree-2"]
    vals_r = [nlr["deg1"]["reservoir"], nlr["deg2"]["reservoir"]]
    vals_b = [nlr["deg1"]["baseline"], nlr["deg2"]["baseline"]]
    vals_n = [nlr["deg1"]["null95"], nlr["deg2"]["null95"]]
    xk = np.arange(2)
    ax.bar(xk - w, vals_r, w, color=C_RES, label="reservoir")
    ax.bar(xk, vals_b, w, color=C_BASELINE, alpha=0.7, label="raw inputs, linear")
    ax.bar(xk + w, vals_n, w, color=C_NULL, label="shift-null 95th")
    bt = nlr["bootstrap"]["Degree-2 capacity"]
    ax.text(1, max(vals_r[1], vals_b[1], vals_n[1]) * 1.05 + 0.02,
            f"Δ = {bt['diff']:+.2f}\n[{bt['ci_lo']:+.2f}, {bt['ci_hi']:+.2f}]", ha="center", fontsize=8)
    ax.set_xticks(xk); ax.set_xticklabels(labels); ax.set_ylabel("summed capacity (Legendre targets, delays 0–5)")
    ax.set_title("Polynomial information capacity"); ax.legend(loc="upper left")
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c")
    names_n = ["NARMA-2", "NARMA-10"]
    key = ["narma2", "narma10"]
    xk = np.arange(2)
    ax.bar(xk - w, [nlr[k]["reservoir_nmse"] for k in key], w, color=C_RES, label="reservoir")
    ax.bar(xk, [nlr[k]["baseline_nmse"] for k in key], w, color=C_BASELINE, alpha=0.7, label="raw inputs, linear (plan baseline 1)")
    ax.bar(xk + w, [nlr[k]["null_nmse_5th"] for k in key], w, color=C_NULL, label="shift-null (best 5%)")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    for i, nm in enumerate(names_n):
        b = nlr["bootstrap"][nm]
        ax.text(i, 1.03, f"Δ NMSE = {b['diff']:+.2f}\n[{b['ci_lo']:+.2f}, {b['ci_hi']:+.2f}]\n(+ = reservoir better)", ha="center", fontsize=7, va="bottom")
    ax.set_xticks(xk); ax.set_xticklabels(names_n); ax.set_ylim(0, max(1.5, 1.3 * max(nlr[k]["baseline_nmse"] for k in key)))
    ax.set_ylabel("test NMSE (1 = predict the mean)"); ax.set_title("NARMA benchmarks"); ax.legend(loc="upper left")
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d")
    ax.plot(rows[te], Yp[te, i_n2], "k-", lw=1.1, label="NARMA-2 target")
    ax.plot(rows[te], Pr[:, i_n2], color=C_RES, lw=1.2, label=f"reservoir (NMSE {nlr['narma2']['reservoir_nmse']:.2f})")
    ax.plot(rows[te], Pb[:, i_n2], color=C_BASELINE, lw=1.0, ls="--", label=f"raw-input linear (NMSE {nlr['narma2']['baseline_nmse']:.2f})")
    ax.set_xlabel("step"); ax.set_ylabel("y(t)"); ax.set_title("NARMA-2 on the test segment"); ax.legend(loc="upper right")
    figs.append(savefig(fig, out, "fig6_nonlinear_benchmarks.png"))

    # ---- Fig 7: feature configuration ablation
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    cn = abl["config"].tolist(); xk = np.arange(len(cn))
    ax[0].bar(xk, abl["total_mc"], color=C_RES, alpha=0.85, label="total MC")
    ax[0].plot(xk, abl["mc_null95"], "_", color=C_NULL, ms=26, mew=2, label="shift-null 95th")
    ax[0].set_title("Total memory capacity (k = 1..15)"); ax[0].legend()
    ax[1].bar(xk, abl["deg2"], color=C_ACC, alpha=0.85); ax[1].set_title("Degree-2 capacity")
    ax[2].bar(xk, abl["narma2_nmse"], color=C_BASE, alpha=0.8)
    ax[2].axhline(nlr["narma2"]["baseline_nmse"], color=C_BASELINE, ls="--", label="raw-input linear baseline")
    ax[2].axhline(1.0, color="k", ls=":", lw=0.8)
    ax[2].set_title("NARMA-2 NMSE"); ax[2].legend()
    for x in ax:
        x.set_xticks(xk); x.set_xticklabels([c.replace(", ", ",\n") for c in cn], rotation=35, ha="right", fontsize=7)
    figs.append(savefig(fig, out, "fig7_feature_config_ablation.png"))

    # ---- Fig 8: temporal stability
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    fold_edges = np.linspace(0, len(rows), a.outer_folds + 1).astype(int)
    wd = 0.25
    for i_, (k, c) in enumerate(((1, C_RES), (2, C_ACC), (3, C_BASE))):
        j = gmc[k - 1]
        vals = []
        for f_ in range(a.outer_folds):
            sl_ = slice(fold_edges[f_], fold_edges[f_ + 1])
            sse = ((Yp[sl_, j] - outer["P"][sl_, j]) ** 2).sum(); sst = ((Yp[sl_, j] - outer["ybar"][sl_, j]) ** 2).sum()
            vals.append(1 - sse / sst)
        ax[0].bar(np.arange(a.outer_folds) + (i_ - 1) * wd, vals, wd, color=c, label=f"k={k}")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xlabel("blocked-CV fold (time order, ~70 steps each)"); ax[0].set_ylabel("out-of-sample R²")
    ax[0].set_title("Does the memory persist across the run?"); ax[0].legend()
    win = 40
    j1 = gmc[0]
    rr = [np.corrcoef(Yp[s_:s_ + win, j1], outer["P"][s_:s_ + win, j1])[0, 1] for s_ in range(0, len(rows) - win + 1, 5)]
    ax[1].plot(rows[np.arange(0, len(rows) - win + 1, 5)] + win / 2, rr, color=C_RES)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].axvline(rows[te][0], color=C_ACC, ls="--", label="train | test boundary")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("rolling Pearson r (40 steps)")
    ax[1].set_title("Lag-1 decoding quality over time"); ax[1].legend()
    figs.append(savefig(fig, out, "fig8_temporal_stability.png"))

    # ================================================================== report
    L_ = []
    A = audit
    L_.append("STAGE 4 (450-STEP) BENCHMARK REPORT  -  all numbers computed by stage4_450_analysis.py")
    L_.append("=" * 88)
    L_.append(f"Steps {N} = {n_wash} washout / {A['n_train']} train / {A['n_test']} test; "
              f"{A['n_acid_pulses']} acid ({A['acid_ml']:.2f} mL) and {A['n_base_pulses']} base ({A['base_ml']:.2f} mL) pulses; "
              f"run {A['run_hours']:.2f} h")
    L_.append(f"Step period {A['step_mean_s']:.2f} +/- {A['step_sd_s']:.2f} s; accumulated drift vs 60 s grid at end: {A['cum_drift_end_s']:.0f} s")
    L_.append(f"Carrier baseline pre {pre['mean']:.4f} (sd {pre['sd']:.4f}), end {post['mean']:.4f} (sd {post['sd']:.4f}); "
              f"dosing range {F_min:.4f} to {F_max:.4f} ({used * 100:.0f}% of window)")
    L_.append("")
    L_.append("PLAN GATES")
    L_.append("-" * 88)
    for g in G:
        L_.append(f"[{g['status']:<14}] {g['gate']:<46} plan: {g['plan']:<26} measured: {g['measured']}")
    L_.append("")
    L_.append("MEMORY CAPACITY (test split, shift null)")
    L_.append("-" * 88)
    L_.append(f"Total MC (k=1..15) = {M['total_mc']:.3f}; null mean {M['null_mean']:.3f}, 95th {M['null_95']:.3f}, p = {M['p_total']:.3f}")
    L_.append(f"Lags individually above null (p<0.05): {M['significant_lags'] or 'none'}")
    L_.append(f"k=0 (current pulse) R2 = {M['k0']['r2']:.3f} (null 95th {M['k0']['null95']:.3f})")
    L_.append(f"Pooled blocked CV over all {len(rows)} post-washout steps: MC = {M['outer_total_mc']:.3f} "
              f"(null 95th {M['outer_null_95']:.3f}, p = {M['outer_p']:.3f})")
    L_.append(f"Effective dimension (participation ratio) = {pr:.2f}; PCs above column-shuffle null = {n_sig_pc}")
    L_.append("")
    L_.append("NONLINEAR BENCHMARKS (reservoir vs plan baseline 1, paired moving-block bootstrap on test steps)")
    L_.append("-" * 88)
    for k_, b in boots.items():
        verdict = "reservoir wins" if b["reservoir_wins"] else ("baseline wins" if b["baseline_wins"] else "no separable difference")
        L_.append(f"{k_:<20} reservoir {b['reservoir']:.3f}  baseline {b['baseline']:.3f}  diff {b['diff']:+.3f} "
                  f"[{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}]  -> {verdict}")
    for k_, p_ in parity.items():
        pp, po = p_["primary"], p_["outer"]
        L_.append(f"Parity {k_}: test bal.acc {pp['bal_acc']:.3f} (null95 {pp['null95']:.3f}, p {pp['p']:.3f}, n={pp['n']}, majority {pp['majority']:.2f}); "
                  f"blocked-CV {po['bal_acc']:.3f} (null95 {po['null95']:.3f}, p {po['p']:.3f}, n={po['n']}); raw linear {pp['raw_linear_bal_acc']:.3f}")
    L_.append("")
    L_.append("IMPULSE RESPONSE")
    L_.append("-" * 88)
    for nm, d in (("acid", dec_acid), ("base", dec_base)):
        L_.append(f"{nm}: peak gain {d['peak_gain_per_mL']:+.4f} ratio/mL at {d['peak_lag_s']:.0f} s, decay tau {d['tau_min']:.2f} +/- {d['tau_se_min']:.2f} min "
                  f"(V/Q = {tau_theory_min:.2f} min)")
    L_.append(f"One level step: acid {step_dF_acid:.4f}, base {step_dF_base:.4f}  vs 5 sigma = {5 * sigma:.4f}")
    L_.append(f"Linear FIR model of the ratio (tap 60): R2 train {lin_r2_train:.2f}, test {lin_r2_test:.2f}")
    L_.append("")
    L_.append("FIGURES: " + ", ".join(Path(f).name for f in figs))
    (out / "report.txt").write_text("\n".join(L_), encoding="utf-8")

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    (out / "summary.json").write_text(json.dumps(clean(R_), indent=2), encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()