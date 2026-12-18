"""Shared Gen1 / Gen2 traditional CGM metrics (+ DeLong AUC helper).

Used by CGMacros / Glucotypes generation benchmarks and the ND–Pre
traditional head-to-head (`benchmark_traditional.py`).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

DAY_START, DAY_END = 6, 24  # daytime [06:00, 24:00)
DT_MIN = 5.0


def daytime_mask(ts: pd.Series) -> np.ndarray:
    h = ts.dt.hour + ts.dt.minute / 60.0
    return (h >= DAY_START) & (h < DAY_END)


def metric_tir(g: np.ndarray, lo: float = 70.0, hi: float = 180.0) -> float:
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) == 0:
        return np.nan
    return float(np.mean((g >= lo) & (g <= hi)) * 100.0)


def metric_cv(g: np.ndarray) -> float:
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) < 2 or np.mean(g) == 0:
        return np.nan
    return float(100.0 * np.std(g, ddof=1) / np.mean(g))


def metric_sd_roc(g: np.ndarray, dt_min: float = DT_MIN) -> float:
    """SD of rate-of-change (mg/dL per min)."""
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) < 3:
        return np.nan
    return float(np.std(np.diff(g) / dt_min, ddof=1))


def metric_mag(g: np.ndarray, dt_min: float = DT_MIN) -> float:
    """Mean Absolute Glucose change per hour (mg/dL/h)."""
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) < 2:
        return np.nan
    t_h = (len(g) - 1) * dt_min / 60.0
    if t_h <= 0:
        return np.nan
    return float(np.sum(np.abs(np.diff(g))) / t_h)


def metric_gvp(g: np.ndarray, dt_min: float = DT_MIN) -> float:
    """Glycemic Variability Percentage (%); iglu-style with Δt in minutes."""
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) < 2:
        return np.nan
    dg = np.diff(g)
    dt = np.full(len(dg), dt_min, dtype=float)
    L = float(np.sum(np.sqrt(dg**2 + dt**2)))
    L0 = float(np.sum(dt))
    if L0 <= 0:
        return np.nan
    return float((L / L0 - 1.0) * 100.0)


def metric_sdhhmm(ts: pd.Series, g: np.ndarray, dt_min: float = DT_MIN) -> float:
    """SD of clock-time mean profile (Rodbard-like SDhh:mm)."""
    df = pd.DataFrame({"ts": ts, "g": g}).dropna()
    if len(df) < 24:
        return np.nan
    tod = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    tod = (tod // int(dt_min)) * int(dt_min)
    means = df.groupby(tod)["g"].mean()
    if len(means) < 5:
        return np.nan
    return float(means.std(ddof=1))


def mage_1sd(g: np.ndarray) -> float:
    """Mean Amplitude of Glycemic Excursions (Service): |peak−nadir| > 1 SD."""
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) < 5:
        return np.nan
    sd = float(np.std(g, ddof=1))
    if sd < 1e-9:
        return 0.0
    peaks = [(0, float(g[0]))]
    for i in range(1, len(g) - 1):
        if (g[i] >= g[i - 1] and g[i] > g[i + 1]) or (g[i] <= g[i - 1] and g[i] < g[i + 1]):
            peaks.append((i, float(g[i])))
    peaks.append((len(g) - 1, float(g[-1])))
    turns = [peaks[0]]
    for p in peaks[1:]:
        if abs(p[1] - turns[-1][1]) < 1e-9:
            continue
        turns.append(p)
    amps = []
    for i in range(1, len(turns)):
        amp = abs(turns[i][1] - turns[i - 1][1])
        if amp > sd:
            amps.append(amp)
    return float(np.mean(amps)) if amps else 0.0


# aliases used by Glucotypes ND–Pre benchmark
tir_70_180 = metric_tir
cv_percent = metric_cv


def compute_subject_trad_from_grid(sid: int, grid: pd.DataFrame) -> Dict:
    g_all = grid["GL"].to_numpy(dtype=float)
    ts = grid["Timestamp"]
    day = daytime_mask(ts)
    g_day = g_all.copy()
    g_day[~day] = np.nan
    return {
        "subject": sid,
        "TIR_70_180": metric_tir(g_all),
        "CV_pct": metric_cv(g_all),
        "MAGE": mage_1sd(g_all),
        "SD_ROC_24h": metric_sd_roc(g_all),
        "SD_ROC_day": metric_sd_roc(g_day[np.isfinite(g_day)]),
        "GVP_day": metric_gvp(g_day[np.isfinite(g_day)]),
        "MAG_day": metric_mag(g_day[np.isfinite(g_day)]),
        "SDhhmm_24h": metric_sdhhmm(ts, g_all),
        "n_cgm": int(np.isfinite(g_all).sum()),
        "n_day": int(np.isfinite(g_day).sum()),
    }


def _mann_whitney_kernel(x: float, y: float) -> float:
    if x > y:
        return 1.0
    if x < y:
        return 0.0
    return 0.5


def delong_auc_ci(y_true, y_score, alpha: float = 0.05) -> dict:
    """Single-AUC DeLong (1988) variance + normal CI."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    msk = np.isfinite(y_score)
    y_true, y_score = y_true[msk], y_score[msk]
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    if m < 1 or n < 1:
        return {"auc": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_pos": m, "n_neg": n}

    v10 = np.empty(m)
    for i, xi in enumerate(pos):
        v10[i] = np.mean([_mann_whitney_kernel(xi, yj) for yj in neg])
    v01 = np.empty(n)
    for j, yj in enumerate(neg):
        v01[j] = np.mean([_mann_whitney_kernel(xi, yj) for xi in pos])

    auc = float(np.mean(v10))
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    se = float(np.sqrt(max(s10 / m + s01 / n, 0.0)))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    return {
        "auc": auc,
        "se": se,
        "ci_low": float(np.clip(auc - z * se, 0.0, 1.0)),
        "ci_high": float(np.clip(auc + z * se, 0.0, 1.0)),
        "n_pos": m,
        "n_neg": n,
    }


def orient_and_auc(y: np.ndarray, score: np.ndarray, name: str) -> dict:
    """Flip score if Spearman(r, y)<0 so high score = high risk; report DeLong AUC."""
    m = np.isfinite(score)
    y_m, s_m = y[m], score[m]
    if len(np.unique(y_m)) < 2:
        return {
            "predictor": name,
            "auc": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "ci95": "NA",
            "flipped": False,
            "spearman_r_raw": np.nan,
        }
    r, _ = spearmanr(s_m, y_m)
    flipped = bool(r < 0)
    s_use = -s_m if flipped else s_m
    d = delong_auc_ci(y_m, s_use)
    return {
        "predictor": name,
        "auc": d["auc"],
        "ci95_low": d["ci_low"],
        "ci95_high": d["ci_high"],
        "ci95": f"{d['auc']:.3f} ({d['ci_low']:.3f}–{d['ci_high']:.3f})",
        "flipped": flipped,
        "spearman_r_raw": float(r),
        "n_pos": d["n_pos"],
        "n_neg": d["n_neg"],
    }
