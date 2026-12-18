"""Shared CSD relaxation fit + AR(1).

Two named profiles (do not silently mix):
  - glucotypes_cf: legacy Phase2 window (peak search ≤180, meal-absolute ≤240,
    τ≤2000, no R² gate) — discovery cohort numbers.
  - free_living: CGMacros / external-validation style (peak search 120,
    recovery = peak+180, τ∈[3,360], R²≥0.3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import curve_fit


@dataclass(frozen=True)
class CSDProfile:
    name: str
    peak_search_min: float
    # If True, recovery is [t_peak, t_peak + recovery_min];
    # else [t_peak, meal_absolute_end] (Glucotypes Phase2).
    recovery_from_peak: bool
    recovery_min: float
    meal_absolute_end: float
    min_rise: float
    min_recovery_pts: int
    tau_lo: float
    tau_hi: float
    min_r2: float
    gap_fail_min: float


GLUCOTYPES_CF = CSDProfile(
    name="glucotypes_cf",
    peak_search_min=180.0,
    recovery_from_peak=False,
    recovery_min=180.0,
    meal_absolute_end=240.0,
    min_rise=15.0,
    min_recovery_pts=6,
    tau_lo=1.0,
    tau_hi=2000.0,
    min_r2=0.0,
    gap_fail_min=15.0,
)

FREE_LIVING = CSDProfile(
    name="free_living",
    peak_search_min=120.0,
    recovery_from_peak=True,
    recovery_min=180.0,
    meal_absolute_end=240.0,
    min_rise=15.0,
    min_recovery_pts=12,
    tau_lo=3.0,
    tau_hi=360.0,
    min_r2=0.3,
    gap_fail_min=15.0,
)


def _offset_exp(t, dg_inf, A, tau):
    return dg_inf + A * np.exp(-t / tau)


def fit_relaxation(
    t_from_peak: np.ndarray,
    dg: np.ndarray,
    profile: CSDProfile = FREE_LIVING,
) -> Optional[dict]:
    """Fit ΔG(t) = ΔG∞ + A exp(-t/τ); t starts at 0 at peak."""
    t = np.asarray(t_from_peak, dtype=float)
    dg = np.asarray(dg, dtype=float)
    if len(t) < profile.min_recovery_pts:
        return None
    peak = float(dg[0])
    if peak <= 1.0:
        return None
    dg_inf0 = max(0.0, float(np.median(dg[-max(3, len(dg) // 5) :])))
    A0 = max(1.0, peak - dg_inf0) if profile.name == "glucotypes_cf" else max(peak, 1.0)
    tau0 = 60.0 if profile.name == "glucotypes_cf" else 40.0
    a_lo = 1e-3 if profile.name == "glucotypes_cf" else 0.0
    a_hi = 500.0 if profile.name == "glucotypes_cf" else max(peak * 3, 200)
    ginf_hi = max(peak, 1.0) if profile.name == "glucotypes_cf" else max(peak * 2, 50)
    try:
        popt, _ = curve_fit(
            _offset_exp,
            t - t[0] if abs(t[0]) > 1e-9 else t,
            dg,
            p0=[dg_inf0, A0, tau0],
            bounds=([0.0, a_lo, profile.tau_lo], [ginf_hi, a_hi, profile.tau_hi]),
            maxfev=20000,
        )
    except Exception:
        return None
    dg_inf, A, tau = map(float, popt)
    if not np.isfinite(tau) or tau <= 0:
        return None
    t_rel = t - t[0] if abs(t[0]) > 1e-9 else t
    yhat = _offset_exp(t_rel, dg_inf, A, tau)
    ss_res = float(np.sum((dg - yhat) ** 2))
    ss_tot = float(np.sum((dg - np.mean(dg)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    if not (profile.tau_lo <= tau <= profile.tau_hi) or r2 < profile.min_r2:
        return None
    return {
        "delta_G_inf": dg_inf,
        "g_inf": dg_inf,
        "A": A,
        "tau": tau,
        "lambda": -1.0 / tau,
        "r2": r2,
        "yhat": yhat,
        "t_rel": t_rel,
    }


def ar1_rho(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan
    x0, x1 = x[:-1], x[1:]
    if np.std(x0) < 1e-8 or np.std(x1) < 1e-8:
        return np.nan
    return float(np.corrcoef(x0, x1)[0, 1])
