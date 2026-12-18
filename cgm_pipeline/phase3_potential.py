"""Phase 3: effective *dynamic* potential from CF meal relaxation (not nocturnal KDE).

Nighttime basal fluctuations are mechanistically decoupled from postprandial recovery.
Here we build V_dynamic(ΔG) from the excited relaxation trajectory:

    V(ΔG) = - ∫ Ġ d(ΔG)

then extract well curvature κ_dynamic at the attractor and correlate with λ from Phase 2.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter

from . import config


def _savgol_smooth_deriv(
    t: np.ndarray,
    y: np.ndarray,
    window: int = None,
    polyorder: int = None,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Savitzky–Golay smooth + 1st derivative; clamp window/order to series length."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    window = config.SAVGOL_WINDOW if window is None else int(window)
    polyorder = config.SAVGOL_POLYORDER if polyorder is None else int(polyorder)

    # Odd window ≤ n, and strictly > polyorder
    w = min(window, n if n % 2 == 1 else n - 1)
    if w % 2 == 0:
        w -= 1
    p = min(polyorder, max(1, w - 1))
    if w < p + 1:
        w = p + 1 + (0 if (p + 1) % 2 == 1 else 1)
        w = min(w, n if n % 2 == 1 else n - 1)
    if w < 5 or w <= p or w > n:
        dt = float(np.median(np.diff(t))) if n > 1 else 1.0
        return y.copy(), np.gradient(y, dt), 0, 0

    dt = float(np.median(np.diff(t))) if n > 1 else float(config.SAMPLE_DT_MIN)
    y_s = savgol_filter(y, window_length=w, polyorder=p, mode="interp")
    y_d = savgol_filter(
        y, window_length=w, polyorder=p, deriv=1, delta=dt, mode="interp"
    )
    return y_s, y_d, w, p


def _event_dynamic_potential(
    t: np.ndarray,
    delta_g: np.ndarray,
) -> Optional[dict]:
    """Build V(ΔG)=-∫Ġ d(ΔG) and κ from local linear force Ġ≈-κ(ΔG-G*)."""
    t = np.asarray(t, dtype=float)
    dg = np.asarray(delta_g, dtype=float)
    if len(t) < 8:
        return None

    # Denoise descent before differentiating / integrating
    dg_s, gdot, w_used, p_used = _savgol_smooth_deriv(t, dg)

    # --- force field on ΔG grid (for Fig2A) ---
    order = np.argsort(dg_s)
    dg_o, gdot_o = dg_s[order], gdot[order]
    n_bins = min(40, max(12, len(dg_o) // 2))
    edges = np.linspace(dg_o.min(), dg_o.max() + 1e-9, n_bins + 1)
    centers, f_mean = [], []
    for i in range(n_bins):
        m = (dg_o >= edges[i]) & (dg_o < edges[i + 1])
        if m.sum() < 1:
            continue
        centers.append(0.5 * (edges[i] + edges[i + 1]))
        f_mean.append(np.mean(gdot_o[m]))
    if len(centers) < 5:
        return None
    centers = np.asarray(centers)
    f_mean = np.asarray(f_mean)
    V = -cumulative_trapezoid(f_mean, centers, initial=0.0)
    V = V - np.min(V)

    # --- κ from overdamped linearization about the late plateau G* ---
    # Shift coordinate to excited-state attractor (not meal-baseline 0):
    #   η = ΔG - G*,  Ġ ≈ -κ η   ⇒  κ ↔ 1/τ = -λ
    n_tail = max(3, len(dg_s) // 5)
    g_star = float(np.median(dg_s[-n_tail:]))
    eta = dg_s - g_star
    # Use points still away from noise floor but on the descent
    mid = len(t) // 4
    eta_l, gd_l = eta[mid:], gdot[mid:]
    # Require some residual elevation so regression isn't pure noise
    amp = np.percentile(np.abs(eta_l), 80)
    mask = np.abs(eta_l) >= max(3.0, 0.15 * amp)
    if mask.sum() >= 5:
        eta_l, gd_l = eta_l[mask], gd_l[mask]
    if len(eta_l) < 5:
        return None
    # Through-origin restoring fit: Ġ ≈ -κ η  (no intercept)
    denom = float(np.dot(eta_l, eta_l)) + 1e-12
    kappa = float(-np.dot(eta_l, gd_l) / denom)
    r = float(np.corrcoef(eta_l, gd_l)[0, 1]) if len(eta_l) > 2 else np.nan

    return {
        "kappa": kappa,
        "G_star": g_star,
        "xs": centers,
        "V": V,
        "f_mean": f_mean,
        "force_r": r,
        "peak_delta_G": float(np.max(dg_s)),
        "end_delta_G": float(dg_s[-1]),
        "savgol_window": w_used,
        "savgol_polyorder": p_used,
    }


def compute_dynamic_potentials(
    events: pd.DataFrame,
    metrics: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, dict]]:
    """Per-event and per-subject dynamic κ from CF relaxation windows."""
    peak_map = metrics.set_index("event_id")["t_peak"].to_dict()
    event_rows = []
    curves: Dict[str, dict] = {}

    for event_id, g in events.groupby("event_id", sort=False):
        if event_id not in peak_map:
            continue
        t_peak = float(peak_map[event_id])
        seg = g[(g["t_min"] >= t_peak)].sort_values("t_min")
        if len(seg) < 8:
            continue
        pot = _event_dynamic_potential(seg["t_min"].values, seg["delta_G"].values)
        if pot is None:
            continue
        # Require restoring well + decent local linear force fit
        if pot["kappa"] <= 0:
            continue
        if np.isfinite(pot.get("force_r", np.nan)) and pot["force_r"] > -0.1:
            # Ġ should anti-correlate with ΔG near attractor (restoring)
            continue
        row0 = seg.iloc[0]
        event_rows.append(
            {
                "event_id": event_id,
                "userID": row0["userID"],
                "meal": row0["meal"],
                "diagnosis": row0["diagnosis"],
                "glucotype": row0["glucotype"],
                "kappa": pot["kappa"],
                "G_star": pot["G_star"],
                "force_r": pot.get("force_r", np.nan),
                "peak_delta_G": pot["peak_delta_G"],
                "end_delta_G": pot["end_delta_G"],
            }
        )
        curves[event_id] = pot

    event_df = pd.DataFrame(event_rows)
    if event_df.empty:
        return event_df, event_df, curves

    subj = (
        event_df.groupby("userID", as_index=False)
        .agg(
            diagnosis=("diagnosis", "first"),
            glucotype=("glucotype", "first"),
            kappa=("kappa", "median"),
            G_star=("G_star", "median"),
            n_events=("event_id", "count"),
        )
        .rename(columns={"kappa": "kappa_dynamic"})
    )
    subj["kappa"] = subj["kappa_dynamic"]
    return event_df, subj, curves


def group_mean_dynamic_V(
    event_df: pd.DataFrame, curves: Dict[str, dict]
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Average V(ΔG) within diagnosis on a common ΔG grid (no mean-centering)."""
    out = {}
    # Cover observed ΔG support (include slightly negative undershoot)
    grid = np.linspace(-20, 140, 161)
    for diag in config.DIAGNOSIS_ORDER:
        eids = event_df.loc[event_df["diagnosis"] == diag, "event_id"].tolist()
        mats = []
        for eid in eids:
            pot = curves.get(eid)
            if pot is None:
                continue
            xs, Vs = pot["xs"], pot["V"]
            # Only interpolate inside each event's support
            Vi = np.full_like(grid, np.nan, dtype=float)
            m = (grid >= xs.min()) & (grid <= xs.max())
            if m.sum() < 5:
                continue
            Vi[m] = np.interp(grid[m], xs, Vs)
            Vi[m] = Vi[m] - np.nanmin(Vi[m])
            mats.append(Vi)
        if not mats:
            continue
        M = np.vstack(mats)
        count = np.sum(np.isfinite(M), axis=0)
        with np.errstate(all="ignore"):
            mean_V = np.nansum(M, axis=0) / np.maximum(count, 1)
        mean_V = np.where(count > 0, mean_V, np.nan)
        if np.isfinite(mean_V).sum() < 5:
            continue
        mean_V = mean_V - np.nanmin(mean_V)
        out[diag] = (grid, mean_V)
    return out


def plot_fig2(
    event_df: pd.DataFrame,
    curves: Dict[str, dict],
    joined: pd.DataFrame,
    out_path: Path,
) -> dict:
    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02", "diabetic": "#7570b3"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axA, axB = axes

    group_V = group_mean_dynamic_V(event_df, curves)
    for diag, (xs, V) in group_V.items():
        axA.plot(
            xs,
            V,
            color=colors.get(diag, "k"),
            lw=2,
            label=config.DIAGNOSIS_LABELS.get(diag, diag),
        )
    axA.set_xlabel(r"$\Delta G$ (mg/dL)")
    axA.set_ylabel(r"$V_{\mathrm{dynamic}}(\Delta G)$ (a.u.)")
    axA.set_title("A  Dynamic wells from CF relaxation")
    axA.legend(frameon=False, fontsize=9)

    stats_out = {
        "pearson_r": np.nan,
        "pearson_p": np.nan,
        "spearman_r": np.nan,
        "spearman_p": np.nan,
        "pearson_r_vs_neg_lambda": np.nan,
        "pearson_p_vs_neg_lambda": np.nan,
        "n": 0,
    }
    if joined is not None and len(joined) >= 3:
        x = joined["kappa"].values
        y = joined["lambda_i"].values
        y_neg = -y  # theory: κ ∝ -λ (=1/τ)
        for diag, sub in joined.groupby("diagnosis"):
            axB.scatter(
                sub["kappa"],
                -sub["lambda_i"],
                c=colors.get(diag, "k"),
                s=36,
                alpha=0.85,
                label=config.DIAGNOSIS_LABELS.get(diag, diag),
            )
        pr = stats.pearsonr(x, y)
        sr = stats.spearmanr(x, y)
        pr_neg = stats.pearsonr(x, y_neg)
        sr_neg = stats.spearmanr(x, y_neg)
        stats_out = {
            "pearson_r": float(pr.statistic),
            "pearson_p": float(pr.pvalue),
            "spearman_r": float(sr.statistic),
            "spearman_p": float(sr.pvalue),
            "pearson_r_vs_neg_lambda": float(pr_neg.statistic),
            "pearson_p_vs_neg_lambda": float(pr_neg.pvalue),
            "spearman_r_vs_neg_lambda": float(sr_neg.statistic),
            "spearman_p_vs_neg_lambda": float(sr_neg.pvalue),
            "n": int(len(joined)),
        }
        coef = np.polyfit(x, y_neg, 1)
        xx = np.linspace(np.min(x), np.max(x), 50)
        axB.plot(xx, np.polyval(coef, xx), "k--", lw=1, alpha=0.7)
        axB.set_title(
            f"B  $\\kappa_{{\\mathrm{{dyn}},i}}$ vs $-\\lambda_i$ (n={stats_out['n']})\n"
            f"Pearson r={stats_out['pearson_r_vs_neg_lambda']:.3f}, "
            f"p={stats_out['pearson_p_vs_neg_lambda']:.3g}"
        )
        axB.legend(frameon=False, fontsize=8)
    else:
        axB.text(0.5, 0.5, "Insufficient paired κ–λ", ha="center", va="center", transform=axB.transAxes)
        axB.set_title(r"B  $\kappa_{\mathrm{dyn},i}$ vs $-\lambda_i$")

    axB.set_xlabel(r"Dynamic well curvature $\kappa_{\mathrm{dyn},i}$")
    axB.set_ylabel(r"$-\lambda_i = 1/\tau_i$ (min$^{-1}$)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return stats_out


def run_phase3(
    subject_lambda: Optional[pd.DataFrame] = None,
    events: Optional[pd.DataFrame] = None,
    metrics: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    if events is None:
        events = pd.read_csv(config.OUT_DIR / "cf_impulse_events.csv")
    if metrics is None:
        metrics = pd.read_csv(config.OUT_DIR / "phase2_event_metrics.csv")
    if subject_lambda is None:
        path = config.OUT_DIR / "phase2_subject_lambda.csv"
        subject_lambda = pd.read_csv(path) if path.exists() else pd.DataFrame()

    event_df, kappa_df, curves = compute_dynamic_potentials(events, metrics)

    # Fig2B uses *event-level* pairs (same CF challenge → κ_dyn and λ)
    joined = pd.DataFrame()
    if len(event_df) and len(metrics):
        joined = event_df.merge(
            metrics[["event_id", "lambda", "tau", "delta_G_inf"]],
            on="event_id",
            how="inner",
        )
        joined = joined.rename(columns={"lambda": "lambda_i", "tau": "tau_i"})

    stats_out = {}
    if save:
        event_df.to_csv(config.OUT_DIR / "phase3_kappa_event.csv", index=False)
        kappa_df.to_csv(config.OUT_DIR / "phase3_kappa_individual.csv", index=False)
        if len(joined):
            joined.to_csv(config.OUT_DIR / "phase3_kappa_lambda_joined.csv", index=False)
        stats_out = plot_fig2(event_df, curves, joined, config.FIG_DIR / "fig2_potential.png")
        pd.DataFrame([stats_out]).to_csv(config.OUT_DIR / "phase3_kappa_lambda_corr.csv", index=False)
        print(
            f"[Phase3] dynamic κ events={len(event_df)} subjects={len(kappa_df)} "
            f"paired_events={len(joined)} "
            f"r(κ,-λ)={stats_out.get('pearson_r_vs_neg_lambda', np.nan):.3f} "
            f"-> {config.FIG_DIR / 'fig2_potential.png'}"
        )
    return kappa_df, joined, stats_out
