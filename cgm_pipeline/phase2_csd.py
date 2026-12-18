"""Phase 2: offset-exponential relaxation + CSD indicators + Fig1."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

from . import config


def _offset_exp(t, dg_inf, A, tau):
    return dg_inf + A * np.exp(-(t) / tau)


def fit_relaxation(t: np.ndarray, dg: np.ndarray) -> Optional[dict]:
    """Fit ΔG(t) = ΔG_∞ + A exp(-(t-t_peak)/τ) on relaxation window."""
    if len(t) < 6:
        return None
    # Relabel so t'=0 at peak
    t_rel = t - t[0]
    peak = float(dg[0])
    if peak < config.MIN_PEAK_DELTA:
        return None

    # Initial guesses
    dg_inf0 = max(0.0, float(np.median(dg[-max(3, len(dg) // 5) :])))
    A0 = max(1.0, peak - dg_inf0)
    tau0 = 60.0
    try:
        popt, _ = curve_fit(
            _offset_exp,
            t_rel,
            dg,
            p0=[dg_inf0, A0, tau0],
            bounds=([0.0, 1e-3, 1.0], [max(peak, 1.0), 500.0, config.TAU_MAX]),
            maxfev=20000,
        )
    except Exception:
        return None

    dg_inf, A, tau = map(float, popt)
    if not np.isfinite(tau) or tau <= 0:
        return None
    yhat = _offset_exp(t_rel, dg_inf, A, tau)
    ss_res = float(np.sum((dg - yhat) ** 2))
    ss_tot = float(np.sum((dg - np.mean(dg)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {
        "delta_G_inf": dg_inf,
        "A": A,
        "tau": tau,
        "lambda": -1.0 / tau,
        "r2": r2,
        "yhat": yhat,
        "t_rel": t_rel,
    }


def ar1_rho(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 5:
        return np.nan
    x = x - np.nanmean(x)
    if np.nanstd(x) < 1e-8:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def analyze_events(events: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-event CSD metrics and fitted curves for plotting."""
    metrics = []
    fits_long = []

    for event_id, g in events.groupby("event_id", sort=False):
        g = g.sort_values("t_min")
        post = g[(g["t_min"] > 0) & (g["t_min"] <= config.PEAK_SEARCH_MAX)]
        if post.empty:
            continue
        ipeak = post["delta_G"].idxmax()
        t_peak = float(g.loc[ipeak, "t_min"])
        if t_peak <= 0 or t_peak > config.PEAK_SEARCH_MAX:
            continue

        relax = g[(g["t_min"] >= t_peak) & (g["t_min"] <= config.POST_MEAL_MIN)].copy()
        if len(relax) < 6:
            continue

        fit = fit_relaxation(relax["t_min"].values, relax["delta_G"].values)
        if fit is None:
            continue

        rho = ar1_rho(relax["delta_G"].values)
        var = float(np.var(relax["delta_G"].values, ddof=1))
        row0 = g.iloc[0]
        metrics.append(
            {
                "event_id": event_id,
                "userID": row0["userID"],
                "meal": row0["meal"],
                "diagnosis": row0["diagnosis"],
                "glucotype": row0["glucotype"],
                "t_peak": t_peak,
                "peak_delta_G": float(g.loc[ipeak, "delta_G"]),
                "tau": fit["tau"],
                "lambda": fit["lambda"],
                "delta_G_inf": fit["delta_G_inf"],
                "A": fit["A"],
                "r2": fit["r2"],
                "ar1_rho": rho,
                "var_delta_G": var,
            }
        )
        fits_long.append(
            pd.DataFrame(
                {
                    "event_id": event_id,
                    "userID": row0["userID"],
                    "diagnosis": row0["diagnosis"],
                    "t_min": relax["t_min"].values,
                    "delta_G": relax["delta_G"].values,
                    "delta_G_fit": fit["yhat"],
                    "t_peak": t_peak,
                }
            )
        )

    metrics_df = pd.DataFrame(metrics)
    fits_df = pd.concat(fits_long, ignore_index=True) if fits_long else pd.DataFrame()
    return metrics_df, fits_df


def subject_level_lambda(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    agg = (
        metrics.groupby("userID", as_index=False)
        .agg(
            diagnosis=("diagnosis", "first"),
            glucotype=("glucotype", "first"),
            lambda_i=("lambda", "median"),
            tau_i=("tau", "median"),
            delta_G_inf_i=("delta_G_inf", "median"),
            ar1_i=("ar1_rho", "median"),
            var_i=("var_delta_G", "median"),
            n_events=("event_id", "count"),
        )
    )
    return agg


def _kw_pvalue(df: pd.DataFrame, col: str, group: str = "diagnosis") -> float:
    samples = [
        df.loc[df[group] == g, col].dropna().values
        for g in config.DIAGNOSIS_ORDER
        if (df[group] == g).any()
    ]
    samples = [s for s in samples if len(s) > 0]
    if len(samples) < 2:
        return np.nan
    try:
        return float(stats.kruskal(*samples).pvalue)
    except Exception:
        return np.nan


def plot_fig1(
    events: pd.DataFrame,
    metrics: pd.DataFrame,
    fits: pd.DataFrame,
    out_path: Path,
) -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    axA, axB, axC, axD = axes.ravel()

    # Panel A: pick exemplar non-diabetic vs diabetic
    exemplars = []
    for diag in ("non-diabetic", "diabetic"):
        sub = metrics[metrics["diagnosis"] == diag]
        if sub.empty:
            continue
        # Prefer high-R2, moderate tau for readability
        pick = sub.sort_values("r2", ascending=False).iloc[0]
        exemplars.append(pick)

    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02", "diabetic": "#7570b3"}
    for pick in exemplars:
        eid = pick["event_id"]
        traj = events[events["event_id"] == eid].sort_values("t_min")
        fit = fits[fits["event_id"] == eid]
        c = colors.get(pick["diagnosis"], "k")
        label = f"{config.DIAGNOSIS_LABELS.get(pick['diagnosis'], pick['diagnosis'])}"
        axA.plot(traj["t_min"], traj["delta_G"], color=c, lw=1.8, label=label)
        if not fit.empty:
            axA.plot(fit["t_min"], fit["delta_G_fit"], color=c, ls="--", lw=1.5, alpha=0.9)
            axA.axvline(pick["t_peak"], color=c, ls=":", alpha=0.6)
    axA.axhline(0, color="0.5", lw=0.8)
    axA.set_xlabel("Time from meal (min)")
    axA.set_ylabel(r"$\Delta G$ (mg/dL)")
    axA.set_title("A  Exemplar CF responses + offset-exp fits")
    axA.legend(frameon=False, fontsize=9)

    def _box(ax, col, ylabel, title):
        order = [d for d in config.DIAGNOSIS_ORDER if (metrics["diagnosis"] == d).any()]
        data = [metrics.loc[metrics["diagnosis"] == d, col].dropna().values for d in order]
        labels = [config.DIAGNOSIS_LABELS.get(d, d) for d in order]
        bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.55)
        for patch, d in zip(bp["boxes"], order):
            patch.set_facecolor(colors.get(d, "0.7"))
            patch.set_alpha(0.7)
        p = _kw_pvalue(metrics, col)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nKruskal–Wallis p={p:.3g}" if np.isfinite(p) else title)
        ax.tick_params(axis="x", labelrotation=15)

    _box(axB, "tau", r"$\tau$ (min)", "B  Relaxation time")
    _box(axC, "ar1_rho", r"AR(1) $\rho$", "C  Lag-1 autocorrelation")
    _box(axD, "var_delta_G", r"Var($\Delta G$)", "D  Relaxation-window variance")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_phase2(
    events: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    if events is None:
        events = pd.read_csv(config.OUT_DIR / "cf_impulse_events.csv")
        # keep only QC-pass events already saved

    metrics, fits = analyze_events(events)
    subj = subject_level_lambda(metrics)

    if save:
        metrics.to_csv(config.OUT_DIR / "phase2_event_metrics.csv", index=False)
        subj.to_csv(config.OUT_DIR / "phase2_subject_lambda.csv", index=False)
        if not fits.empty:
            fits.to_csv(config.OUT_DIR / "phase2_fit_curves.csv", index=False)
        plot_fig1(events, metrics, fits, config.FIG_DIR / "fig1_csd.png")
        print(
            f"[Phase2] events_fit={len(metrics)} subjects={subj['userID'].nunique() if len(subj) else 0} "
            f"-> {config.FIG_DIR / 'fig1_csd.png'}"
        )
    return metrics, fits, subj
