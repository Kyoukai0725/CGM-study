"""CGMacros external validation: postprandial CSD triad (τ, AR(1), Var).

Uses free-living CSD profile (peak search 120, recovery peak+180, R²≥0.3).
Science logic aligned with former root `cgmacros_csd_triad.py`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .cgmacros_io import (
    MAIN_MEALS,
    a1c_to_diagnosis,
    list_subject_dirs,
    load_bio,
    to_grid,
    unify_subject_csv,
)
from .csd_core import FREE_LIVING, ar1_rho, fit_relaxation

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

PROFILE = FREE_LIVING
BASELINE_PRE_MIN = 30
DIAG_ORDER = list(config.DIAGNOSIS_ORDER)
DIAG_SHORT = {"non-diabetic": "ND", "pre-diabetic": "Pre", "diabetic": "DM"}


def extract_events(subject_id: int, raw: pd.DataFrame, grid: pd.DataFrame) -> list[dict]:
    meals = raw.loc[raw["Meal Type Norm"].isin(MAIN_MEALS), ["Timestamp", "Meal Type Norm", "Calories", "Carbs"]].copy()
    meals = meals.dropna(subset=["Timestamp"]).drop_duplicates(subset=["Timestamp"])
    events = []
    if grid.empty or grid["GL"].notna().sum() < 20:
        return events

    gts = grid.set_index("Timestamp")["GL"]
    for _, row in meals.iterrows():
        t_meal = row["Timestamp"]
        base_idx = gts.loc[
            (gts.index >= t_meal - pd.Timedelta(minutes=BASELINE_PRE_MIN)) & (gts.index <= t_meal)
        ]
        if base_idx.dropna().shape[0] < 3:
            continue
        g_base = float(np.median(base_idx.dropna().values))

        peak_win = gts.loc[
            (gts.index >= t_meal) & (gts.index <= t_meal + pd.Timedelta(minutes=PROFILE.peak_search_min))
        ].dropna()
        if peak_win.shape[0] < 4:
            continue
        t_peak = peak_win.idxmax()
        g_peak = float(peak_win.max())
        rise = g_peak - g_base
        if rise < PROFILE.min_rise:
            continue

        rec = gts.loc[
            (gts.index >= t_peak) & (gts.index <= t_peak + pd.Timedelta(minutes=PROFILE.recovery_min))
        ].dropna()
        if rec.shape[0] < PROFILE.min_recovery_pts:
            continue
        dt = rec.index.to_series().diff().dt.total_seconds().div(60).dropna()
        if (dt > PROFILE.gap_fail_min).any():
            continue

        t_min = (rec.index - t_peak).total_seconds().to_numpy() / 60.0
        gl = rec.to_numpy(dtype=float)
        dg = gl - g_base
        fit = fit_relaxation(t_min, dg, PROFILE)
        if fit is None:
            continue

        events.append(
            {
                "subject": subject_id,
                "t_meal": t_meal,
                "meal_type": row["Meal Type Norm"],
                "calories": row.get("Calories", np.nan),
                "carbs": row.get("Carbs", np.nan),
                "t_peak": t_peak,
                "g_baseline": g_base,
                "g_peak": g_peak,
                "rise": rise,
                "n_rec": int(rec.shape[0]),
                "tau": fit["tau"],
                "lambda": fit["lambda"],
                "g_inf": fit["g_inf"],
                "A": fit["A"],
                "r2": fit["r2"],
                "ar1": ar1_rho(dg),
                "var_dg": float(np.var(dg, ddof=1)) if len(dg) > 2 else np.nan,
            }
        )
    return events


def zscore(s: pd.Series) -> pd.Series:
    mu, sd = s.mean(), s.std(ddof=0)
    if sd < 1e-12:
        return s * 0.0
    return (s - mu) / sd


def arm_test(df: pd.DataFrame, col: str) -> dict:
    groups = [df.loc[df["diagnosis"] == d, col].dropna().values for d in DIAG_ORDER]
    med = {d: float(np.median(g)) if len(g) else np.nan for d, g in zip(DIAG_ORDER, groups)}
    nonempty = [g for g in groups if len(g) >= 2]
    if len(nonempty) >= 2:
        kw_h, kw_p = stats.kruskal(*nonempty)
    else:
        kw_h, kw_p = np.nan, np.nan
    ord_map = {d: i for i, d in enumerate(DIAG_ORDER)}
    y = df[col].astype(float)
    x = df["diagnosis"].map(ord_map)
    m = y.notna() & x.notna()
    if m.sum() >= 5:
        rho, p = stats.spearmanr(x[m], y[m])
    else:
        rho, p = np.nan, np.nan
    direction_ok = bool(rho >= 0)
    sig = bool((p < 0.05) or (abs(rho) >= 0.25 if np.isfinite(rho) else False))
    return {
        "metric": col,
        "median_ND": med["non-diabetic"],
        "median_Pre": med["pre-diabetic"],
        "median_DM": med["diabetic"],
        "kw_H": kw_h,
        "kw_p": kw_p,
        "spearman_r": rho,
        "spearman_p": p,
        "pass": bool(direction_ok and sig and np.isfinite(rho)),
    }


def plot_triad(df: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    metrics = [("tau", "τ (min)"), ("ar1", "AR(1) ρ"), ("var_dg", "Var(ΔG)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), dpi=160)
    palette = {"non-diabetic": "#4C78A8", "pre-diabetic": "#F58518", "diabetic": "#E45756"}
    for ax, (col, title), _ in zip(axes, metrics, summary.iterrows()):
        data = [df.loc[df["diagnosis"] == d, col].dropna().values for d in DIAG_ORDER]
        bp = ax.boxplot(
            data,
            tick_labels=[DIAG_SHORT[d] for d in DIAG_ORDER],
            patch_artist=True,
            widths=0.55,
            flierprops=dict(marker="o", markersize=4, markerfacecolor="#9e9e9e", markeredgecolor="none", alpha=0.35),
        )
        for patch, d in zip(bp["boxes"], DIAG_ORDER):
            patch.set_facecolor(palette[d])
            patch.set_alpha(0.75)
        for i, d in enumerate(DIAG_ORDER, start=1):
            y = df.loc[df["diagnosis"] == d, col].dropna().values
            ax.scatter(
                np.random.default_rng(0).normal(i, 0.05, size=len(y)),
                y,
                s=10,
                c="#9e9e9e",
                alpha=0.25,
                edgecolors="none",
                zorder=2,
            )
        ax.set_xlabel("Diagnosis (A1c)")
        ax.set_ylabel(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_cgmacros_csd(save: bool = True) -> dict:
    out_dir = config.CGMACROS_OUT
    fig_dir = config.CGMACROS_FIG
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    bio = load_bio()
    bio_map = bio.set_index("subject")[["Age", "Gender", "BMI", "A1c PDL (Lab)", "diagnosis"]]

    all_events, load_log = [], []
    for p in list_subject_dirs():
        sid = int(p.name.split("-")[1])
        raw = unify_subject_csv(p / f"{p.name}.csv")
        grid = to_grid(raw)
        ev = extract_events(sid, raw, grid)
        all_events.extend(ev)
        load_log.append({"subject": sid, "n_rows_raw": len(raw), "n_grid": len(grid), "n_events": len(ev)})

    ev_df = pd.DataFrame(all_events)
    if ev_df.empty:
        raise SystemExit("No valid meal-recovery events — check QC thresholds.")

    ev_df = ev_df.join(bio_map, on="subject", how="left")
    ev_df = ev_df[ev_df["diagnosis"].isin(DIAG_ORDER)].copy()

    summary = pd.DataFrame([arm_test(ev_df, c) for c in ["tau", "ar1", "var_dg"]])
    ev_df["z_tau"] = zscore(ev_df["tau"])
    ev_df["z_ar1"] = zscore(ev_df["ar1"])
    ev_df["z_var"] = zscore(ev_df["var_dg"])
    ev_df["triad_z"] = ev_df[["z_tau", "z_ar1", "z_var"]].mean(axis=1)

    ord_map = {d: i for i, d in enumerate(DIAG_ORDER)}
    m = ev_df["triad_z"].notna()
    tr, tp = stats.spearmanr(ev_df.loc[m, "diagnosis"].map(ord_map), ev_df.loc[m, "triad_z"])
    n_pass = int(summary["pass"].sum())
    overall = {
        "n_events": int(len(ev_df)),
        "n_subjects": int(ev_df["subject"].nunique()),
        "arms_pass": f"{n_pass}/3",
        "triad_spearman_r": float(tr),
        "triad_spearman_p": float(tp),
        "overall_pass": bool(n_pass >= 2 and tr > 0),
        "n_by_diag": ev_df["diagnosis"].value_counts().reindex(DIAG_ORDER).to_dict(),
        "subjects_by_diag": ev_df.groupby("diagnosis")["subject"].nunique().reindex(DIAG_ORDER).to_dict(),
        "csd_profile": PROFILE.name,
    }
    corr = {
        "tau_ar1": stats.spearmanr(ev_df["tau"], ev_df["ar1"], nan_policy="omit"),
        "tau_var": stats.spearmanr(ev_df["tau"], ev_df["var_dg"], nan_policy="omit"),
        "ar1_var": stats.spearmanr(ev_df["ar1"], ev_df["var_dg"], nan_policy="omit"),
    }
    corr_rows = [{"pair": k, "spearman_r": float(v.statistic), "p": float(v.pvalue)} for k, v in corr.items()]

    if save:
        ev_df.to_csv(out_dir / "cgmacros_phase2_event_metrics.csv", index=False)
        summary.to_csv(out_dir / "cgmacros_csd_triad_summary.csv", index=False)
        pd.DataFrame([overall]).to_csv(out_dir / "cgmacros_csd_triad_overall.csv", index=False)
        pd.DataFrame(corr_rows).to_csv(out_dir / "cgmacros_csd_triad_corr.csv", index=False)
        pd.DataFrame(load_log).to_csv(out_dir / "cgmacros_csd_load_log.csv", index=False)
        plot_triad(ev_df, summary, fig_dir / "fig_cgmacros_csd_triad.png")
        print("=== CGMacros CSD triad ===")
        print(f"events={overall['n_events']} subjects={overall['n_subjects']} profile={PROFILE.name}")
        print(summary.to_string(index=False))
        print(f"triad_z Spearman r={tr:.3f} p={tp:.2e} | arms_pass={overall['arms_pass']}")

    return {"events": ev_df, "summary": summary, "overall": overall}


def main() -> None:
    run_cgmacros_csd(save=True)


if __name__ == "__main__":
    main()
