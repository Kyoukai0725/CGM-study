"""临界慢化三联征（CSD Triad）on Glucotypes CF relaxation events.

Classic early-warning triad under loss of resilience:
  (1) recovery time τ ↑  (or |λ|=1/τ ↓)
  (2) lag-1 autocorrelation AR(1) ρ → 1
  (3) variance Var(ΔG) ↑

Uses Phase-2 event metrics; reports per-arm tests + composite z-score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config


TRIAD_COLS = {
    "tau": {"label": r"$\tau$ (min)", "direction": "up", "name": "relax_time"},
    "ar1_rho": {"label": r"AR(1) $\rho$", "direction": "up", "name": "ar1"},
    "var_delta_G": {"label": r"Var($\Delta G$)", "direction": "up", "name": "variance"},
}


def _kw(df: pd.DataFrame, col: str, group: str = "diagnosis") -> Tuple[float, float]:
    samples = [
        df.loc[df[group] == g, col].dropna().values
        for g in config.DIAGNOSIS_ORDER
        if (df[group] == g).any()
    ]
    samples = [s for s in samples if len(s)]
    if len(samples) < 2:
        return np.nan, np.nan
    H, p = stats.kruskal(*samples)
    return float(H), float(p)


def _jonckheere_like_trend(df: pd.DataFrame, col: str) -> dict:
    """Simple ordinal trend: Spearman of metric vs diagnosis rank 0/1/2."""
    rank = {d: i for i, d in enumerate(config.DIAGNOSIS_ORDER)}
    x = df["diagnosis"].map(rank)
    y = df[col]
    m = x.notna() & y.notna()
    if m.sum() < 5:
        return {"spearman_r": np.nan, "spearman_p": np.nan}
    r, p = stats.spearmanr(x[m], y[m])
    return {"spearman_r": float(r), "spearman_p": float(p)}


def _arm_pass(trend_r: float, trend_p: float, direction: str, alpha: float = 0.1) -> bool:
    """Soft PASS: trend in expected direction; p < alpha OR r strong."""
    if not np.isfinite(trend_r):
        return False
    ok_dir = (trend_r > 0) if direction == "up" else (trend_r < 0)
    return bool(ok_dir and (trend_p < alpha or abs(trend_r) >= 0.25))


def composite_triad_z(df: pd.DataFrame) -> pd.Series:
    """Mean of z-scored triad arms (all expected to increase with severity)."""
    zs = []
    for col in TRIAD_COLS:
        x = df[col].astype(float)
        mu, sd = np.nanmean(x), np.nanstd(x)
        zs.append((x - mu) / (sd + 1e-12))
    return pd.concat(zs, axis=1).mean(axis=1)


def analyze_triad(metrics: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    if metrics is None:
        metrics = pd.read_csv(config.OUT_DIR / "phase2_event_metrics.csv")
    df = metrics.dropna(subset=["diagnosis"]).copy()
    df = df[df["diagnosis"].isin(config.DIAGNOSIS_ORDER)].copy()
    df["triad_z"] = composite_triad_z(df)

    arm_rows = []
    arm_pass = {}
    for col, meta in TRIAD_COLS.items():
        H, p_kw = _kw(df, col)
        tr = _jonckheere_like_trend(df, col)
        med = df.groupby("diagnosis")[col].median().reindex(config.DIAGNOSIS_ORDER)
        passed = _arm_pass(tr["spearman_r"], tr["spearman_p"], meta["direction"])
        arm_pass[col] = passed
        arm_rows.append(
            {
                "arm": meta["name"],
                "column": col,
                "direction_expected": meta["direction"],
                "kw_H": H,
                "kw_p": p_kw,
                "trend_spearman_r": tr["spearman_r"],
                "trend_spearman_p": tr["spearman_p"],
                "median_non_diabetic": float(med.get("non-diabetic", np.nan)),
                "median_pre_diabetic": float(med.get("pre-diabetic", np.nan)),
                "median_diabetic": float(med.get("diabetic", np.nan)),
                "pass": passed,
            }
        )

    # Composite triad
    H_z, p_z = _kw(df, "triad_z")
    tr_z = _jonckheere_like_trend(df, "triad_z")
    n_pass = sum(arm_pass.values())
    summary = {
        "n_events": int(len(df)),
        "n_subjects": int(df["userID"].nunique()),
        "arms_passed": int(n_pass),
        "arms_total": 3,
        "triad_pass": n_pass >= 2,  # at least 2/3 arms
        "composite_kw_p": p_z,
        "composite_trend_r": tr_z["spearman_r"],
        "composite_trend_p": tr_z["spearman_p"],
        "pairwise_corr_tau_ar1": float(df["tau"].corr(df["ar1_rho"], method="spearman")),
        "pairwise_corr_tau_var": float(df["tau"].corr(df["var_delta_G"], method="spearman")),
        "pairwise_corr_ar1_var": float(df["ar1_rho"].corr(df["var_delta_G"], method="spearman")),
    }
    return df, pd.DataFrame(arm_rows), summary


def plot_triad(df: pd.DataFrame, arms: pd.DataFrame, summary: dict, out_path: Path) -> None:
    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02", "diabetic": "#7570b3"}
    # A–C on top; D–E on bottom (panel F removed — move verdict text to figure legend)
    fig = plt.figure(figsize=(11, 7.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.55)

    # Top row: three triad arms (each spans 2 cols)
    for i, (col, meta) in enumerate(TRIAD_COLS.items()):
        ax = fig.add_subplot(gs[0, 2 * i : 2 * i + 2])
        order = [d for d in config.DIAGNOSIS_ORDER if (df["diagnosis"] == d).any()]
        data = [df.loc[df["diagnosis"] == d, col].dropna().values for d in order]
        bp = ax.boxplot(
            data,
            tick_labels=[config.DIAGNOSIS_LABELS[d] for d in order],
            patch_artist=True,
            widths=0.55,
        )
        for patch, d in zip(bp["boxes"], order):
            patch.set_facecolor(colors[d])
            patch.set_alpha(0.7)
        row = arms.loc[arms["column"] == col].iloc[0]
        flag = "PASS" if row["pass"] else "FAIL"
        ax.set_title(
            f"{'ABC'[i]}  {meta['label']}\n"
            f"trend r={row['trend_spearman_r']:.2f}, p={row['trend_spearman_p']:.3g} [{flag}]",
            fontsize=10,
        )
        ax.tick_params(axis="x", labelrotation=15)
        ax.set_ylabel(meta["label"])
        # Panel A: clip y-axis so rare τ outliers do not squash the main range
        if col == "tau":
            ax.set_ylim(0, 150)

    # Bottom-left: composite z
    ax_z = fig.add_subplot(gs[1, 0:3])
    order = [d for d in config.DIAGNOSIS_ORDER if (df["diagnosis"] == d).any()]
    data = [df.loc[df["diagnosis"] == d, "triad_z"].dropna().values for d in order]
    bp = ax_z.boxplot(
        data,
        tick_labels=[config.DIAGNOSIS_LABELS[d] for d in order],
        patch_artist=True,
        widths=0.55,
    )
    for patch, d in zip(bp["boxes"], order):
        patch.set_facecolor(colors[d])
        patch.set_alpha(0.7)
    ax_z.axhline(0, color="0.5", lw=0.8)
    ax_z.set_title(
        f"D  Composite triad z\n"
        f"r={summary['composite_trend_r']:.2f}, p={summary['composite_trend_p']:.3g}",
        fontsize=10,
    )
    ax_z.tick_params(axis="x", labelrotation=15)
    ax_z.set_ylabel("mean z(τ, AR1, Var)")

    # Bottom-right: pairwise spearman heatmap
    ax_h = fig.add_subplot(gs[1, 3:6])
    cols = list(TRIAD_COLS.keys())
    C = df[cols].corr(method="spearman").values
    im = ax_h.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
    ax_h.set_xticks(range(3))
    ax_h.set_yticks(range(3))
    labels = [r"$\tau$", r"AR(1)", r"Var"]
    ax_h.set_xticklabels(labels)
    ax_h.set_yticklabels(labels)
    for i in range(3):
        for j in range(3):
            ax_h.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax_h.set_title("E  Triad Spearman correlations")
    fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Figure 1  Clinical CSD triad on Glucotypes CF challenges",
        fontsize=13,
        y=0.98,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_csd_triad(save: bool = True) -> dict:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    df, arms, summary = analyze_triad()
    if save:
        df.to_csv(config.OUT_DIR / "csd_triad_event_scores.csv", index=False)
        arms.to_csv(config.OUT_DIR / "csd_triad_arm_tests.csv", index=False)
        pd.DataFrame([summary]).to_csv(config.OUT_DIR / "csd_triad_summary.csv", index=False)
        out = config.FIG_DIR / "fig1_csd_triad.png"
        plot_triad(df, arms, summary, out)
        # legacy alias
        import shutil

        shutil.copy(out, config.FIG_DIR / "fig_csd_triad.png")
        print(
            f"[CSD Triad] events={summary['n_events']} subjects={summary['n_subjects']} "
            f"arms_pass={summary['arms_passed']}/3 "
            f"triad={'PASS' if summary['triad_pass'] else 'FAIL'} "
            f"-> {out}"
        )
        for _, row in arms.iterrows():
            print(
                f"  {row['arm']}: {'PASS' if row['pass'] else 'FAIL'}  "
                f"trend r={row['trend_spearman_r']:.3f} p={row['trend_spearman_p']:.3g}  "
                f"med={row['median_non_diabetic']:.3g}/{row['median_pre_diabetic']:.3g}/{row['median_diabetic']:.3g}"
            )
    return summary


if __name__ == "__main__":
    run_csd_triad(save=True)
