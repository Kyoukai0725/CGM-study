"""CGMacros three-generation benchmark (Gen1 / Lu Gen2 / CSD Gen3) vs OGTT-2h."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config
from .cgmacros_io import list_subject_dirs, to_grid, unify_subject_csv
from .metrics_traditional import compute_subject_trad_from_grid, orient_and_auc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

GEN_META = [
    ("1_clinical", "TIR_70_180", "TIR (70–180)"),
    ("1_clinical", "CV_pct", "CV (%)"),
    ("1_clinical", "MAGE", "MAGE"),
    ("2_lu_npj", "SD_ROC_24h", "SD-ROC (24h)"),
    ("2_lu_npj", "SD_ROC_day", "SD-ROC (Day)"),
    ("2_lu_npj", "GVP_day", "GVP (Day)"),
    ("2_lu_npj", "MAG_day", "MAG (Day)"),
    ("2_lu_npj", "SDhhmm_24h", "SDhhmm (24h)"),
    ("3_ours", "tau", "τ (min)"),
    ("3_ours", "ar1", "AR(1)"),
    ("3_ours", "var_dg", "Var(ΔG)"),
    ("3_ours", "DCI", "DCI"),
]


def eval_task(df: pd.DataFrame, y: np.ndarray, task: str) -> pd.DataFrame:
    rows = []
    for gen, col, label in GEN_META:
        r = orient_and_auc(y, df[col].to_numpy(dtype=float), col)
        r["task"] = task
        r["generation"] = gen
        r["label"] = label
        pos = df.loc[y.astype(bool), col]
        neg = df.loc[~y.astype(bool), col]
        r["median_pos"] = float(pos.median()) if pos.notna().any() else np.nan
        r["median_neg"] = float(neg.median()) if neg.notna().any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def plot_benchmark(auc_df: pd.DataFrame, task: str, path: Path) -> None:
    sub = auc_df[auc_df["task"] == task].copy().sort_values("auc")
    colors = {"1_clinical": "#9e9e9e", "2_lu_npj": "#F58518", "3_ours": "#E45756"}
    fig = plt.figure(figsize=(8.6, 6.4), dpi=150)
    ax = fig.add_axes([0.20, 0.15, 0.72, 0.74])
    y = np.arange(len(sub))
    for i, row in enumerate(sub.itertuples()):
        c = colors.get(row.generation, "k")
        lo = max(float(row.ci95_low), 0.3)
        hi = min(float(row.ci95_high), 1.0)
        ax.errorbar(
            row.auc,
            i,
            xerr=[[row.auc - lo], [max(hi - row.auc, 0.0)]],
            fmt="o",
            color=c,
            capsize=3,
            ms=7,
            zorder=3,
        )
        if row.flipped:
            ax.text(min(float(row.auc) + 0.012, 0.98), i, "†", va="center", ha="left", fontsize=8, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"].tolist())
    ax.axvline(0.5, color="k", ls="--", lw=1, alpha=0.45, zorder=1)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("ROC-AUC (DeLong 95% CI); † = score flipped (raw OR-like reverse)")
    handles = [
        Line2D([0], [0], marker="o", color="#9e9e9e", label="Gen1", ls=""),
        Line2D([0], [0], marker="o", color="#F58518", label="Gen2", ls=""),
        Line2D([0], [0], marker="o", color="#E45756", label="Gen3", ls=""),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.08), ncol=3, fontsize=9, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_cgmacros_benchmark(save: bool = True) -> pd.DataFrame:
    out = config.CGMACROS_OUT
    fig = config.CGMACROS_FIG
    sub_path = out / "cgmacros_subject_metrics_ogtt.csv"
    if not sub_path.exists():
        raise SystemExit(f"missing {sub_path}; run: python -m cgm_pipeline.cgmacros_ogtt")
    base = pd.read_csv(sub_path)

    trad_rows = []
    for p in list_subject_dirs():
        sid = int(p.name.split("-")[1])
        raw = unify_subject_csv(p / f"{p.name}.csv")
        grid = to_grid(raw)
        trad_rows.append(compute_subject_trad_from_grid(sid, grid))
    trad = pd.DataFrame(trad_rows)
    df = base.merge(trad, on="subject", how="inner")

    # Subclinical: Pre vs ND only (drop DM)
    d_pre = df[df["ogtt_dx"].isin(["non-diabetic", "pre-diabetic"])].copy()
    y_pre = (d_pre["ogtt_dx"] == "pre-diabetic").to_numpy()
    y_dys = df["ogtt_dx"].isin(["pre-diabetic", "diabetic"]).to_numpy()
    y_dm = (df["ogtt_dx"] == "diabetic").to_numpy()

    auc_pre = eval_task(d_pre, y_pre, "Pre vs ND (OGTT-2h)")
    auc_dys = eval_task(df, y_dys, "Pre+DM vs ND (OGTT-2h)")
    auc_dm = eval_task(df, y_dm, "DM vs nonDM (OGTT-2h)")
    auc_all = pd.concat([auc_pre, auc_dys, auc_dm], ignore_index=True)

    if save:
        df.to_csv(out / "cgmacros_benchmark_subject_features.csv", index=False)
        d_pre.to_csv(out / "cgmacros_benchmark_pre_vs_nd_ogtt.csv", index=False)
        auc_all.to_csv(out / "cgmacros_benchmark_generations_auc.csv", index=False)
        plot_benchmark(auc_all, "Pre vs ND (OGTT-2h)", fig / "fig_cgmacros_benchmark_generations_pre_vs_nd.png")
        plot_benchmark(auc_all, "Pre+DM vs ND (OGTT-2h)", fig / "fig_cgmacros_benchmark_generations_pre.png")
        plot_benchmark(auc_all, "DM vs nonDM (OGTT-2h)", fig / "fig_cgmacros_benchmark_generations_dm.png")
        show = ["generation", "label", "predictor", "auc", "ci95", "flipped"]
        print(f"=== Pre vs ND (n={len(d_pre)} pos={int(y_pre.sum())}) ===")
        print(auc_pre[show].to_string(index=False))
        print("=== Pre+DM vs ND ===")
        print(auc_dys[show].to_string(index=False))
        print("=== DM vs nonDM ===")
        print(auc_dm[show].to_string(index=False))
    return auc_all


def main() -> None:
    run_cgmacros_benchmark(save=True)


if __name__ == "__main__":
    main()
