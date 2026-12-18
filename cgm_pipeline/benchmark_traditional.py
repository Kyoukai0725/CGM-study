"""Head-to-head: traditional CGM metrics vs dynamical CSD metrics (ND vs Pre).

Computes subject-level TIR / CV / MAGE from raw CGM, and subject-aggregated
τ / AR(1) / DCI (triad_z) from Phase2/CSD triad event scores. Reports ROC-AUC,
Mann–Whitney p, and group medians for the subclinical contrast
non-diabetic vs pre-diabetic — the regime where TIR saturates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .io_load import load_cgm, load_clinical
from .metrics_traditional import cv_percent, mage_1sd, tir_70_180


def subject_traditional_from_cgm(cgm: pd.DataFrame, user_ids) -> pd.DataFrame:
    rows = []
    for uid, g in cgm[cgm["userID"].isin(user_ids)].groupby("userID"):
        vals = g["GlucoseValue"].to_numpy(dtype=float)
        rows.append(
            {
                "userID": uid,
                "tir": tir_70_180(vals),
                "cv": cv_percent(vals),
                "mage": mage_1sd(vals),
                "n_cgm": int(np.isfinite(vals).sum()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dynamical metrics (subject aggregate of CF events)
# ---------------------------------------------------------------------------

def subject_dynamical(triad: pd.DataFrame) -> pd.DataFrame:
    """Median τ / AR(1), mean DCI (triad_z) per subject."""
    g = (
        triad.groupby(["userID", "diagnosis"], as_index=False)
        .agg(
            tau=("tau", "median"),
            ar1=("ar1_rho", "median"),
            dci=("triad_z", "mean"),
            n_events=("event_id", "count"),
        )
    )
    return g


# ---------------------------------------------------------------------------
# ND vs Pre discrimination
# ---------------------------------------------------------------------------

def _oriented_scores(
    y_true: np.ndarray, scores: np.ndarray, higher_is_positive: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if not higher_is_positive:
        s = -s
    return y, s, mask


def _structural_components(pos: np.ndarray, neg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """DeLong structural components V10, V01 and AUC (Sun & Xu / DeLong 1988)."""
    # ψ(x,y) = 1_{x>y} + 0.5 1_{x=y}
    # broadcast: pos[:,None] vs neg[None,:]
    diff = pos[:, None] - neg[None, :]
    psi = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
    v10 = psi.mean(axis=1)  # per positive
    v01 = psi.mean(axis=0)  # per negative
    auc = float(psi.mean())
    return v10, v01, auc


def delong_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    higher_is_positive: bool = True,
    alpha: float = 0.05,
) -> Tuple[float, float, float, float]:
    """DeLong AUC with (1-α) normal CI.

    Returns (auc, ci_lo, ci_hi, se). CI clipped to [0, 1].
    """
    y, s, _ = _oriented_scores(y_true, scores, higher_is_positive)
    if len(np.unique(y)) < 2 or len(s) < 3:
        return np.nan, np.nan, np.nan, np.nan
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan, np.nan
    v10, v01, auc = _structural_components(pos, neg)
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    var = s10 / m + s01 / n
    se = float(np.sqrt(max(var, 0.0)))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    lo = float(np.clip(auc - z * se, 0.0, 1.0))
    hi = float(np.clip(auc + z * se, 0.0, 1.0))
    return float(auc), lo, hi, se


def _roc_auc_mw(y_true: np.ndarray, scores: np.ndarray, higher_is_positive: bool) -> Tuple[float, float]:
    """ROC-AUC via Mann–Whitney; returns (auc, two-sided p)."""
    y, s, _ = _oriented_scores(y_true, scores, higher_is_positive)
    if len(np.unique(y)) < 2 or len(s) < 3:
        return np.nan, np.nan
    pos, neg = s[y == 1], s[y == 0]
    u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auc = float(u / (len(pos) * len(neg)))
    return auc, float(p)


def _roc_curve(y_true: np.ndarray, scores: np.ndarray, higher_is_positive: bool):
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if not higher_is_positive:
        s = -s
    order = np.argsort(-s)
    y = y[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int(len(y) - y.sum()), 1)
    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    return fpr, tpr


def evaluate_nd_vs_pre(subj: pd.DataFrame) -> pd.DataFrame:
    """Build the head-to-head table for non-diabetic vs pre-diabetic."""
    d = subj[subj["diagnosis"].isin(["non-diabetic", "pre-diabetic"])].copy()
    y = (d["diagnosis"] == "pre-diabetic").astype(int).to_numpy()

    specs = [
        (
            "传统静态指标",
            "TIR (70–180)",
            "tir",
            False,  # clinical intent: lower TIR → higher risk
            "天花板效应：亚临床期两组均近饱和（~96–98%）",
        ),
        (
            "传统统计指标",
            "CV (%)",
            "cv",
            True,
            "置换不变；无视时间箭头与恢复斜率",
        ),
        (
            "传统波动指标",
            "MAGE",
            "mage",
            True,
            "1·SD 启发式阈值，丢失亚阈值动力学",
        ),
        ("物理指标", "松弛时间 τ", "tau", True, "恢复力直接读数；Pre ≈ 2× ND"),
        ("物理指标", "自相关 AR(1)", "ar1", True, "记忆效应 / 临界慢化"),
        ("综合指标", "DCI (三联征 z)", "dci", True, "τ+AR(1)+Var 综合临界指数"),
    ]

    rows = []
    nd = d[d["diagnosis"] == "non-diabetic"]
    pre = d[d["diagnosis"] == "pre-diabetic"]
    for typ, name, col, higher_pos, defect in specs:
        scores = d[col].to_numpy()
        auc, p = _roc_auc_mw(y, scores, higher_is_positive=higher_pos)
        auc_d, lo, hi, se = delong_auc_ci(y, scores, higher_is_positive=higher_pos)
        # MW and DeLong AUC should match; prefer DeLong point for CI pairing
        if np.isfinite(auc_d):
            auc = auc_d
        med_nd = float(nd[col].median())
        med_pre = float(pre[col].median())
        rows.append(
            {
                "metric_type": typ,
                "metric": name,
                "column": col,
                "higher_means_pre": higher_pos,
                "n_nd": int(len(nd)),
                "n_pre": int(len(pre)),
                "median_nd": med_nd,
                "median_pre": med_pre,
                "roc_auc": auc,
                "auc_ci95_lo": lo,
                "auc_ci95_hi": hi,
                "auc_se_delong": se,
                "mw_p": p,
                "clinical_defect": defect,
            }
        )
    return pd.DataFrame(rows)


def format_ability_cell(row: pd.Series) -> str:
    auc, p = row["roc_auc"], row["mw_p"]
    lo, hi = row.get("auc_ci95_lo", np.nan), row.get("auc_ci95_hi", np.nan)
    if not np.isfinite(auc):
        return "n/a"
    if np.isfinite(p) and p < 0.001:
        p_str = "p < 0.001"
    elif np.isfinite(p) and p >= 0.05:
        p_str = f"p = {p:.2g} (n.s.)"
    elif np.isfinite(p):
        p_str = f"p = {p:.2g}"
    else:
        p_str = "p = n/a"
    ci_str = (
        f"DeLong 95% CI [{lo:.2f}, {hi:.2f}]"
        if np.isfinite(lo) and np.isfinite(hi)
        else "DeLong 95% CI n/a"
    )
    # TIR often anti-ordered under ceiling saturation (Pre TIR ≥ ND TIR)
    if row["column"] == "tir" and auc < 0.5:
        return (
            f"ROC-AUC = {auc:.2f} ({ci_str}; oriented↓ TIR→Pre; {p_str}; "
            f"disc.={max(auc, 1 - auc):.2f})"
        )
    return f"ROC-AUC = {auc:.2f} ({ci_str}; {p_str})"


def format_median_note(row: pd.Series) -> str:
    col = row["column"]
    a, b = row["median_nd"], row["median_pre"]
    if col == "tir":
        return f"median ND {a:.1f}% → Pre {b:.1f}%"
    if col == "cv":
        return f"median ND {a:.1f}% → Pre {b:.1f}%"
    if col == "mage":
        return f"median ND {a:.1f} → Pre {b:.1f} mg/dL"
    if col == "tau":
        return f"median ND {a:.1f} → Pre {b:.1f} min"
    if col == "ar1":
        return f"median ND {a:.3f} → Pre {b:.3f}"
    if col == "dci":
        return f"median ND {a:.2f} → Pre {b:.2f}"
    return f"ND {a:.3g} → Pre {b:.3g}"


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_benchmark(subj: pd.DataFrame, table: pd.DataFrame, out_path: Path) -> None:
    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02"}
    d = subj[subj["diagnosis"].isin(["non-diabetic", "pre-diabetic"])].copy()
    y = (d["diagnosis"] == "pre-diabetic").astype(int).to_numpy()

    # A–C top; D bottom full-width (panel E removed); legend outside axes
    fig = plt.figure(figsize=(11.0, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.05], hspace=0.38, wspace=0.32)

    box_cols = [
        ("tir", "A  TIR (70–180) %", False),
        ("cv", "B  CV (%)", False),
        ("tau", r"C  Relaxation $\tau$ (min)", False),
    ]
    for i, (col, title, _) in enumerate(box_cols):
        ax = fig.add_subplot(gs[0, i])
        order = ["non-diabetic", "pre-diabetic"]
        data = [d.loc[d["diagnosis"] == k, col].dropna().values for k in order]
        bp = ax.boxplot(
            data,
            tick_labels=["ND", "Pre"],
            patch_artist=True,
            widths=0.55,
        )
        for patch, k in zip(bp["boxes"], order):
            patch.set_facecolor(colors[k])
            patch.set_alpha(0.75)
        row = table.loc[table["column"] == col].iloc[0]
        ax.set_title(f"{title}\nAUC={row['roc_auc']:.2f}", fontsize=10)
        ax.set_ylabel(col if col != "tau" else r"$\tau$ (min)")

    ax_roc = fig.add_subplot(gs[1, :])
    style = {
        "tir": ("#6a3d9a", "--", "TIR"),
        "cv": ("#b15928", "--", "CV"),
        "mage": ("#cab2d6", "--", "MAGE"),
        "tau": ("#1b9e77", "-", r"$\tau$"),
        "ar1": ("#d95f02", "-", "AR(1)"),
        "dci": ("#e7298a", "-", "DCI"),
    }
    for _, row in table.iterrows():
        col = row["column"]
        fpr, tpr = _roc_curve(y, d[col].to_numpy(), bool(row["higher_means_pre"]))
        c, ls, lab = style[col]
        ax_roc.plot(
            fpr,
            tpr,
            color=c,
            ls=ls,
            lw=2.0 if col in ("tau", "ar1", "dci") else 1.4,
            label=(
                f"{lab}  AUC={row['roc_auc']:.2f} "
                f"[{row['auc_ci95_lo']:.2f}, {row['auc_ci95_hi']:.2f}]"
            ),
        )
    ax_roc.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("D  ROC: ND vs Pre-diabetic (subject-level)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.legend(
        frameon=False,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )

    fig.suptitle(
        "Benchmark  Traditional CGM metrics vs dynamical CSD (ND vs Pre)",
        fontsize=13,
        y=0.98,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_table(table: pd.DataFrame) -> str:
    header = (
        "| 指标类型 | 指标名称 | ND vs Pre 识别能力（实测） | 中位数 (ND → Pre) | 临床缺陷 |\n"
        "| :--- | :--- | :--- | :--- | :--- |"
    )
    lines = [header]
    for _, row in table.iterrows():
        lines.append(
            f"| **{row['metric_type']}** | **{row['metric']}** | "
            f"{format_ability_cell(row)} | {format_median_note(row)} | {row['clinical_defect']} |"
        )
    return "\n".join(lines)


def run_benchmark(save: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    triad_path = config.OUT_DIR / "csd_triad_event_scores.csv"
    if not triad_path.exists():
        # fall back to phase2 + recompute z-like mean of standardized cols
        triad_path = config.OUT_DIR / "phase2_event_metrics.csv"
    triad = pd.read_csv(triad_path)
    if "triad_z" not in triad.columns:
        # lightweight DCI: mean of z(τ), z(AR1), z(Var)
        for col, out in (("tau", "z_tau"), ("ar1_rho", "z_ar1"), ("var_delta_G", "z_var")):
            x = triad[col].astype(float)
            triad[out] = (x - x.mean()) / (x.std(ddof=0) + 1e-12)
        triad["triad_z"] = triad[["z_tau", "z_ar1", "z_var"]].mean(axis=1)

    dyn = subject_dynamical(triad)
    cgm = load_cgm()
    trad = subject_traditional_from_cgm(cgm, dyn["userID"].unique())

    # optional: clinical mage/cv cross-check
    clin = load_clinical()[["userID", "mage", "coef_variation"]].rename(
        columns={"mage": "mage_clinical", "coef_variation": "cv_clinical_frac"}
    )
    clin["cv_clinical"] = 100.0 * clin["cv_clinical_frac"]

    subj = dyn.merge(trad, on="userID", how="inner").merge(clin, on="userID", how="left")

    table = evaluate_nd_vs_pre(subj)

    # CV shuffle sanity: permutation must leave CV unchanged (time-invariance fallacy)
    rng = np.random.default_rng(0)
    shuffle_rows = []
    for uid, g in cgm[cgm["userID"].isin(subj["userID"])].groupby("userID"):
        vals = g["GlucoseValue"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 5:
            continue
        cv0 = cv_percent(vals)
        sh = vals.copy()
        rng.shuffle(sh)
        shuffle_rows.append({"userID": uid, "cv": cv0, "cv_shuffled": cv_percent(sh)})
    shuffle_df = pd.DataFrame(shuffle_rows)
    cv_shuffle_max_abs = (
        float(np.max(np.abs(shuffle_df["cv"] - shuffle_df["cv_shuffled"])))
        if len(shuffle_df)
        else np.nan
    )

    if save:
        subj.to_csv(config.OUT_DIR / "benchmark_subject_metrics.csv", index=False)
        table.to_csv(config.OUT_DIR / "benchmark_nd_vs_pre.csv", index=False)
        shuffle_df.to_csv(config.OUT_DIR / "benchmark_cv_shuffle_check.csv", index=False)
        fig_path = config.FIG_DIR / "fig_benchmark_nd_vs_pre.png"
        plot_benchmark(subj, table, fig_path)
        md = markdown_table(table)
        note = (
            f"\n> Cohort: CF-challenge subjects with QC-pass events "
            f"(ND={int((subj.diagnosis=='non-diabetic').sum())}, "
            f"Pre={int((subj.diagnosis=='pre-diabetic').sum())}, subject-level). "
            f"TIR/CV/MAGE from full CGM wear; τ/AR(1)/DCI = subject aggregate of CF events. "
            f"CV shuffle check: max|CV−CV_perm|={cv_shuffle_max_abs:.2e} (exact invariance).\n"
        )
        (config.OUT_DIR / "benchmark_nd_vs_pre_table.md").write_text(md + note, encoding="utf-8")
        print(
            f"[Benchmark] subjects ND={int((subj.diagnosis=='non-diabetic').sum())} "
            f"Pre={int((subj.diagnosis=='pre-diabetic').sum())} "
            f"DM={int((subj.diagnosis=='diabetic').sum())} -> {fig_path}"
        )
        print(f"  CV shuffle invariance: max|Δ|={cv_shuffle_max_abs:.2e}")
        for _, row in table.iterrows():
            print(
                f"  {row['metric']}: AUC={row['roc_auc']:.3f} "
                f"DeLong95%[{row['auc_ci95_lo']:.3f}, {row['auc_ci95_hi']:.3f}] "
                f"SE={row['auc_se_delong']:.3f} p={row['mw_p']:.3g}  "
                f"{format_median_note(row)}"
            )
        print("\nMarkdown table:\n" + md + note)
    return subj, table, triad


if __name__ == "__main__":
    run_benchmark(save=True)
