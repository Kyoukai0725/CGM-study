"""Glucotypes / cornflakes three-generation AUC (Gen1 / Lu Gen2 / CSD Gen3).

CF recovery uses free_living CSD profile (same as CGMacros external validation).
CGM Gen1–2 metrics come from shared `metrics_traditional`.
"""
from __future__ import annotations

import gzip
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config
from .csd_core import FREE_LIVING, ar1_rho, fit_relaxation
from .metrics_traditional import (
    DAY_END,
    DAY_START,
    mage_1sd,
    metric_cv,
    metric_gvp,
    metric_mag,
    metric_sd_roc,
    metric_sdhhmm,
    metric_tir,
    orient_and_auc,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

PROFILE = FREE_LIVING
BASELINE_PRE_MIN = 30
# CF segments are shorter than free-living meals → slightly looser point floor
MIN_RECOVERY_PTS_CF = 8
GRID_MIN = 5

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

TRAD_COLS = [
    "subject",
    "TIR_70_180",
    "CV_pct",
    "MAGE",
    "SD_ROC_24h",
    "SD_ROC_day",
    "GVP_day",
    "MAG_day",
    "SDhhmm_24h",
]


def load_clinical() -> pd.DataFrame:
    con = sqlite3.connect(config.S5_PATH)
    clin = pd.read_sql("SELECT * FROM clinical", con)
    con.close()
    clin = clin.rename(columns={"userID": "subject", "ogtt.2hr": "ogtt_2hr"})
    clin["diagnosis"] = clin["diagnosis"].astype(str).str.strip().str.lower()
    g = clin["ogtt_2hr"].astype(float)
    dx = pd.Series(np.nan, index=clin.index, dtype=object)
    ok = np.isfinite(g)
    dx.loc[ok & (g >= 200.0)] = "diabetic"
    dx.loc[ok & (g >= 154.8) & (g < 200.0)] = "pre-diabetic"
    dx.loc[ok & (g < 154.8)] = "non-diabetic"
    clin["ogtt_dx"] = dx
    return clin


def load_cgm() -> pd.DataFrame:
    with gzip.open(config.S1_PATH, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f, sep="\t")
    df = df.rename(columns={"subjectId": "subject", "DisplayTime": "Timestamp", "GlucoseValue": "GL"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    gl = df["GL"].astype(str).str.strip().replace({"Low": "40", "High": "400"})
    df["GL"] = pd.to_numeric(gl, errors="coerce")
    return df.dropna(subset=["Timestamp", "GL", "subject"]).sort_values(["subject", "Timestamp"])


def load_cf_meals() -> pd.DataFrame:
    s6 = pd.read_csv(config.S6_PATH, sep="\t")
    s6 = s6.rename(columns={"userID": "subject", "time": "Timestamp", "GlucoseValue": "GL"})
    s6["Timestamp"] = pd.to_datetime(s6["Timestamp"], errors="coerce")
    s6["Meal"] = s6["Meal"].astype(str)
    cf = s6[s6["Meal"].str.upper().str.contains("CF")].copy()
    cf["GL"] = pd.to_numeric(
        cf["GL"].astype(str).str.replace("Low", "40").str.replace("High", "400"),
        errors="coerce",
    )
    return cf.dropna(subset=["Timestamp", "GL"])


def daytime_mask(ts: pd.Series) -> np.ndarray:
    h = ts.dt.hour + ts.dt.minute / 60.0
    return (h >= DAY_START) & (h < DAY_END)


def subject_trad_from_cgm(sid, sub: pd.DataFrame) -> dict:
    g = sub["GL"].to_numpy(dtype=float)
    ts = sub["Timestamp"]
    day = daytime_mask(ts)
    g_day = g.copy()
    g_day[~day] = np.nan
    return {
        "subject": sid,
        "TIR_70_180": metric_tir(g),
        "CV_pct": metric_cv(g),
        "MAGE": mage_1sd(g),
        "SD_ROC_24h": metric_sd_roc(g, dt_min=GRID_MIN),
        "SD_ROC_day": metric_sd_roc(g_day[np.isfinite(g_day)], dt_min=GRID_MIN),
        "GVP_day": metric_gvp(g_day[np.isfinite(g_day)], dt_min=GRID_MIN),
        "MAG_day": metric_mag(g_day[np.isfinite(g_day)], dt_min=GRID_MIN),
        "SDhhmm_24h": metric_sdhhmm(ts, g),
        "n_cgm": int(np.isfinite(g).sum()),
    }


def build_pre_vs_nd_cf_qc(trad: pd.DataFrame) -> pd.DataFrame:
    """Subclinical discovery cohort: CF-QC subjects (Pre vs ND, n≈6 vs 20).

    Gen3 (τ / AR(1) / DCI / Var) comes from the glucotypes_cf triad used in
    `benchmark_traditional`; Gen1–2 come from full-wear CGM on the same IDs.
    """
    bench_path = config.OUT_DIR / "benchmark_subject_metrics.csv"
    triad_path = config.OUT_DIR / "csd_triad_event_scores.csv"
    if not bench_path.exists():
        return pd.DataFrame()
    bench = pd.read_csv(bench_path)
    d = bench[bench["diagnosis"].isin(["non-diabetic", "pre-diabetic"])].copy()
    d = d.rename(columns={"userID": "subject", "dci": "DCI"})
    out = d[["subject", "diagnosis", "tau", "ar1", "DCI"]].merge(
        trad[TRAD_COLS], on="subject", how="left"
    )
    if triad_path.exists():
        triad = pd.read_csv(triad_path)
        vcol = "var_delta_G" if "var_delta_G" in triad.columns else "var_dg"
        var_s = (
            triad.groupby("userID", as_index=False)
            .agg(var_dg=(vcol, "median"))
            .rename(columns={"userID": "subject"})
        )
        out = out.merge(var_s, on="subject", how="left")
    return out


def extract_cf_events(cf: pd.DataFrame) -> pd.DataFrame:
    """Per subject×Meal CF copy; t0 = earliest timestamp in that copy (S6 CF window)."""
    rows = []
    for (sid, meal), g in cf.groupby(["subject", "Meal"]):
        g = g.sort_values("Timestamp").drop_duplicates("Timestamp")
        if len(g) < 10:
            continue
        t0 = g["Timestamp"].min()
        early = g.loc[g["Timestamp"] <= t0 + pd.Timedelta(minutes=BASELINE_PRE_MIN), "GL"]
        g_base = float(np.median(early.values)) if len(early) >= 2 else float(g["GL"].iloc[0])
        peak_win = g.loc[(g["Timestamp"] >= t0) & (g["Timestamp"] <= t0 + pd.Timedelta(minutes=PROFILE.peak_search_min))]
        if len(peak_win) < 4:
            continue
        t_peak = peak_win.loc[peak_win["GL"].idxmax(), "Timestamp"]
        g_peak = float(peak_win["GL"].max())
        if g_peak - g_base < PROFILE.min_rise:
            continue
        rec = g.loc[
            (g["Timestamp"] >= t_peak) & (g["Timestamp"] <= t_peak + pd.Timedelta(minutes=PROFILE.recovery_min))
        ].dropna(subset=["GL"])
        if len(rec) < MIN_RECOVERY_PTS_CF:
            continue
        dt = rec["Timestamp"].diff().dt.total_seconds().div(60).dropna()
        if len(dt) and (dt > 20).any():
            continue
        t_min = (rec["Timestamp"] - t_peak).dt.total_seconds().to_numpy() / 60.0
        dg = rec["GL"].to_numpy(dtype=float) - g_base
        fit = fit_relaxation(t_min, dg, PROFILE)
        if fit is None:
            continue
        rows.append(
            {
                "subject": sid,
                "meal": meal,
                "tau": fit["tau"],
                "r2": fit["r2"],
                "ar1": ar1_rho(dg),
                "var_dg": float(np.var(dg, ddof=1)) if len(dg) > 2 else np.nan,
                "rise": g_peak - g_base,
            }
        )
    return pd.DataFrame(rows)


def zscore(s: pd.Series) -> pd.Series:
    mu, sd = s.mean(), s.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-12:
        return s * 0.0
    return (s - mu) / sd


def eval_task(df, y, task):
    rows = []
    for gen, col, label in GEN_META:
        if col not in df.columns:
            continue
        r = orient_and_auc(y, df[col].to_numpy(dtype=float), col)
        r.update({"task": task, "generation": gen, "label": label})
        rows.append(r)
    return pd.DataFrame(rows)


def plot_benchmark(auc_df, task, path):
    sub = auc_df[auc_df["task"] == task].sort_values("auc")
    colors = {"1_clinical": "#9e9e9e", "2_lu_npj": "#F58518", "3_ours": "#E45756"}
    fig, ax = plt.subplots(figsize=(8.6, 6.2), dpi=150)
    for i, row in enumerate(sub.itertuples()):
        ax.errorbar(
            row.auc,
            i,
            xerr=[[row.auc - row.ci95_low], [row.ci95_high - row.auc]],
            fmt="o",
            color=colors.get(row.generation, "k"),
            capsize=3,
            ms=7,
        )
        tag = "†" if row.flipped else ""
        ax.text(min(row.ci95_high + 0.02, 1.01), i, f"{row.auc:.3f}{tag}", va="center", fontsize=8)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub["label"].tolist())
    ax.axvline(0.5, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlim(0.2, 1.05)
    ax.set_xlabel("ROC-AUC (DeLong 95% CI); † = flipped")
    ax.set_title(f"Glucotypes (Hall CF / S1) three-generation benchmark\n{task}")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="#9e9e9e", label="Gen1", ls=""),
            Line2D([0], [0], marker="o", color="#F58518", label="Gen2 Lu features", ls=""),
            Line2D([0], [0], marker="o", color="#E45756", label="Gen3 CSD/DCI", ls=""),
        ],
        loc="lower right",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_glucotypes_benchmark(save: bool = True) -> pd.DataFrame:
    out = config.CGMACROS_OUT  # shared root data_processed with CGMacros external tables
    fig = config.CGMACROS_FIG
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    clin = load_clinical()
    cgm = load_cgm()
    trad = pd.DataFrame([subject_trad_from_cgm(sid, sub) for sid, sub in cgm.groupby("subject")])
    cf = load_cf_meals()
    events = extract_cf_events(cf)
    if len(events):
        events.to_csv(out / "glucotypes_cf_phase2_events.csv", index=False)
        sub_csd = (
            events.groupby("subject")
            .agg(tau=("tau", "median"), ar1=("ar1", "median"), var_dg=("var_dg", "median"), n_cf=("tau", "size"))
            .reset_index()
        )
        sub_csd["z_tau"] = zscore(sub_csd["tau"])
        sub_csd["z_ar1"] = zscore(sub_csd["ar1"])
        sub_csd["z_var"] = zscore(sub_csd["var_dg"])
        sub_csd["DCI"] = sub_csd[["z_tau", "z_ar1", "z_var"]].mean(axis=1)
    else:
        sub_csd = pd.DataFrame(columns=["subject", "tau", "ar1", "var_dg", "DCI", "n_cf"])

    df = trad.merge(clin[["subject", "diagnosis", "ogtt_dx", "A1C", "ogtt_2hr", "FBG"]], on="subject", how="left")
    df = df.merge(sub_csd, on="subject", how="left")
    if save:
        df.to_csv(out / "glucotypes_benchmark_subject_features.csv", index=False)

    tasks = []
    # Subclinical CF-QC discovery contrast (matches §4.1d col1: Pre n=6 vs ND n=20)
    d_pre = build_pre_vs_nd_cf_qc(trad)
    if len(d_pre) and d_pre["diagnosis"].nunique() >= 2:
        y_pre = (d_pre["diagnosis"] == "pre-diabetic").to_numpy()
        tasks.append((d_pre, y_pre, "Pre vs ND (CF-QC diagnosis)"))
        if save:
            d_pre.to_csv(out / "glucotypes_benchmark_pre_vs_nd_cfqc.csv", index=False)

    m = df["diagnosis"].isin(["non-diabetic", "pre-diabetic", "diabetic"])
    d1 = df.loc[m].copy()
    tasks.append((d1, d1["diagnosis"].isin(["pre-diabetic", "diabetic"]).to_numpy(), "Pre+DM vs ND (diagnosis)"))
    tasks.append((d1, (d1["diagnosis"] == "diabetic").to_numpy(), "DM vs nonDM (diagnosis)"))
    m2 = df["ogtt_dx"].isin(["non-diabetic", "pre-diabetic", "diabetic"])
    d2 = df.loc[m2].copy()
    if len(d2) and d2["ogtt_dx"].nunique() >= 2:
        tasks.append((d2, d2["ogtt_dx"].isin(["pre-diabetic", "diabetic"]).to_numpy(), "Pre+DM vs ND (OGTT-2h)"))
        tasks.append((d2, (d2["ogtt_dx"] == "diabetic").to_numpy(), "DM vs nonDM (OGTT-2h)"))

    auc_all = []
    for d, y, name in tasks:
        tab = eval_task(d, y, name)
        auc_all.append(tab)
        print(f"\n=== {name} n={len(d)} pos={int(y.sum())} neg={int((~y.astype(bool)).sum())} ===")
        print(tab[["generation", "label", "ci95", "flipped"]].to_string(index=False))

    auc_df = pd.concat(auc_all, ignore_index=True)
    if save:
        auc_df.to_csv(out / "glucotypes_benchmark_generations_auc.csv", index=False)
        plot_benchmark(auc_df, "Pre vs ND (CF-QC diagnosis)", fig / "fig_glucotypes_benchmark_generations_pre_vs_nd.png")
        plot_benchmark(auc_df, "Pre+DM vs ND (diagnosis)", fig / "fig_glucotypes_benchmark_generations_pre.png")
        plot_benchmark(auc_df, "DM vs nonDM (diagnosis)", fig / "fig_glucotypes_benchmark_generations_dm.png")
    return auc_df


def main() -> None:
    run_glucotypes_benchmark(save=True)


if __name__ == "__main__":
    main()
