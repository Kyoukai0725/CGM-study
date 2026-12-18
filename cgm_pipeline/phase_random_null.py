"""Phase-randomization null on Glucotypes cornflakes (CF-QC Pre vs ND).

Surrogate: FFT → scramble phases → iFFT, preserving the amplitude spectrum
(hence approx. the power spectrum / ACF). Compare Gen1 / Gen2 / Gen3 AUCs
on real data vs the null distribution over surrogates.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config
from .csd_core import GLUCOTYPES_CF, ar1_rho, fit_relaxation
from .glucotypes_benchmark import (
    GEN_META,
    daytime_mask,
    load_cf_meals,
    load_cgm,
    load_clinical,
    subject_trad_from_cgm,
    zscore,
)
from .metrics_traditional import orient_and_auc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

N_SURR = 40
SEED = 42
BASELINE_PRE_MIN = 30
GRID_MIN = 5
PROFILE = GLUCOTYPES_CF


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fourier phase scramble; keep |FFT| (power spectrum) and real-valuedness."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 8:
        return x.copy()
    X = np.fft.rfft(x)
    mag = np.abs(X)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(X))
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    y = np.fft.irfft(mag * np.exp(1j * phases), n=n)
    return y.astype(float)


def _cf_qc_subjects() -> pd.DataFrame:
    bench = pd.read_csv(config.OUT_DIR / "benchmark_subject_metrics.csv")
    d = bench[bench["diagnosis"].isin(["non-diabetic", "pre-diabetic"])].copy()
    return d.rename(columns={"userID": "subject"})[["subject", "diagnosis"]]


def extract_cf_events_gl(cf: pd.DataFrame) -> pd.DataFrame:
    """CF event extraction with glucotypes_cf profile (discovery)."""
    rows = []
    for (sid, meal), g in cf.groupby(["subject", "Meal"]):
        g = g.sort_values("Timestamp").drop_duplicates("Timestamp")
        if len(g) < 10:
            continue
        t0 = g["Timestamp"].min()
        early = g.loc[g["Timestamp"] <= t0 + pd.Timedelta(minutes=BASELINE_PRE_MIN), "GL"]
        g_base = float(np.median(early.values)) if len(early) >= 2 else float(g["GL"].iloc[0])
        peak_win = g.loc[
            (g["Timestamp"] >= t0)
            & (g["Timestamp"] <= t0 + pd.Timedelta(minutes=PROFILE.peak_search_min))
        ]
        if len(peak_win) < 4:
            continue
        t_peak = peak_win.loc[peak_win["GL"].idxmax(), "Timestamp"]
        g_peak = float(peak_win["GL"].max())
        if g_peak - g_base < PROFILE.min_rise:
            continue
        if PROFILE.recovery_from_peak:
            t_end = t_peak + pd.Timedelta(minutes=PROFILE.recovery_min)
        else:
            t_end = t0 + pd.Timedelta(minutes=PROFILE.meal_absolute_end)
        rec = g.loc[(g["Timestamp"] >= t_peak) & (g["Timestamp"] <= t_end)].dropna(subset=["GL"])
        if len(rec) < PROFILE.min_recovery_pts:
            continue
        dt = rec["Timestamp"].diff().dt.total_seconds().div(60).dropna()
        if len(dt) and (dt > PROFILE.gap_fail_min).any():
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
            }
        )
    return pd.DataFrame(rows)


def subject_gen3(events: pd.DataFrame) -> pd.DataFrame:
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=["subject", "tau", "ar1", "var_dg", "DCI", "n_cf"])
    sub = (
        events.groupby("subject")
        .agg(tau=("tau", "median"), ar1=("ar1", "median"), var_dg=("var_dg", "median"), n_cf=("tau", "size"))
        .reset_index()
    )
    sub["z_tau"] = zscore(sub["tau"])
    sub["z_ar1"] = zscore(sub["ar1"])
    sub["z_var"] = zscore(sub["var_dg"])
    sub["DCI"] = sub[["z_tau", "z_ar1", "z_var"]].mean(axis=1)
    return sub


def trad_from_series(sid, ts: pd.Series, g: np.ndarray) -> dict:
    day = daytime_mask(ts)
    g_day = g.copy()
    g_day[~day] = np.nan
    from .metrics_traditional import mage_1sd, metric_cv, metric_gvp, metric_mag, metric_sd_roc, metric_sdhhmm, metric_tir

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
    }


def eval_auc_table(df: pd.DataFrame, y: np.ndarray, tag: str) -> pd.DataFrame:
    rows = []
    for gen, col, label in GEN_META:
        if col not in df.columns:
            continue
        r = orient_and_auc(y, df[col].to_numpy(dtype=float), col)
        r.update({"generation": gen, "label": label, "source": tag})
        rows.append(r)
    return pd.DataFrame(rows)


def build_subject_frame(cohort: pd.DataFrame, trad: pd.DataFrame, gen3: pd.DataFrame) -> pd.DataFrame:
    df = cohort.merge(trad, on="subject", how="left").merge(gen3, on="subject", how="left")
    return df


def run_phase_random_null(n_surr: int = N_SURR, seed: int = SEED, save: bool = True) -> pd.DataFrame:
    out = config.CGMACROS_OUT
    fig = config.CGMACROS_FIG
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    cohort = _cf_qc_subjects()
    ids = set(cohort["subject"])
    print(f"CF-QC Pre vs ND: {cohort['diagnosis'].value_counts().to_dict()} n={len(cohort)}")

    cgm = load_cgm()
    cgm = cgm[cgm["subject"].isin(ids)].copy()
    cf = load_cf_meals()
    cf = cf[cf["subject"].isin(ids)].copy()

    # --- real ---
    trad_real = pd.DataFrame([subject_trad_from_cgm(sid, sub) for sid, sub in cgm.groupby("subject")])
    events_real = extract_cf_events_gl(cf)
    gen3_real = subject_gen3(events_real)
    df_real = build_subject_frame(cohort, trad_real, gen3_real)
    y = (df_real["diagnosis"] == "pre-diabetic").to_numpy().astype(int)
    auc_real = eval_auc_table(df_real, y, "real")
    print("\n=== REAL Pre vs ND ===")
    print(auc_real[["generation", "label", "ci95", "flipped"]].to_string(index=False))
    print(f"real CF events: {len(events_real)} subjects with Gen3: {gen3_real['subject'].nunique()}")

    # cache per-subject arrays for speed
    cgm_by = {sid: sub.sort_values("Timestamp") for sid, sub in cgm.groupby("subject")}
    cf_groups = [(key, g.sort_values("Timestamp").drop_duplicates("Timestamp")) for key, g in cf.groupby(["subject", "Meal"])]

    rng = np.random.default_rng(seed)
    surr_rows = []
    n_events_surr = []

    for s in range(n_surr):
        # Gen1/2: phase-randomize full wear
        trad_rows = []
        for sid, sub in cgm_by.items():
            g0 = sub["GL"].to_numpy(dtype=float)
            # scramble only finite contiguous index order (drop NaN positions)
            ok = np.isfinite(g0)
            g_s = g0.copy()
            if ok.sum() >= 8:
                g_s[ok] = phase_randomize(g0[ok], rng)
            trad_rows.append(trad_from_series(sid, sub["Timestamp"], g_s))
        trad_s = pd.DataFrame(trad_rows)

        # Gen3: phase-randomize each CF meal series, re-extract
        cf_s_parts = []
        for (sid, meal), g in cf_groups:
            gg = g.copy()
            vals = gg["GL"].to_numpy(dtype=float)
            ok = np.isfinite(vals)
            if ok.sum() >= 8:
                vals = vals.copy()
                vals[ok] = phase_randomize(vals[ok], rng)
                gg["GL"] = vals
            cf_s_parts.append(gg)
        cf_s = pd.concat(cf_s_parts, ignore_index=True)
        events_s = extract_cf_events_gl(cf_s)
        n_events_surr.append(len(events_s))
        gen3_s = subject_gen3(events_s)
        df_s = build_subject_frame(cohort, trad_s, gen3_s)
        # keep same y aligned by subject order
        df_s = cohort.merge(df_s.drop(columns=["diagnosis"]), on="subject", how="left")
        tab = eval_auc_table(df_s, y, f"surr_{s:03d}")
        tab["surr_id"] = s
        tab["n_cf_events"] = len(events_s)
        surr_rows.append(tab)
        if (s + 1) % 10 == 0:
            print(f"  surrogate {s+1}/{n_surr}  CF events={len(events_s)}")

    auc_surr = pd.concat(surr_rows, ignore_index=True)

    # summary: real AUC vs null mean/CI + empirical p (one-sided: real > null)
    summ = []
    for gen, col, label in GEN_META:
        r = auc_real[auc_real["label"] == label].iloc[0]
        null = auc_surr[auc_surr["label"] == label]["auc"].to_numpy(dtype=float)
        null = null[np.isfinite(null)]
        real_auc = float(r["auc"])
        p_gt = float(np.mean(null >= real_auc)) if len(null) else np.nan  # how often null beats real
        summ.append(
            {
                "generation": gen,
                "label": label,
                "predictor": col,
                "auc_real": real_auc,
                "ci95_real": r["ci95"],
                "flipped_real": bool(r["flipped"]),
                "auc_null_mean": float(np.mean(null)) if len(null) else np.nan,
                "auc_null_lo": float(np.quantile(null, 0.025)) if len(null) else np.nan,
                "auc_null_hi": float(np.quantile(null, 0.975)) if len(null) else np.nan,
                "p_null_ge_real": p_gt,
                "n_surr": int(len(null)),
                "n_cf_events_null_mean": float(np.mean(n_events_surr)),
            }
        )
    summary = pd.DataFrame(summ)

    print("\n=== REAL vs PHASE-RANDOM NULL ===")
    print(
        summary[
            ["generation", "label", "auc_real", "auc_null_mean", "auc_null_lo", "auc_null_hi", "p_null_ge_real"]
        ].to_string(index=False)
    )
    print(f"real CF events={len(events_real)}; null mean CF events={np.mean(n_events_surr):.1f}")

    if save:
        auc_real.to_csv(out / "phase_random_auc_real.csv", index=False)
        auc_surr.to_csv(out / "phase_random_auc_surrogates.csv", index=False)
        summary.to_csv(out / "phase_random_auc_summary.csv", index=False)
        for dest in (
            fig / "FigS1_phase_randomization_null.png",
            fig / "fig_phase_random_null_cf.png",
            config.FIG_DIR / "FigS1_phase_randomization_null.png",
        ):
            dest.parent.mkdir(parents=True, exist_ok=True)
            _plot_null(summary, auc_surr, dest)

    return summary


def _plot_null(summary: pd.DataFrame, auc_surr: pd.DataFrame, path: Path) -> None:
    """Supplemental Figure S1 — English labels only."""
    colors = {"1_clinical": "#9e9e9e", "2_lu_npj": "#F58518", "3_ours": "#E45756"}
    order = summary.sort_values("auc_real")
    fig, ax = plt.subplots(figsize=(9.2, 6.8), dpi=150)
    y = np.arange(len(order))
    for i, row in enumerate(order.itertuples()):
        c = colors.get(row.generation, "k")
        null = auc_surr.loc[auc_surr["label"] == row.label, "auc"].to_numpy(dtype=float)
        null = null[np.isfinite(null)]
        if len(null):
            lo, hi = np.quantile(null, [0.025, 0.975])
            ax.plot([lo, hi], [i, i], color=c, lw=4, alpha=0.25, solid_capstyle="round", zorder=1)
            ax.plot(np.mean(null), i, "o", color=c, ms=5, alpha=0.45, zorder=2)
        ax.plot(row.auc_real, i, "D", color=c, ms=8, zorder=3)
        ax.text(1.02, i, f"{row.auc_real:.2f}", va="center", fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_yticks(y)
    ax.set_yticklabels(order["label"].tolist())
    ax.axvline(0.5, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlim(0.2, 1.05)
    ax.set_xlabel("ROC-AUC (Pre vs ND, cornflakes CF-QC)")
    ax.set_title(
        "Supplemental Figure S1. Phase-randomization null (Glucotypes cornflakes)\n"
        f"Diamonds = real AUC; circles/bands = null mean & 95% range (N={N_SURR} surrogates)\n"
        "Power spectrum preserved; phases scrambled — dynamical signal is expected to collapse"
    )
    ax.legend(
        handles=[
            Line2D([0], [0], marker="D", color="k", label="Real", ls=""),
            Line2D([0], [0], marker="o", color="k", alpha=0.45, label="Null mean", ls=""),
            Line2D([0], [0], color="k", alpha=0.25, lw=4, label="Null 95% band"),
            Line2D([0], [0], marker="o", color="#9e9e9e", label="Gen1", ls=""),
            Line2D([0], [0], marker="o", color="#F58518", label="Gen2", ls=""),
            Line2D([0], [0], marker="o", color="#E45756", label="Gen3", ls=""),
        ],
        loc="lower right",
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)

def main() -> None:
    run_phase_random_null(save=True)


if __name__ == "__main__":
    main()
