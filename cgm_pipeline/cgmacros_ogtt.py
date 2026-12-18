"""CGMacros Contour≈OGTT-2h labels + CSD/DCI ROC-AUC (DeLong CI)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from . import config
from .cgmacros_io import a1c_to_diagnosis, load_bio
from .metrics_traditional import delong_auc_ci

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

MGDL_PER_MMOL = 18.0
DM_MMOL = 11.1
PRE_MMOL = 8.6


def parse_time(x):
    if pd.isna(x):
        return None
    s = str(x).strip()
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M", "%I:%M %p"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def minutes_between(a, b):
    if a is None or b is None:
        return np.nan
    return (b - a).total_seconds() / 60.0


def ogtt_label_from_bio(bio: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in bio.iterrows():
        t1 = parse_time(r["Time (t)"])
        t2 = parse_time(r["Time (t).1"])
        t3 = parse_time(r["Time (t).2"])
        g1 = float(r["#1 Contour Fingerstick GLU"])
        g2 = float(r[" #2 Contour Fingerstick GLU"])
        g3 = float(r["#3 Contour Fingerstick GLU"])
        dt12 = minutes_between(t1, t2)
        dt13 = minutes_between(t1, t3)
        cands = []
        if np.isfinite(dt12):
            cands.append((abs(dt12 - 120.0), g2, dt12, 2))
        if np.isfinite(dt13):
            cands.append((abs(dt13 - 120.0), g3, dt13, 3))
        cands.sort()
        g2h, dt, which = cands[0][1], cands[0][2], cands[0][3]
        mmol = g2h / MGDL_PER_MMOL
        if mmol >= DM_MMOL:
            dx = "diabetic"
        elif mmol >= PRE_MMOL:
            dx = "pre-diabetic"
        else:
            dx = "non-diabetic"
        mmol3 = g3 / MGDL_PER_MMOL
        if mmol3 >= DM_MMOL:
            dx3 = "diabetic"
        elif mmol3 >= PRE_MMOL:
            dx3 = "pre-diabetic"
        else:
            dx3 = "non-diabetic"
        rows.append(
            {
                "subject": int(r["subject"]),
                "a1c": float(r["A1c PDL (Lab)"]),
                "g1_mg": g1,
                "g2_mg": g2,
                "g3_mg": g3,
                "dt12": dt12,
                "dt13": dt13,
                "g2h_mg": g2h,
                "g2h_mmol": mmol,
                "g2h_which": which,
                "g2h_dt": dt,
                "ogtt_dx": dx,
                "g3_mmol": mmol3,
                "ogtt_dx_g3": dx3,
            }
        )
    return pd.DataFrame(rows)


def a1c_dx(a1c: float) -> str:
    return a1c_to_diagnosis(a1c)


def subject_metrics(ev: pd.DataFrame) -> pd.DataFrame:
    g = (
        ev.groupby("subject")
        .agg(
            n_events=("tau", "size"),
            tau=("tau", "median"),
            ar1=("ar1", "median"),
            var_dg=("var_dg", "median"),
            triad_z=("triad_z", "median"),
        )
        .reset_index()
    )
    g["DCI"] = g["triad_z"]
    return g


def eval_binary(df: pd.DataFrame, pos_mask, label: str, score_cols) -> list[dict]:
    y = pos_mask.astype(int).values
    rows = []
    for col in score_cols:
        s = df[col].values
        m = np.isfinite(s)
        d = delong_auc_ci(y[m], s[m])
        sk = float(roc_auc_score(y[m], s[m])) if len(np.unique(y[m])) > 1 else np.nan
        rows.append(
            {
                "task": label,
                "predictor": col,
                "n": int(m.sum()),
                "n_pos": int(d["n_pos"]),
                "n_neg": int(d["n_neg"]),
                "auc": d["auc"],
                "auc_sklearn": sk,
                "se_delong": d["se"],
                "ci95_low": d["ci_low"],
                "ci95_high": d["ci_high"],
                "ci95": f"{d['auc']:.3f} ({d['ci_low']:.3f}–{d['ci_high']:.3f})",
            }
        )
    return rows


def plot_roc(df: pd.DataFrame, tasks: list[tuple[str, np.ndarray]], score_cols, path: Path):
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 4.2), dpi=150)
    if len(tasks) == 1:
        axes = [axes]
    colors = {"tau": "#4C78A8", "ar1": "#F58518", "var_dg": "#54A24B", "DCI": "#E45756"}
    for ax, (task_name, y) in zip(axes, tasks):
        for col in score_cols:
            s = df[col].values
            m = np.isfinite(s)
            if len(np.unique(y[m])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y[m], s[m])
            d = delong_auc_ci(y[m], s[m])
            ax.plot(
                fpr,
                tpr,
                lw=2,
                color=colors.get(col, "k"),
                label=f"{col}  {d['auc']:.3f} ({d['ci_low']:.2f}–{d['ci_high']:.2f})",
            )
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title(task_name, fontsize=10)
        ax.legend(fontsize=7.5, loc="lower right", title="AUC (DeLong 95% CI)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.suptitle("CGMacros: CSD predictors vs OGTT-2h labels (11.1 / 8.6 mmol/L)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_cgmacros_ogtt(save: bool = True) -> pd.DataFrame:
    out = config.CGMACROS_OUT
    fig = config.CGMACROS_FIG
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    bio = load_bio()
    lab = ogtt_label_from_bio(bio)
    lab["a1c_dx"] = lab["a1c"].map(a1c_dx)

    ev_path = out / "cgmacros_phase2_event_metrics.csv"
    if not ev_path.exists():
        raise SystemExit(f"missing {ev_path}; run: python -m cgm_pipeline.cgmacros_csd")
    ev = pd.read_csv(ev_path)
    if "triad_z" not in ev.columns:
        for c, zc in [("tau", "z_tau"), ("ar1", "z_ar1"), ("var_dg", "z_var")]:
            mu, sd = ev[c].mean(), ev[c].std(ddof=0)
            ev[zc] = (ev[c] - mu) / (sd if sd > 1e-12 else 1.0)
        ev["triad_z"] = ev[["z_tau", "z_ar1", "z_var"]].mean(axis=1)

    sub = subject_metrics(ev)
    df = sub.merge(lab, on="subject", how="inner")
    score_cols = ["tau", "ar1", "var_dg", "DCI"]

    y_dm = (df["ogtt_dx"] == "diabetic").values
    y_dys = df["ogtt_dx"].isin(["pre-diabetic", "diabetic"]).values
    y_pre_vs_nd = df["ogtt_dx"].isin(["pre-diabetic", "non-diabetic"])
    df_pre_nd = df.loc[y_pre_vs_nd].copy()
    y_pre = (df_pre_nd["ogtt_dx"] == "pre-diabetic").values

    rows = []
    rows += eval_binary(df, pd.Series(y_dm), "DM vs nonDM (2h≈120min)", score_cols)
    rows += eval_binary(df, pd.Series(y_dys), "Pre+DM vs ND (2h≈120min)", score_cols)
    rows += eval_binary(df_pre_nd, pd.Series(y_pre), "Pre vs ND (2h≈120min)", score_cols)
    y_dm3 = (df["ogtt_dx_g3"] == "diabetic").values
    y_dys3 = df["ogtt_dx_g3"].isin(["pre-diabetic", "diabetic"]).values
    rows += eval_binary(df, pd.Series(y_dm3), "DM vs nonDM (Contour#3)", score_cols)
    rows += eval_binary(df, pd.Series(y_dys3), "Pre+DM vs ND (Contour#3)", score_cols)
    y_dm_a = (df["a1c_dx"] == "diabetic").values
    y_dys_a = df["a1c_dx"].isin(["pre-diabetic", "diabetic"]).values
    rows += eval_binary(df, pd.Series(y_dm_a), "DM vs nonDM (A1c)", score_cols)
    rows += eval_binary(df, pd.Series(y_dys_a), "Pre+DM vs ND (A1c)", score_cols)
    auc_df = pd.DataFrame(rows)

    if save:
        df.to_csv(out / "cgmacros_subject_metrics_ogtt.csv", index=False)
        lab.to_csv(out / "cgmacros_ogtt2h_labels.csv", index=False)
        auc_df.to_csv(out / "cgmacros_ogtt_roc_auc.csv", index=False)
        plot_roc(
            df,
            [("DM vs non-DM", y_dm.astype(int)), ("Pre+DM vs ND", y_dys.astype(int))],
            score_cols,
            fig / "fig_cgmacros_ogtt_roc.png",
        )
        print("=== OGTT 2h ROC ===")
        print(auc_df.to_string(index=False))
    return auc_df


def main() -> None:
    run_cgmacros_ogtt(save=True)


if __name__ == "__main__":
    main()
