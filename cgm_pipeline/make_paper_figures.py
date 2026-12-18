"""Assemble the four narrative paper figures (cgm_workflow.md Fig1–4 layout).

Figure 1  Clinical CSD triad (τ, AR1, Var)
Figure 2  Phase-space geometry + SINDy Hopf damping fingerprint
Figure 3  Real-data SINDy vs MBAM divergence (dual-atlas conjecture)
Figure 4  Duffing Ground-Truth benchmark (mechanism verdict)

Outputs (overwrite canonical names in figures/):
  fig1_csd_triad.png
  fig2_phase_hopf.png
  fig3_sindy_mbam_atlas.png
  fig4_duffing_benchmark.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .csd_triad import TRIAD_COLS, analyze_triad, plot_triad
from .phase4_sindy import collect_relaxation_segments, fit_sindy_group
from .phase5_mbam import run_phase5
from .sim_duffing_sindy_mbam import run_simulation


def _fig1():
    df, arms, summary = analyze_triad()
    out = config.FIG_DIR / "fig1_csd_triad.png"
    plot_triad(df, arms, summary, out)
    # also keep legacy alias
    import shutil

    shutil.copy(out, config.FIG_DIR / "fig_csd_triad.png")
    print(f"[Fig1] {out}")


def _fig2():
    """Phase portraits by diagnosis + SINDy damping / Landau bars."""
    events = pd.read_csv(config.OUT_DIR / "cf_impulse_events.csv")
    metrics = pd.read_csv(config.OUT_DIR / "phase2_event_metrics.csv")
    by = collect_relaxation_segments(events, metrics)
    eq = pd.read_csv(config.OUT_DIR / "phase4_sindy_equations.csv").set_index("diagnosis")

    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02", "diabetic": "#7570b3"}
    fig = plt.figure(figsize=(11, 8.0))
    # A–C on top; D–E on bottom (panel F removed)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 0.9], hspace=0.35, wspace=0.55)

    # Top: three phase portraits
    for i, diag in enumerate(config.DIAGNOSIS_ORDER):
        ax = fig.add_subplot(gs[0, 2 * i : 2 * i + 2])
        segs = by.get(diag, [])
        for seg in segs[:10]:
            ax.plot(seg["eta"], seg["eta_dot"], color=colors[diag], alpha=0.35, lw=1)
        # Origin crosshair: same light-gray dashed style for η̇=0 and η=0
        ax.axhline(0, color="0.7", lw=1.0, ls="--", zorder=0)
        ax.axvline(0, color="0.7", lw=1.0, ls="--", zorder=0)
        ax.set_xlabel(r"$\eta$")
        ax.set_ylabel(r"$\dot{\eta}$")
        title = config.DIAGNOSIS_LABELS[diag]
        if diag in eq.index:
            g = float(eq.loc[diag, "coef_eta_dot_damping"])
            tag = "neg. damp / Hopf?" if g > 0 else "dissipative"
            title += f"\n$\\tilde\\gamma$={g:+.3g} ({tag})"
        ax.set_title(["A", "B", "C"][i] + f"  {title}", fontsize=10)
        ax.set_xlim(-80, 120)
        ax.set_ylim(-8, 6)

    # Bottom: damping + Landau bars (centered under A–C)
    ax_d = fig.add_subplot(gs[1, 1:3])
    diags = [d for d in config.DIAGNOSIS_ORDER if d in eq.index]
    vals = [float(eq.loc[d, "coef_eta_dot_damping"]) for d in diags]
    ax_d.bar(
        range(len(diags)),
        vals,
        color=[colors[d] for d in diags],
        width=0.6,
    )
    ax_d.axhline(0, color="0.4", lw=1)
    ax_d.set_xticks(range(len(diags)))
    ax_d.set_xticklabels([config.DIAGNOSIS_LABELS[d] for d in diags], rotation=15)
    ax_d.set_ylabel(r"SINDy coef($\dot\eta$) $\tilde\gamma$")
    ax_d.set_title(r"D  Damping sign: $\tilde\gamma<0$ diss. → $>0$ Hopf")

    ax_l = fig.add_subplot(gs[1, 3:5])
    vals3 = [float(eq.loc[d, "coef_eta3_landau"]) for d in diags]
    ax_l.bar(range(len(diags)), vals3, color=[colors[d] for d in diags], width=0.6)
    ax_l.set_xticks(range(len(diags)))
    ax_l.set_xticklabels([config.DIAGNOSIS_LABELS[d] for d in diags], rotation=15)
    ax_l.set_ylabel(r"SINDy coef($\eta^3$)")
    ax_l.set_title(r"E  Landau $\eta^3$ emergence")

    fig.suptitle(
        "Figure 2  Phase-space geometry and SINDy bifurcation fingerprints",
        fontsize=13,
        y=0.98,
    )
    out = config.FIG_DIR / "fig2_phase_hopf.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig2] {out}")


def _fig3():
    """Reuse Phase5 plot but save under narrative name."""
    # Prefer regenerating for consistency
    run_phase5(save=True)
    src = config.FIG_DIR / "fig4_mbam_vs_sindy.png"
    dst = config.FIG_DIR / "fig3_sindy_mbam_atlas.png"
    import shutil

    shutil.copy(src, dst)
    # Annotate title overlay by rewriting lightly via reload is heavy; copy is enough
    print(f"[Fig3] {dst} (from clinical MBAM vs SINDy)")


def _fig4():
    """Duffing benchmark → narrative fig4 name."""
    # Skip re-running long geodesic if verdict already exists; still ensure figure
    verdict_path = config.OUT_DIR / "sim_duffing_verdict.csv"
    fig_src = config.FIG_DIR / "fig_sim_duffing_sindy_mbam.png"
    if not verdict_path.exists() or not fig_src.exists():
        run_simulation(save=True)
    import shutil

    dst = config.FIG_DIR / "fig4_duffing_benchmark.png"
    shutil.copy(fig_src, dst)
    print(f"[Fig4] {dst}")


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Assemble paper figures Fig1–4 ===")
    _fig1()
    _fig2()
    _fig3()
    _fig4()
    print("\nCanonical layout:")
    for name, desc in [
        ("fig1_csd_triad.png", "Clinical CSD triad"),
        ("fig2_phase_hopf.png", "Phase space + Hopf/Landau"),
        ("fig3_sindy_mbam_atlas.png", "Real-data dual atlas"),
        ("fig4_duffing_benchmark.png", "GT mechanism verdict"),
    ]:
        p = config.FIG_DIR / name
        print(f"  {name}: {'OK' if p.exists() else 'MISSING'}  — {desc}")


if __name__ == "__main__":
    main()
