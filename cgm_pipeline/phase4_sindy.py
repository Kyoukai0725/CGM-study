"""Phase 4: SINDy on autonomous relaxation segment [t_peak, 240] (u≡0)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from . import config
from .phase3_potential import _savgol_smooth_deriv

try:
    import pysindy as ps
except ImportError:  # pragma: no cover
    ps = None


def _smooth_derivatives(t: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Savitzky–Golay smoothed η, η̇, η̈ on relaxation window."""
    eta_s, eta_d, w, p = _savgol_smooth_deriv(t, eta)
    if w < 5:
        dt = float(np.median(np.diff(t))) if len(t) > 1 else float(config.SAMPLE_DT_MIN)
        eta_dd = np.gradient(eta_d, dt)
        return eta_s, eta_d, eta_dd
    dt = float(np.median(np.diff(t))) if len(t) > 1 else float(config.SAMPLE_DT_MIN)
    # 2nd derivative with same SG window
    eta_dd = savgol_filter(
        eta, window_length=w, polyorder=p, deriv=2, delta=dt, mode="interp"
    )
    return eta_s, eta_d, eta_dd


def collect_relaxation_segments(
    events: pd.DataFrame,
    metrics: pd.DataFrame,
) -> Dict[str, List[dict]]:
    """Group autonomous segments by diagnosis."""
    peak_map = metrics.set_index("event_id")["t_peak"].to_dict()
    by_diag: Dict[str, List[dict]] = {d: [] for d in config.DIAGNOSIS_ORDER}

    for event_id, g in events.groupby("event_id", sort=False):
        if event_id not in peak_map:
            continue
        t_peak = float(peak_map[event_id])
        seg = g[(g["t_min"] >= t_peak) & (g["t_min"] <= config.POST_MEAL_MIN)].sort_values("t_min")
        if len(seg) < 10:
            continue
        diag = seg["diagnosis"].iloc[0]
        if diag not in by_diag:
            continue
        t = seg["t_min"].values.astype(float)
        # Order parameter: deviation from end-window plateau (approx ΔG_∞)
        eta = seg["delta_G"].values.astype(float)
        eta = eta - np.median(eta[-5:])
        try:
            eta_s, eta_d, eta_dd = _smooth_derivatives(t, eta)
        except Exception:
            continue
        by_diag[diag].append(
            {
                "event_id": event_id,
                "t": t,
                "eta": eta_s,
                "eta_dot": eta_d,
                "eta_ddot": eta_dd,
            }
        )
    return by_diag


def fit_sindy_group(segments: List[dict], threshold: float = 0.05) -> Optional[dict]:
    """Identify η̈ = f(η, η̇) with polynomial library (degree ≤ 3).

    η is RMS-normalized within the diagnosis group so library columns are O(1).
    Derivatives remain w.r.t. time in minutes: η_s=η/S, η̇_s=η̇/S, η̈_s=η̈/S.
    """
    if ps is None or len(segments) < 2:
        return None

    eta_all = np.concatenate([s["eta"] for s in segments])
    scale_eta = float(np.sqrt(np.mean(eta_all**2)) + 1e-8)

    X_list = []
    Xdot_list = []
    for seg in segments:
        eta_s = seg["eta"] / scale_eta
        ed_s = seg["eta_dot"] / scale_eta
        edd_s = seg["eta_ddot"] / scale_eta
        X = np.column_stack([eta_s, ed_s])
        Xdot = np.column_stack([ed_s, edd_s])
        X_list.append(X)
        Xdot_list.append(Xdot)

    library = ps.PolynomialLibrary(degree=3, include_interaction=True, include_bias=True)
    optimizer = ps.STLSQ(
        threshold=threshold,
        alpha=1e-3,
        max_iter=200,
        normalize_columns=True,
    )
    model = ps.SINDy(feature_library=library, optimizer=optimizer)
    dt = float(config.SAMPLE_DT_MIN)
    feature_names = ["eta", "eta_dot"]
    try:
        model.fit(X_list, t=dt, x_dot=Xdot_list, feature_names=feature_names)
    except Exception:
        try:
            model.fit(
                np.vstack(X_list),
                t=dt,
                x_dot=np.vstack(Xdot_list),
                feature_names=feature_names,
            )
        except Exception:
            return None

    return {
        "model": model,
        "equations": model.equations(),
        "coefficients": model.coefficients(),
        "feature_names": model.get_feature_names(),
        "n_segments": len(segments),
        "scale_eta": scale_eta,
    }


def _highlight_terms(feature_names: List[str], coef_row: np.ndarray) -> str:
    """Build a readable second-state equation string with key terms marked."""
    parts = []
    for name, c in zip(feature_names, coef_row):
        if abs(c) < 1e-8:
            continue
        tag = ""
        if name in ("eta^3", "eta**3", "eta^3"):
            tag = " [Landau η³]"
        elif "eta^3" in name.replace(" ", ""):
            tag = " [Landau η³]"
        elif name in ("eta_dot", "x1"):
            tag = " [damping]"
        parts.append(f"{c:+.4g}*{name}{tag}")
    return " ".join(parts) if parts else "0"


def _wrap_eq(s: str, width: int = 96) -> str:
    """Hard-wrap a long equation string for vertical panel readability."""
    if len(s) <= width:
        return s
    parts, buf = [], []
    n = 0
    for tok in s.split(" "):
        add = (1 if buf else 0) + len(tok)
        if n + add > width and buf:
            parts.append(" ".join(buf))
            buf = [tok]
            n = len(tok)
        else:
            buf.append(tok)
            n += add
    if buf:
        parts.append(" ".join(buf))
    return "\n    ".join(parts)


def plot_fig3(
    by_diag: Dict[str, List[dict]],
    fits: Dict[str, dict],
    out_path: Path,
) -> None:
    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02", "diabetic": "#7570b3"}
    # Vertical stack: equations on top, phase portrait below
    fig, (ax_eq, ax_ph) = plt.subplots(
        2,
        1,
        figsize=(10, 10),
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )

    ax_eq.axis("off")
    lines = [
        "SINDy autonomous relaxation  η̈ = f(η, η̇)",
        f"u ≡ 0 on [t_peak, end]; unified threshold={config.SINDY_THRESHOLD:g}",
        "",
    ]
    for diag in config.DIAGNOSIS_ORDER:
        if diag not in fits or fits[diag] is None:
            continue
        f = fits[diag]
        coef = f["coefficients"]
        if coef.ndim == 2 and coef.shape[0] >= 2:
            eq2 = _highlight_terms(f["feature_names"], coef[1])
        else:
            eq2 = str(f["equations"])
        damp = f.get("coef_eta_dot", np.nan)
        landau = f.get("coef_eta3", np.nan)
        note = []
        if np.isfinite(damp):
            note.append(
                f"γ̃=coef(η̇)={damp:+.3g}"
                + ("  NEG.DAMP/Hopf?" if damp > 0 else "  dissipative")
            )
        if np.isfinite(landau) and abs(landau) > 1e-12:
            note.append(f"Landau η³={landau:+.3g}")
        lines.append(f"{config.DIAGNOSIS_LABELS.get(diag, diag)} (n_seg={f['n_segments']}):")
        lines.append(f"  η̈ = {_wrap_eq(eq2)}")
        if note:
            lines.append(f"  {' | '.join(note)}")
        lines.append("")

    ax_eq.text(
        0.02,
        0.98,
        "\n".join(lines).rstrip(),
        va="top",
        ha="left",
        family="monospace",
        fontsize=9,
        transform=ax_eq.transAxes,
        wrap=False,
    )
    ax_eq.set_title("A  Identified reduced ODEs (fixed threshold)", loc="left", fontsize=12)

    for diag in config.DIAGNOSIS_ORDER:
        segs = by_diag.get(diag, [])
        if not segs:
            continue
        for seg in segs[:8]:
            ax_ph.plot(
                seg["eta"],
                seg["eta_dot"],
                color=colors.get(diag, "k"),
                alpha=0.35,
                lw=1,
            )
        ax_ph.plot(
            [],
            [],
            color=colors.get(diag, "k"),
            lw=2,
            label=config.DIAGNOSIS_LABELS.get(diag, diag),
        )

    ax_ph.axhline(0, color="0.6", lw=0.7)
    ax_ph.axvline(0, color="0.6", lw=0.7)
    ax_ph.set_xlabel(r"$\eta$ (centered $\Delta G$)")
    ax_ph.set_ylabel(r"$\dot{\eta}$")
    ax_ph.set_title("B  Phase portrait (data, relaxation)", loc="left", fontsize=12)
    ax_ph.legend(frameon=False, fontsize=9, loc="best")
    ax_ph.set_aspect("auto")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_phase4(
    events: Optional[pd.DataFrame] = None,
    metrics: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Dict[str, dict]:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    if events is None:
        events = pd.read_csv(config.OUT_DIR / "cf_impulse_events.csv")
    if metrics is None:
        metrics = pd.read_csv(config.OUT_DIR / "phase2_event_metrics.csv")

    by_diag = collect_relaxation_segments(events, metrics)
    fits: Dict[str, dict] = {}
    rows = []
    # Fixed threshold for all groups — avoid apples-to-oranges sparsity
    thr = float(config.SINDY_THRESHOLD)
    for diag, segs in by_diag.items():
        best = fit_sindy_group(segs, threshold=thr)
        if best is None:
            fits[diag] = None
            continue
        coef = best["coefficients"]
        names = best["feature_names"]
        nnz = int(np.count_nonzero(np.abs(coef[1]) > 1e-10)) if coef.ndim == 2 else 0
        best["threshold"] = thr
        best["nnz_eta_ddot"] = nnz

        # Bifurcation fingerprints from η̈ equation
        coef_map = {n: float(c) for n, c in zip(names, coef[1])} if coef.ndim == 2 else {}
        damp = coef_map.get("eta_dot", np.nan)
        landau = coef_map.get("eta^3", coef_map.get("eta**3", np.nan))
        linear = coef_map.get("eta", np.nan)
        best["coef_eta_dot"] = damp
        best["coef_eta3"] = landau
        best["coef_eta"] = linear
        fits[diag] = best
        rows.append(
            {
                "diagnosis": diag,
                "n_segments": best["n_segments"],
                "threshold": thr,
                "scale_eta": best.get("scale_eta", np.nan),
                "nnz_eta_ddot": nnz,
                "coef_eta": linear,
                "coef_eta_dot_damping": damp,
                "coef_eta3_landau": landau,
                "damping_sign": (
                    "negative_dissipative"
                    if np.isfinite(damp) and damp < 0
                    else ("positive_negative_damping" if np.isfinite(damp) and damp > 0 else "absent")
                ),
                "equation_eta_dot": best["equations"][0] if best["equations"] else "",
                "equation_eta_ddot": best["equations"][1] if len(best["equations"]) > 1 else "",
                "eta_ddot_terms": _highlight_terms(names, coef[1]) if coef.ndim == 2 else "",
            }
        )

    if save:
        pd.DataFrame(rows).to_csv(config.OUT_DIR / "phase4_sindy_equations.csv", index=False)
        plot_fig3(by_diag, {k: v for k, v in fits.items() if v is not None}, config.FIG_DIR / "fig3_sindy.png")
        print(f"[Phase4] groups_fit={len(rows)} -> {config.FIG_DIR / 'fig3_sindy.png'}")
    return fits
