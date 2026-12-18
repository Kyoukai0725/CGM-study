"""Phase 5: MBAM-style information-geometry pruning vs SINDy.

Starts from the *same* cubic polynomial library used by Phase 4 SINDy for
    η̈ = Σ_k θ_k φ_k(η, η̇),
fits a dense MLE, then iteratively walks the sloppiest log-FIM eigendirection
to a coordinate boundary (θ_j → 0) and drops that term — a practical MBAM
reduction on the algebraic/derivative manifold (Transtrum–Sethna style).

Compares surviving stiff terms and linearization topology with SINDy.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .phase4_sindy import collect_relaxation_segments, fit_sindy_group


# Library monomials for η̈ (must match SINDy poly degree-3 interaction set conceptually)
FEATURE_NAMES = [
    "1",
    "eta",
    "eta_dot",
    "eta^2",
    "eta eta_dot",
    "eta_dot^2",
    "eta^3",
    "eta^2 eta_dot",
    "eta eta_dot^2",
    "eta_dot^3",
]


def library_features(eta: np.ndarray, eta_dot: np.ndarray) -> np.ndarray:
    e, d = eta, eta_dot
    return np.column_stack(
        [
            np.ones_like(e),
            e,
            d,
            e**2,
            e * d,
            d**2,
            e**3,
            e**2 * d,
            e * d**2,
            d**3,
        ]
    )


def stack_group_design(segments: List[dict]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Φ, y for η̈ regression (η RMS-normalized like Phase 4)."""
    eta_all = np.concatenate([s["eta"] for s in segments])
    scale = float(np.sqrt(np.mean(eta_all**2)) + 1e-8)
    Phis, ys = [], []
    for seg in segments:
        e = seg["eta"] / scale
        d = seg["eta_dot"] / scale
        dd = seg["eta_ddot"] / scale
        Phis.append(library_features(e, d))
        ys.append(dd)
    return np.vstack(Phis), np.concatenate(ys), scale


def fit_dense(Phi: np.ndarray, y: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Least-squares on active columns; inactive → 0."""
    theta = np.zeros(Phi.shape[1])
    idx = np.where(active)[0]
    if len(idx) == 0:
        return theta
    coef, *_ = np.linalg.lstsq(Phi[:, idx], y, rcond=None)
    theta[idx] = coef
    return theta


def log_fim(Phi: np.ndarray, theta: np.ndarray, active: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """FIM in log-parameter space for Gaussian regression y=Φθ.

    FIM_ij = (Φ^T Φ)_ij ;  G_ab = θ_a θ_b FIM_ab  (no sum) for active a,b.
    """
    idx = np.where(active)[0]
    if len(idx) == 0:
        return np.zeros((0, 0)), idx
    F = Phi[:, idx].T @ Phi[:, idx]
    th = np.maximum(np.abs(theta[idx]), eps)
    # log-param metric: ∂y/∂logθ_a = θ_a ∂y/∂θ_a
    G = (th[:, None] * th[None, :]) * F
    # symmetrize numerically
    G = 0.5 * (G + G.T)
    return G, idx


def sloppiest_direction(G: np.ndarray) -> Tuple[np.ndarray, float]:
    """Eigenvector for smallest eigenvalue of log-FIM."""
    if G.size == 0:
        return np.array([]), np.nan
    # Stabilize
    G = G + 1e-12 * np.eye(G.shape[0])
    w, v = np.linalg.eigh(G)
    return v[:, 0], float(w[0])


def _geodesic_hit_boundary(
    theta: np.ndarray,
    idx: np.ndarray,
    v: np.ndarray,
    n_steps: int = 80,
) -> int:
    """Walk φ ← φ ± s v in log-space until a |θ| collapses; return global index to drop."""
    th = np.array(theta[idx], dtype=float)
    # Prefer direction that decreases the largest |θ| components overall
    best_drop, best_score = int(idx[int(np.argmax(np.abs(v)))]), -np.inf
    for sign in (+1.0, -1.0):
        phi = np.log(np.maximum(np.abs(th), 1e-12))
        sgn = np.sign(th)
        sgn[sgn == 0] = 1.0
        for s in range(1, n_steps + 1):
            phi_s = phi + sign * (s / n_steps) * 8.0 * v  # O(1) log travel
            th_s = sgn * np.exp(phi_s)
            # boundary = smallest |θ| relative to median
            rel = np.abs(th_s) / (np.median(np.abs(th_s)) + 1e-12)
            j = int(np.argmin(rel))
            score = -rel[j]  # more collapsed → better
            if score > best_score:
                best_score = score
                best_drop = int(idx[j])
            if rel[j] < 1e-3:
                return int(idx[j])
    return best_drop


def mbam_prune(
    Phi: np.ndarray,
    y: np.ndarray,
    n_keep: int = 4,
    max_steps: int = 20,
) -> dict:
    """Iterative MBAM-like pruning: geodesic in log-FIM → θ→0 boundary."""
    p = Phi.shape[1]
    active = np.ones(p, dtype=bool)
    history = []

    theta = fit_dense(Phi, y, active)
    # Full spectrum at dense MLE (for reporting)
    G0, idx0 = log_fim(Phi, theta, active)
    evals0 = (
        np.linalg.eigvalsh(G0 + 1e-12 * np.eye(G0.shape[0])).tolist() if G0.size else []
    )

    for step in range(max_steps):
        if int(active.sum()) <= n_keep:
            break
        G, idx = log_fim(Phi, theta, active)
        if len(idx) <= n_keep:
            break
        v, lam_min = sloppiest_direction(G)
        drop = _geodesic_hit_boundary(theta, idx, v)
        history.append(
            {
                "step": step,
                "n_active": int(active.sum()),
                "lambda_min": lam_min,
                "dropped": FEATURE_NAMES[drop],
                "evals": np.linalg.eigvalsh(G + 1e-12 * np.eye(G.shape[0])).tolist(),
            }
        )
        active[drop] = False
        theta = fit_dense(Phi, y, active)

    G, idx = log_fim(Phi, theta, active)
    evals = (
        np.linalg.eigvalsh(G + 1e-12 * np.eye(G.shape[0])).tolist() if G.size else []
    )
    yhat = Phi @ theta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    return {
        "theta": theta,
        "active": active,
        "history": history,
        "evals_full": evals0,
        "evals_final": evals,
        "r2": 1.0 - ss_res / ss_tot,
        "terms": {FEATURE_NAMES[i]: float(theta[i]) for i in range(p) if active[i]},
    }


def linearization_fingerprint(terms: dict) -> dict:
    """Topology at (η,η̇)=(0,0): η̈ + γ η̇ + α η + β η³ + … ≈ 0 form."""
    alpha = -terms.get("eta", 0.0)  # η̈ = … + c_eta * eta ⇒ restoring α = -c_eta
    gamma = -terms.get("eta_dot", 0.0)
    beta = -terms.get("eta^3", 0.0)
    # Characteristic polynomial for [η, η̇]:  s^2 - c_edot s - c_eta = 0
    # with η̈ = c_eta η + c_edot η̇
    c_eta = terms.get("eta", 0.0)
    c_edot = terms.get("eta_dot", 0.0)
    # eigenvalues of [[0,1],[c_eta, c_edot]]
    disc = c_edot**2 + 4 * c_eta
    if disc >= 0:
        s1 = 0.5 * (c_edot + np.sqrt(disc))
        s2 = 0.5 * (c_edot - np.sqrt(disc))
        kind = "node" if (s1.real < 0 and s2.real < 0) else (
            "saddle" if s1.real * s2.real < 0 else "unstable_node"
        )
    else:
        re = 0.5 * c_edot
        kind = "spiral_stable" if re < 0 else ("spiral_unstable_Hopf" if re > 0 else "center")
        s1 = complex(re, 0.5 * np.sqrt(-disc))
        s2 = complex(re, -0.5 * np.sqrt(-disc))
    return {
        "alpha_restoring": float(alpha),
        "gamma_damping": float(gamma),
        "beta_landau": float(beta),
        "damping_sign": (
            "dissipative"
            if terms.get("eta_dot", 0.0) < 0
            else ("neg_damping" if terms.get("eta_dot", 0.0) > 0 else "absent")
        ),
        "has_landau_eta3": abs(terms.get("eta^3", 0.0)) > 1e-12,
        "has_linear_eta": abs(terms.get("eta", 0.0)) > 1e-12,
        "eq_type": kind,
        "eig1": s1,
        "eig2": s2,
    }


def sindy_terms_from_fit(fit: dict) -> dict:
    if fit is None:
        return {}
    coef = fit["coefficients"]
    names = fit["feature_names"]
    if coef.ndim != 2 or coef.shape[0] < 2:
        return {}
    return {n: float(c) for n, c in zip(names, coef[1]) if abs(c) > 1e-12}


def project_landau_hopf_normal_form(terms: dict) -> dict:
    """Project a general cubic VF onto Landau–Hopf skeleton {eta, eta_dot, eta^3}.

    Evaluates η̈(θ) on a grid and LS-fits
        η̈ ≈ c0 + c_η η + c_η̇ η̇ + c_η³ η³
    so topology compares normal forms, not raw library support.
    """
    e = np.linspace(-1.5, 1.5, 25)
    d = np.linspace(-1.0, 1.0, 25)
    E, D = np.meshgrid(e, d)
    Phi = library_features(E.ravel(), D.ravel())
    th = np.array([terms.get(nm, 0.0) for nm in FEATURE_NAMES])
    y = Phi @ th
    A = np.column_stack(
        [np.ones_like(E.ravel()), E.ravel(), D.ravel(), E.ravel() ** 3]
    )
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {
        "1": float(coef[0]),
        "eta": float(coef[1]),
        "eta_dot": float(coef[2]),
        "eta^3": float(coef[3]),
    }


def _eq_family(k: str) -> str:
    if "unstable" in k or "Hopf" in k:
        return "unstable"
    if "saddle" in k:
        return "saddle"
    if "stable" in k or k == "node":
        return "stable"
    return k


def topological_equivalence(fp_a: dict, fp_b: dict) -> dict:
    """Match on damping class, Landau presence, and linearized eq-family."""
    damp_match = fp_a["damping_sign"] == fp_b["damping_sign"]
    landau_match = fp_a["has_landau_eta3"] == fp_b["has_landau_eta3"]
    type_match = _eq_family(fp_a["eq_type"]) == _eq_family(fp_b["eq_type"])
    # Jacobian qualitative: same sign pattern of (trace, det) for 2D linearization
    # trace = c_edot, det = -c_eta  for [[0,1],[c_eta,c_edot]]
    def trace_det(fp):
        # recover from fingerprints: η̈ = -α η - γ η̇ + … with α=alpha_restoring, γ=gamma_damping
        # c_eta = -α, c_edot = -γ
        c_eta = -fp["alpha_restoring"]
        c_edot = -fp["gamma_damping"]
        return c_edot, -c_eta

    tr_a, det_a = trace_det(fp_a)
    tr_b, det_b = trace_det(fp_b)
    jac_match = (np.sign(tr_a) == np.sign(tr_b)) and (np.sign(det_a) == np.sign(det_b) or abs(det_a) + abs(det_b) < 1e-14)
    score = int(damp_match) + int(landau_match) + int(type_match) + int(jac_match)
    return {
        "damping_match": damp_match,
        "landau_match": landau_match,
        "eq_family_match": type_match,
        "jacobian_sign_match": jac_match,
        "score_0to4": score,
        "topologically_equivalent": score >= 3,
    }


def _draw_equivalence_cards(ax, results: Dict[str, dict], colors: dict) -> None:
    """Panel C: minimal matrix cards with Match/Diverge badges (no console dump)."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("C  Equivalence summary", loc="left", fontsize=11, pad=8)

    criteria = [
        ("damping_match", "damp"),
        ("landau_match", "Landau"),
        ("eq_family_match", "family"),
        ("jacobian_sign_match", "Jac"),
    ]
    diags = [d for d in config.DIAGNOSIS_ORDER if d in results]
    n = max(len(diags), 1)
    n_match = sum(1 for d in diags if results[d]["equivalence"]["topologically_equivalent"])
    n_div = len(diags) - n_match

    # Aggregate badges (top strip)
    ax.text(0.02, 0.96, "MBAM ↔ SINDy", fontsize=9, color="0.35", va="top", ha="left")
    for x0, label, face, edge in (
        (0.42, f"{n_match}/{n} Match", "#e8f5e9", "#2e7d32"),
        (0.70, f"{n_div}/{n} Diverge", "#ffebee", "#c62828"),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.88),
                0.26,
                0.09,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.2,
                transform=ax.transAxes,
                clip_on=False,
            )
        )
        ax.text(
            x0 + 0.13,
            0.925,
            label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=edge,
            transform=ax.transAxes,
        )

    # One card per diagnosis
    gap = 0.02
    card_h = 0.68
    card_w = (0.96 - gap * (n - 1)) / n
    y0 = 0.12
    for i, diag in enumerate(diags):
        eq = results[diag]["equivalence"]
        score = int(eq["score_0to4"])
        is_match = bool(eq["topologically_equivalent"])
        x0 = 0.02 + i * (card_w + gap)
        accent = colors[diag]
        face = "#f7fbf8" if is_match else "#fbf7f7"
        edge = "#c8d9cc" if is_match else "#e0c8c8"
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                card_w,
                card_h,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.0,
                transform=ax.transAxes,
                clip_on=False,
            )
        )
        # left color rail
        ax.add_patch(
            Rectangle(
                (x0, y0),
                0.012,
                card_h,
                facecolor=accent,
                edgecolor="none",
                transform=ax.transAxes,
                clip_on=False,
            )
        )
        ax.text(
            x0 + 0.04,
            y0 + card_h - 0.08,
            config.DIAGNOSIS_LABELS[diag],
            fontsize=9,
            fontweight="bold",
            color="0.15",
            va="top",
            ha="left",
            transform=ax.transAxes,
        )
        badge_face = "#2e7d32" if is_match else "#c62828"
        badge_txt = f"{score}/4 Match" if is_match else f"{score}/4 Diverge"
        bx = x0 + 0.04
        by = y0 + card_h - 0.26
        bw = card_w - 0.08
        ax.add_patch(
            FancyBboxPatch(
                (bx, by),
                bw,
                0.11,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor=badge_face,
                edgecolor="none",
                transform=ax.transAxes,
                clip_on=False,
            )
        )
        ax.text(
            bx + bw / 2,
            by + 0.055,
            badge_txt,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
            transform=ax.transAxes,
        )
        # criterion chips
        chip_y = y0 + 0.08
        chip_h = 0.22
        chip_gap = 0.012
        chip_w = (bw - chip_gap * 3) / 4
        for j, (key, short) in enumerate(criteria):
            ok = bool(eq[key])
            cx = bx + j * (chip_w + chip_gap)
            ax.add_patch(
                FancyBboxPatch(
                    (cx, chip_y),
                    chip_w,
                    chip_h,
                    boxstyle="round,pad=0.004,rounding_size=0.01",
                    facecolor="#e8f5e9" if ok else "#ffebee",
                    edgecolor="#a5d6a7" if ok else "#ef9a9a",
                    linewidth=0.8,
                    transform=ax.transAxes,
                    clip_on=False,
                )
            )
            ax.text(
                cx + chip_w / 2,
                chip_y + chip_h * 0.62,
                "✓" if ok else "✗",
                ha="center",
                va="center",
                fontsize=9,
                color="#2e7d32" if ok else "#c62828",
                transform=ax.transAxes,
            )
            ax.text(
                cx + chip_w / 2,
                chip_y + chip_h * 0.22,
                short,
                ha="center",
                va="center",
                fontsize=6.5,
                color="0.35",
                transform=ax.transAxes,
            )


def plot_mbam_vs_sindy(
    results: Dict[str, dict],
    out_path: Path,
) -> None:
    from matplotlib.patches import Patch

    colors = {"non-diabetic": "#1b9e77", "pre-diabetic": "#d95f02", "diabetic": "#7570b3"}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2))
    ax_spec, ax_terms, ax_top, ax_phase = axes.ravel()

    # A: full (pre-prune) log-FIM spectra — sloppiness hierarchy
    for diag in config.DIAGNOSIS_ORDER:
        r = results.get(diag)
        if not r:
            continue
        ev = np.array(r["mbam"].get("evals_full") or r["mbam"]["evals_final"], dtype=float)
        if len(ev) == 0:
            continue
        ev = np.sort(ev)[::-1]
        ax_spec.semilogy(
            np.arange(1, len(ev) + 1),
            np.maximum(np.abs(ev), 1e-18),
            "o-",
            color=colors[diag],
            label=config.DIAGNOSIS_LABELS[diag],
        )
    ax_spec.set_xlabel("eigenvalue rank (stiff → sloppy)")
    ax_spec.set_ylabel(r"|log-FIM eigenvalue|")
    ax_spec.set_title("A  Dense-model log-FIM spectrum (sloppy hierarchy)")
    ax_spec.legend(frameon=False, fontsize=8)

    # B: term presence — color = group; solid = MBAM, hatch = SINDy
    key_terms = ["eta", "eta_dot", "eta^3", "eta^2", "eta eta_dot", "eta_dot^2"]
    x = np.arange(len(key_terms))
    width = 0.12
    offset = 0
    present_diags = []
    for diag in config.DIAGNOSIS_ORDER:
        r = results.get(diag)
        if not r:
            continue
        present_diags.append(diag)
        mb = [float(abs(r["mbam"]["terms"].get(t, 0.0)) > 1e-12) for t in key_terms]
        sy = [float(abs(r["sindy_terms"].get(t, 0.0)) > 1e-12) for t in key_terms]
        ax_terms.bar(
            x + offset,
            mb,
            width,
            color=colors[diag],
            edgecolor=colors[diag],
            linewidth=0.8,
            alpha=0.92,
        )
        ax_terms.bar(
            x + offset + width,
            sy,
            width,
            facecolor="white",
            edgecolor=colors[diag],
            linewidth=0.9,
            hatch="///",
        )
        offset += 2 * width + 0.04
    ax_terms.set_xticks(x + width)
    ax_terms.set_xticklabels(key_terms, rotation=30, ha="right", fontsize=8)
    ax_terms.set_ylim(0, 1.35)
    ax_terms.set_ylabel("term present (1/0)")
    ax_terms.set_title("B  Surviving terms: MBAM vs SINDy")
    # Simplified legend: color = group; fill style = method
    group_handles = [
        Patch(facecolor=colors[d], edgecolor=colors[d], label=config.DIAGNOSIS_LABELS[d])
        for d in present_diags
    ]
    method_handles = [
        Patch(facecolor="0.55", edgecolor="0.35", label="MBAM (solid)"),
        Patch(facecolor="white", edgecolor="0.35", hatch="///", label="SINDy (hatch)"),
    ]
    leg1 = ax_terms.legend(
        handles=group_handles,
        frameon=False,
        fontsize=8,
        loc="upper left",
        title="Group",
        title_fontsize=8,
    )
    ax_terms.add_artist(leg1)
    ax_terms.legend(
        handles=method_handles,
        frameon=False,
        fontsize=8,
        loc="upper right",
        title="Method",
        title_fontsize=8,
    )

    # C: badge cards (not console text)
    _draw_equivalence_cards(ax_top, results, colors)

    # D: phase arrows from MBAM reduced field (non-diabetic vs diabetic)
    def _field(terms, xlim, vlim, n=18):
        xs = np.linspace(xlim[0], xlim[1], n)
        vs = np.linspace(vlim[0], vlim[1], n)
        X, V = np.meshgrid(xs, vs)
        # η̈ from library
        Phi = library_features(X.ravel(), V.ravel())
        th = np.array([terms.get(nm, 0.0) for nm in FEATURE_NAMES])
        A = (Phi @ th).reshape(X.shape)
        return X, V, V, A  # η̇ = v, η̈ = A

    plotted = False
    for diag, xlim, vlim in (
        ("non-diabetic", (-2, 2), (-1.5, 1.5)),
        ("diabetic", (-2, 2), (-1.5, 1.5)),
    ):
        r = results.get(diag)
        if not r or not r["mbam"]["terms"]:
            continue
        X, V, U, W = _field(r["mbam"]["terms"], xlim, vlim)
        ax_phase.streamplot(
            X, V, U, W, color=colors[diag], density=0.85, linewidth=0.8, arrowsize=0.7
        )
        plotted = True
    if plotted:
        ax_phase.axhline(0, color="0.7", lw=0.6)
        ax_phase.axvline(0, color="0.7", lw=0.6)
        ax_phase.set_xlabel(r"$\eta$")
        ax_phase.set_ylabel(r"$\dot{\eta}$")
        ax_phase.set_title("D  MBAM reduced phase flow (ND + DM)")
    else:
        ax_phase.text(0.5, 0.5, "no field", ha="center", va="center")

    fig.suptitle(
        "Figure 3  Real-data SINDy vs MBAM (dual-atlas)",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_phase5(save: bool = True) -> Dict[str, dict]:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(config.OUT_DIR / "cf_impulse_events.csv")
    metrics = pd.read_csv(config.OUT_DIR / "phase2_event_metrics.csv")
    by_diag = collect_relaxation_segments(events, metrics)

    results: Dict[str, dict] = {}
    rows = []
    for diag, segs in by_diag.items():
        if len(segs) < 2:
            continue
        Phi, y, scale = stack_group_design(segs)
        mbam = mbam_prune(Phi, y, n_keep=4)
        sindy = fit_sindy_group(segs, threshold=float(config.SINDY_THRESHOLD))
        s_terms = sindy_terms_from_fit(sindy)
        # Normal-form projection → fair topological compare
        nf_m = project_landau_hopf_normal_form(mbam["terms"])
        nf_s = project_landau_hopf_normal_form(s_terms)
        fp_m = linearization_fingerprint(nf_m)
        fp_s = linearization_fingerprint(nf_s)
        eq = topological_equivalence(fp_m, fp_s)
        results[diag] = {
            "mbam": mbam,
            "sindy_terms": s_terms,
            "nf_mbam": nf_m,
            "nf_sindy": nf_s,
            "fp_mbam": fp_m,
            "fp_sindy": fp_s,
            "equivalence": eq,
            "scale_eta": scale,
            "n_segments": len(segs),
        }
        rows.append(
            {
                "diagnosis": diag,
                "n_segments": len(segs),
                "mbam_r2": mbam["r2"],
                "mbam_terms": "; ".join(f"{k}={v:.4g}" for k, v in mbam["terms"].items()),
                "sindy_terms": "; ".join(f"{k}={v:.4g}" for k, v in s_terms.items()),
                "nf_mbam": "; ".join(f"{k}={v:.4g}" for k, v in nf_m.items()),
                "nf_sindy": "; ".join(f"{k}={v:.4g}" for k, v in nf_s.items()),
                "mbam_damping": fp_m["damping_sign"],
                "sindy_damping": fp_s["damping_sign"],
                "mbam_landau": fp_m["has_landau_eta3"],
                "sindy_landau": fp_s["has_landau_eta3"],
                "mbam_eq_type": fp_m["eq_type"],
                "sindy_eq_type": fp_s["eq_type"],
                "topo_score": eq["score_0to4"],
                "topo_equivalent": eq["topologically_equivalent"],
                "jac_sign_match": eq["jacobian_sign_match"],
                "dropped_order": " -> ".join(h["dropped"] for h in mbam["history"]),
            }
        )

    if save:
        pd.DataFrame(rows).to_csv(config.OUT_DIR / "phase5_mbam_vs_sindy.csv", index=False)
        hist_rows = []
        for diag, r in results.items():
            for h in r["mbam"]["history"]:
                hist_rows.append({"diagnosis": diag, **{k: v for k, v in h.items() if k != "evals"}})
        pd.DataFrame(hist_rows).to_csv(config.OUT_DIR / "phase5_mbam_prune_history.csv", index=False)
        plot_mbam_vs_sindy(results, config.FIG_DIR / "fig4_mbam_vs_sindy.png")
        n_eq = sum(1 for r in results.values() if r["equivalence"]["topologically_equivalent"])
        print(
            f"[Phase5] groups={len(results)} topologically_equivalent={n_eq}/{len(results)} "
            f"-> {config.FIG_DIR / 'fig4_mbam_vs_sindy.png'}"
        )
        for diag, r in results.items():
            print(
                f"  {diag}: score={r['equivalence']['score_0to4']}/4 "
                f"MBAM{{{', '.join(r['mbam']['terms'])}}} "
                f"SINDy_damp={r['fp_sindy']['damping_sign']} "
                f"Landau_s={r['fp_sindy']['has_landau_eta3']}"
            )
    return results


if __name__ == "__main__":
    run_phase5(save=True)
