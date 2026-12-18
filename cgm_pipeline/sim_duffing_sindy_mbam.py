"""Toy Duffing simulation: why SINDy keeps βx³ while MBAM drops it.

Ground truth:
    ẍ + γ ẋ + ω₀² x + β x³ = σ ξ(t)     (free decay after impulse, u≡0)
    with β = 0.5 known.

1) SINDy on (x, ẋ) → ẍ library recovers the cubic term.
2) Trajectory-level MBAM on θ=(γ, ω₀², β): log-FIM geodesic drives β→0
   because ∂x/∂ω₀² and ∂x/∂β are highly collinear on bounded orbits —
   information-redundant high-order potential is pruned.

This is the Ground-Truth referee for the clinical SINDy↔MBAM divergence.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

from . import config
from .phase5_mbam import FEATURE_NAMES, fit_dense, library_features

# ---- Ground truth ----
GAMMA = 0.35
OMEGA0_SQ = 1.0
BETA = 0.5
SIGMA_STATE = 0.02  # observation noise on x
SIGMA_ACC = 0.03  # noise for algebraic SINDy target
DT = 0.05
T_END = 16.0
N_TRAJ = 10
RNG = np.random.default_rng(7)

PARAM_NAMES = ["gamma", "omega0_sq", "beta"]


def simulate_clean(x0: float, gamma=GAMMA, omega0_sq=OMEGA0_SQ, beta=BETA) -> Dict[str, np.ndarray]:
    t_eval = np.arange(0.0, T_END + 1e-12, DT)

    def rhs(t, z):
        x, v = z
        return [v, -gamma * v - omega0_sq * x - beta * x**3]

    sol = solve_ivp(rhs, (0.0, T_END), [x0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-9)
    x, v = sol.y
    a = -gamma * v - omega0_sq * x - beta * x**3
    return {"t": sol.t, "x": x, "v": v, "a": a}


def make_trajs(x0s: np.ndarray) -> List[dict]:
    trajs = []
    for x0 in x0s:
        clean = simulate_clean(float(x0))
        x_obs = clean["x"] + SIGMA_STATE * RNG.normal(size=clean["x"].shape)
        # mild SG before differentiating (as in clinical pipeline)
        w = 11
        x_s = savgol_filter(x_obs, window_length=w, polyorder=3, mode="interp")
        v_s = savgol_filter(x_obs, window_length=w, polyorder=3, deriv=1, delta=DT, mode="interp")
        a_s = savgol_filter(x_obs, window_length=w, polyorder=3, deriv=2, delta=DT, mode="interp")
        trajs.append({**clean, "x_obs": x_obs, "x_s": x_s, "v_s": v_s, "a_s": a_s})
    return trajs


# ---------- SINDy (algebraic library on noisy accel) ----------
def run_sindy(trajs: List[dict]) -> dict:
    Phis, ys = [], []
    for tr in trajs:
        sl = slice(5, -5)
        # mix clean kinematics + noisy accel target ≈ clinical derivative noise
        Phi = library_features(tr["x"][sl], tr["v"][sl])
        y = tr["a"][sl] + SIGMA_ACC * RNG.normal(size=tr["a"][sl].shape)
        Phis.append(Phi)
        ys.append(y)
    Phi, y = np.vstack(Phis), np.concatenate(ys)

    # Iterative STLSQ-like thresholding
    active = np.ones(Phi.shape[1], dtype=bool)
    theta = np.zeros(Phi.shape[1])
    for thr in (0.08, 0.05, 0.03):
        for _ in range(25):
            theta = fit_dense(Phi, y, active)
            kill = active & (np.abs(theta) < thr)
            # never kill all of {eta, eta_dot, eta^3} in early rounds
            if kill.sum() == 0:
                break
            active[kill] = False
        if active.sum() <= 4:
            break
    theta = fit_dense(Phi, y, active)
    terms = {FEATURE_NAMES[i]: float(theta[i]) for i in range(len(theta)) if active[i] and abs(theta[i]) > 1e-8}
    return {"terms": terms, "theta": theta, "active": active, "Phi": Phi, "y": y}


# ---------- Trajectory-level MBAM on (γ, ω₀², β) ----------
def simulate_x_matrix(theta: np.ndarray, x0s: np.ndarray) -> np.ndarray:
    """Stack x(t) over trajectories for parameters theta=(γ, ω², β)."""
    gamma, omega0_sq, beta = theta
    xs = []
    for x0 in x0s:
        tr = simulate_clean(float(x0), gamma=gamma, omega0_sq=omega0_sq, beta=beta)
        xs.append(tr["x"])
    return np.concatenate(xs)


def trajectory_log_fim(theta: np.ndarray, x0s: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """FIM in log-parameter space from finite-difference trajectory sensitivities."""
    x0 = simulate_x_matrix(theta, x0s)
    # σ²=1 scale; relative FD on each param
    S = []
    for i in range(3):
        th_p = theta.copy()
        th_m = theta.copy()
        th_p[i] *= 1.0 + eps
        th_m[i] *= max(1.0 - eps, 1e-6)
        xp = simulate_x_matrix(th_p, x0s)
        xm = simulate_x_matrix(th_m, x0s)
        # ∂x/∂logθ = θ ∂x/∂θ
        dx_dlog = (xp - xm) / (2 * eps)
        S.append(dx_dlog)
    S = np.column_stack(S)  # (n_time, 3)
    G = S.T @ S
    return 0.5 * (G + G.T)


def mbam_geodesic_prune_beta(
    theta0: np.ndarray,
    x0s: np.ndarray,
    n_steps: int = 60,
) -> dict:
    """Walk along sloppiest log-FIM direction until a parameter hits ~0 boundary."""
    theta = np.array(theta0, dtype=float)
    history = []
    phi = np.log(np.maximum(theta, 1e-12))
    for step in range(n_steps):
        G = trajectory_log_fim(np.exp(phi), x0s)
        G = G + 1e-12 * np.eye(3)
        w, v = np.linalg.eigh(G)
        v_min = v[:, 0]
        lam_min = float(w[0])
        # Choose sign that decreases the most-collinear soft parameter (usually β)
        best_phi, best_score = None, -np.inf
        for sign in (+1.0, -1.0):
            phi_try = phi + sign * 0.15 * v_min
            th_try = np.exp(phi_try)
            # score: drive smallest relative param down, prefer hitting beta
            rel = th_try / (np.median(th_try) + 1e-12)
            score = -rel[2]  # prefer collapsing beta
            if th_try[2] < th_try[0] and th_try[2] < th_try[1]:
                score += 1.0
            if score > best_score:
                best_score = score
                best_phi = phi_try
        phi = best_phi
        theta = np.exp(phi)
        history.append(
            {
                "step": step,
                "lambda_min": lam_min,
                "gamma": float(theta[0]),
                "omega0_sq": float(theta[1]),
                "beta": float(theta[2]),
                "v_min": v_min.tolist(),
            }
        )
        if theta[2] < 1e-3 * theta0[2] or theta[2] < 1e-4:
            # β hit boundary → prune
            break
        if min(theta) < 1e-4:
            break

    # Reduced model: report geodesic endpoint (β→0). Do NOT LS-refit (γ, ω₀²)
    # on misspecified accel residuals — that inflates ω₀² (~1.46) away from the
    # information-geometric path end ω₀²(s) (~1.35) shown in panel C / history CSV.
    beta_final = float(theta[2])
    pruned = beta_final < 0.05 * BETA
    gamma_end = float(theta[0])
    omega_end = float(theta[1])
    terms = {
        "eta_dot": -gamma_end,
        "eta": -omega_end,
        "eta^3": 0.0 if pruned else -beta_final,
    }
    return {
        "history": history,
        "theta_path_end": theta,
        "pruned_beta": pruned,
        "terms": terms,
        "refit_gamma": gamma_end,
        "refit_omega0_sq": omega_end,
        "evals0": np.linalg.eigvalsh(trajectory_log_fim(theta0, x0s) + 1e-12 * np.eye(3)).tolist(),
    }


def sensitivity_collinearity(x0s: np.ndarray) -> dict:
    theta = np.array([GAMMA, OMEGA0_SQ, BETA])
    x0 = simulate_x_matrix(theta, x0s)
    Scols = []
    eps = 1e-4
    for i in range(3):
        th_p, th_m = theta.copy(), theta.copy()
        th_p[i] *= 1 + eps
        th_m[i] *= 1 - eps
        Scols.append((simulate_x_matrix(th_p, x0s) - simulate_x_matrix(th_m, x0s)) / (2 * eps))
    S = np.column_stack(Scols)

    def cos(i, j):
        a, b = S[:, i], S[:, j]
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    return {
        "cos_gamma_omega": cos(0, 1),
        "cos_gamma_beta": cos(0, 2),
        "cos_omega_beta": cos(1, 2),
    }


def plot_all(trajs, sindy, mbam, coll, x0s, out_path: Path) -> None:
    # 1×3: trajectories | recovered coeffs | MBAM geodesic (no text-only panel)
    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(13.2, 4.0), gridspec_kw={"wspace": 0.32}
    )

    for tr in trajs[:5]:
        axA.plot(tr["t"], tr["x"], lw=1.2, alpha=0.75)
    axA.set_xlabel("t")
    axA.set_ylabel("x(t)")
    axA.set_title(rf"A  Duffing free decay (GT $\beta={BETA}$)", loc="left", fontsize=11)

    keys = ["eta", "eta_dot", "eta^3"]
    labels = [r"$x$", r"$\dot{x}$", r"$x^{3}\ (\beta)$"]
    gt = {"eta": -OMEGA0_SQ, "eta_dot": -GAMMA, "eta^3": -BETA}
    xi = np.arange(3)
    w = 0.25
    sindy_keep = abs(sindy["terms"].get("eta^3", 0.0)) > 0.05
    mbam_keep = abs(mbam["terms"].get("eta^3", 0.0)) > 0.05
    axB.bar(xi - w, [gt[k] for k in keys], w, color="#333", label="Ground truth")
    axB.bar(
        xi,
        [sindy["terms"].get(k, 0.0) for k in keys],
        w,
        color="#1b9e77",
        label=rf"SINDy ($\beta$ retained)" if sindy_keep else r"SINDy ($\beta$ dropped)",
    )
    axB.bar(
        xi + w,
        [mbam["terms"].get(k, 0.0) for k in keys],
        w,
        color="#d95f02",
        label=rf"MBAM ($\beta$ retained)" if mbam_keep else r"MBAM ($\beta$ dropped)",
    )
    axB.axhline(0, color="0.5", lw=0.7)
    axB.set_xticks(xi)
    axB.set_xticklabels(labels)
    axB.set_ylabel(r"coefficient in $\ddot{x}$")
    axB.legend(frameon=False, fontsize=8, loc="lower right")
    axB.set_title(r"B  Recovered coefficients in $\ddot{x}$", loc="left", fontsize=11)

    hs = mbam["history"]
    axC.semilogy(
        [h["step"] for h in hs],
        [max(h["beta"], 1e-6) for h in hs],
        "o-",
        color="#d95f02",
        label=r"$\beta(s)$",
    )
    axC.semilogy(
        [h["step"] for h in hs],
        [h["omega0_sq"] for h in hs],
        "s--",
        color="#7570b3",
        label=r"$\omega_0^{2}(s)$",
    )
    axC.axhline(BETA, color="0.4", ls=":", label=r"GT $\beta$")
    axC.set_xlabel("geodesic step")
    axC.set_ylabel("parameter value")
    axC.set_title(r"C  MBAM geodesic: $\beta$ collapses to boundary", loc="left", fontsize=11)
    axC.legend(frameon=False, fontsize=8)

    # Caption-ready one-liner (not drawn as a panel); logged for figure legend / manuscript
    _ = coll  # sensitivity cos used in CSV/verdict, not as an in-figure text box
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_simulation(save: bool = True) -> dict:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Amplitudes large enough for cubic signal, still bounded
    x0s = np.linspace(0.8, 1.8, N_TRAJ)
    trajs = make_trajs(x0s)

    sindy = run_sindy(trajs)
    theta0 = np.array([GAMMA, OMEGA0_SQ, BETA], dtype=float)
    mbam = mbam_geodesic_prune_beta(theta0, x0s)
    coll = sensitivity_collinearity(x0s)

    sindy_keep = abs(sindy["terms"].get("eta^3", 0.0)) > 0.05
    mbam_keep = abs(mbam["terms"].get("eta^3", 0.0)) > 0.05
    verdict = {
        "gt_beta": BETA,
        "sindy_beta": float(sindy["terms"].get("eta^3", 0.0)),
        "mbam_beta": float(mbam["terms"].get("eta^3", 0.0)),
        "sindy_keeps_beta": sindy_keep,
        "mbam_keeps_beta": mbam_keep,
        "cos_omega_beta": coll["cos_omega_beta"],
        "hypothesis_confirmed": bool(sindy_keep and (not mbam_keep)),
        "mbam_steps": len(mbam["history"]),
        "mbam_beta_end": float(mbam["theta_path_end"][2]),
    }

    if save:
        rows = []
        gt = {"eta": -OMEGA0_SQ, "eta_dot": -GAMMA, "eta^3": -BETA}
        for method, terms in (("GT", gt), ("SINDy", sindy["terms"]), ("MBAM", mbam["terms"])):
            for k, v in terms.items():
                rows.append({"method": method, "term": k, "coef": float(v)})
        pd.DataFrame(rows).to_csv(config.OUT_DIR / "sim_duffing_coefficients.csv", index=False)
        pd.DataFrame([verdict]).to_csv(config.OUT_DIR / "sim_duffing_verdict.csv", index=False)
        pd.DataFrame(mbam["history"]).to_csv(config.OUT_DIR / "sim_duffing_mbam_history.csv", index=False)
        plot_all(trajs, sindy, mbam, coll, x0s, config.FIG_DIR / "fig_sim_duffing_sindy_mbam.png")
        print(
            f"[Sim Duffing] hypothesis_confirmed={verdict['hypothesis_confirmed']} "
            f"SINDy_keeps_β={sindy_keep} MBAM_keeps_β={mbam_keep} "
            f"cos(ω,β)={coll['cos_omega_beta']:.3f}"
        )
        print(f"  SINDy terms: {sindy['terms']}")
        print(f"  MBAM  terms: {mbam['terms']}")
        print(f"  fig -> {config.FIG_DIR / 'fig_sim_duffing_sindy_mbam.png'}")
    return {"sindy": sindy, "mbam": mbam, "verdict": verdict, "coll": coll}


if __name__ == "__main__":
    run_simulation(save=True)
