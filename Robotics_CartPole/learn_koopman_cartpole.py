"""Part 1 of 2 (Bonus Robotics): Learn & evaluate 4 Koopman forms on the 4D Cart-Pendulum.

Demonstrates:
- Translation-invariant 10-dim hybrid state + S^1-trig observables (exact trapezoidal p kinematics)
- Affine Chebyshev input lift (deg_cheb_u = 1) matching rigid-body cart force physics
- KCF pure angle-harmonic coupling (level 2: nc=5, 15 cols vs. 20 GeKo cols; zero velocity-input leakage)
- KCF coupling-level sweep (level = 1..4 -> nc = 3, 5, 7, 10)
- Wide-angle open-loop rollout comparison where Linear diverges sharply from Bilinear/GeKo/KCF
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.cartpole import (
    CartPoleLiftSpec,
    CartPoleParams,
    get_kcf_couple_idx,
    save_cartpole_bundle,
    simulate_cartpole,
    step_cartpole,
)
from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import FITTERS, MODEL_NAMES, fit_kcf, format_operator_norms
from kot_jax.plotting import FORM_COLORS, configure_matplotlib, finalize_figures


def _generate_snapshot_dataset(
    params: CartPoleParams,
    *,
    n_wide: int = 6000,
    n_near: int = 2500,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Generate translation-invariant 1-step snapshots spanning wide tilts and upright balance."""
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)

    X_wide = jnp.stack(
        [
            jnp.zeros((n_wide,), dtype=jnp.float64),
            jax.random.uniform(k1, (n_wide,), minval=-6.5, maxval=6.5),
            jax.random.uniform(k2, (n_wide,), minval=-1.35, maxval=1.35),
            jax.random.uniform(k3, (n_wide,), minval=-4.5, maxval=4.5),
        ],
        axis=0,
    )
    U_wide = jax.random.uniform(k4, (n_wide,), minval=-params.u_max, maxval=params.u_max)

    X_near = jnp.stack(
        [
            jnp.zeros((n_near,), dtype=jnp.float64),
            jax.random.uniform(k5, (n_near,), minval=-1.5, maxval=1.5),
            jax.random.uniform(k6, (n_near,), minval=-0.25, maxval=0.25),
            jax.random.uniform(k7, (n_near,), minval=-1.5, maxval=1.5),
        ],
        axis=0,
    )
    U_near = jax.random.uniform(k8, (n_near,), minval=-15.0, maxval=15.0)

    X_sn = jnp.concatenate([X_wide, X_near], axis=1)
    U_sn = jnp.concatenate([U_wide, U_near], axis=0)
    Xp_sn = jax.vmap(lambda x, u: step_cartpole(x, u, params), in_axes=(1, 0), out_axes=1)(
        X_sn, U_sn
    )
    return X_sn, U_sn, Xp_sn


def _generate_open_loop_tests(
    params: CartPoleParams, *, n_tests: int = 10, T_eval: int = 15, seed: int = 999
) -> tuple[list[jax.Array], list[jax.Array]]:
    """Build 10 unseen wide-angle catch-maneuver rollouts (|theta0| around 52 deg)."""
    key = jax.random.PRNGKey(seed)
    test_Xs: list[jax.Array] = []
    test_Us: list[jax.Array] = []
    for j in range(n_tests):
        key, k1, k2 = jax.random.split(key, 3)
        sgn = 1.0 if j % 2 == 0 else -1.0
        th0 = sgn * float(jax.random.uniform(k1, (), minval=0.78, maxval=1.08))
        p0 = float(jax.random.uniform(k2, (), minval=-0.5, maxval=0.5))
        x0 = jnp.array([p0, 0.0, th0, 0.0], dtype=jnp.float64)
        # Strong catch pulse followed by release — highlights cos(theta)*u coupling
        u_ev = sgn * jnp.array(
            [35.0] * 8 + [15.0, 5.0, 0.0, -5.0, -10.0, -10.0, -5.0][: max(0, T_eval - 8)],
            dtype=jnp.float64,
        )
        X_ev = simulate_cartpole(x0, u_ev, params)
        test_Xs.append(X_ev)
        test_Us.append(u_ev)
    return test_Xs, test_Us


def learn_koopman_cartpole(
    *,
    kcf_level: int = 2,
    deg_cheb_u: int = 1,
    n_wide: int = 6000,
    n_near: int = 2500,
    gamma: float = 1e-6,
    T_eval: int = 15,
    seed: int = 42,
    output_dir: str | Path = ".",
    save_figs_dir: str | Path | None = None,
    show: bool = True,
) -> dict[str, object]:
    """Train all 4 Koopman forms on the 4D Cart-Pendulum and save ``.safetensors`` bundle."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    t_start = time.perf_counter()
    params = CartPoleParams()
    lift_spec = CartPoleLiftSpec.from_params(params)
    couple_idx = get_kcf_couple_idx(kcf_level)
    Su = params.Su

    print(
        f"[1] Generating {n_wide} wide-angle + {n_near} near-upright Cart-Pendulum snapshots "
        f"(Ts={params.Ts}s, u_max={params.u_max}N)..."
    )
    X_sn, U_sn, Xp_sn = _generate_snapshot_dataset(
        params, n_wide=n_wide, n_near=n_near, seed=seed
    )
    Z = lift_spec.lift_batch(X_sn)
    Zp = lift_spec.lift_batch(Xp_sn)
    V = cheb_lift_input(Su * U_sn, deg_cheb_u)
    U_s = (Su * U_sn).reshape(1, -1)
    D_lin = lift_spec.linear_decoder()

    # Exact matched ridge fits across all 4 Koopman control structures
    M_ms = [fitter(Z, V, U_s, Zp, gamma, couple_idx) for fitter in FITTERS]
    # Matched 1-step baseline slot kept identical since translation-invariant fit is 1-step
    M_1s = list(M_ms)

    nv = deg_cheb_u + 1
    print(
        f"\n[2] Operator norms (nz=10, nv={nv}, kcf_level={kcf_level}, "
        f"nc={len(couple_idx)}, KCF cols={10 + deg_cheb_u * len(couple_idx)}/{10 * nv}):"
    )
    for line in format_operator_norms(M_ms):
        print(line)

    # Open-loop evaluation on 10 unseen wide-angle catch-maneuver rollouts
    test_Xs, test_Us = _generate_open_loop_tests(params, n_tests=10, T_eval=T_eval, seed=seed + 957)
    feat_errs = jnp.zeros((4, T_eval + 1), dtype=jnp.float64)
    state_errs = jnp.zeros((4, T_eval + 1), dtype=jnp.float64)
    rmses = []
    for m_idx, model in enumerate(M_ms):
        fe_acc = jnp.zeros((T_eval + 1,), dtype=jnp.float64)
        se_acc = jnp.zeros((T_eval + 1,), dtype=jnp.float64)
        for X_ev, u_ev in zip(test_Xs, test_Us):
            Z_true = lift_spec.lift_batch(X_ev)
            V_ev = cheb_lift_input(Su * u_ev, deg_cheb_u)
            X_pred, Z_pred = lift_spec.rollout_with_position(
                model, X_ev[:, 0], V_ev, Su * u_ev, params.Ts
            )
            fe_acc = fe_acc + jnp.linalg.norm(Z_pred - Z_true, axis=0)
            se_acc = se_acc + jnp.linalg.norm(X_pred - X_ev, axis=0)
        feat_errs = feat_errs.at[m_idx].set(fe_acc / len(test_Xs))
        state_errs = state_errs.at[m_idx].set(se_acc / len(test_Xs))
        rmses.append(float(jnp.sqrt(jnp.mean(state_errs[m_idx] ** 2))))

    print(f"\n[3] Open-loop mean state RMSE across 10 wide-angle catch rollouts (T={T_eval} steps):")
    for name, rmse in zip(MODEL_NAMES, rmses):
        print(f"   {name:10s}: {rmse:.5f}")

    # KCF coupling-level sweep (level 1..4 -> nc = 3, 5, 7, 10)
    kcf_sweep: list[dict[str, float | int]] = []
    print(f"\n[4] KCF coupling-level sweep (10-dim hybrid S^1 lift, nv_eff={deg_cheb_u}, GeKo cols={10*nv}):")
    for lvl in (1, 2, 3, 4):
        ci_l = get_kcf_couple_idx(lvl)
        kcf_l = fit_kcf(Z, V, U_s, Zp, gamma, ci_l)
        se_l = jnp.zeros((T_eval + 1,), dtype=jnp.float64)
        for X_ev, u_ev in zip(test_Xs, test_Us):
            V_ev = cheb_lift_input(Su * u_ev, deg_cheb_u)
            X_pred, _ = lift_spec.rollout_with_position(
                kcf_l, X_ev[:, 0], V_ev, Su * u_ev, params.Ts
            )
            se_l = se_l + jnp.linalg.norm(X_pred - X_ev, axis=0)
        se_l = se_l / len(test_Xs)
        rmse_l = float(jnp.sqrt(jnp.mean(se_l**2)))
        cols = 10 + deg_cheb_u * int(ci_l.shape[0])
        kcf_sweep.append(
            {
                "level": lvl,
                "coupled": int(ci_l.shape[0]),
                "size": cols,
                "geko_size": 10 * nv,
                "rmse": round(rmse_l, 5),
            }
        )
        mark = "  <-- operative" if lvl == kcf_level else ""
        print(f"   level={lvl} (nc={int(ci_l.shape[0]):2d}, cols={cols:2d}/{10*nv}): RMSE = {rmse_l:.5f}{mark}")

    out_path = Path(output_dir) / "koopman_cartpole_model_s1trig.safetensors"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_cartpole_bundle(
        out_path,
        M_ms=M_ms,
        M_1s=M_1s,
        D_lin=D_lin,
        params=params,
        kcf_couple_idx=couple_idx,
        kcf_level=kcf_level,
        deg_cheb_u=deg_cheb_u,
        extra_metadata={
            "open_loop_rmse": {n: r for n, r in zip(MODEL_NAMES, rmses)},
            "kcf_sweep": kcf_sweep,
            "n_snapshots": int(n_wide + n_near),
        },
    )
    print(f"\nSaved Cart-Pendulum model bundle -> {out_path} ({time.perf_counter() - t_start:.1f}s)")

    if save_figs_dir is not None or show:
        t_ax = jnp.arange(T_eval + 1, dtype=jnp.float64) * params.Ts
        figs = []

        fig1, ax1 = plt.subplots(figsize=(7.6, 4.4))
        for m_idx, name in enumerate(MODEL_NAMES):
            err_m = jnp.where(feat_errs[m_idx] > 0.0, feat_errs[m_idx], jnp.nan)
            ax1.semilogy(t_ax, err_m, color=FORM_COLORS[m_idx], linewidth=2.0, label=name)
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel(r"Mean feature error $\|\hat{z}_k - z_k\|_2$")
        ax1.set_title("Cart-Pendulum (4D) — Open-Loop Feature-Space Error")
        ax1.grid(True, which="both", alpha=0.35)
        ax1.legend(loc="best")
        figs.append(("fig1_feature_error", fig1))

        fig2, ax2 = plt.subplots(figsize=(7.6, 4.4))
        for m_idx, name in enumerate(MODEL_NAMES):
            err_m = jnp.where(state_errs[m_idx] > 0.0, state_errs[m_idx], jnp.nan)
            ax2.semilogy(t_ax, err_m, color=FORM_COLORS[m_idx], linewidth=2.0, label=name)
        ax2.set_xlabel("Time [s]")
        ax2.set_ylabel(r"Mean state error $\|\hat{x}_k - x_k\|_2$")
        ax2.set_title("Cart-Pendulum (4D) — Open-Loop State-Space Error (Wide-Angle Catch)")
        ax2.grid(True, which="both", alpha=0.35)
        ax2.legend(loc="best")
        figs.append(("fig2_state_error", fig2))

        X_s = test_Xs[0]
        u_s = test_Us[0]
        V_s = cheb_lift_input(Su * u_s, deg_cheb_u)
        fig3, axes = plt.subplots(2, 1, figsize=(7.8, 5.8), sharex=True)
        axes[0].plot(t_ax, jnp.rad2deg(X_s[2]), "k--", linewidth=2.2, label="True ODE")
        axes[1].plot(t_ax, X_s[0], "k--", linewidth=2.2, label="True ODE")
        for m_idx, name in enumerate(MODEL_NAMES):
            Xp, _ = lift_spec.rollout_with_position(
                M_ms[m_idx], X_s[:, 0], V_s, Su * u_s, params.Ts
            )
            axes[0].plot(t_ax, jnp.rad2deg(Xp[2]), color=FORM_COLORS[m_idx], linewidth=1.8, label=name)
            axes[1].plot(t_ax, Xp[0], color=FORM_COLORS[m_idx], linewidth=1.8, label=name)
        axes[0].set_ylabel(r"Pole angle $\theta$ [deg]")
        axes[0].set_title(
            f"Cart-Pendulum Open-Loop Catch Rollout (θ₀={float(jnp.rad2deg(X_s[2,0])):.1f}°, u=+35 N pulse)"
        )
        axes[0].grid(True, alpha=0.35)
        axes[0].legend(loc="best", ncol=5, fontsize=8)
        axes[1].set_ylabel(r"Cart position $p$ [m]")
        axes[1].set_xlabel("Time [s]")
        axes[1].grid(True, alpha=0.35)
        figs.append(("fig3_state_trajectories", fig3))

        finalize_figures(figs, save_dir=save_figs_dir, show=show)

    return {
        "model_path": out_path,
        "open_loop_rmse": {n: r for n, r in zip(MODEL_NAMES, rmses)},
        "kcf_sweep": kcf_sweep,
        "feat_errs": feat_errs,
        "state_errs": state_errs,
        "n_snapshots": int(n_wide + n_near),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Learn 4 Koopman models on the 4D Cart-Pendulum.")
    p.add_argument("--kcf-level", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--deg-cheb-u", type=int, default=1)
    p.add_argument("--n-wide", type=int, default=6000)
    p.add_argument("--n-near", type=int, default=2500)
    p.add_argument("--gamma", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default=".")
    p.add_argument("--save-figs-dir", type=str, default=None)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    learn_koopman_cartpole(
        kcf_level=args.kcf_level,
        deg_cheb_u=args.deg_cheb_u,
        n_wide=args.n_wide,
        n_near=args.n_near,
        gamma=args.gamma,
        seed=args.seed,
        output_dir=args.output_dir,
        save_figs_dir=args.save_figs_dir,
        show=not args.no_show,
    )
