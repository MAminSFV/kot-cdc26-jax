"""Part 1 of 2 (Bonus Robotics): Learn & evaluate 4 Koopman forms on Double (6D) & Triple (8D) Cart-Pendulum.

Uses the verified compact bounded translation-invariant S^1-trig lift:
- Double (6D): nz=12, kcf_level=1 (pure even-cosine harmonics [0,6,7,8], 16/24 cols)
- Triple (8D): nz=18, kcf_level=2 (all pure angle harmonics [0,8..17], 29/36 cols)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import FITTERS, MODEL_NAMES, fit_kcf, format_operator_norms
from kot_jax.multi_cartpole import (
    MultiCartPoleLiftSpec,
    MultiCartPoleParams,
    double_cartpole_params,
    get_multi_kcf_couple_idx,
    save_multi_cartpole_bundle,
    simulate_multi_cartpole,
    step_multi_cartpole,
    triple_cartpole_params,
)
from kot_jax.plotting import FORM_COLORS, configure_matplotlib, finalize_figures


def default_multi_config(n_links: int) -> dict[str, object]:
    """Return verified training & benchmark defaults for ``n_links`` in ``{2, 3}``."""
    if n_links == 2:
        return {
            "name": "double",
            "title": "Double Cart-Pendulum (6D)",
            "params": double_cartpole_params(),
            "kcf_level": 1,
            "th_wide": 0.65,
            "dth_wide": 1.5,
            "ol_th_range": (0.28, 0.45),
            "bundle_name": "koopman_double_cartpole_s1trig.safetensors",
        }
    if n_links == 3:
        return {
            "name": "triple",
            "title": "Triple Cart-Pendulum (8D)",
            "params": triple_cartpole_params(),
            "kcf_level": 2,
            "th_wide": 0.35,
            "dth_wide": 1.0,
            "ol_th_range": (0.16, 0.30),
            "bundle_name": "koopman_triple_cartpole_s1trig.safetensors",
        }
    raise ValueError(f"n_links must be 2 or 3 (got {n_links}).")


def _generate_snapshot_dataset(
    params: MultiCartPoleParams,
    *,
    n_near: int = 5000,
    n_wide: int = 7000,
    th_wide: float = 0.65,
    dth_wide: float = 1.5,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Generate 2-tier (near-upright + wide-angle) translation-invariant 1-step snapshots."""
    N = params.n_links
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 8)

    def _sample_box(k0, k1, k2, k3, n, dp_b, th_b, dth_b, u_b):
        return (
            jnp.concatenate(
                [
                    jnp.zeros((1, n), dtype=jnp.float64),
                    jax.random.uniform(k0, (1, n), minval=-dp_b, maxval=dp_b, dtype=jnp.float64),
                    jax.random.uniform(k1, (N, n), minval=-th_b, maxval=th_b, dtype=jnp.float64),
                    jax.random.uniform(k2, (N, n), minval=-dth_b, maxval=dth_b, dtype=jnp.float64),
                ],
                axis=0,
            ),
            jax.random.uniform(k3, (n,), minval=-u_b, maxval=u_b, dtype=jnp.float64),
        )

    X1, U1 = _sample_box(keys[0], keys[1], keys[2], keys[3], n_near, 1.0, 0.08, 0.5, 0.25 * params.u_max)
    X2, U2 = _sample_box(keys[4], keys[5], keys[6], keys[7], n_wide, 3.0, th_wide, dth_wide, params.u_max)
    X_sn = jnp.concatenate([X1, X2], axis=1)
    U_sn = jnp.concatenate([U1, U2], axis=0)
    Xp_sn = jax.vmap(lambda x, u: step_multi_cartpole(x, u, params), in_axes=(1, 0), out_axes=1)(
        X_sn, U_sn
    )
    return X_sn, U_sn, Xp_sn


def _generate_open_loop_tests(
    params: MultiCartPoleParams,
    *,
    th_range: tuple[float, float],
    n_tests: int = 10,
    T_eval: int = 12,
    seed: int = 999,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """Generate 10 unseen nonlinear open-loop pulse rollouts."""
    N = params.n_links
    key = jax.random.PRNGKey(seed)
    test_Xs: list[jax.Array] = []
    test_Us: list[jax.Array] = []
    for j in range(n_tests):
        key, k1, k2 = jax.random.split(key, 3)
        sgn = 1.0 if j % 2 == 0 else -1.0
        p0 = float(jax.random.uniform(k1, (), minval=-0.35, maxval=0.35))
        th0 = jax.random.uniform(k2, (N,), minval=th_range[0], maxval=th_range[1], dtype=jnp.float64)
        alt = jnp.array([1.0 if i % 2 == 0 else -1.0 for i in range(N)], dtype=jnp.float64)
        x0 = jnp.concatenate(
            [
                jnp.array([p0, 0.0], dtype=jnp.float64),
                sgn * alt * th0,
                jnp.zeros((N,), dtype=jnp.float64),
            ]
        )
        u_ev = sgn * jnp.linspace(0.65 * params.u_max, -0.45 * params.u_max, T_eval, dtype=jnp.float64)
        X_ev = simulate_multi_cartpole(x0, u_ev, params)
        test_Xs.append(X_ev)
        test_Us.append(u_ev)
    return test_Xs, test_Us


def learn_koopman_multi_cartpole(
    n_links: int = 2,
    *,
    kcf_level: int | None = None,
    deg_cheb_u: int = 1,
    n_near: int = 5000,
    n_wide: int = 7000,
    gamma: float = 1e-6,
    T_eval: int = 12,
    seed: int = 42,
    output_dir: str | Path = ".",
    save_figs_dir: str | Path | None = None,
    show: bool = True,
) -> dict[str, object]:
    """Train all 4 Koopman forms on Double (6D) or Triple (8D) Cart-Pendulum."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    cfg = default_multi_config(n_links)
    params: MultiCartPoleParams = cfg["params"]  # type: ignore[assignment]
    lift_spec = MultiCartPoleLiftSpec.from_params(params)
    level = int(cfg["kcf_level"]) if kcf_level is None else int(kcf_level)
    couple_idx = get_multi_kcf_couple_idx(n_links, level)
    Su = params.Su
    nv = deg_cheb_u + 1

    t_start = time.perf_counter()
    print(
        f"[1] Generating {n_near} near + {n_wide} wide {cfg['title']} snapshots "
        f"(Ts={params.Ts}s, u_max={params.u_max}N, nz={lift_spec.nz})..."
    )
    X_sn, U_sn, Xp_sn = _generate_snapshot_dataset(
        params,
        n_near=n_near,
        n_wide=n_wide,
        th_wide=float(cfg["th_wide"]),
        dth_wide=float(cfg["dth_wide"]),
        seed=seed,
    )
    Z = lift_spec.lift_batch(X_sn)
    Zp = lift_spec.lift_batch(Xp_sn)
    V = cheb_lift_input(Su * U_sn, deg_cheb_u)
    U_s = (Su * U_sn).reshape(1, -1)
    D_lin = lift_spec.linear_decoder()

    M_ms = [fitter(Z, V, U_s, Zp, gamma, couple_idx) for fitter in FITTERS]
    M_1s = list(M_ms)

    print(
        f"\n[2] Operator norms ({cfg['title']}, nz={lift_spec.nz}, nv={nv}, "
        f"kcf_level={level}, nc={int(couple_idx.shape[0])}, "
        f"KCF cols={lift_spec.nz + deg_cheb_u * int(couple_idx.shape[0])}/{lift_spec.nz * nv}):"
    )
    for line in format_operator_norms(M_ms):
        print(line)

    test_Xs, test_Us = _generate_open_loop_tests(
        params,
        th_range=cfg["ol_th_range"],  # type: ignore[arg-type]
        n_tests=10,
        T_eval=T_eval,
        seed=seed + 957,
    )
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

    print(f"\n[3] Open-loop mean state RMSE across 10 unseen rollouts (T={T_eval} steps):")
    for name, rmse in zip(MODEL_NAMES, rmses):
        print(f"   {name:10s}: {rmse:.5f}")

    # KCF coupling-level sweep (level = 1, 2, 3)
    kcf_sweep: list[dict[str, float | int]] = []
    geko_cols = lift_spec.nz * nv
    print(f"\n[4] KCF coupling-level sweep ({cfg['title']}, nz={lift_spec.nz}, GeKo cols={geko_cols}):")
    for lvl in (1, 2, 3):
        ci_l = get_multi_kcf_couple_idx(n_links, lvl)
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
        cols = lift_spec.nz + deg_cheb_u * int(ci_l.shape[0])
        kcf_sweep.append(
            {
                "level": lvl,
                "coupled": int(ci_l.shape[0]),
                "size": cols,
                "geko_size": geko_cols,
                "rmse": round(rmse_l, 5),
            }
        )
        mark = "  <-- operative" if lvl == level else ""
        print(f"   level={lvl} (nc={int(ci_l.shape[0]):2d}, cols={cols:2d}/{geko_cols}): RMSE = {rmse_l:.5f}{mark}")

    out_path = Path(output_dir) / str(cfg["bundle_name"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_multi_cartpole_bundle(
        out_path,
        M_ms=M_ms,
        M_1s=M_1s,
        D_lin=D_lin,
        params=params,
        kcf_couple_idx=couple_idx,
        kcf_level=level,
        deg_cheb_u=deg_cheb_u,
        extra_metadata={
            "open_loop_rmse": {n: r for n, r in zip(MODEL_NAMES, rmses)},
            "kcf_sweep": kcf_sweep,
            "n_snapshots": int(n_near + n_wide),
        },
    )
    print(f"\nSaved {cfg['title']} bundle -> {out_path} ({time.perf_counter() - t_start:.1f}s)")

    if save_figs_dir is not None or show:
        t_ax = jnp.arange(T_eval + 1, dtype=jnp.float64) * params.Ts
        figs = []

        fig1, ax1 = plt.subplots(figsize=(7.6, 4.4))
        for m_idx, name in enumerate(MODEL_NAMES):
            err_m = jnp.where(feat_errs[m_idx] > 0.0, feat_errs[m_idx], jnp.nan)
            ax1.semilogy(t_ax, err_m, color=FORM_COLORS[m_idx], linewidth=2.0, label=name)
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel(r"Mean feature error $\|\hat{z}_k - z_k\|_2$")
        ax1.set_title(f"{cfg['title']} — Open-Loop Feature-Space Error")
        ax1.grid(True, which="both", alpha=0.35)
        ax1.legend(loc="best")
        figs.append(("fig1_feature_error", fig1))

        fig2, ax2 = plt.subplots(figsize=(7.6, 4.4))
        for m_idx, name in enumerate(MODEL_NAMES):
            err_m = jnp.where(state_errs[m_idx] > 0.0, state_errs[m_idx], jnp.nan)
            ax2.semilogy(t_ax, err_m, color=FORM_COLORS[m_idx], linewidth=2.0, label=name)
        ax2.set_xlabel("Time [s]")
        ax2.set_ylabel(r"Mean state error $\|\hat{x}_k - x_k\|_2$")
        ax2.set_title(f"{cfg['title']} — Open-Loop State-Space Error")
        ax2.grid(True, which="both", alpha=0.35)
        ax2.legend(loc="best")
        figs.append(("fig2_state_error", fig2))

        X_s = test_Xs[0]
        u_s = test_Us[0]
        V_s = cheb_lift_input(Su * u_s, deg_cheb_u)
        fig3, axes = plt.subplots(n_links, 1, figsize=(7.8, 2.5 * n_links + 1.0), sharex=True)
        for i in range(n_links):
            axes[i].plot(t_ax, jnp.rad2deg(X_s[2 + i]), "k--", linewidth=2.1, label="True ODE")
        for m_idx, name in enumerate(MODEL_NAMES):
            Xp, _ = lift_spec.rollout_with_position(
                M_ms[m_idx], X_s[:, 0], V_s, Su * u_s, params.Ts
            )
            for i in range(n_links):
                axes[i].plot(t_ax, jnp.rad2deg(Xp[2 + i]), color=FORM_COLORS[m_idx], linewidth=1.7, label=name)
        for i in range(n_links):
            axes[i].set_ylabel(rf"$\theta_{i+1}$ [deg]")
            axes[i].grid(True, alpha=0.35)
        axes[0].set_title(f"{cfg['title']} — Open-Loop Multi-Link Rollout")
        axes[0].legend(loc="best", ncol=5, fontsize=8)
        axes[-1].set_xlabel("Time [s]")
        figs.append(("fig3_state_trajectories", fig3))

        finalize_figures(figs, save_dir=save_figs_dir, show=show)

    return {
        "model_path": out_path,
        "nz": int(lift_spec.nz),
        "kcf_level": level,
        "kcf_cols": int(lift_spec.nz + deg_cheb_u * int(couple_idx.shape[0])),
        "geko_cols": int(geko_cols),
        "open_loop_rmse": {n: r for n, r in zip(MODEL_NAMES, rmses)},
        "kcf_sweep": kcf_sweep,
        "n_snapshots": int(n_near + n_wide),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Learn 4 Koopman models on Double (6D) or Triple (8D) Cart-Pendulum.")
    p.add_argument("--links", type=int, choices=(2, 3), default=2)
    p.add_argument("--kcf-level", type=int, choices=(1, 2, 3), default=None)
    p.add_argument("--deg-cheb-u", type=int, default=1)
    p.add_argument("--n-near", type=int, default=5000)
    p.add_argument("--n-wide", type=int, default=7000)
    p.add_argument("--gamma", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default=".")
    p.add_argument("--save-figs-dir", type=str, default=None)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    learn_koopman_multi_cartpole(
        n_links=args.links,
        kcf_level=args.kcf_level,
        deg_cheb_u=args.deg_cheb_u,
        n_near=args.n_near,
        n_wide=args.n_wide,
        gamma=args.gamma,
        seed=args.seed,
        output_dir=args.output_dir,
        save_figs_dir=args.save_figs_dir,
        show=not args.no_show,
    )
