"""Part 2 of 2 (Bonus Robotics): Closed-loop Koopman MPC on Double (6D) & Triple (8D) Cart-Pendulum.

Supports both pure-JAX ``diffrax`` and real **MuJoCo ``mj_step``-in-the-loop** plants
using prestabilized shooting (``u_k = clip(-K_lqr @ x_k + c_k, -u_max, u_max)``).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.edmdc import MODEL_NAMES
from kot_jax.mpc import SOLVER_CHOICES, make_mpc_step_solver
from kot_jax.multi_cartpole import (
    MultiCartPoleLiftSpec,
    MultiCartPoleParams,
    compute_multi_cartpole_dare,
    load_multi_cartpole_bundle,
    multi_cartpole_mpc_cost,
    step_multi_cartpole,
)
from kot_jax.plotting import FORM_COLORS, configure_matplotlib, finalize_figures


@dataclass
class MultiCartPoleMPCRun:
    name: str
    X: jax.Array          # (2+2N, T+1)
    U: jax.Array          # (T,)
    cpu: jax.Array        # (T,) seconds per MPC solve
    ise_theta: float
    max_p: float
    end_max_th_deg: float
    end_max_p: float
    recovered: bool
    t_done: int


def default_mpc_config(n_links: int) -> dict[str, object]:
    """Return verified closed-loop benchmark settings for ``n_links`` in ``{2, 3}``."""
    if n_links == 2:
        return {
            "name": "double",
            "title": "Double Cart-Pendulum (6D)",
            "bundle_name": "koopman_double_cartpole_s1trig.safetensors",
            "fig_name": "mpc_closed_loop_double_cartpole_all4",
            "Q_diag": (8.0, 1.5, 60.0, 90.0, 2.0, 2.5),
            "R_u": 0.005,
            "R_c": 2e-4,
            "Hp": 14,
            "T_mpc": 260,
            "x0": (-0.25, 0.0, math.radians(25.0), math.radians(-22.0), 0.0, 0.0),
            "impulse_step": 110,
            "impulse_joint": 1,
            "impulse_d_dth": 0.8,
        }
    if n_links == 3:
        return {
            "name": "triple",
            "title": "Triple Cart-Pendulum (8D)",
            "bundle_name": "koopman_triple_cartpole_s1trig.safetensors",
            "fig_name": "mpc_closed_loop_triple_cartpole_all4",
            "Q_diag": (10.0, 1.5, 80.0, 120.0, 160.0, 2.0, 3.0, 3.0),
            "R_u": 0.002,
            "R_c": 2e-4,
            "Hp": 14,
            "T_mpc": 360,
            "x0": (
                -0.20,
                0.0,
                math.radians(16.0),
                math.radians(11.0),
                math.radians(-9.0),
                0.0,
                0.0,
                0.0,
            ),
            "impulse_step": 140,
            "impulse_joint": 1,
            "impulse_d_dth": 0.5,
        }
    raise ValueError(f"n_links must be 2 or 3 (got {n_links}).")


def run_single_multi_cartpole_mpc(
    name: str,
    model,
    lift_spec: MultiCartPoleLiftSpec,
    params: MultiCartPoleParams,
    *,
    x0: jax.Array,
    Q_diag: tuple[float, ...],
    R_u: float,
    R_c: float = 2e-4,
    Hp: int = 14,
    T_mpc: int = 260,
    impulse_step: int = 110,
    impulse_joint: int = 1,
    impulse_d_dth: float = 0.8,
    deg_cheb_u: int = 1,
    solver_name: str = "pnewton",
    plant: str = "mujoco",
    max_iter: int = 30,
) -> MultiCartPoleMPCRun:
    N = params.n_links
    u_max = float(params.u_max)
    c_max = 1.5 * u_max
    lb = jnp.full((Hp,), -c_max, dtype=jnp.float64)
    ub = jnp.full((Hp,), c_max, dtype=jnp.float64)

    Q = jnp.diag(jnp.array(Q_diag, dtype=jnp.float64))
    _, _, P_term, K_lqr = compute_multi_cartpole_dare(params, Q, R_u)

    def cost_fn(c_seq, p0, z0):
        return multi_cartpole_mpc_cost(
            c_seq, p0, z0, model, params, Q, P_term, K_lqr, R_u, R_c, deg_cheb_u
        )

    solve_step = make_mpc_step_solver(cost_fn, lb, ub, solver=solver_name, max_iter=max_iter)

    mj_plant = None
    if plant == "mujoco":
        repo_root = Path(__file__).resolve().parent.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from Robotics_CartPole.mujoco_multi_cartpole import MuJoCoMultiCartPolePlant

        mj_plant = MuJoCoMultiCartPolePlant(params)
        x_curr = mj_plant.reset(x0)
    elif plant == "diffrax":
        x_curr = jnp.asarray(x0, dtype=jnp.float64).reshape(params.state_dim)
    else:
        raise ValueError(f"Unknown plant '{plant}'. Choose 'diffrax' or 'mujoco'.")

    # Warm up JIT once outside timed loop
    c_init = jnp.zeros((Hp,), dtype=jnp.float64)
    _, _ = solve_step(c_init, x_curr[0], lift_spec.lift(x_curr))

    X_hist = [x_curr]
    U_hist = []
    cpu_hist = []

    kick_vel_idx = 2 + N + (int(impulse_joint) - 1)
    for k in range(T_mpc):
        if k == impulse_step and abs(impulse_d_dth) > 0.0:
            if mj_plant is not None:
                x_curr = mj_plant.apply_impulse(impulse_joint, impulse_d_dth)
            else:
                x_curr = x_curr.at[kick_vel_idx].add(impulse_d_dth)

        z0 = lift_spec.lift(x_curr)
        t0 = time.perf_counter()
        c_opt, _ = solve_step(c_init, x_curr[0], z0)
        c_opt.block_until_ready()
        cpu_hist.append(time.perf_counter() - t0)

        u_app = float(jnp.clip(-jnp.dot(K_lqr, x_curr) + c_opt[0], -u_max, u_max))
        if mj_plant is not None:
            x_next = mj_plant.step(u_app)
        else:
            x_next = step_multi_cartpole(x_curr, u_app, params)

        X_hist.append(x_next)
        U_hist.append(u_app)
        x_curr = x_next
        c_init = jnp.concatenate([c_opt[1:], jnp.zeros((1,), dtype=jnp.float64)])

    X_arr = jnp.stack(X_hist, axis=1)
    U_arr = jnp.array(U_hist, dtype=jnp.float64)
    cpu_arr = jnp.array(cpu_hist, dtype=jnp.float64)

    th_all = X_arr[2 : 2 + N, :]
    ise_theta = float(jnp.sum(th_all**2) * params.Ts)
    max_p = float(jnp.max(jnp.abs(X_arr[0])))
    end_max_th_deg = float(jnp.rad2deg(jnp.max(jnp.abs(th_all[:, -20:]))))
    end_max_p = float(jnp.max(jnp.abs(X_arr[0, -20:])))
    recovered = bool((end_max_th_deg < 4.0) and (end_max_p < 0.45) and (max_p < 2.5))

    return MultiCartPoleMPCRun(
        name=name,
        X=X_arr,
        U=U_arr,
        cpu=cpu_arr,
        ise_theta=ise_theta,
        max_p=max_p,
        end_max_th_deg=end_max_th_deg,
        end_max_p=end_max_p,
        recovered=recovered,
        t_done=T_mpc,
    )


def mpc_koopman_multi_cartpole(
    n_links: int = 2,
    *,
    model_dir: str | Path = ".",
    plant: str = "mujoco",
    solver: str = "pnewton",
    save_figs_dir: str | Path | None = None,
    show: bool = True,
) -> tuple[list[MultiCartPoleMPCRun], dict[str, object]]:
    """Run closed-loop MPC comparison across all 4 Koopman forms on Double or Triple Cart-Pendulum."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    cfg = default_mpc_config(n_links)
    model_path = Path(model_dir) / str(cfg["bundle_name"])
    print(f"[1] Loading {cfg['title']} bundle from {model_path}...")
    bundle = load_multi_cartpole_bundle(model_path)
    params: MultiCartPoleParams = bundle["multi_cartpole_params"]
    lift_spec: MultiCartPoleLiftSpec = bundle["lift_spec"]
    deg_cheb_u = int(bundle["deg_cheb_u"])
    models = bundle["M_ms"]
    x0_arr = jnp.array(cfg["x0"], dtype=jnp.float64)
    Hp = int(cfg["Hp"])
    T_mpc = int(cfg["T_mpc"])
    impulse_step = int(cfg["impulse_step"])
    impulse_joint = int(cfg["impulse_joint"])
    impulse_d_dth = float(cfg["impulse_d_dth"])

    init_deg = [round(math.degrees(float(x0_arr[2 + i])), 1) for i in range(n_links)]
    print(
        f"   Plant        : {plant}\n"
        f"   MPC solver   : JAX autodiff / {solver} (prestabilized shooting)\n"
        f"   Horizon      : Hp={Hp}, T_mpc={T_mpc} ({T_mpc * params.Ts:.2f}s)\n"
        f"   Initial tilt : theta0={init_deg} deg, p0={float(x0_arr[0]):.2f} m\n"
        f"   Impulse kick : +{impulse_d_dth:.2f} rad/s on link {impulse_joint} at k={impulse_step} (t={impulse_step*params.Ts:.2f}s)"
    )

    runs: list[MultiCartPoleMPCRun] = []
    for name, model in zip(MODEL_NAMES, models):
        print(f"   Running MPC with {name} model...")
        r = run_single_multi_cartpole_mpc(
            name,
            model,
            lift_spec,
            params,
            x0=x0_arr,
            Q_diag=cfg["Q_diag"],  # type: ignore[arg-type]
            R_u=float(cfg["R_u"]),
            R_c=float(cfg["R_c"]),
            Hp=Hp,
            T_mpc=T_mpc,
            impulse_step=impulse_step,
            impulse_joint=impulse_joint,
            impulse_d_dth=impulse_d_dth,
            deg_cheb_u=deg_cheb_u,
            solver_name=solver,
            plant=plant,
        )
        runs.append(r)

    print("\n============================================================")
    print(f"   {cfg['title']} MPC summary  (plant={plant}, solver={solver})")
    print("============================================================")
    print(f"   {'Metric':<18s}" + "".join(f"{n:>11s}" for n in MODEL_NAMES))
    print(
        f"   {'mean CPU [ms]':<18s}"
        + "".join(f"{float(jnp.mean(r.cpu)*1e3):11.3f}" for r in runs)
    )
    print(
        f"   {'median CPU [ms]':<18s}"
        + "".join(f"{float(jnp.median(r.cpu)*1e3):11.3f}" for r in runs)
    )
    print(
        f"   {'worst CPU [ms]':<18s}"
        + "".join(f"{float(jnp.max(r.cpu)*1e3):11.3f}" for r in runs)
    )
    print(f"   {'ISE_theta':<18s}" + "".join(f"{r.ise_theta:11.4f}" for r in runs))
    print(f"   {'max |p| [m]':<18s}" + "".join(f"{r.max_p:11.2f}" for r in runs))
    print(f"   {'end |θ| [deg]':<18s}" + "".join(f"{r.end_max_th_deg:11.2f}" for r in runs))
    print(
        f"   {'Recovered?':<18s}"
        + "".join(f"{'YES' if r.recovered else 'NO':>11s}" for r in runs)
    )
    print("============================================================")

    if save_figs_dir is not None or show:
        t_ax = jnp.arange(T_mpc + 1, dtype=jnp.float64) * params.Ts
        t_kick = impulse_step * params.Ts
        fig, axes = plt.subplots(3, 1, figsize=(9.4, 7.6), sharex=True)

        for m_idx, r in enumerate(runs):
            c = FORM_COLORS[m_idx]
            max_th_deg = jnp.rad2deg(jnp.max(jnp.abs(r.X[2 : 2 + n_links, :]), axis=0))
            axes[0].plot(
                t_ax,
                jnp.clip(max_th_deg, 0.0, 90.0),
                color=c,
                linewidth=2.0,
                label=f"{r.name} (ISE={r.ise_theta:.3f}, {'OK' if r.recovered else 'FAIL'})",
            )
            axes[1].plot(t_ax, jnp.clip(r.X[0], -3.0, 3.0), color=c, linewidth=1.9, label=r.name)
            axes[2].step(t_ax[:-1], r.U, where="post", color=c, linewidth=1.5, label=r.name)

        for ax in axes:
            ax.axvline(t_kick, color="#d97706", linestyle=":", linewidth=1.6, alpha=0.9)
            ax.grid(True, alpha=0.32)

        axes[0].axhline(0.0, color="k", linestyle="--", linewidth=0.9, alpha=0.6)
        axes[0].set_ylabel(r"$\max_i |\theta_i|$ [deg] (clipped 90°)")
        axes[0].set_title(
            f"{cfg['title']} — Koopman MPC ({plant} plant, θ₀={init_deg}°, kick @ t={t_kick:.2f}s)"
        )
        axes[0].legend(loc="upper right", fontsize=8.2, ncol=2)

        axes[1].axhline(0.0, color="k", linestyle="--", linewidth=0.9, alpha=0.6)
        axes[1].set_ylabel(r"Cart position $p$ [m] (clipped ±3 m)")

        axes[2].axhline(params.u_max, color="r", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[2].axhline(-params.u_max, color="r", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[2].set_ylabel("Force $u$ [N]")
        axes[2].set_xlabel("Time [s]")

        finalize_figures([(str(cfg["fig_name"]), fig)], save_dir=save_figs_dir, show=show)

    return runs, bundle


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run closed-loop Koopman MPC on Double (6D) or Triple (8D) Cart-Pendulum.")
    p.add_argument("--links", type=int, choices=(2, 3), default=2)
    p.add_argument("--model-dir", type=str, default=".")
    p.add_argument("--plant", choices=("diffrax", "mujoco"), default="mujoco")
    p.add_argument("--solver", choices=SOLVER_CHOICES, default="pnewton")
    p.add_argument("--save-figs-dir", type=str, default=None)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    mpc_koopman_multi_cartpole(
        n_links=args.links,
        model_dir=args.model_dir,
        plant=args.plant,
        solver=args.solver,
        save_figs_dir=args.save_figs_dir,
        show=not args.no_show,
    )
