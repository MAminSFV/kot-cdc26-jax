"""Part 2 of 2 (Bonus Robotics): Closed-loop Koopman MPC on the 4D Cart-Pendulum.

Supports both pure-JAX ``diffrax`` and real **MuJoCo ``mj_step``-in-the-loop** plants.
Compares Linear, Bilinear, GeKo, and KCF from a wide 60 deg tilt + mid-run impulse kick.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from math import pi
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.cartpole import (
    CartPoleLiftSpec,
    CartPoleParams,
    cartpole_mpc_cost,
    compute_cartpole_dare_terminal,
    load_cartpole_bundle,
    step_cartpole,
)
from kot_jax.edmdc import MODEL_NAMES
from kot_jax.mpc import SOLVER_CHOICES, make_mpc_step_solver
from kot_jax.plotting import FORM_COLORS, configure_matplotlib, finalize_figures


@dataclass
class CartPoleMPCRun:
    name: str
    X: jax.Array          # (4, T+1)
    U: jax.Array          # (T,)
    cpu: jax.Array        # (T,) seconds per MPC solve
    ise_theta: float
    ise_total: float
    max_p: float
    recovered: bool
    t_done: int


def run_single_cartpole_mpc(
    name: str,
    model,
    lift_spec: CartPoleLiftSpec,
    params: CartPoleParams,
    *,
    x0: jax.Array,
    Hp: int = 18,
    T_mpc: int = 200,
    impulse_step: int = 90,
    impulse_d_dth: float = 2.0,
    deg_cheb_u: int = 1,
    solver_name: str = "pnewton",
    plant: str = "mujoco",
) -> CartPoleMPCRun:
    u_max = float(params.u_max)
    lb = jnp.full((Hp,), -u_max, dtype=jnp.float64)
    ub = jnp.full((Hp,), u_max, dtype=jnp.float64)

    Q4 = jnp.diag(jnp.array([6.0, 1.5, 50.0, 3.0], dtype=jnp.float64))
    R_u = 0.01
    R_du = 0.002
    _, _, P_term = compute_cartpole_dare_terminal(params, Q4, R_u)

    def cost_fn(u_seq, p0, z0, u_prev):
        return cartpole_mpc_cost(
            u_seq, p0, z0, u_prev, model, params, Q4, P_term, R_u, R_du, deg_cheb_u
        )

    solve_step = make_mpc_step_solver(cost_fn, lb, ub, solver=solver_name, max_iter=60)

    mj_plant = None
    if plant == "mujoco":
        repo_root = Path(__file__).resolve().parent.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from Robotics_CartPole.mujoco_cartpole import MuJoCoCartPolePlant

        mj_plant = MuJoCoCartPolePlant(params)
        x_curr = mj_plant.reset(x0)
    elif plant == "diffrax":
        x_curr = jnp.asarray(x0, dtype=jnp.float64).reshape(4)
    else:
        raise ValueError(f"Unknown plant '{plant}'. Choose 'diffrax' or 'mujoco'.")

    # Warm up JIT once outside timed loop
    u_init = jnp.zeros((Hp,), dtype=jnp.float64)
    u_prev = jnp.asarray(0.0, dtype=jnp.float64)
    _, _ = solve_step(u_init, x_curr[0], lift_spec.lift(x_curr), u_prev)

    X_hist = [x_curr]
    U_hist = []
    cpu_hist = []

    for k in range(T_mpc):
        if k == impulse_step and abs(impulse_d_dth) > 0.0:
            if mj_plant is not None:
                x_curr = mj_plant.apply_impulse(impulse_d_dth)
            else:
                x_curr = x_curr.at[3].add(impulse_d_dth)

        z0 = lift_spec.lift(x_curr)
        t0 = time.perf_counter()
        u_opt, _ = solve_step(u_init, x_curr[0], z0, u_prev)
        u_opt.block_until_ready()
        cpu_hist.append(time.perf_counter() - t0)

        u_app = float(u_opt[0])
        if mj_plant is not None:
            x_next = mj_plant.step(u_app)
        else:
            x_next = step_cartpole(x_curr, u_app, params)

        X_hist.append(x_next)
        U_hist.append(u_app)
        x_curr = x_next
        u_prev = u_opt[0]
        u_init = jnp.concatenate([u_opt[1:], u_opt[-1:]])

    X_arr = jnp.stack(X_hist, axis=1)
    U_arr = jnp.array(U_hist, dtype=jnp.float64)
    cpu_arr = jnp.array(cpu_hist, dtype=jnp.float64)

    ise_theta = float(jnp.sum(X_arr[2] ** 2) * params.Ts)
    ise_total = float(jnp.sum(X_arr[2] ** 2 + 0.1 * X_arr[0] ** 2) * params.Ts)
    max_p = float(jnp.max(jnp.abs(X_arr[0])))
    final_th = float(jnp.max(jnp.abs(X_arr[2, -15:])))
    final_p = float(jnp.max(jnp.abs(X_arr[0, -15:])))
    recovered = bool((final_th < 0.08) and (final_p < 0.40))

    return CartPoleMPCRun(
        name=name,
        X=X_arr,
        U=U_arr,
        cpu=cpu_arr,
        ise_theta=ise_theta,
        ise_total=ise_total,
        max_p=max_p,
        recovered=recovered,
        t_done=T_mpc,
    )


def mpc_koopman_cartpole(
    *,
    model_dir: str | Path = ".",
    plant: str = "mujoco",
    solver: str = "pnewton",
    Hp: int = 18,
    T_mpc: int = 200,
    x0: tuple[float, float, float, float] = (-0.35, 0.0, pi / 3.0, 0.0),
    impulse_step: int = 90,
    impulse_d_dth: float = 2.0,
    save_figs_dir: str | Path | None = None,
    show: bool = True,
) -> tuple[list[CartPoleMPCRun], dict[str, object]]:
    """Run closed-loop MPC comparison across all 4 Koopman forms on the 4D Cart-Pendulum."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    model_path = Path(model_dir) / "koopman_cartpole_model_s1trig.safetensors"
    print(f"[1] Loading Cart-Pendulum bundle from {model_path}...")
    bundle = load_cartpole_bundle(model_path)
    params: CartPoleParams = bundle["cartpole_params"]
    lift_spec: CartPoleLiftSpec = bundle["lift_spec"]
    deg_cheb_u = int(bundle["deg_cheb_u"])
    models = bundle["M_ms"]
    x0_arr = jnp.array(x0, dtype=jnp.float64)

    print(
        f"   Plant        : {plant}\n"
        f"   MPC solver   : JAX autodiff / {solver}\n"
        f"   Horizon      : Hp={Hp}, T_mpc={T_mpc} ({T_mpc * params.Ts:.2f}s)\n"
        f"   Initial tilt : theta0={x0[2]:.3f} rad ({float(jnp.rad2deg(x0[2])):.1f} deg), p0={x0[0]:.2f} m\n"
        f"   Impulse kick : +{impulse_d_dth:.2f} rad/s at step k={impulse_step} (t={impulse_step*params.Ts:.2f}s)"
    )

    runs: list[CartPoleMPCRun] = []
    for name, model in zip(MODEL_NAMES, models):
        print(f"   Running MPC with {name} model...")
        r = run_single_cartpole_mpc(
            name,
            model,
            lift_spec,
            params,
            x0=x0_arr,
            Hp=Hp,
            T_mpc=T_mpc,
            impulse_step=impulse_step,
            impulse_d_dth=impulse_d_dth,
            deg_cheb_u=deg_cheb_u,
            solver_name=solver,
            plant=plant,
        )
        runs.append(r)

    print("\n============================================================")
    print(f"   Cart-Pendulum MPC summary  (plant={plant}, solver={solver})")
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
            axes[0].plot(
                t_ax,
                jnp.clip(jnp.rad2deg(r.X[2]), -220.0, 220.0),
                color=c,
                linewidth=2.0,
                label=f"{r.name} (ISE={r.ise_theta:.2f}, {'OK' if r.recovered else 'FAIL'})",
            )
            axes[1].plot(t_ax, jnp.clip(r.X[0], -5.0, 5.0), color=c, linewidth=1.9, label=r.name)
            axes[2].step(t_ax[:-1], r.U, where="post", color=c, linewidth=1.6, label=r.name)

        for ax in axes:
            ax.axvline(t_kick, color="#d97706", linestyle=":", linewidth=1.6, alpha=0.9)
            ax.grid(True, alpha=0.32)

        axes[0].axhline(0.0, color="k", linestyle="--", linewidth=0.9, alpha=0.6)
        axes[0].set_ylabel(r"Angle $\theta$ [deg] (clipped ±220°)")
        axes[0].set_title(
            f"4D Cart-Pendulum — Koopman MPC ({plant} plant, θ₀={float(jnp.rad2deg(x0[2])):.0f}°, impulse @ t={t_kick:.2f}s)"
        )
        axes[0].legend(loc="upper right", fontsize=8.2, ncol=2)

        axes[1].axhline(0.0, color="k", linestyle="--", linewidth=0.9, alpha=0.6)
        axes[1].set_ylabel(r"Cart position $p$ [m] (clipped ±5 m)")

        axes[2].axhline(params.u_max, color="r", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[2].axhline(-params.u_max, color="r", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[2].set_ylabel("Force $u$ [N]")
        axes[2].set_xlabel("Time [s]")

        finalize_figures([("mpc_closed_loop_cartpole_all4", fig)], save_dir=save_figs_dir, show=show)

    return runs, bundle


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run closed-loop Koopman MPC on 4D Cart-Pendulum.")
    p.add_argument("--model-dir", type=str, default=".")
    p.add_argument("--plant", choices=("diffrax", "mujoco"), default="mujoco")
    p.add_argument("--solver", choices=SOLVER_CHOICES, default="pnewton")
    p.add_argument("--Hp", type=int, default=18)
    p.add_argument("--T-mpc", type=int, default=200)
    p.add_argument("--theta0", type=float, default=pi / 3.0)
    p.add_argument("--impulse-step", type=int, default=90)
    p.add_argument("--impulse-d-dth", type=float, default=2.0)
    p.add_argument("--save-figs-dir", type=str, default=None)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    mpc_koopman_cartpole(
        model_dir=args.model_dir,
        plant=args.plant,
        solver=args.solver,
        Hp=args.Hp,
        T_mpc=args.T_mpc,
        x0=(-0.35, 0.0, args.theta0, 0.0),
        impulse_step=args.impulse_step,
        impulse_d_dth=args.impulse_d_dth,
        save_figs_dir=args.save_figs_dir,
        show=not args.no_show,
    )
