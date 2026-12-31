"""Pure-JAX Koopman MPC powered by Equinox, Optax, and Optimistix.

Replaces hand-coded MATLAB Jacobians and backward adjoint loops with
``jax.value_and_grad`` and ``jax.hessian`` over ``jax.lax.scan`` rollouts.

Supports four 100% pure-JAX JIT-compiled box-constrained NLP solvers:
- ``"pnewton"``          : Levenberg-Marquardt Bertsekas Two-Metric Projected Newton
                           using ``optax.projections.projection_box`` (default).
- ``"optimistix_bfgs"``  : ``optimistix.minimise`` with ``optimistix.BFGS`` over a
                           smooth ``tanh`` box parameterization.
- ``"optimistix_lbfgs"`` : ``optimistix.minimise`` with ``optimistix.LBFGS`` over a
                           smooth ``tanh`` box parameterization.
- ``"optax_lbfgs"``      : ``optax.lbfgs`` with Wolfe zoom line search over a
                           smooth ``tanh`` box parameterization.
"""

from __future__ import annotations

import sys
import time
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import optimistix as optx

from kot_jax.dictionaries import StateLiftSpec, cheb_lift_input
from kot_jax.edmdc import KoopmanModel, predict_step
from kot_jax.ode import DCMotorParams, DuffingMPCParams, step_dcmotor, step_duffing_mpc

jax.config.update("jax_enable_x64", True)

SOLVER_CHOICES = ("pnewton", "optimistix_bfgs", "optimistix_lbfgs", "optax_lbfgs")


# =========================================================================
# Differentiable MPC Cost Functions (Forward Rollout via jax.lax.scan)
# =========================================================================


def duffing_mpc_cost(
    u_seq: jax.Array,
    z0: jax.Array,
    z_ref: jax.Array,
    model: KoopmanModel,
    Q_z_mat: jax.Array,
    R_u: float,
    R_du: float,
    u_prev: jax.Array,
    deg_cheb_u: int,
    Su: float,
) -> jax.Array:
    """Duffing regulation MPC cost (pre-step state penalty + terminal penalty)."""

    def scan_step(carry, uk_phys):
        z_curr, u_km1, j_acc = carry
        dz = z_curr - z_ref
        stage = (
            dz @ (Q_z_mat @ dz)
            + R_u * (uk_phys**2)
            + R_du * ((uk_phys - u_km1) ** 2)
        )
        uk_s = Su * uk_phys
        v_k = cheb_lift_input(uk_s, deg_cheb_u)
        z_next = predict_step(model, z_curr, v_k, uk_s)
        return (z_next, uk_phys, j_acc + stage), None

    (z_term, _, j_stages), _ = jax.lax.scan(
        scan_step, (z0, u_prev, jnp.asarray(0.0, dtype=jnp.float64)), u_seq
    )
    dz_term = z_term - z_ref
    return j_stages + dz_term @ (Q_z_mat @ dz_term)


def dcmotor_mpc_cost(
    u_seq: jax.Array,
    z0: jax.Array,
    r_window: jax.Array,
    model: KoopmanModel,
    H_lift: jax.Array,
    Q_y: float,
    R_u: float,
    R_du: float,
    u_prev_phys: jax.Array,
    deg_cheb_u: int,
    Su: float,
) -> jax.Array:
    """DC motor tracking MPC cost (post-step output penalty on angular velocity ``x2``)."""
    h_vec = H_lift.reshape(-1)

    def scan_step(carry, inputs):
        z_curr, u_km1, j_acc = carry
        uk_phys, r_k = inputs
        uk_s = Su * uk_phys
        v_k = cheb_lift_input(uk_s, deg_cheb_u)
        z_next = predict_step(model, z_curr, v_k, uk_s)
        y_pred = jnp.dot(h_vec, z_next)
        e_y = y_pred - r_k
        stage = (
            Q_y * (e_y**2)
            + R_u * (uk_phys**2)
            + R_du * ((uk_phys - u_km1) ** 2)
        )
        return (z_next, uk_phys, j_acc + stage), None

    (_, _, j_total), _ = jax.lax.scan(
        scan_step,
        (z0, u_prev_phys, jnp.asarray(0.0, dtype=jnp.float64)),
        (u_seq, r_window),
    )
    return j_total


# =========================================================================
# Pure-JAX Box-Constrained NLP Solvers (Projected Newton, Optimistix, Optax)
# =========================================================================


def make_projected_newton_solver(
    cost_fn: Callable[..., jax.Array],
    lb: jax.Array,
    ub: jax.Array,
    *,
    max_iter: int = 100,
    gtol: float = 1e-4,
    xtol: float = 1e-6,
    c1: float = 1e-4,
    max_ls: int = 25,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """JIT-compiled Bertsekas Two-Metric Projected Newton solver with ``optax.projections.projection_box``."""
    val_and_grad = jax.value_and_grad(cost_fn, argnums=0)
    hess_fn = jax.hessian(cost_fn, argnums=0)
    proj_box = lambda v: optax.projections.projection_box(v, lb, ub)

    @jax.jit
    def solve(u_init: jax.Array, *args) -> tuple[jax.Array, jax.Array]:
        u0 = proj_box(u_init)
        f0, g0 = val_and_grad(u0, *args)

        def cond_fn(state):
            u, _f, g, step_norm, it = state
            pg = u - proj_box(u - g)
            pg_norm = jnp.max(jnp.abs(pg))
            return (it < max_iter) & (pg_norm > gtol) & (step_norm > xtol)

        def body_fn(state):
            u, f_val, g, _step_norm, it = state
            pg = u - proj_box(u - g)
            eps_k = jnp.minimum(1e-3, jnp.linalg.norm(pg))

            is_active = ((u <= lb + eps_k) & (g > 0.0)) | ((u >= ub - eps_k) & (g < 0.0))
            is_free = ~is_active
            mask = is_free.astype(jnp.float64)

            H = hess_fn(u, *args)
            H = 0.5 * (H + H.T)
            diag_active = jnp.where(is_active, jnp.maximum(jnp.diag(H), 1.0), 0.0)
            H_block = (mask[:, None] * mask[None, :]) * H + jnp.diag(diag_active)

            eigvals, eigvecs = jnp.linalg.eigh(H_block)
            shift = jnp.maximum(0.0, -jnp.min(eigvals) + 1e-4)
            eigvals_pd = eigvals + shift
            d = -(eigvecs @ ((eigvecs.T @ g) / eigvals_pd))

            # Clip active-bound components before trust-region scaling so large
            # outward multipliers on active bounds cannot shrink free-variable steps.
            d = jnp.where(is_active, jnp.clip(d, lb - u, ub - u), d)
            max_step = 0.15 * jnp.maximum(jnp.max(ub - lb), 1.0)
            d_inf = jnp.max(jnp.abs(d))
            d = jnp.where(d_inf > max_step, d * (max_step / jnp.maximum(d_inf, 1e-12)), d)

            def ls_cond(ls_state):
                alpha, u_tr, f_tr, ls_it = ls_state
                du = u_tr - u
                sufficient = f_tr <= f_val + c1 * jnp.dot(g, du)
                return (~sufficient) & (ls_it < max_ls) & (alpha > 1e-12)

            def ls_body(ls_state):
                alpha, _u_tr, _f_tr, ls_it = ls_state
                alpha_new = 0.5 * alpha
                u_tr = proj_box(u + alpha_new * d)
                f_tr = cost_fn(u_tr, *args)
                return (alpha_new, u_tr, f_tr, ls_it + 1)

            u_trial0 = proj_box(u + d)
            f_trial0 = cost_fn(u_trial0, *args)
            _, u_next, f_next, _ = jax.lax.while_loop(
                ls_cond,
                ls_body,
                (jnp.asarray(1.0, dtype=jnp.float64), u_trial0, f_trial0, 0),
            )
            improved = f_next <= f_val
            u_final = jnp.where(improved, u_next, u)
            f_final, g_final = val_and_grad(u_final, *args)
            step_norm = jnp.where(improved, jnp.max(jnp.abs(u_final - u)), 0.0)
            return (u_final, f_final, g_final, step_norm, it + 1)

        u_opt, f_opt, _, _, _ = jax.lax.while_loop(
            cond_fn, body_fn, (u0, f0, g0, jnp.asarray(jnp.inf, dtype=jnp.float64), 0)
        )
        return u_opt, f_opt

    return solve


def make_optimistix_box_solver(
    cost_fn: Callable[..., jax.Array],
    lb: jax.Array,
    ub: jax.Array,
    *,
    kind: str = "bfgs",
    max_iter: int = 100,
    gtol: float = 1e-5,
    xtol: float = 1e-6,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """JIT-compiled ``optimistix.minimise`` (``BFGS`` or ``LBFGS``) with smooth ``tanh`` box map."""
    mid = 0.5 * (lb + ub)
    half = 0.5 * (ub - lb)
    tol = min(gtol, xtol) * 1e-2
    optx_solver = (
        optx.BFGS(rtol=tol, atol=tol)
        if kind == "bfgs"
        else optx.LBFGS(rtol=tol, atol=tol)
    )

    @jax.jit
    def solve(u_init: jax.Array, *args) -> tuple[jax.Array, jax.Array]:
        u0 = optax.projections.projection_box(u_init, lb, ub)
        # Keep warm-start strictly inside (-0.98, 0.98) so sech^2(theta0) >= 0.04
        # and coordinates can cleanly escape active bounds on subsequent MPC steps.
        ratio = jnp.clip((u0 - mid) / jnp.maximum(half, 1e-12), -0.98, 0.98)
        theta0 = jnp.arctanh(ratio)

        def loss_theta(theta: jax.Array, dyn_args) -> jax.Array:
            u = mid + half * jnp.tanh(theta)
            return cost_fn(u, *dyn_args)

        sol = optx.minimise(
            loss_theta,
            optx_solver,
            theta0,
            args=args,
            max_steps=max_iter,
            throw=False,
        )
        u_opt = optax.projections.projection_box(mid + half * jnp.tanh(sol.value), lb, ub)
        return u_opt, cost_fn(u_opt, *args)

    return solve


def make_optax_lbfgs_box_solver(
    cost_fn: Callable[..., jax.Array],
    lb: jax.Array,
    ub: jax.Array,
    *,
    max_iter: int = 100,
    gtol: float = 1e-5,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """JIT-compiled ``optax.lbfgs`` solver over a smooth ``tanh`` box parameterization."""
    mid = 0.5 * (lb + ub)
    half = 0.5 * (ub - lb)
    optimizer = optax.lbfgs()
    grad_u_fn = jax.grad(cost_fn, argnums=0)
    proj_box = lambda v: optax.projections.projection_box(v, lb, ub)

    @jax.jit
    def solve(u_init: jax.Array, *args) -> tuple[jax.Array, jax.Array]:
        u0 = proj_box(u_init)
        ratio = jnp.clip((u0 - mid) / jnp.maximum(half, 1e-12), -0.98, 0.98)
        theta0 = jnp.arctanh(ratio)

        def loss_theta(theta: jax.Array) -> jax.Array:
            return cost_fn(mid + half * jnp.tanh(theta), *args)

        vg_from_state = optax.value_and_grad_from_state(loss_theta)
        opt_state0 = optimizer.init(theta0)
        v0, g0 = vg_from_state(theta0, state=opt_state0)

        def cond_fn(carry):
            th, _st, _v, g, it = carry
            u_curr = proj_box(mid + half * jnp.tanh(th))
            gu = grad_u_fn(u_curr, *args)
            pg_u = jnp.max(jnp.abs(u_curr - proj_box(u_curr - gu)))
            return (it < max_iter) & (pg_u > gtol) & (jnp.max(jnp.abs(g)) > 1e-12)

        def body_fn(carry):
            th, st, v, g, it = carry
            updates, st_new = optimizer.update(
                g, st, th, value=v, grad=g, value_fn=loss_theta
            )
            th_new = optax.apply_updates(th, updates)
            v_new, g_new = vg_from_state(th_new, state=st_new)
            return (th_new, st_new, v_new, g_new, it + 1)

        theta_opt, _, _, _, _ = jax.lax.while_loop(
            cond_fn, body_fn, (theta0, opt_state0, v0, g0, 0)
        )
        u_opt = optax.projections.projection_box(mid + half * jnp.tanh(theta_opt), lb, ub)
        return u_opt, cost_fn(u_opt, *args)

    return solve


def make_mpc_step_solver(
    cost_fn: Callable[..., jax.Array],
    lb: jax.Array,
    ub: jax.Array,
    *,
    solver: str = "pnewton",
    max_iter: int = 100,
    gtol: float = 1e-4,
    xtol: float = 1e-6,
) -> Callable[..., tuple[jax.Array, float]]:
    """Build a reusable JIT-compiled per-step MPC NLP solver for ``cost_fn(u, *args)``."""
    solver_norm = solver.lower().strip()
    if solver_norm in ("pnewton", "jax_pnewton"):
        raw_solve = make_projected_newton_solver(
            cost_fn, lb, ub, max_iter=max_iter, gtol=gtol, xtol=xtol
        )
    elif solver_norm == "optimistix_bfgs":
        raw_solve = make_optimistix_box_solver(
            cost_fn, lb, ub, kind="bfgs", max_iter=max_iter, gtol=gtol, xtol=xtol
        )
    elif solver_norm == "optimistix_lbfgs":
        raw_solve = make_optimistix_box_solver(
            cost_fn, lb, ub, kind="lbfgs", max_iter=max_iter, gtol=gtol, xtol=xtol
        )
    elif solver_norm == "optax_lbfgs":
        raw_solve = make_optax_lbfgs_box_solver(
            cost_fn, lb, ub, max_iter=max_iter, gtol=gtol
        )
    else:
        raise ValueError(
            f"Unknown solver '{solver}'. Expected one of {SOLVER_CHOICES}."
        )

    def solve_step(u_init: jax.Array, *args) -> tuple[jax.Array, float]:
        u_opt, f_opt = raw_solve(u_init, *args)
        jax.block_until_ready(u_opt)
        return u_opt, float(f_opt)

    return solve_step


# =========================================================================
# Closed-Loop MPC Runners (Pure jax.Array Results via Equinox)
# =========================================================================


class MPCRunResult(eqx.Module):
    X: jax.Array      # (2, t_done + 1) physical states
    U: jax.Array      # (t_done,) physical inputs
    cpu: jax.Array    # (t_done,) per-step solve time [s]
    J: jax.Array      # (t_done,) optimal cost values
    ise: float = eqx.field(static=True)
    label: str = eqx.field(static=True)
    t_done: int = eqx.field(static=True)
    R: jax.Array | None = None  # (t_done,) reference log (DC motor)


def _check_slow_safeguards(
    *,
    t: int,
    T_mpc: int,
    cpu_list: list[float],
    slow_iter_thresh_s: float,
    cumulative_thresh_s: float,
    cum_warned: bool,
    interactive: bool,
) -> tuple[bool, bool]:
    """Check per-iteration and cumulative safeguards matching MATLAB Part 2 scripts."""
    if not interactive:
        return False, cum_warned

    if t == 0 and cpu_list[0] > slow_iter_thresh_s:
        est_total = cpu_list[0] * T_mpc
        print("\n   *** SLOW MPC WARNING (per-iteration) ***")
        print(f"   Iteration 1 took {cpu_list[0]:.2f} s (threshold {slow_iter_thresh_s:.1f} s).")
        print(f"   At this pace the full {T_mpc}-step run will take ~{est_total / 60:.1f} minutes.")
        ans = input("   Continue? [y/n] : ").strip().lower()
        if ans != "y":
            print(f"   User aborted. Returning partial results ({t + 1} step done).")
            return True, cum_warned
        print("   Continuing...")

    cum_elapsed = sum(cpu_list)
    if (not cum_warned) and cum_elapsed > cumulative_thresh_s:
        cum_warned = True
        steps_left = T_mpc - (t + 1)
        mean_so_far = cum_elapsed / (t + 1)
        est_rem = steps_left * mean_so_far
        print("\n   *** SLOW MPC WARNING (cumulative) ***")
        print(
            f"   {t + 1} / {T_mpc} steps done in {cum_elapsed:.1f} s "
            f"(threshold {cumulative_thresh_s:.1f} s)."
        )
        print(
            f"   Mean per-step so far: {mean_so_far:.2f} s.  "
            f"Estimated remaining: ~{est_rem / 60:.1f} min."
        )
        ans = input("   Continue? [y/n] : ").strip().lower()
        if ans != "y":
            print(f"   User aborted. Returning partial results ({t + 1} steps done).")
            return True, cum_warned
        print("   Continuing (no further cumulative prompts this run)...")

    return False, cum_warned


def run_mpc_duffing(
    model: KoopmanModel,
    *,
    x0_mpc: jax.Array,
    z_ref_mpc: jax.Array,
    Q_z_mat: jax.Array,
    R_u: float,
    R_du: float,
    Hp: int,
    T_mpc: int,
    u_max_phys: float,
    params: DuffingMPCParams,
    lift_spec: StateLiftSpec,
    deg_cheb_u: int,
    Su: float,
    label: str,
    solver: str = "pnewton",
    max_iter: int = 100,
    slow_iter_thresh_s: float = 60.0,
    cumulative_thresh_s: float = 300.0,
    interactive: bool | None = None,
    warmup_jit: bool = True,
) -> MPCRunResult:
    """Run closed-loop regulation MPC for the forced Duffing oscillator."""
    if interactive is None:
        interactive = sys.stdin.isatty()

    lb = jnp.full((Hp,), -u_max_phys, dtype=jnp.float64)
    ub = jnp.full((Hp,), u_max_phys, dtype=jnp.float64)

    def cost_fn(u_seq, z0, u_prev):
        return duffing_mpc_cost(
            u_seq, z0, z_ref_mpc, model, Q_z_mat, R_u, R_du, u_prev, deg_cheb_u, Su
        )

    step_solver = make_mpc_step_solver(cost_fn, lb, ub, solver=solver, max_iter=max_iter)

    x_curr = jnp.asarray(x0_mpc, dtype=jnp.float64).reshape(2)
    u_init = jnp.zeros((Hp,), dtype=jnp.float64)
    if warmup_jit:
        z_warm = lift_spec.lift(x_curr)
        _ = step_solver(u_init, z_warm, jnp.asarray(0.0, dtype=jnp.float64))

    X_hist: list[jax.Array] = [x_curr]
    U_hist: list[float] = []
    J_hist: list[float] = []
    cpu_hist: list[float] = []

    u_prev = jnp.asarray(0.0, dtype=jnp.float64)
    t_done = 0
    cum_warned = False

    for t in range(T_mpc):
        z0_t = lift_spec.lift(x_curr)
        t0 = time.perf_counter()
        u_opt, J_opt = step_solver(u_init, z0_t, u_prev)
        cpu_hist.append(time.perf_counter() - t0)

        u0_arr = u_opt[0]
        u0 = float(u0_arr)
        U_hist.append(u0)
        J_hist.append(J_opt)
        x_curr = step_duffing_mpc(x_curr, u0_arr, params)
        X_hist.append(x_curr)

        u_init = jnp.concatenate([u_opt[1:], u_opt[-1:]])
        u_prev = u0_arr
        t_done = t + 1

        abort, cum_warned = _check_slow_safeguards(
            t=t,
            T_mpc=T_mpc,
            cpu_list=cpu_hist,
            slow_iter_thresh_s=slow_iter_thresh_s,
            cumulative_thresh_s=cumulative_thresh_s,
            cum_warned=cum_warned,
            interactive=interactive,
        )
        if abort:
            break

    X_cl = jnp.stack(X_hist, axis=1)
    U_cl = jnp.array(U_hist, dtype=jnp.float64)
    J_cl = jnp.array(J_hist, dtype=jnp.float64)
    cpu_arr = jnp.array(cpu_hist, dtype=jnp.float64)
    ise_track = float(params.Ts * jnp.sum(X_cl[:, :-1] ** 2)) if t_done > 0 else 0.0

    return MPCRunResult(
        X=X_cl,
        U=U_cl,
        cpu=cpu_arr,
        J=J_cl,
        ise=ise_track,
        label=label,
        t_done=t_done,
    )


def run_mpc_dcmotor(
    model: KoopmanModel,
    *,
    x0_mpc_phys: jax.Array,
    H_lift: jax.Array,
    Q_y: float,
    R_u: float,
    R_du: float,
    Hp: int,
    T_mpc: int,
    u_max_phys: float,
    params: DCMotorParams,
    lift_spec: StateLiftSpec,
    deg_cheb_u: int,
    ref_fun: Callable[[jax.Array], jax.Array],
    label: str,
    solver: str = "pnewton",
    max_iter: int = 100,
    slow_iter_thresh_s: float = 60.0,
    cumulative_thresh_s: float = 300.0,
    interactive: bool | None = None,
    warmup_jit: bool = True,
) -> MPCRunResult:
    """Run closed-loop angular-velocity tracking MPC for the nonlinear DC motor."""
    if interactive is None:
        interactive = sys.stdin.isatty()

    lb = jnp.full((Hp,), -u_max_phys, dtype=jnp.float64)
    ub = jnp.full((Hp,), u_max_phys, dtype=jnp.float64)
    Sx = params.Sx

    def cost_fn(u_seq, z0, r_window, u_prev_phys):
        return dcmotor_mpc_cost(
            u_seq, z0, r_window, model, H_lift, Q_y, R_u, R_du, u_prev_phys, deg_cheb_u, params.Su
        )

    step_solver = make_mpc_step_solver(cost_fn, lb, ub, solver=solver, max_iter=max_iter)

    x_curr = jnp.asarray(x0_mpc_phys, dtype=jnp.float64).reshape(2)
    u_init = jnp.zeros((Hp,), dtype=jnp.float64)
    offsets = jnp.arange(1, Hp + 1, dtype=jnp.float64) * params.Ts
    if warmup_jit:
        z_warm = lift_spec.lift(Sx @ x_curr)
        r_warm = ref_fun(offsets)
        _ = step_solver(u_init, z_warm, r_warm, jnp.asarray(0.0, dtype=jnp.float64))

    X_hist: list[jax.Array] = [x_curr]
    U_hist: list[float] = []
    J_hist: list[float] = []
    cpu_hist: list[float] = []
    R_hist: list[float] = []

    u_prev_phys = jnp.asarray(0.0, dtype=jnp.float64)
    t_done = 0
    cum_warned = False

    for t in range(T_mpc):
        z0_t = lift_spec.lift(Sx @ x_curr)
        r_window = ref_fun(t * params.Ts + offsets)

        t0 = time.perf_counter()
        u_opt, J_opt = step_solver(u_init, z0_t, r_window, u_prev_phys)
        cpu_hist.append(time.perf_counter() - t0)

        u0_arr = u_opt[0]
        u0_phys = float(u0_arr)
        U_hist.append(u0_phys)
        J_hist.append(J_opt)
        R_hist.append(float(r_window[0]))
        x_curr = step_dcmotor(x_curr, u0_arr, params)
        X_hist.append(x_curr)

        u_init = jnp.concatenate([u_opt[1:], u_opt[-1:]])
        u_prev_phys = u0_arr
        t_done = t + 1

        abort, cum_warned = _check_slow_safeguards(
            t=t,
            T_mpc=T_mpc,
            cpu_list=cpu_hist,
            slow_iter_thresh_s=slow_iter_thresh_s,
            cumulative_thresh_s=cumulative_thresh_s,
            cum_warned=cum_warned,
            interactive=interactive,
        )
        if abort:
            break

    X_phys = jnp.stack(X_hist, axis=1)
    U_phys = jnp.array(U_hist, dtype=jnp.float64)
    J_cl = jnp.array(J_hist, dtype=jnp.float64)
    cpu_arr = jnp.array(cpu_hist, dtype=jnp.float64)
    R_log = jnp.array(R_hist, dtype=jnp.float64)

    if t_done > 0:
        x2_phys = X_phys[1, 1:]
        ise_track = float(params.Ts * jnp.sum((x2_phys - R_log) ** 2))
    else:
        ise_track = 0.0

    return MPCRunResult(
        X=X_phys,
        U=U_phys,
        cpu=cpu_arr,
        J=J_cl,
        ise=ise_track,
        label=label,
        t_done=t_done,
        R=R_log,
    )
