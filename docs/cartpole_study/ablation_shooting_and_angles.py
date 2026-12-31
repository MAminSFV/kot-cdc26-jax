"""Controlled ablation: Prestabilized vs. Raw Open-Loop Shooting, Angle Regime, and DARE LQR.

Compares Linear, Bilinear, GeKo, KCF, and pure DARE LQR (c = 0) across the 4D Single,
6D Double, and 8D Triple Cart-Pendulum benchmarks using either real MuJoCo ``mj_step``
physics (requires ``uv sync --extra viz``) or the pure-JAX ``diffrax`` plant.

Examples:
    # Run using trained .safetensors bundles in the repository root:
    uv run python docs/cartpole_study/ablation_shooting_and_angles.py

    # Automatically train any missing .safetensors bundles and save JSON results:
    uv run python docs/cartpole_study/ablation_shooting_and_angles.py \\
        --train-missing --output-json outputs/ablation_shooting_and_angles.json

    # Run with pure-JAX diffrax plant (no MuJoCo required):
    uv run python docs/cartpole_study/ablation_shooting_and_angles.py --plant diffrax
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.cartpole import (
    CartPoleLiftSpec,
    CartPoleParams,
    cartpole_mpc_cost,
    compute_cartpole_dare_terminal,
    load_cartpole_bundle,
    step_cartpole,
)
from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import MODEL_NAMES, predict_step
from kot_jax.mpc import SOLVER_CHOICES, make_mpc_step_solver
from kot_jax.multi_cartpole import (
    MultiCartPoleLiftSpec,
    MultiCartPoleParams,
    compute_multi_cartpole_dare,
    load_multi_cartpole_bundle,
    step_multi_cartpole,
)
from Robotics_CartPole.mpc_koopman_cartpole import run_single_cartpole_mpc
from Robotics_CartPole.mpc_koopman_multi_cartpole import (
    default_mpc_config,
    run_single_multi_cartpole_mpc,
)

BUNDLE_SINGLE = "koopman_cartpole_model_s1trig.safetensors"
BUNDLE_DOUBLE = "koopman_double_cartpole_s1trig.safetensors"
BUNDLE_TRIPLE = "koopman_triple_cartpole_s1trig.safetensors"


def _resolve_single_plant(plant: str, params: CartPoleParams):
    if plant == "mujoco":
        try:
            from Robotics_CartPole.mujoco_cartpole import MuJoCoCartPolePlant
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo is not installed. Run `uv sync --extra viz` or pass `--plant diffrax`."
            ) from exc
        return MuJoCoCartPolePlant(params)
    if plant == "diffrax":
        return None
    raise ValueError(f"Unknown plant '{plant}'. Choose 'mujoco' or 'diffrax'.")


def _resolve_multi_plant(plant: str, params: MultiCartPoleParams):
    if plant == "mujoco":
        try:
            from Robotics_CartPole.mujoco_multi_cartpole import MuJoCoMultiCartPolePlant
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo is not installed. Run `uv sync --extra viz` or pass `--plant diffrax`."
            ) from exc
        return MuJoCoMultiCartPolePlant(params)
    if plant == "diffrax":
        return None
    raise ValueError(f"Unknown plant '{plant}'. Choose 'mujoco' or 'diffrax'.")


def _summarize(
    case: str,
    model: str,
    X: jax.Array,
    cpu: jax.Array | None,
    Ts: float,
    n_links: int,
    rail_lim: float,
    end_win: int,
    end_th_lim_deg: float,
    end_p_lim: float,
) -> dict:
    th_all = X[2 : 2 + n_links, :]
    ise_theta = float(jnp.sum(th_all**2) * Ts)
    max_p = float(jnp.max(jnp.abs(X[0])))
    max_abs_theta_deg = float(jnp.rad2deg(jnp.max(jnp.abs(th_all))))
    end_max_th_deg = float(jnp.rad2deg(jnp.max(jnp.abs(th_all[:, -end_win:]))))
    end_max_p = float(jnp.max(jnp.abs(X[0, -end_win:])))
    finite = bool(jnp.all(jnp.isfinite(X)))
    recovered = bool(
        finite
        and (end_max_th_deg < end_th_lim_deg)
        and (end_max_p < end_p_lim)
        and (max_p < rail_lim)
    )
    mean_cpu_ms = float(jnp.mean(cpu) * 1000.0) if cpu is not None and len(cpu) > 0 else 0.0
    return {
        "case": case,
        "model": model,
        "recovered": recovered,
        "finite": finite,
        "ise_theta": round(ise_theta, 4) if math.isfinite(ise_theta) else None,
        "max_p": round(max_p, 2) if math.isfinite(max_p) else None,
        "max_abs_theta_deg": round(max_abs_theta_deg, 2) if math.isfinite(max_abs_theta_deg) else None,
        "end_max_th_deg": round(end_max_th_deg, 2) if math.isfinite(end_max_th_deg) else None,
        "end_max_p": round(end_max_p, 2) if math.isfinite(end_max_p) else None,
        "mean_cpu_ms": round(mean_cpu_ms, 3),
    }


def _single_prestabilized_cost(
    c_seq: jax.Array,
    p0: jax.Array,
    z0: jax.Array,
    model,
    params: CartPoleParams,
    Q4: jax.Array,
    P_term: jax.Array,
    K_lqr: jax.Array,
    R_u: float,
    R_c: float,
    deg_cheb_u: int,
) -> jax.Array:
    Su = float(params.Su)
    u_max = float(params.u_max)
    Ts = float(params.Ts)
    dp_sc = float(params.dp_scale)
    dth_sc = float(params.dth_scale)

    def scan_step(carry, ck):
        pk, zk, j_acc = carry
        e4 = jnp.array([pk, zk[1] * dp_sc, zk[2], zk[3] * dth_sc], dtype=jnp.float64)
        uk = u_max * jnp.tanh((-jnp.dot(K_lqr, e4) + ck) / u_max)
        stage = e4 @ (Q4 @ e4) + R_u * (uk**2) + R_c * (ck**2)
        us = Su * uk
        v_k = cheb_lift_input(us, deg_cheb_u)
        z_next = predict_step(model, zk, v_k, us)
        p_next = pk + 0.5 * Ts * (zk[1] + z_next[1]) * dp_sc
        return (p_next, z_next, j_acc + stage), None

    (p_term, z_term, j_stages), _ = jax.lax.scan(
        scan_step, (p0, z0, jnp.asarray(0.0, dtype=jnp.float64)), c_seq
    )
    e_term = jnp.array(
        [p_term, z_term[1] * dp_sc, z_term[2], z_term[3] * dth_sc], dtype=jnp.float64
    )
    return j_stages + e_term @ (P_term @ e_term)


def run_single_prestabilized(
    case: str,
    model_name: str,
    model,
    lift_spec: CartPoleLiftSpec,
    params: CartPoleParams,
    Q4: jax.Array,
    P_term: jax.Array,
    K_lqr: jax.Array,
    *,
    x0: jax.Array,
    plant: str = "mujoco",
    solver: str = "pnewton",
    Hp: int = 18,
    T_mpc: int = 200,
    impulse_step: int = 90,
    impulse_d_dth: float = 2.0,
    R_u: float = 0.01,
    R_c: float = 2e-4,
    deg_cheb_u: int = 1,
    max_iter: int = 30,
) -> dict:
    u_max = float(params.u_max)
    c_max = 1.5 * u_max
    lb = jnp.full((Hp,), -c_max, dtype=jnp.float64)
    ub = jnp.full((Hp,), c_max, dtype=jnp.float64)

    def cost_fn(c_seq, p0, z0):
        return _single_prestabilized_cost(
            c_seq, p0, z0, model, params, Q4, P_term, K_lqr, R_u, R_c, deg_cheb_u
        )

    solve_step = make_mpc_step_solver(cost_fn, lb, ub, solver=solver, max_iter=max_iter)
    mj_plant = _resolve_single_plant(plant, params)
    x_curr = mj_plant.reset(x0) if mj_plant is not None else jnp.asarray(x0, dtype=jnp.float64).reshape(4)

    c_init = jnp.zeros((Hp,), dtype=jnp.float64)
    _, _ = solve_step(c_init, x_curr[0], lift_spec.lift(x_curr))

    X_hist = [x_curr]
    cpu_hist = []
    for k in range(T_mpc):
        if k == impulse_step and abs(impulse_d_dth) > 0.0:
            x_curr = mj_plant.apply_impulse(impulse_d_dth) if mj_plant is not None else x_curr.at[3].add(impulse_d_dth)
        z0 = lift_spec.lift(x_curr)
        t0 = time.perf_counter()
        c_opt, _ = solve_step(c_init, x_curr[0], z0)
        c_opt.block_until_ready()
        cpu_hist.append(time.perf_counter() - t0)
        if not bool(jnp.all(jnp.isfinite(c_opt))):
            row = _summarize(case, model_name, jnp.stack(X_hist, axis=1), jnp.array(cpu_hist), params.Ts, 1, 2.5, 15, math.degrees(0.08), 0.40)
            row["recovered"] = False
            row["status"] = "DIVERGED_SOLVER"
            return row
        u_app = float(u_max * jnp.tanh((-jnp.dot(K_lqr, x_curr) + c_opt[0]) / u_max))
        x_next = mj_plant.step(u_app) if mj_plant is not None else step_cartpole(x_curr, u_app, params)
        if not bool(jnp.all(jnp.isfinite(x_next))):
            row = _summarize(case, model_name, jnp.stack(X_hist, axis=1), jnp.array(cpu_hist), params.Ts, 1, 2.5, 15, math.degrees(0.08), 0.40)
            row["recovered"] = False
            row["status"] = "DIVERGED_PLANT"
            return row
        X_hist.append(x_next)
        x_curr = x_next
        c_init = jnp.concatenate([c_opt[1:], jnp.zeros((1,), dtype=jnp.float64)])

    X_arr = jnp.stack(X_hist, axis=1)
    row = _summarize(case, model_name, X_arr, jnp.array(cpu_hist), params.Ts, 1, 2.5, 15, math.degrees(0.08), 0.40)
    final_th = float(jnp.max(jnp.abs(X_arr[2, -15:])))
    final_p = float(jnp.max(jnp.abs(X_arr[0, -15:])))
    row["recovered"] = bool((final_th < 0.08) and (final_p < 0.40))
    return row


def run_single_lqr(
    case: str,
    params: CartPoleParams,
    K_lqr: jax.Array,
    *,
    x0: jax.Array,
    plant: str = "mujoco",
    T_mpc: int = 200,
    impulse_step: int = 90,
    impulse_d_dth: float = 2.0,
) -> dict:
    u_max = float(params.u_max)
    mj_plant = _resolve_single_plant(plant, params)
    x_curr = mj_plant.reset(x0) if mj_plant is not None else jnp.asarray(x0, dtype=jnp.float64).reshape(4)
    X_hist = [x_curr]
    for k in range(T_mpc):
        if k == impulse_step and abs(impulse_d_dth) > 0.0:
            x_curr = mj_plant.apply_impulse(impulse_d_dth) if mj_plant is not None else x_curr.at[3].add(impulse_d_dth)
        u_app = float(u_max * jnp.tanh((-jnp.dot(K_lqr, x_curr)) / u_max))
        x_curr = mj_plant.step(u_app) if mj_plant is not None else step_cartpole(x_curr, u_app, params)
        X_hist.append(x_curr)
    X_arr = jnp.stack(X_hist, axis=1)
    row = _summarize(case, "DARE_LQR(c=0)", X_arr, None, params.Ts, 1, 2.5, 15, math.degrees(0.08), 0.40)
    final_th = float(jnp.max(jnp.abs(X_arr[2, -15:])))
    final_p = float(jnp.max(jnp.abs(X_arr[0, -15:])))
    row["recovered"] = bool((final_th < 0.08) and (final_p < 0.40))
    return row


def _multi_raw_cost(
    u_seq: jax.Array,
    p0: jax.Array,
    z0: jax.Array,
    u_prev0: jax.Array,
    model,
    params: MultiCartPoleParams,
    Q: jax.Array,
    P_term: jax.Array,
    R_u: float,
    R_du: float,
    deg_cheb_u: int,
) -> jax.Array:
    N = params.n_links
    Su = float(params.Su)
    Ts = float(params.Ts)
    dp_sc = float(params.dp_scale)
    dth_sc = float(params.dth_scale)

    def _decode(pk: jax.Array, zk: jax.Array) -> jax.Array:
        return jnp.concatenate(
            [
                jnp.array([pk, zk[1] * dp_sc], dtype=jnp.float64),
                zk[2 : 2 + N],
                zk[2 + N : 2 + 2 * N] * dth_sc,
            ]
        )

    def scan_step(carry, uk_phys):
        pk, zk, u_km1, j_acc = carry
        e = _decode(pk, zk)
        stage = e @ (Q @ e) + R_u * (uk_phys**2) + R_du * ((uk_phys - u_km1) ** 2)
        us = Su * uk_phys
        v_k = cheb_lift_input(us, deg_cheb_u)
        z_next = predict_step(model, zk, v_k, us)
        p_next = pk + 0.5 * Ts * (zk[1] + z_next[1]) * dp_sc
        return (p_next, z_next, uk_phys, j_acc + stage), None

    (p_term, z_term, _, j_stages), _ = jax.lax.scan(
        scan_step,
        (p0, z0, u_prev0, jnp.asarray(0.0, dtype=jnp.float64)),
        u_seq,
    )
    e_term = _decode(p_term, z_term)
    return j_stages + e_term @ (P_term @ e_term)


def run_multi_raw(
    case: str,
    model_name: str,
    model,
    lift_spec: MultiCartPoleLiftSpec,
    params: MultiCartPoleParams,
    Q_diag: tuple[float, ...],
    R_u: float,
    *,
    x0: jax.Array,
    plant: str = "mujoco",
    solver: str = "pnewton",
    Hp: int,
    T_mpc: int,
    impulse_step: int,
    impulse_joint: int,
    impulse_d_dth: float,
    R_du: float = 0.002,
    deg_cheb_u: int = 1,
    max_iter: int = 60,
) -> dict:
    N = params.n_links
    u_max = float(params.u_max)
    lb = jnp.full((Hp,), -u_max, dtype=jnp.float64)
    ub = jnp.full((Hp,), u_max, dtype=jnp.float64)
    Q = jnp.diag(jnp.array(Q_diag, dtype=jnp.float64))
    _, _, P_term, _ = compute_multi_cartpole_dare(params, Q, R_u)

    def cost_fn(u_seq, p0, z0, u_prev):
        return _multi_raw_cost(
            u_seq, p0, z0, u_prev, model, params, Q, P_term, R_u, R_du, deg_cheb_u
        )

    solve_step = make_mpc_step_solver(cost_fn, lb, ub, solver=solver, max_iter=max_iter)
    mj_plant = _resolve_multi_plant(plant, params)
    x_curr = mj_plant.reset(x0) if mj_plant is not None else jnp.asarray(x0, dtype=jnp.float64).reshape(params.state_dim)

    u_init = jnp.zeros((Hp,), dtype=jnp.float64)
    u_prev = jnp.asarray(0.0, dtype=jnp.float64)
    _, _ = solve_step(u_init, x_curr[0], lift_spec.lift(x_curr), u_prev)

    kick_vel_idx = 2 + N + (int(impulse_joint) - 1)
    X_hist = [x_curr]
    cpu_hist = []
    for k in range(T_mpc):
        if k == impulse_step and abs(impulse_d_dth) > 0.0:
            x_curr = mj_plant.apply_impulse(impulse_joint, impulse_d_dth) if mj_plant is not None else x_curr.at[kick_vel_idx].add(impulse_d_dth)
        z0 = lift_spec.lift(x_curr)
        t0 = time.perf_counter()
        u_opt, _ = solve_step(u_init, x_curr[0], z0, u_prev)
        u_opt.block_until_ready()
        cpu_hist.append(time.perf_counter() - t0)
        if not bool(jnp.all(jnp.isfinite(u_opt))):
            row = _summarize(case, model_name, jnp.stack(X_hist, axis=1), jnp.array(cpu_hist), params.Ts, N, 2.5, 20, 4.0, 0.45)
            row["recovered"] = False
            row["status"] = "DIVERGED_SOLVER"
            return row
        u_app = float(u_opt[0])
        x_next = mj_plant.step(u_app) if mj_plant is not None else step_multi_cartpole(x_curr, u_app, params)
        if not bool(jnp.all(jnp.isfinite(x_next))):
            row = _summarize(case, model_name, jnp.stack(X_hist, axis=1), jnp.array(cpu_hist), params.Ts, N, 2.5, 20, 4.0, 0.45)
            row["recovered"] = False
            row["status"] = "DIVERGED_PLANT"
            return row
        X_hist.append(x_next)
        x_curr = x_next
        u_prev = u_opt[0]
        u_init = jnp.concatenate([u_opt[1:], u_opt[-1:]])

    X_arr = jnp.stack(X_hist, axis=1)
    return _summarize(case, model_name, X_arr, jnp.array(cpu_hist), params.Ts, N, 2.5, 20, 4.0, 0.45)


def run_multi_lqr(
    case: str,
    params: MultiCartPoleParams,
    Q_diag: tuple[float, ...],
    R_u: float,
    *,
    x0: jax.Array,
    plant: str = "mujoco",
    T_mpc: int,
    impulse_step: int,
    impulse_joint: int,
    impulse_d_dth: float,
) -> dict:
    u_max = float(params.u_max)
    Q = jnp.diag(jnp.array(Q_diag, dtype=jnp.float64))
    _, _, _, K_lqr = compute_multi_cartpole_dare(params, Q, R_u)
    mj_plant = _resolve_multi_plant(plant, params)
    x_curr = mj_plant.reset(x0) if mj_plant is not None else jnp.asarray(x0, dtype=jnp.float64).reshape(params.state_dim)
    kick_vel_idx = 2 + params.n_links + (int(impulse_joint) - 1)
    X_hist = [x_curr]
    for k in range(T_mpc):
        if k == impulse_step and abs(impulse_d_dth) > 0.0:
            x_curr = mj_plant.apply_impulse(impulse_joint, impulse_d_dth) if mj_plant is not None else x_curr.at[kick_vel_idx].add(impulse_d_dth)
        u_app = float(u_max * jnp.tanh((-jnp.dot(K_lqr, x_curr)) / u_max))
        x_curr = mj_plant.step(u_app) if mj_plant is not None else step_multi_cartpole(x_curr, u_app, params)
        X_hist.append(x_curr)
    X_arr = jnp.stack(X_hist, axis=1)
    return _summarize(case, "DARE_LQR(c=0)", X_arr, None, params.Ts, params.n_links, 2.5, 20, 4.0, 0.45)


def _ensure_bundles(models_dir: Path, train_missing: bool) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    missing = [b for b in (BUNDLE_SINGLE, BUNDLE_DOUBLE, BUNDLE_TRIPLE) if not (models_dir / b).exists()]
    if not missing:
        return
    if not train_missing:
        raise FileNotFoundError(
            f"Missing model bundle(s) in {models_dir}: {missing}. "
            "Pass `--train-missing` or run the `learn_koopman_*.py` scripts first."
        )
    if BUNDLE_SINGLE in missing:
        from Robotics_CartPole.learn_koopman_cartpole import learn_koopman_cartpole

        print(f"[train] Generating missing {BUNDLE_SINGLE} in {models_dir}...")
        learn_koopman_cartpole(output_dir=models_dir, show=False)
    for n_links, bname in [(2, BUNDLE_DOUBLE), (3, BUNDLE_TRIPLE)]:
        if bname in missing:
            from Robotics_CartPole.learn_koopman_multi_cartpole import learn_koopman_multi_cartpole

            print(f"[train] Generating missing {bname} in {models_dir}...")
            learn_koopman_multi_cartpole(n_links=n_links, output_dir=models_dir, show=False)


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Case':<26} {'Model':<15} {'Rec':<4} {'ISE_th':>10} {'max|p|':>8} {'max|th|':>9} {'end|th|':>9} {'cpu_ms':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        rec = "YES" if r["recovered"] else ("DIV" if r.get("status") else "NO")
        ise = f"{r['ise_theta']:.4f}" if r["ise_theta"] is not None else "NaN"
        mp = f"{r['max_p']:.2f}" if r["max_p"] is not None else "NaN"
        mt = f"{r['max_abs_theta_deg']:.2f}" if r["max_abs_theta_deg"] is not None else "NaN"
        et = f"{r['end_max_th_deg']:.2f}" if r["end_max_th_deg"] is not None else "NaN"
        print(f"{r['case']:<26} {r['model']:<15} {rec:<4} {ise:>10} {mp:>8} {mt:>9} {et:>9} {r['mean_cpu_ms']:>7.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled shooting, angle-regime, and DARE LQR ablation for 4D/6D/8D Cart-Pendulums."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT,
        help="Directory containing trained .safetensors bundles (default: repository root).",
    )
    parser.add_argument(
        "--plant",
        choices=("mujoco", "diffrax"),
        default="mujoco",
        help="Closed-loop physics plant (default: mujoco; requires `uv sync --extra viz`).",
    )
    parser.add_argument(
        "--solver",
        choices=SOLVER_CHOICES,
        default="pnewton",
        help="Pure-JAX box-constrained MPC solver (default: pnewton).",
    )
    parser.add_argument(
        "--train-missing",
        action="store_true",
        help="Automatically train any missing .safetensors bundle(s) in --models-dir.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON ablation results.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    models_dir = args.models_dir.resolve()
    _ensure_bundles(models_dir, args.train_missing)

    results: dict[str, list[dict]] = {"single": [], "double": [], "triple": []}

    # ---------- SINGLE CART-PENDULUM (4D) ----------
    sb = load_cartpole_bundle(models_dir / BUNDLE_SINGLE)
    s_params: CartPoleParams = sb["cartpole_params"]
    s_lift: CartPoleLiftSpec = sb["lift_spec"]
    s_deg = int(sb["deg_cheb_u"])
    s_models = sb["M_ms"]
    Q4 = jnp.diag(jnp.array([6.0, 1.5, 50.0, 3.0], dtype=jnp.float64))
    R_u_s = 0.01
    A_lin, B_lin, P_s = compute_cartpole_dare_terminal(s_params, Q4, R_u_s)
    K_s = jnp.linalg.solve(
        jnp.array([[R_u_s]], dtype=jnp.float64) + B_lin.T @ P_s @ B_lin,
        B_lin.T @ P_s @ A_lin,
    )[0]

    x0_s60 = jnp.array([-0.35, 0.0, math.pi / 3.0, 0.0], dtype=jnp.float64)
    x0_s25 = jnp.array([-0.35, 0.0, math.radians(25.0), 0.0], dtype=jnp.float64)

    for case, x0 in [("S1_60deg_raw", x0_s60), ("S3_25deg_raw", x0_s25)]:
        for name, m in zip(MODEL_NAMES, s_models):
            run = run_single_cartpole_mpc(
                name, m, s_lift, s_params,
                x0=x0, Hp=18, T_mpc=200, impulse_step=90, impulse_d_dth=2.0,
                deg_cheb_u=s_deg, solver_name=args.solver, plant=args.plant,
            )
            row = _summarize(case, name, run.X, run.cpu, s_params.Ts, 1, 2.5, 15, math.degrees(0.08), 0.40)
            row["recovered"] = run.recovered
            results["single"].append(row)

    for case, x0 in [("S2_60deg_prestab", x0_s60), ("S4_25deg_prestab", x0_s25)]:
        for name, m in zip(MODEL_NAMES, s_models):
            row = run_single_prestabilized(
                case, name, m, s_lift, s_params, Q4, P_s, K_s,
                x0=x0, plant=args.plant, solver=args.solver,
                Hp=18, T_mpc=200, impulse_step=90, impulse_d_dth=2.0,
                R_u=R_u_s, R_c=2e-4, deg_cheb_u=s_deg, max_iter=30,
            )
            results["single"].append(row)

    results["single"].append(run_single_lqr("S_60deg_LQR", s_params, K_s, x0=x0_s60, plant=args.plant, T_mpc=200, impulse_step=90, impulse_d_dth=2.0))
    results["single"].append(run_single_lqr("S_25deg_LQR", s_params, K_s, x0=x0_s25, plant=args.plant, T_mpc=200, impulse_step=90, impulse_d_dth=2.0))

    # ---------- DOUBLE (6D) & TRIPLE (8D) ----------
    for n_links, key, bname, tag in [
        (2, "double", BUNDLE_DOUBLE, "D"),
        (3, "triple", BUNDLE_TRIPLE, "T"),
    ]:
        mb = load_multi_cartpole_bundle(models_dir / bname)
        m_params: MultiCartPoleParams = mb["multi_cartpole_params"]
        m_lift: MultiCartPoleLiftSpec = mb["lift_spec"]
        m_deg = int(mb["deg_cheb_u"])
        m_models = mb["M_ms"]
        cfg = default_mpc_config(n_links)
        x0 = jnp.array(cfg["x0"], dtype=jnp.float64)
        Q_diag = tuple(cfg["Q_diag"])  # type: ignore[arg-type]
        R_u = float(cfg["R_u"])
        R_c = float(cfg["R_c"])
        Hp = int(cfg["Hp"])
        T_mpc = int(cfg["T_mpc"])
        imp_step = int(cfg["impulse_step"])
        imp_joint = int(cfg["impulse_joint"])
        imp_ddth = float(cfg["impulse_d_dth"])

        for name, m in zip(MODEL_NAMES, m_models):
            run = run_single_multi_cartpole_mpc(
                name, m, m_lift, m_params,
                x0=x0, Q_diag=Q_diag, R_u=R_u, R_c=R_c,
                Hp=Hp, T_mpc=T_mpc, impulse_step=imp_step,
                impulse_joint=imp_joint, impulse_d_dth=imp_ddth,
                deg_cheb_u=m_deg, solver_name=args.solver, plant=args.plant, max_iter=30,
            )
            row = _summarize(f"{tag}1_{key}_prestab", name, run.X, run.cpu, m_params.Ts, n_links, 2.5, 20, 4.0, 0.45)
            row["recovered"] = run.recovered
            results[key].append(row)

        for name, m in zip(MODEL_NAMES, m_models):
            row = run_multi_raw(
                f"{tag}2_{key}_raw", name, m, m_lift, m_params,
                Q_diag, R_u, x0=x0, plant=args.plant, solver=args.solver,
                Hp=Hp, T_mpc=T_mpc, impulse_step=imp_step,
                impulse_joint=imp_joint, impulse_d_dth=imp_ddth,
                R_du=0.002, deg_cheb_u=m_deg, max_iter=60,
            )
            results[key].append(row)

        results[key].append(
            run_multi_lqr(
                f"{tag}_{key}_LQR", m_params, Q_diag, R_u,
                x0=x0, plant=args.plant, T_mpc=T_mpc,
                impulse_step=imp_step, impulse_joint=imp_joint, impulse_d_dth=imp_ddth,
            )
        )

    plant_label = "Real MuJoCo mj_step" if args.plant == "mujoco" else "Pure-JAX diffrax.Dopri5"
    print_table(results["single"], f"SINGLE CART-PENDULUM (4D) — {plant_label}")
    print_table(results["double"], f"DOUBLE CART-PENDULUM (6D) — {plant_label}")
    print_table(results["triple"], f"TRIPLE CART-PENDULUM (8D) — {plant_label}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {args.output_json}")
    print(f"\nCompleted ablation in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
