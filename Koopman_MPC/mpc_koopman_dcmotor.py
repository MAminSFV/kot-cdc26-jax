"""Part 2 of 2: Reference-tracking Koopman MPC for the nonlinear DC motor.

Pure-JAX ecosystem port of ``Koopman_MPC/mpc_koopman_dcmotor.m`` (Equinox, Diffrax, Optax, Optimistix, Safetensors).
Loads ``koopman_dcmotor_model_<kernel>.safetensors`` saved by ``learn_koopman_dcmotor.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import KERNEL_TAGS, StateLiftSpec
from kot_jax.edmdc import MODEL_KINDS, load_koopman_bundle
from kot_jax.mpc import SOLVER_CHOICES, MPCRunResult, run_mpc_dcmotor
from kot_jax.ode import DCMotorParams
from kot_jax.plotting import (
    configure_matplotlib,
    finalize_figures,
    plot_mpc_closed_loop,
    print_mpc_summary_table,
)


def _resolve_model_file(model_dir: Path, kernel_choice: int, model_file: str | None) -> Path:
    if model_file is not None:
        return Path(model_file)
    if kernel_choice == 0:
        cands = list(model_dir.glob("koopman_dcmotor_model_*.safetensors"))
        if not cands:
            raise FileNotFoundError(
                f"No koopman_dcmotor_model_*.safetensors found in '{model_dir.resolve()}'.\n"
                "Run Part 1 (learn_koopman_dcmotor.py) first."
            )
        newest = max(cands, key=lambda p: p.stat().st_mtime)
        if len(cands) > 1:
            print(f"   Auto-detect: {len(cands)} model files found; using newest ({newest.name}).")
            print("   Pass --kernel-choice 1..4 to force a specific kernel.")
        return newest
    if kernel_choice in KERNEL_TAGS:
        return model_dir / f"koopman_dcmotor_model_{KERNEL_TAGS[kernel_choice]}.safetensors"
    raise ValueError(f"kernel_choice must be 0 (auto) or 1..4 (got {kernel_choice}).")


def mpc_koopman_dcmotor(
    *,
    mpc_mode: int = 2,
    mpc_form: int = 3,
    kernel_choice: int = 0,
    model_file: str | None = None,
    model_dir: str | Path = ".",
    Hp: int = 20,
    Q_y: float = 4.0,
    R_u: float = 0.1,
    R_du: float = 0.01,
    u_max_phys: float = 4.0,
    T_mpc: int = 600,
    x0_mpc_phys: tuple[float, float] = (0.0, 0.0),
    ref_offset: float = -40.0,
    ref_amp: float = 15.0,
    ref_period_s: float = 1.5,
    solver: str = "pnewton",
    max_iter: int = 100,
    slow_iter_thresh_s: float = 60.0,
    cumulative_thresh_s: float = 300.0,
    interactive: bool | None = None,
    save_figs_dir: str | Path | None = None,
    show: bool = True,
) -> list[MPCRunResult]:
    """Load trained DC motor ``.safetensors`` models and run angular-velocity tracking MPC."""
    configure_matplotlib(show)

    resolved_path = _resolve_model_file(Path(model_dir), kernel_choice, model_file)
    print(f"\n[1] Loading trained models from {resolved_path}...")
    S = load_koopman_bundle(resolved_path)

    required_keys = (
        "M_ms",
        "M_1s",
        "model_names",
        "params",
        "D_lin",
        "nz",
        "nv",
        "deg_cheb_u",
        "deg_poly_x",
        "use_centres_x",
        "C_x",
        "hp_x",
        "KERNEL_TYPE",
        "INPUT_NONLINEARITY",
        "kernel_name_x",
        "kernel_name_u",
        "prepend_state",
    )
    if S.get("system") != "dcmotor":
        raise ValueError(
            f"Model bundle '{resolved_path}' is for system {S.get('system')!r}, expected 'dcmotor'."
        )
    missing = [k for k in required_keys if k not in S]
    if missing:
        raise ValueError(
            f"Model bundle '{resolved_path}' is missing required key(s): {', '.join(missing)}."
        )

    M_ms = S["M_ms"]
    M_1s = S["M_1s"]
    names = S["model_names"]
    for m, expected in enumerate(MODEL_KINDS):
        if M_ms[m].kind != expected or M_1s[m].kind != expected:
            raise ValueError(f"Model index {m} expected kind '{expected}'.")

    p_dict = S["params"]
    sx_d = p_dict["Sx_diag"]
    params = DCMotorParams(
        Ra=float(p_dict["Ra"]),
        La=float(p_dict["La"]),
        km=float(p_dict["km"]),
        ua=float(p_dict["ua"]),
        B=float(p_dict["B"]),
        tau_l=float(p_dict["tau_l"]),
        J=float(p_dict["J"]),
        Ts=float(p_dict["Ts"]),
        Sx_diag=(float(sx_d[0]), float(sx_d[1])),
        Su=float(p_dict["Su"]),
        input_nonlinearity=int(S["INPUT_NONLINEARITY"]),
    )
    D_lin = S["D_lin"]
    nz = int(S["nz"])
    deg_cheb_u = int(S["deg_cheb_u"])
    deg_poly_x = int(S["deg_poly_x"])
    use_centres_x = bool(S["use_centres_x"])
    C_x = S["C_x"]
    hp_x = tuple(float(v) for v in S["hp_x"])
    kernel_type = int(S["KERNEL_TYPE"])
    kernel_name_x = str(S["kernel_name_x"])
    kernel_name_u = str(S["kernel_name_u"])
    prepend_state = bool(S["prepend_state"])

    if mpc_mode not in (1, 2, 3):
        raise ValueError(f"mpc_mode must be 1, 2, or 3 (got {mpc_mode}).")
    if mpc_mode == 1 and not (1 <= mpc_form <= len(names)):
        raise ValueError(f"mpc_form must be in 1..{len(names)} (got {mpc_form}).")

    lift_spec = StateLiftSpec(
        kernel_type=kernel_type,
        use_centres_x=use_centres_x,
        deg_poly_x=deg_poly_x,
        prepend_state=prepend_state,
        hp_x=hp_x,
        nz=nz,
        C_x=C_x,
    )

    def ref_fun(t: jax.Array) -> jax.Array:
        return ref_offset + ref_amp * jnp.sin(2.0 * jnp.pi * t / ref_period_s)

    print(f"   State kernel : {kernel_name_x}")
    print(f"   Input kernel : {kernel_name_u}")
    print(f"   Nonlinearity : {params.f_name}")
    print(f"   MPC solver   : JAX autodiff / {solver}")
    print(
        f"   Ref period   : {ref_period_s:.2f} s   "
        f"(T_mpc = {T_mpc * params.Ts:.2f} s = {(T_mpc * params.Ts) / ref_period_s:.2f} periods)"
    )
    if mpc_mode == 1:
        print(f"   Mode 1 form  : {names[mpc_form - 1]}  (one-step vs multi-step)")
    elif mpc_mode == 2:
        print("   Mode 2       : all 4 forms (multi-step), cross-comparison")
    else:
        print("   Mode 3       : all 4 forms (one-step), cross-comparison")

    C_out = jnp.array([[0.0, 1.0]], dtype=jnp.float64)
    H_lift = C_out @ params.Sx_inv @ D_lin
    x0_arr = jnp.array(x0_mpc_phys, dtype=jnp.float64)

    runs: list[MPCRunResult] = []
    headers: list[str] = []

    if mpc_mode == 1:
        idx = mpc_form - 1
        print(f"\n[2] Mode 1: {names[idx]}  (one-step vs multi-step)")
        for r, (mod, lbl) in enumerate(((M_1s[idx], "one-step"), (M_ms[idx], "multi-step")), start=1):
            print(f"\n[2.{r}] MPC with {names[idx]} {lbl} model...")
            res = run_mpc_dcmotor(
                mod,
                x0_mpc_phys=x0_arr,
                H_lift=H_lift,
                Q_y=Q_y,
                R_u=R_u,
                R_du=R_du,
                Hp=Hp,
                T_mpc=T_mpc,
                u_max_phys=u_max_phys,
                params=params,
                lift_spec=lift_spec,
                deg_cheb_u=deg_cheb_u,
                ref_fun=ref_fun,
                label=lbl,
                solver=solver,
                max_iter=max_iter,
                slow_iter_thresh_s=slow_iter_thresh_s,
                cumulative_thresh_s=cumulative_thresh_s,
                interactive=interactive,
            )
            runs.append(res)
            headers.append(lbl)
        subtitle = f"MPC summary  (form = {names[idx]}, one-step vs multi-step)"
    elif mpc_mode == 2:
        print("\n[2] Mode 2: all 4 forms (multi-step), cross-comparison")
        for m, name in enumerate(names):
            print(f"\n[2.{m + 1}] MPC with {name} multi-step model...")
            res = run_mpc_dcmotor(
                M_ms[m],
                x0_mpc_phys=x0_arr,
                H_lift=H_lift,
                Q_y=Q_y,
                R_u=R_u,
                R_du=R_du,
                Hp=Hp,
                T_mpc=T_mpc,
                u_max_phys=u_max_phys,
                params=params,
                lift_spec=lift_spec,
                deg_cheb_u=deg_cheb_u,
                ref_fun=ref_fun,
                label=name,
                solver=solver,
                max_iter=max_iter,
                slow_iter_thresh_s=slow_iter_thresh_s,
                cumulative_thresh_s=cumulative_thresh_s,
                interactive=interactive,
            )
            runs.append(res)
            headers.append(name)
        subtitle = "MPC summary  (multi-step, all 4 forms)"
    else:
        print("\n[2] Mode 3: all 4 forms (one-step), cross-comparison")
        for m, name in enumerate(names):
            print(f"\n[2.{m + 1}] MPC with {name} one-step model...")
            res = run_mpc_dcmotor(
                M_1s[m],
                x0_mpc_phys=x0_arr,
                H_lift=H_lift,
                Q_y=Q_y,
                R_u=R_u,
                R_du=R_du,
                Hp=Hp,
                T_mpc=T_mpc,
                u_max_phys=u_max_phys,
                params=params,
                lift_spec=lift_spec,
                deg_cheb_u=deg_cheb_u,
                ref_fun=ref_fun,
                label=name,
                solver=solver,
                max_iter=max_iter,
                slow_iter_thresh_s=slow_iter_thresh_s,
                cumulative_thresh_s=cumulative_thresh_s,
                interactive=interactive,
            )
            runs.append(res)
            headers.append(name)
        subtitle = "MPC summary  (one-step, all 4 forms)"

    print_mpc_summary_table(subtitle, runs, headers, T_mpc)

    figs = plot_mpc_closed_loop(
        runs=runs,
        headers=headers,
        mpc_mode=mpc_mode,
        Ts=params.Ts,
        T_mpc=T_mpc,
        u_max_phys=u_max_phys,
        x1_label="x_1  (A)",
        x2_label="x_2  (rad/s)",
        u_label="u  (V)",
        form_name=names[mpc_form - 1] if mpc_mode == 1 else "",
        ref_fun=ref_fun,
    )
    finalize_figures(figs, save_dir=save_figs_dir, show=show)
    print("\nPart 2 complete.")
    return runs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part 2: Koopman MPC for DC motor.")
    parser.add_argument("--mpc-mode", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--mpc-form", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--kernel-choice", type=int, choices=(0, 1, 2, 3, 4), default=0)
    parser.add_argument("--model-file", type=str, default=None)
    parser.add_argument("--model-dir", type=str, default=".")
    parser.add_argument("--Hp", type=int, default=20)
    parser.add_argument("--T-mpc", type=int, default=600)
    parser.add_argument("--solver", choices=SOLVER_CHOICES, default="pnewton")
    parser.add_argument("--no-prompt", action="store_true")
    parser.add_argument("--save-figs-dir", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    mpc_koopman_dcmotor(
        mpc_mode=args.mpc_mode,
        mpc_form=args.mpc_form,
        kernel_choice=args.kernel_choice,
        model_file=args.model_file,
        model_dir=args.model_dir,
        Hp=args.Hp,
        T_mpc=args.T_mpc,
        solver=args.solver,
        interactive=False if args.no_prompt else None,
        save_figs_dir=args.save_figs_dir,
        show=not args.no_show,
    )
