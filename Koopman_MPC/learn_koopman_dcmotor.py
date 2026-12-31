"""Part 1 of 2: Learn & evaluate four Koopman model structures on a nonlinear DC motor.

Pure-JAX ecosystem port of ``Koopman_MPC/learn_koopman_dcmotor.m`` (Equinox, Diffrax, Safetensors).
Saves trained models to ``koopman_dcmotor_model_<kernel>.safetensors``.
"""

from __future__ import annotations

import argparse
import time
import warnings
from math import comb, floor
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import (
    KERNEL_NAMES,
    KERNEL_TAGS,
    StateLiftSpec,
    cheb_lift_input,
    state_lift_dim,
)
from kot_jax.edmdc import (
    FITTERS,
    MODEL_NAMES,
    build_training_pairs,
    compute_kcf_couple_idx,
    fit_kcf,
    fit_linear_decoder,
    format_operator_norms,
    rollout,
    save_koopman_bundle,
)
from kot_jax.kmeans import kmeans
from kot_jax.ode import DCMotorParams, simulate_dcmotor
from kot_jax.plotting import (
    configure_matplotlib,
    finalize_figures,
    plot_open_loop_comparison,
    print_per_ic_mae_table,
)


def _round_half_up(val: float) -> int:
    return int(floor(val + 0.5))


def learn_koopman_dcmotor(
    *,
    kernel_type: int = 4,
    prepend_state: bool = False,
    kcf_couple_deg: int = 2,
    kcf_s_ratio: float = 2.0,
    input_nonlinearity: int = 2,
    nz_rbf: int = 300,
    sigma_rbf_x: float = 0.5,
    nz_rq: int = 300,
    ell_rq_x: float = 0.5,
    alpha_rq_x: float = 2.0,
    nz_mat: int = 300,
    ell_mat_x: float = 0.5,
    deg_poly_x: int = 3,
    deg_cheb_u: int = 8,
    L: int = 6,
    T_long: int = 2000,
    M_raw_max: int = 6000,
    M_target: int = 800,
    N: int = 20,
    gamma: float = 1e-4,
    T_test: int = 300,
    x0_test_phys: tuple[float, float] = (3.0, -40.0),
    N_test: int = 10,
    seed: int = 42,
    output_dir: str | Path = ".",
    save_figs_dir: str | Path | None = None,
    show: bool = True,
) -> Path:
    """Train all 4 Koopman forms on the nonlinear DC motor and save ``.safetensors`` bundle."""
    configure_matplotlib(show)

    if kernel_type not in (1, 2, 3, 4):
        raise ValueError(f"kernel_type must be 1, 2, 3, or 4 (got {kernel_type}).")
    if input_nonlinearity not in (1, 2):
        raise ValueError(f"input_nonlinearity must be 1 or 2 (got {input_nonlinearity}).")

    params = DCMotorParams(input_nonlinearity=input_nonlinearity)

    must_pos = {
        "sigma_rbf_x": sigma_rbf_x,
        "nz_rbf": nz_rbf,
        "ell_rq_x": ell_rq_x,
        "nz_rq": nz_rq,
        "alpha_rq_x": alpha_rq_x,
        "ell_mat_x": ell_mat_x,
        "nz_mat": nz_mat,
        "deg_poly_x": deg_poly_x,
        "deg_cheb_u": deg_cheb_u,
        "L": L,
        "T_long": T_long,
        "M_raw_max": M_raw_max,
        "M_target": M_target,
        "N": N,
        "gamma": gamma,
        "T_test": T_test,
        "N_test": N_test,
        "Ts": params.Ts,
    }
    for name_p, val_p in must_pos.items():
        if val_p <= 0:
            raise ValueError(f"{name_p} must be > 0 (got {val_p}).")
    if L < 3:
        raise ValueError(f"L must be >= 3 (got {L}).")
    if N >= T_long:
        raise ValueError(f"N (={N}) must be < T_long (={T_long}).")
    if M_target > M_raw_max:
        warnings.warn(
            f"M_target ({M_target}) > M_raw_max ({M_raw_max}); k-means will select from a smaller pool.",
            stacklevel=2,
        )
    if len(x0_test_phys) != 2:
        raise ValueError(
            f"x0_test_phys must be a 2-element sequence (got {len(x0_test_phys)} elements)."
        )
    if kernel_type == 4:
        if kcf_couple_deg < 1 or kcf_couple_deg > deg_poly_x or int(kcf_couple_deg) != kcf_couple_deg:
            raise ValueError(
                f"kcf_couple_deg must be an integer in 1..deg_poly_x (={deg_poly_x}), got {kcf_couple_deg}."
            )
    elif kcf_s_ratio <= 1.0:
        raise ValueError(f"kcf_s_ratio must be > 1 (got {kcf_s_ratio}).")

    Sx = params.Sx
    Sx_inv = params.Sx_inv

    kernel_name_x = KERNEL_NAMES[kernel_type]
    ktag = KERNEL_TAGS[kernel_type]
    use_centres_x = kernel_type in (1, 2, 3)

    if kernel_type == 1:
        n_centres_x = nz_rbf
        hp_x: tuple[float, ...] = (sigma_rbf_x,)
    elif kernel_type == 2:
        n_centres_x = nz_rq
        hp_x = (ell_rq_x, alpha_rq_x)
    elif kernel_type == 3:
        n_centres_x = nz_mat
        hp_x = (ell_mat_x,)
    else:
        n_centres_x = 0
        hp_x = ()

    nz = state_lift_dim(kernel_type, n_centres_x, deg_poly_x, prepend_state)
    nv = deg_cheb_u + 1
    kernel_name_u = f"Chebyshev T_0..T_{deg_cheb_u}"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"koopman_dcmotor_model_{ktag}.safetensors"

    print("\n=========================================")
    print(" Koopman Form Comparison — DC motor (Part 1, JAX)")
    print(f" Nonlinearity : {params.f_name}")
    print(f" State kernel : {kernel_name_x}")
    print(f" Input kernel : {kernel_name_u}")
    print(f" nz={nz}  nv={nv}  Ts={params.Ts:.3f} s")
    print("=========================================")

    key = jax.random.PRNGKey(seed)
    key_ic, key_ph, key_km_x, key_win, key_tph = jax.random.split(key, 5)

    # SECTION 1: GENERATE TRAINING TRAJECTORIES
    print("\n[1] Generating training trajectories...")
    x1_box = (-5.0, 5.0)
    x2_box = (-80.0, 20.0)
    key_x1, key_x2 = jax.random.split(key_ic)
    x1_0 = jax.random.uniform(key_x1, (L,), minval=x1_box[0], maxval=x1_box[1])
    x2_0 = jax.random.uniform(key_x2, (L,), minval=x2_box[0], maxval=x2_box[1])
    X0_phys = jnp.stack([x1_0, x2_0], axis=0)

    t_vec = jnp.arange(T_long, dtype=jnp.float64) * params.Ts
    freqs = jnp.array([0.3, 0.7, 1.1, 1.9, 3.1, 5.3], dtype=jnp.float64) * 5.0
    phases_all = jax.random.uniform(key_ph, (L, 6), minval=0.0, maxval=2.0 * jnp.pi)

    X_trajs: list[jax.Array] = []
    U_trajs: list[jax.Array] = []
    for l in range(L):
        u_l_phys = jnp.sum(
            0.8 * jnp.sin(t_vec[:, None] * freqs[None, :] + phases_all[l : l + 1, :]), axis=1
        )
        u_l_phys = jnp.clip(u_l_phys, -4.0, 4.0)
        X_l_phys = simulate_dcmotor(X0_phys[:, l], u_l_phys, params)
        X_trajs.append(Sx @ X_l_phys)
        U_trajs.append(params.Su * u_l_phys)

    X_all = jnp.concatenate([Xl[:, :-1] for Xl in X_trajs], axis=1)
    print(f"   L={L} trajectories, total snapshots: {X_all.shape[1]}")

    # SECTION 2: KERNEL CENTRES
    print("\n[2] Kernel centres...")
    if use_centres_x:
        _, C_x_T = kmeans(X_all.T, n_centres_x, key_km_x, max_iter=300, replicates=3)
        C_x: jax.Array | None = C_x_T.T
        print(f"   C_x: {C_x.shape[0]}x{C_x.shape[1]}")
    else:
        C_x = None
        print("   State: polynomial (no centres)")

    lift_spec = StateLiftSpec(
        kernel_type=kernel_type,
        use_centres_x=use_centres_x,
        deg_poly_x=deg_poly_x,
        prepend_state=prepend_state,
        hp_x=hp_x,
        nz=nz,
        C_x=C_x,
    )

    # SECTION 3: LIFT TRAINING DATA
    print("\n[3] Lifting training trajectories...")
    Z_trajs = [lift_spec.lift(Xl) for Xl in X_trajs]
    V_trajs = [cheb_lift_input(Ul, deg_cheb_u) for Ul in U_trajs]

    # SECTION 4: WINDOWS, K-MEANS SELECTION & DESIGN MATRICES
    print(f"\n[4] Collecting & selecting windows (N={N}, M_target={M_target})...")
    pairs = build_training_pairs(
        Z_trajs, V_trajs, U_trajs, N=N, M_raw_max=M_raw_max, M_target=M_target, key=key_win
    )
    print(f"   Raw windows: {pairs.M_raw}")
    print(f"   Selected windows: {pairs.M_selected}   Multi-step pairs: {pairs.M_aug}")
    print(f"   One-step pool:    {pairs.M_one_pool}   sampled: {pairs.M_one}")

    # SECTION 5: LINEAR DECODER D
    print("\n[5] Fitting linear decoder D...")
    Z_all = lift_spec.lift(X_all)
    D_lin = fit_linear_decoder(X_all, Z_all, gamma, prepend_state)
    dec_rmse = float(jnp.mean(jnp.sqrt(jnp.sum((D_lin @ Z_all - X_all) ** 2, axis=0))))
    print(f"   Decode RMSE (scaled): {dec_rmse:.4f}")

    # SECTION 6: FIT ALL 4 KOOPMAN FORMS
    print("\n[6] Fitting all 4 Koopman forms...")
    kcf_couple_idx, kcf_var_order = compute_kcf_couple_idx(
        Z_all,
        use_centres_x=use_centres_x,
        deg_poly_x=deg_poly_x,
        nv=nv,
        prepend_state=prepend_state,
        kcf_couple_deg=kcf_couple_deg,
        kcf_s_ratio=kcf_s_ratio,
    )
    nv_eff_k = nv - 1
    print(
        f"   KCF couples input to {kcf_couple_idx.shape[0]} of {nz} lift features "
        f"(s = {nz + nv_eff_k * int(kcf_couple_idx.shape[0])})."
    )

    M_ms = []
    M_1s = []
    for name, fitter in zip(MODEL_NAMES, FITTERS):
        t0 = time.perf_counter()
        mod_ms = fitter(pairs.Z_ms, pairs.V_ms, pairs.U_ms, pairs.Zp_ms, gamma, kcf_couple_idx)
        jax.block_until_ready(jax.tree_util.tree_leaves(mod_ms))
        dt_ms = time.perf_counter() - t0

        t0 = time.perf_counter()
        mod_1s = fitter(pairs.Z_1s, pairs.V_1s, pairs.U_1s, pairs.Zp_1s, gamma, kcf_couple_idx)
        jax.block_until_ready(jax.tree_util.tree_leaves(mod_1s))
        dt_1s = time.perf_counter() - t0

        M_ms.append(mod_ms)
        M_1s.append(mod_1s)
        print(f"   {name:<14s} multi-step: {dt_ms:6.3f}s   one-step: {dt_1s:6.3f}s")

    # SECTION 7: OPERATOR-NORM DIAGNOSTICS
    print("\n[7] Operator norm diagnostics")
    print("   ----- Multi-step models -----")
    for line in format_operator_norms(M_ms):
        print(line)
    print("   ----- One-step models -----")
    for line in format_operator_norms(M_1s):
        print(line)

    # SECTION 8: OPEN-LOOP VALIDATION (10 test ICs)
    print(f"\n[8] Open-loop validation (T={T_test}, N_test={N_test} ICs)...")
    t_ax = jnp.arange(T_test + 1, dtype=jnp.float64) * params.Ts
    freqs_t = jnp.array([0.4, 1.0, 2.3, 4.7], dtype=jnp.float64) * 5.0
    phases_t = jax.random.uniform(key_tph, (1, 4), minval=0.0, maxval=2.0 * jnp.pi)
    u_test_phys = jnp.sum(
        0.8 * jnp.sin(t_ax[:T_test, None] * freqs_t[None, :] + phases_t), axis=1
    )
    u_test_phys = jnp.clip(u_test_phys, -4.0, 4.0)
    u_test = params.Su * u_test_phys
    V_test = cheb_lift_input(u_test, deg_cheb_u)

    key_test_ic = jax.random.PRNGKey(2025)
    kt1, kt2 = jax.random.split(key_test_ic)
    x1_t = jax.random.uniform(kt1, (N_test - 1,), minval=x1_box[0], maxval=x1_box[1])
    x2_t = jax.random.uniform(kt2, (N_test - 1,), minval=x2_box[0], maxval=x2_box[1])
    X0_test_phys = jnp.concatenate(
        [jnp.array(x0_test_phys, dtype=jnp.float64)[:, None], jnp.stack([x1_t, x2_t], axis=0)],
        axis=1,
    )

    n_models = len(MODEL_NAMES)
    err_z_ms_rows: list[list[jax.Array]] = [[] for _ in range(n_models)]
    err_x_ms_rows: list[list[jax.Array]] = [[] for _ in range(n_models)]
    err_z_1s_rows: list[list[jax.Array]] = [[] for _ in range(n_models)]
    err_x_1s_rows: list[list[jax.Array]] = [[] for _ in range(n_models)]

    Xgt_list: list[jax.Array] = []
    z0gt_list: list[jax.Array] = []
    X_test_rep_phys: jax.Array | None = None
    X_hat_rep_phys: list[jax.Array] = []

    for i in range(N_test):
        X_i_phys = simulate_dcmotor(X0_test_phys[:, i], u_test_phys, params)
        X_i = Sx @ X_i_phys
        Z_true_i = lift_spec.lift(X_i)
        Xgt_list.append(X_i)
        z0gt_list.append(Z_true_i[:, 0])
        if i == 0:
            X_test_rep_phys = X_i_phys

        for m in range(n_models):
            Z_hat_ms = rollout(M_ms[m], Z_true_i[:, 0], V_test, u_test)
            Z_hat_1s = rollout(M_1s[m], Z_true_i[:, 0], V_test, u_test)
            X_hat_ms = D_lin @ Z_hat_ms
            X_hat_1s = D_lin @ Z_hat_1s
            err_z_ms_rows[m].append(jnp.sqrt(jnp.sum((Z_hat_ms - Z_true_i) ** 2, axis=0)))
            err_x_ms_rows[m].append(jnp.sqrt(jnp.sum((X_hat_ms - X_i) ** 2, axis=0)))
            err_z_1s_rows[m].append(jnp.sqrt(jnp.sum((Z_hat_1s - Z_true_i) ** 2, axis=0)))
            err_x_1s_rows[m].append(jnp.sqrt(jnp.sum((X_hat_1s - X_i) ** 2, axis=0)))
            if i == 0:
                X_hat_rep_phys.append(Sx_inv @ X_hat_ms)

    err_z_all_ms = [jnp.stack(rows, axis=0) for rows in err_z_ms_rows]
    err_x_all_ms = [jnp.stack(rows, axis=0) for rows in err_x_ms_rows]
    err_z_all_1s = [jnp.stack(rows, axis=0) for rows in err_z_1s_rows]
    err_x_all_1s = [jnp.stack(rows, axis=0) for rows in err_x_1s_rows]

    mae_x_ms = jnp.column_stack([jnp.mean(err_x_all_ms[m], axis=1) for m in range(n_models)])
    mae_x_1s = jnp.column_stack([jnp.mean(err_x_all_1s[m], axis=1) for m in range(n_models)])

    print_per_ic_mae_table(
        "Per-trajectory aggregated error (scaled state, MULTI-STEP)", mae_x_ms, MODEL_NAMES, T_test
    )
    print_per_ic_mae_table(
        "Per-trajectory aggregated error (scaled state, ONE-STEP)", mae_x_1s, MODEL_NAMES, T_test
    )

    # SECTION 8b: KCF COUPLING SWEEP
    print("\n[8b] KCF coupling sweep (open-loop state RMSE):")
    budgets: list[jax.Array] = []
    blabels: list[str] = []
    if not use_centres_x:
        for q in range(1, deg_poly_x + 1):
            budgets.append(jnp.arange(comb(2 + q, q), dtype=jnp.int32))
            blabels.append(f"deg={q}")
    else:
        assert kcf_var_order is not None
        if prepend_state:
            base = max(3, _round_half_up(nz / nv_eff_k))
            nc_grid = sorted(
                set(min(nz, v) for v in (max(3, _round_half_up(base / 2.0)), base, 2 * base, 4 * base, nz))
            )
            for nc_val in nc_grid:
                ci = jnp.sort(
                    jnp.concatenate(
                        [jnp.array([0, 1, 2], dtype=jnp.int32), kcf_var_order[: nc_val - 3]]
                    )
                )
                budgets.append(ci)
                blabels.append(f"p={nc_val}")
        else:
            base = max(1, _round_half_up(nz / nv_eff_k))
            p_grid = sorted(
                set(min(nz, v) for v in (max(1, _round_half_up(base / 2.0)), base, 2 * base, 4 * base, nz))
            )
            for p_val in p_grid:
                budgets.append(jnp.sort(kcf_var_order[:p_val]))
                blabels.append(f"p={p_val}")

    print(f"       {'budget':<8s} {'#coupled':<9s} {'s':<5s} {'state RMSE':<12s}")
    for ci, lbl in zip(budgets, blabels):
        Mq = fit_kcf(pairs.Z_ms, pairs.V_ms, pairs.U_ms, pairs.Zp_ms, gamma, ci)
        e_ic = []
        for i in range(N_test):
            Z_hat = rollout(Mq, z0gt_list[i], V_test, u_test)
            X_hat = D_lin @ Z_hat
            e_ic.append(float(jnp.mean(jnp.sqrt(jnp.sum((X_hat - Xgt_list[i]) ** 2, axis=0)))))
        tag = ""
        if ci.shape[0] == kcf_couple_idx.shape[0]:
            tag += "  <- operative"
        if ci.shape[0] == nz:
            tag += "  (full coupling)"
        mean_rmse = sum(e_ic) / len(e_ic)
        print(
            f"       {lbl:<8s} {int(ci.shape[0]):<9d} {nz + nv_eff_k * int(ci.shape[0]):<5d} "
            f"{mean_rmse:12.4e}{tag}"
        )

    # SECTION 9: PLOTS
    print("\n[9] Plotting...")
    assert X_test_rep_phys is not None
    figs = plot_open_loop_comparison(
        t_ax=t_ax,
        err_z_ms=err_z_all_ms,
        err_z_1s=err_z_all_1s,
        err_x_ms=err_x_all_ms,
        err_x_1s=err_x_all_1s,
        X_true_rep=X_test_rep_phys,
        X_hat_rep=X_hat_rep_phys,
        model_names=MODEL_NAMES,
        kernel_name_x=kernel_name_x,
        x1_label="x_1  (current, A)",
        x2_label="x_2  (angular vel, rad/s)",
        phase_x1_label="x_1  (A)",
        phase_x2_label="x_2  (rad/s)",
        state_err_ylabel=r"$\|\hat{x} - x^*\|$  (scaled)",
        extra_title=params.f_name,
        equilibria=None,
        equal_aspect=False,
    )
    finalize_figures(figs, save_dir=save_figs_dir, show=show)

    # SECTION 10: SAVE TRAINED MODELS TO SAFETENSORS
    print("\n[10] Saving trained models (safetensors)...")
    metadata = {
        "system": "dcmotor",
        "model_names": list(MODEL_NAMES),
        "KERNEL_TYPE": kernel_type,
        "INPUT_NONLINEARITY": input_nonlinearity,
        "kernel_name_x": kernel_name_x,
        "kernel_name_u": kernel_name_u,
        "use_centres_x": use_centres_x,
        "hp_x": list(hp_x),
        "deg_poly_x": deg_poly_x,
        "deg_cheb_u": deg_cheb_u,
        "nz": nz,
        "nv": nv,
        "params": {
            "Ra": params.Ra,
            "La": params.La,
            "km": params.km,
            "ua": params.ua,
            "B": params.B,
            "tau_l": params.tau_l,
            "J": params.J,
            "Ts": params.Ts,
            "Sx_diag": list(params.Sx_diag),
            "Su": params.Su,
            "f_name": params.f_name,
        },
        "prepend_state": prepend_state,
    }
    save_koopman_bundle(save_path, M_ms=M_ms, M_1s=M_1s, D_lin=D_lin, C_x=C_x, metadata=metadata)
    print(f"   Saved to {save_path}")
    print("\nPart 1 complete.")
    return save_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part 1: Learn Koopman models (DC motor).")
    parser.add_argument("--kernel-type", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--prepend-state", action="store_true")
    parser.add_argument("--kcf-couple-deg", type=int, default=2)
    parser.add_argument("--kcf-s-ratio", type=float, default=2.0)
    parser.add_argument("--input-nonlinearity", type=int, choices=(1, 2), default=2)
    parser.add_argument("--deg-poly-x", type=int, default=3)
    parser.add_argument("--deg-cheb-u", type=int, default=8)
    parser.add_argument("--L", type=int, default=6)
    parser.add_argument("--T-long", type=int, default=2000)
    parser.add_argument("--M-raw-max", type=int, default=6000)
    parser.add_argument("--M-target", type=int, default=800)
    parser.add_argument("--N", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=".")
    parser.add_argument("--save-figs-dir", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    learn_koopman_dcmotor(
        kernel_type=args.kernel_type,
        prepend_state=args.prepend_state,
        kcf_couple_deg=args.kcf_couple_deg,
        kcf_s_ratio=args.kcf_s_ratio,
        input_nonlinearity=args.input_nonlinearity,
        deg_poly_x=args.deg_poly_x,
        deg_cheb_u=args.deg_cheb_u,
        L=args.L,
        T_long=args.T_long,
        M_raw_max=args.M_raw_max,
        M_target=args.M_target,
        N=args.N,
        gamma=args.gamma,
        seed=args.seed,
        output_dir=args.output_dir,
        save_figs_dir=args.save_figs_dir,
        show=not args.no_show,
    )
