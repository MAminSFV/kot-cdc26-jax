"""EDMD demo for the uncontrolled Duffing oscillator (pure-JAX port of EDMD/run_EDMD_demo.m)."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import generate_n_d_grid, make_edmd_dictionary
from kot_jax.edmd import (
    DuffingEDMDParams,
    evaluate_edmd_errors,
    fit_edmd,
    generate_edmd_data,
    rollout_edmd_reprojected,
)
from kot_jax.ode import rollout_duffing_autonomous_batch, step_duffing_autonomous_batch
from kot_jax.plotting import configure_matplotlib, finalize_figures


def run_edmd_demo(
    *,
    data_type: str = "grid",
    N_train: tuple[int, int] = (5, 5),
    range_train: tuple[tuple[float, float], tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0)),
    horizon: int = 10,
    dictionary_type: str = "rbf",
    num_feat: int = 100,
    degree: int = 4,
    include_state: bool = True,
    N_test: tuple[int, int] = (101, 101),
    range_test: tuple[tuple[float, float], tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0)),
    hor_pred: int = 50,
    reproj_after: int = 4,
    seed: int = 1,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> dict[str, object]:
    """Run the EDMD autonomous Duffing demo and return metrics and trajectories."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    params = DuffingEDMDParams(delta=0.5, beta=-1.0, alpha=1.0, dt=0.25)
    key = jax.random.PRNGKey(seed)

    X_test = generate_n_d_grid(list(map(list, range_test)), N_test)
    Y_test = step_duffing_autonomous_batch(
        X_test, dt=params.dt, delta=params.delta, beta=params.beta, alpha=params.alpha
    )

    X_train, Y_train = generate_edmd_data(
        data_type, list(map(list, range_train)), N_train, params, horizon=horizon
    )

    psi, eff_include_state = make_edmd_dictionary(
        dictionary_type,
        X_train,
        num_feat=num_feat,
        degree=degree,
        include_state=include_state,
        key=key,
    )

    psi_X = psi(X_train)
    psi_Y = psi(Y_train)
    A, C = fit_edmd(psi_X, psi_Y, Y_train, include_state=eff_include_state)

    eval_res = evaluate_edmd_errors(A, C, psi, X_test, Y_test)
    Y_pred = eval_res["Y_pred"]
    err = eval_res["err"]
    e_miss = eval_res["e_prop"]
    e_proj = eval_res["e_proj"]

    mean_err = float(jnp.mean(err))
    max_err = float(jnp.max(err))
    mean_miss = float(jnp.mean(e_miss))
    max_miss = float(jnp.max(e_miss))
    mean_proj = float(jnp.mean(e_proj))
    max_proj = float(jnp.max(e_proj))

    print(f"mean error: {mean_err:.6g}")
    print(f"max error: {max_err:.6g}")
    print(f"mean propagation error: {mean_miss:.6g}")
    print(f"max propagation error: {max_miss:.6g}")
    print(f"mean projection error: {mean_proj:.6g}")
    print(f"max projection error: {max_proj:.6g}")

    X0 = jnp.array(
        [[-1.25, -1.25, 1.25, 1.25], [-1.25, 1.25, -1.25, 1.25]], dtype=jnp.float64
    )
    Ytraj_pred = rollout_edmd_reprojected(
        A, C, psi, X0, hor_pred=hor_pred, reproj_after=reproj_after
    )
    Ytraj_true = rollout_duffing_autonomous_batch(
        X0,
        horizon=hor_pred,
        dt=params.dt,
        delta=params.delta,
        beta=params.beta,
        alpha=params.alpha,
    )

    Xmat1 = X_test[0].reshape(N_test[0], N_test[1], order="F")
    Xmat2 = X_test[1].reshape(N_test[0], N_test[1], order="F")
    errmat = err.reshape(N_test[0], N_test[1], order="F")
    e_miss_mat = e_miss.reshape(N_test[0], N_test[1], order="F")
    e_proj_mat = e_proj.reshape(N_test[0], N_test[1], order="F")

    diff = Y_pred - X_test
    norms = jnp.maximum(jnp.sqrt(jnp.sum(diff**2, axis=0)), 1e-12)
    D = diff / norms
    Dmat1 = D[0].reshape(N_test[0], N_test[1], order="F")
    Dmat2 = D[1].reshape(N_test[0], N_test[1], order="F")

    downsample = 4
    figs: list[tuple[str, object]] = []

    fig1 = plt.figure(figsize=(7, 5))
    ax1 = fig1.add_subplot(111, projection="3d")
    ax1.plot_surface(Xmat1, Xmat2, errmat, cmap="viridis")
    ax1.set_xlabel("x_1")
    ax1.set_ylabel("x_2")
    ax1.set_zlabel("One-step squared error")
    ax1.set_title(f"EDMD Prediction Error ({dictionary_type})")
    figs.append(("edmd_demo_pred_error", fig1))

    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.quiver(
        Xmat1[::downsample, ::downsample],
        Xmat2[::downsample, ::downsample],
        Dmat1[::downsample, ::downsample],
        Dmat2[::downsample, ::downsample],
    )
    ax2.set_xlabel("x_1")
    ax2.set_ylabel("x_2")
    ax2.set_title(f"EDMD Vector Field ({dictionary_type})")
    ax2.grid(True, alpha=0.4)
    figs.append(("edmd_demo_quiver", fig2))

    fig3 = plt.figure(figsize=(7, 5))
    ax3 = fig3.add_subplot(111, projection="3d")
    ax3.plot_surface(Xmat1, Xmat2, e_miss_mat, cmap="viridis")
    ax3.set_xlabel("x_1")
    ax3.set_ylabel("x_2")
    ax3.set_zlabel("Propagation error")
    ax3.set_title(f"EDMD Propagation Error ({dictionary_type})")
    figs.append(("edmd_demo_prop_error", fig3))

    fig4 = plt.figure(figsize=(7, 5))
    ax4 = fig4.add_subplot(111, projection="3d")
    ax4.plot_surface(Xmat1, Xmat2, e_proj_mat, cmap="viridis")
    ax4.set_xlabel("x_1")
    ax4.set_ylabel("x_2")
    ax4.set_zlabel("Projection error")
    ax4.set_title(f"EDMD Projection Error ({dictionary_type})")
    figs.append(("edmd_demo_proj_error", fig4))

    fig5, ax5 = plt.subplots(figsize=(7, 6))
    for i in range(Ytraj_pred.shape[2]):
        (line,) = ax5.plot(Ytraj_pred[:, 0, i], Ytraj_pred[:, 1, i], "-", label=f"EDMD IC {i + 1}")
        ax5.plot(
            Ytraj_true[:, 0, i],
            Ytraj_true[:, 1, i],
            "--",
            color=line.get_color(),
            label=f"True IC {i + 1}",
        )
    ax5.set_xlabel("x_1")
    ax5.set_ylabel("x_2")
    ax5.set_title(f"Long-term EDMD Rollout (reproj every {reproj_after} steps)")
    ax5.grid(True, alpha=0.4)
    ax5.legend(loc="best", fontsize=8, ncol=2)
    figs.append(("edmd_demo_rollout", fig5))

    finalize_figures(figs, save_dir=save_dir, show=show)

    return {
        "A": A,
        "C": C,
        "mean_err": mean_err,
        "max_err": max_err,
        "mean_miss": mean_miss,
        "max_miss": max_miss,
        "mean_proj": mean_proj,
        "max_proj": max_proj,
        "Ytraj_pred": Ytraj_pred,
        "Ytraj_true": Ytraj_true,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run autonomous EDMD demo (Duffing oscillator).")
    parser.add_argument("--data-type", choices=("grid", "trajectory"), default="grid")
    parser.add_argument("--n-train", type=int, nargs=2, default=[5, 5])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--dictionary-type", choices=("poly", "fourier", "rbf"), default="rbf")
    parser.add_argument("--num-feat", type=int, default=100)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--no-include-state", action="store_true")
    parser.add_argument("--n-test", type=int, nargs=2, default=[101, 101])
    parser.add_argument("--hor-pred", type=int, default=50)
    parser.add_argument("--reproj-after", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_edmd_demo(
        data_type=args.data_type,
        N_train=(args.n_train[0], args.n_train[1]),
        horizon=args.horizon,
        dictionary_type=args.dictionary_type,
        num_feat=args.num_feat,
        degree=args.degree,
        include_state=not args.no_include_state,
        N_test=(args.n_test[0], args.n_test[1]),
        hor_pred=args.hor_pred,
        reproj_after=args.reproj_after,
        seed=args.seed,
        save_dir=args.save_dir,
        show=not args.no_show,
    )
