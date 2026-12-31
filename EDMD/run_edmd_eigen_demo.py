"""EDMD eigenfunction approximation & Region of Attraction (pure-JAX port of EDMD/run_EDMD_eigen_demo.m)."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import generate_n_d_grid, make_edmd_dictionary
from kot_jax.edmd import (
    DuffingEDMDParams,
    EigenAnalysisResult,
    compute_eigen_analysis,
    fit_edmd,
    generate_edmd_data,
)
from kot_jax.ode import step_duffing_autonomous_batch
from kot_jax.plotting import configure_matplotlib, finalize_figures


def run_edmd_eigen_demo(
    *,
    data_type: str = "grid",
    N_train: tuple[int, int] = (100, 100),
    range_train: tuple[tuple[float, float], tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0)),
    horizon: int = 10,
    dictionary_type: str = "rbf",
    num_feat: int = 600,
    degree: int = 7,
    include_state: bool = True,
    N_test: tuple[int, int] = (101, 101),
    range_test: tuple[tuple[float, float], tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0)),
    seed: int = 1,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> EigenAnalysisResult:
    """Run EDMD eigenfunction approximation and RoA estimation."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    params = DuffingEDMDParams(delta=0.5, beta=-1.0, alpha=1.0, dt=0.25)
    key = jax.random.PRNGKey(seed)

    X_test = generate_n_d_grid(list(map(list, range_test)), N_test)
    _Y_test = step_duffing_autonomous_batch(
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

    res = compute_eigen_analysis(A, C, psi, X_test)
    print(
        f"eigenvalues near 1: [{float(res.eigvals_near_one[0]):.8f}, "
        f"{float(res.eigvals_near_one[1]):.8f}]"
    )
    print(f"num_sig = {res.num_sig}")

    Xmat1 = X_test[0].reshape(N_test[0], N_test[1], order="F")
    Xmat2 = X_test[1].reshape(N_test[0], N_test[1], order="F")
    ef1_mat = res.eigfun_vals[0].reshape(N_test[0], N_test[1], order="F")
    ef2_mat = res.eigfun_vals[1].reshape(N_test[0], N_test[1], order="F")

    figs: list[tuple[str, object]] = []

    fig1 = plt.figure(figsize=(7, 5))
    ax1 = fig1.add_subplot(111, projection="3d")
    ax1.plot_surface(Xmat1, Xmat2, ef1_mat, cmap="viridis")
    ax1.set_xlabel("x_1")
    ax1.set_ylabel("x_2")
    ax1.set_zlabel(r"$\hat{\zeta}_1(x)$")
    ax1.set_title(
        f"Eigenfunction 1 (lambda={float(res.eigvals_near_one[0]):.5f}, approx. constant)"
    )
    figs.append(("edmd_eigen_fun1", fig1))

    fig2 = plt.figure(figsize=(7, 5))
    ax2 = fig2.add_subplot(111, projection="3d")
    ax2.plot_surface(Xmat1, Xmat2, ef2_mat, cmap="coolwarm")
    ax2.set_xlabel("x_1")
    ax2.set_ylabel("x_2")
    ax2.set_zlabel(r"$\hat{\zeta}_2(x)$")
    ax2.set_title(
        f"Eigenfunction 2 (lambda={float(res.eigvals_near_one[1]):.5f}, RoA indicator)"
    )
    figs.append(("edmd_eigen_fun2", fig2))

    mask_neg = res.eigfun_vals[1] < 0.0
    mask_pos = res.eigfun_vals[1] > 0.0
    roa1 = X_test[:, mask_neg]
    roa2 = X_test[:, mask_pos]

    fig3, ax3 = plt.subplots(figsize=(6, 6))
    ax3.plot(roa1[0], roa1[1], "r*", markersize=2, label="RoA 1 (eigfun < 0)")
    ax3.plot(roa2[0], roa2[1], "g*", markersize=2, label="RoA 2 (eigfun > 0)")
    ax3.set_xlabel("x_1")
    ax3.set_ylabel("x_2")
    ax3.set_title(f"Estimated Regions of Attraction ({dictionary_type})")
    ax3.legend(loc="best")
    ax3.grid(True, alpha=0.4)
    figs.append(("edmd_eigen_roa", fig3))

    finalize_figures(figs, save_dir=save_dir, show=show)
    return res


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDMD eigenfunction and RoA demo.")
    parser.add_argument("--data-type", choices=("grid", "trajectory"), default="grid")
    parser.add_argument("--n-train", type=int, nargs=2, default=[100, 100])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--dictionary-type", choices=("poly", "fourier", "rbf"), default="rbf")
    parser.add_argument("--num-feat", type=int, default=600)
    parser.add_argument("--degree", type=int, default=7)
    parser.add_argument("--no-include-state", action="store_true")
    parser.add_argument("--n-test", type=int, nargs=2, default=[101, 101])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_edmd_eigen_demo(
        data_type=args.data_type,
        N_train=(args.n_train[0], args.n_train[1]),
        horizon=args.horizon,
        dictionary_type=args.dictionary_type,
        num_feat=args.num_feat,
        degree=args.degree,
        include_state=not args.no_include_state,
        N_test=(args.n_test[0], args.n_test[1]),
        seed=args.seed,
        save_dir=args.save_dir,
        show=not args.no_show,
    )
