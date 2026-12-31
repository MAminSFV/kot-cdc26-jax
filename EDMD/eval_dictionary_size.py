"""Dictionary-size ablation study for autonomous EDMD (pure-JAX port of EDMD/eval_dictionary_size.m)."""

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
)
from kot_jax.ode import step_duffing_autonomous_batch
from kot_jax.plotting import configure_matplotlib, finalize_figures

DEFAULT_DICT_RANGES = {
    "fourier": 100,
    "rbf": 200,
    "poly": 19,
}


def eval_dictionary_size(
    *,
    data_type: str = "grid",
    N_train: tuple[int, int] = (15, 15),
    range_train: tuple[tuple[float, float], tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0)),
    horizon: int = 10,
    dictionary_type: str = "fourier",
    include_state: bool = True,
    dict_range: int | None = None,
    N_test: tuple[int, int] = (101, 101),
    range_test: tuple[tuple[float, float], tuple[float, float]] = ((-2.0, 2.0), (-2.0, 2.0)),
    seed: int = 1,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> dict[str, jax.Array]:
    """Run dictionary-size sweep and return pure ``jax.Array`` metrics over ``k = 2..dict_range``."""
    configure_matplotlib(show)
    import matplotlib.pyplot as plt

    if dict_range is None:
        if dictionary_type not in DEFAULT_DICT_RANGES:
            raise ValueError(f"Unknown dictionary_type '{dictionary_type}'.")
        dict_range = DEFAULT_DICT_RANGES[dictionary_type]

    params = DuffingEDMDParams(delta=0.5, beta=-1.0, alpha=1.0, dt=0.25)
    key = jax.random.PRNGKey(seed)

    X_test = generate_n_d_grid(list(map(list, range_test)), N_test)
    Y_test = step_duffing_autonomous_batch(
        X_test, dt=params.dt, delta=params.delta, beta=params.beta, alpha=params.alpha
    )
    X_train, Y_train = generate_edmd_data(
        data_type, list(map(list, range_train)), N_train, params, horizon=horizon
    )

    k_values = list(range(2, dict_range + 1))
    num_dict_list: list[int] = []
    err_mean_list: list[float] = []
    err_max_list: list[float] = []
    eprop_test_mean_list: list[float] = []
    eprop_test_max_list: list[float] = []
    eproj_test_mean_list: list[float] = []
    eproj_test_max_list: list[float] = []
    eprop_train_mean_list: list[float] = []
    eprop_train_max_list: list[float] = []
    eproj_train_mean_list: list[float] = []
    eproj_train_max_list: list[float] = []

    keys = jax.random.split(key, len(k_values))
    for idx, k in enumerate(k_values):
        psi, eff_include_state = make_edmd_dictionary(
            dictionary_type,
            X_train,
            num_feat=k,
            degree=k,
            include_state=include_state,
            key=keys[idx],
        )
        psi_X = psi(X_train)
        psi_Y = psi(Y_train)
        num_dict_list.append(int(psi_X.shape[0]))

        A, C = fit_edmd(psi_X, psi_Y, Y_train, include_state=eff_include_state)

        test_eval = evaluate_edmd_errors(A, C, psi, X_test, Y_test)
        train_eval = evaluate_edmd_errors(A, C, psi, X_train, Y_train)

        err_mean_list.append(float(jnp.mean(test_eval["err"])))
        err_max_list.append(float(jnp.max(test_eval["err"])))
        eprop_test_mean_list.append(float(jnp.mean(test_eval["e_prop"])))
        eprop_test_max_list.append(float(jnp.max(test_eval["e_prop"])))
        eproj_test_mean_list.append(float(jnp.mean(test_eval["e_proj"])))
        eproj_test_max_list.append(float(jnp.max(test_eval["e_proj"])))
        eprop_train_mean_list.append(float(jnp.mean(train_eval["e_prop"])))
        eprop_train_max_list.append(float(jnp.max(train_eval["e_prop"])))
        eproj_train_mean_list.append(float(jnp.mean(train_eval["e_proj"])))
        eproj_train_max_list.append(float(jnp.max(train_eval["e_proj"])))

    num_dict = jnp.array(num_dict_list, dtype=jnp.int32)
    err_mean = jnp.array(err_mean_list, dtype=jnp.float64)
    err_max = jnp.array(err_max_list, dtype=jnp.float64)
    eprop_test_mean = jnp.array(eprop_test_mean_list, dtype=jnp.float64)
    eprop_test_max = jnp.array(eprop_test_max_list, dtype=jnp.float64)
    eproj_test_mean = jnp.array(eproj_test_mean_list, dtype=jnp.float64)
    eproj_test_max = jnp.array(eproj_test_max_list, dtype=jnp.float64)
    eprop_train_mean = jnp.array(eprop_train_mean_list, dtype=jnp.float64)
    eprop_train_max = jnp.array(eprop_train_max_list, dtype=jnp.float64)
    eproj_train_mean = jnp.array(eproj_train_mean_list, dtype=jnp.float64)
    eproj_train_max = jnp.array(eproj_train_max_list, dtype=jnp.float64)

    best_idx = int(jnp.argmin(err_mean))
    print(
        f"Completed dictionary size ablation ({dictionary_type}, k=2..{dict_range}): "
        f"min mean pred error = {float(err_mean[best_idx]):.4e} at dict size {int(num_dict[best_idx])}"
    )

    figs: list[tuple[str, object]] = []
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(num_dict, err_mean, label="err_mean (test)")
    ax1.plot(num_dict, eprop_test_mean, label="eprop_test_mean")
    ax1.plot(num_dict, eprop_train_mean, label="eprop_train_mean")
    ax1.set_xlabel("Dictionary size")
    ax1.set_ylabel("Mean squared error")
    ax1.set_title(f"EDMD Mean Errors vs Dictionary Size ({dictionary_type})")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.4)
    figs.append(("eval_dict_size_mean", fig1))

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.plot(num_dict, err_max, label="err_max (test)")
    ax2.plot(num_dict, eprop_test_max, label="eprop_test_max")
    ax2.plot(num_dict, eprop_train_max, label="eprop_train_max")
    ax2.set_xlabel("Dictionary size")
    ax2.set_ylabel("Max squared error")
    ax2.set_title(f"EDMD Max Errors vs Dictionary Size ({dictionary_type})")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.4)
    figs.append(("eval_dict_size_max", fig2))

    finalize_figures(figs, save_dir=save_dir, show=show)

    return {
        "num_dict": num_dict,
        "err_mean": err_mean,
        "err_max": err_max,
        "eprop_test_mean": eprop_test_mean,
        "eprop_test_max": eprop_test_max,
        "eproj_test_mean": eproj_test_mean,
        "eproj_test_max": eproj_test_max,
        "eprop_train_mean": eprop_train_mean,
        "eprop_train_max": eprop_train_max,
        "eproj_train_mean": eproj_train_mean,
        "eproj_train_max": eproj_train_max,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EDMD accuracy across dictionary sizes.")
    parser.add_argument("--data-type", choices=("grid", "trajectory"), default="grid")
    parser.add_argument("--n-train", type=int, nargs=2, default=[15, 15])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--dictionary-type", choices=("poly", "fourier", "rbf"), default="fourier")
    parser.add_argument("--dict-range", type=int, default=None)
    parser.add_argument("--no-include-state", action="store_true")
    parser.add_argument("--n-test", type=int, nargs=2, default=[101, 101])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    eval_dictionary_size(
        data_type=args.data_type,
        N_train=(args.n_train[0], args.n_train[1]),
        horizon=args.horizon,
        dictionary_type=args.dictionary_type,
        include_state=not args.no_include_state,
        dict_range=args.dict_range,
        N_test=(args.n_test[0], args.n_test[1]),
        seed=args.seed,
        save_dir=args.save_dir,
        show=not args.no_show,
    )
