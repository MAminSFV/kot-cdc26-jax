"""Tests for autonomous EDMD fitting, rollouts, and eigenfunction RoA separation (pure JAX)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import kot_jax  # noqa: F401
from kot_jax.dictionaries import generate_n_d_grid, make_edmd_dictionary
from kot_jax.edmd import (
    DuffingEDMDParams,
    compute_eigen_analysis,
    evaluate_edmd_errors,
    fit_edmd,
    generate_edmd_data,
    rollout_edmd_reprojected,
)


def _assert_allclose(actual: jax.Array, expected: jax.Array, *, rtol: float = 1e-7, atol: float = 1e-12) -> None:
    a = jnp.asarray(actual)
    b = jnp.asarray(expected)
    if not bool(jnp.allclose(a, b, rtol=rtol, atol=atol)):
        max_err = float(jnp.max(jnp.abs(a - b)))
        raise AssertionError(f"Arrays not close (max abs diff = {max_err:.3e}):\n  actual={a}\n  expected={b}")


def test_fit_edmd_recovers_exact_linear_dynamics():
    A_true = jnp.array([[0.9, 0.2], [-0.15, 0.85]], dtype=jnp.float64)
    X = generate_n_d_grid([[-2.0, 2.0], [-2.0, 2.0]], [7, 7])
    Y = A_true @ X

    psi, inc = make_edmd_dictionary("poly", X, degree=2, include_state=True)
    assert inc is True
    A_hat, C_hat = fit_edmd(psi(X), psi(Y), Y, include_state=inc)
    res = evaluate_edmd_errors(A_hat, C_hat, psi, X, Y)
    assert float(jnp.max(res["err"])) < 1e-24
    assert float(jnp.max(res["e_proj"])) < 1e-24

    # poly with include_state=False must preserve False (matching MATLAB)
    psi_p_no, inc_p_no = make_edmd_dictionary("poly", X, degree=2, include_state=False)
    assert inc_p_no is False
    A_p_no, C_p_no = fit_edmd(psi_p_no(X), psi_p_no(Y), Y, include_state=inc_p_no)
    res_p_no = evaluate_edmd_errors(A_p_no, C_p_no, psi_p_no, X, Y)
    assert float(jnp.max(res_p_no["err"])) < 1e-20

    psi_f, inc_f = make_edmd_dictionary(
        "fourier", X, num_feat=30, include_state=False, key=jax.random.PRNGKey(3)
    )
    assert inc_f is False
    A_f, C_f = fit_edmd(psi_f(X), psi_f(Y), Y, include_state=False)
    res_f = evaluate_edmd_errors(A_f, C_f, psi_f, X, Y)
    assert float(jnp.mean(res_f["err"])) < 1e-4


def test_edmd_data_generation_grid_and_trajectory():
    params = DuffingEDMDParams()
    Xg, Yg = generate_edmd_data("grid", [[-2.0, 2.0], [-2.0, 2.0]], [4, 4], params)
    assert Xg.shape == (2, 16)
    assert Yg.shape == (2, 16)

    Xt, Yt = generate_edmd_data("trajectory", [[-2.0, 2.0], [-2.0, 2.0]], [3, 3], params, horizon=6)
    assert Xt.shape == (2, 9 * 5)
    assert Yt.shape == (2, 9 * 5)
    _assert_allclose(Yt[:, 0], Xt[:, 1], atol=1e-14)


def test_edmd_rollout_reprojected_and_roa_eigenfunctions():
    params = DuffingEDMDParams()
    X_train, Y_train = generate_edmd_data("grid", [[-2.0, 2.0], [-2.0, 2.0]], [25, 25], params)
    psi, inc = make_edmd_dictionary("poly", X_train, degree=7, include_state=True)
    A, C = fit_edmd(psi(X_train), psi(Y_train), Y_train, include_state=inc)

    X0 = jnp.array([[-1.25, 1.25], [-0.5, 0.5]], dtype=jnp.float64)
    traj = rollout_edmd_reprojected(A, C, psi, X0, hor_pred=10, reproj_after=4)
    assert traj.shape == (11, 2, 2)
    _assert_allclose(traj[0], X0, atol=1e-14)

    X_probe = jnp.array([[-1.0, 1.0, -0.9, 0.9], [0.0, 0.0, 0.1, -0.1]], dtype=jnp.float64)
    eig_res = compute_eigen_analysis(A, C, psi, X_probe)
    _assert_allclose(eig_res.eigvals_near_one, jnp.array([1.0, 1.0]), atol=2e-2)
    ef2 = eig_res.eigfun_vals[1]
    assert float(ef2[0] * ef2[1]) < 0.0
    assert float(ef2[0] * ef2[2]) > 0.0
    assert float(ef2[1] * ef2[3]) > 0.0

    # Pure rotation matrix has no real eigenvalues -> must raise ValueError
    A_rot = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    C_rot = jnp.eye(2, dtype=jnp.float64)
    with pytest.raises(ValueError, match="at least 2 eigenvalues"):
        compute_eigen_analysis(A_rot, C_rot, lambda x: x, X_probe)
