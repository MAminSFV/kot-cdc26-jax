"""Tests for grids, polynomial/Fourier/kernel/Chebyshev lifts, and JAX k-means (pure JAX)."""

from __future__ import annotations

from math import comb

import jax
import jax.numpy as jnp
import pytest

import kot_jax  # noqa: F401
from kot_jax.dictionaries import (
    cheb_lift_and_deriv,
    cheb_lift_input,
    generate_n_d_grid,
    lift_state_kernel,
    make_edmd_dictionary,
    poly_dict,
    poly_lift_state,
)
from kot_jax.kmeans import kmeans


def _assert_allclose(actual: jax.Array, expected: jax.Array, *, rtol: float = 1e-7, atol: float = 1e-12) -> None:
    a = jnp.asarray(actual)
    b = jnp.asarray(expected)
    if not bool(jnp.allclose(a, b, rtol=rtol, atol=atol)):
        max_err = float(jnp.max(jnp.abs(a - b)))
        raise AssertionError(f"Arrays not close (max abs diff = {max_err:.3e}):\n  actual={a}\n  expected={b}")


def test_generate_n_d_grid_matlab_ordering():
    X = generate_n_d_grid([[-1.0, 1.0], [0.0, 2.0]], [3, 4])
    assert X.shape == (2, 12)
    _assert_allclose(X[0, :3], jnp.array([-1.0, 0.0, 1.0]))
    _assert_allclose(X[1, :3], jnp.array([0.0, 0.0, 0.0]))
    Xmat1 = X[0].reshape(3, 4, order="F")
    Xmat2 = X[1].reshape(3, 4, order="F")
    _assert_allclose(Xmat1[:, 0], jnp.array([-1.0, 0.0, 1.0]))
    _assert_allclose(Xmat2[0, :], jnp.linspace(0.0, 2.0, 4))


def test_edmd_poly_dict_puts_state_first():
    psi = poly_dict(degree=3, dim=2)
    X = jnp.array([[2.0, -1.5], [3.0, 0.5]], dtype=jnp.float64)
    Z = psi(X)
    assert Z.shape == (comb(2 + 3, 3), 2)
    _assert_allclose(Z[:2, :], X, atol=1e-14)
    z_single = psi(X[:, 0])
    assert z_single.shape == (comb(2 + 3, 3),)
    _assert_allclose(z_single, Z[:, 0], atol=1e-14)


def test_koopman_mpc_poly_lift_ordering():
    X = jnp.array([[2.0, -1.0], [3.0, 0.5]], dtype=jnp.float64)
    Z = poly_lift_state(X, degree=2)
    expected = jnp.array(
        [
            [1.0, 1.0],
            [2.0, -1.0],
            [3.0, 0.5],
            [4.0, 1.0],
            [6.0, -0.5],
            [9.0, 0.25],
        ],
        dtype=jnp.float64,
    )
    _assert_allclose(Z, expected, atol=1e-14)


def test_chebyshev_lift_and_autodiff_derivative():
    deg = 8
    u_vec = jnp.linspace(-0.95, 0.95, 11, dtype=jnp.float64)
    V = cheb_lift_input(u_vec, deg)
    assert V.shape == (deg + 1, 11)
    # Trigonometric identity: T_k(u) = cos(k * arccos(u)) for u in [-1, 1]
    theta = jnp.arccos(u_vec)
    for k in range(deg + 1):
        _assert_allclose(V[k], jnp.cos(k * theta), atol=1e-13)

    u_scalar = jnp.asarray(0.63, dtype=jnp.float64)
    v, dv = cheb_lift_and_deriv(u_scalar, deg)
    th_s = jnp.arccos(u_scalar)
    for k in range(deg + 1):
        _assert_allclose(v[k], jnp.cos(k * th_s), atol=1e-13)
        expected_dv = k * jnp.sin(k * th_s) / jnp.sqrt(1.0 - u_scalar**2)
        _assert_allclose(dv[k], expected_dv, atol=1e-12)


def test_kernel_lifts_and_prepend_state():
    key = jax.random.PRNGKey(0)
    X = jax.random.normal(key, (2, 15))
    C_x = jax.random.normal(jax.random.PRNGKey(1), (2, 10))

    for ktype, hp in ((1, (0.8,)), (2, (0.8, 2.0)), (3, (0.8,))):
        Z_pure = lift_state_kernel(X, C_x, hp, ktype, prepend_state=False)
        assert Z_pure.shape == (10, 15)
        Z_prep = lift_state_kernel(X, C_x, hp, ktype, prepend_state=True)
        assert Z_prep.shape == (13, 15)
        _assert_allclose(Z_prep[0], jnp.ones(15), atol=1e-14)
        _assert_allclose(Z_prep[1:3], X, atol=1e-14)
        _assert_allclose(Z_prep[3:], Z_pure, atol=1e-14)


def test_edmd_dictionaries():
    X = generate_n_d_grid([[-1.0, 1.0], [-1.0, 1.0]], [5, 5])
    key = jax.random.PRNGKey(7)
    for dtype in ("poly", "fourier", "rbf"):
        psi, inc = make_edmd_dictionary(dtype, X, num_feat=12, degree=3, include_state=True, key=key)
        assert inc is True
        Z = psi(X)
        _assert_allclose(Z[:2], X, atol=1e-14)


def test_jax_kmeans_recovers_clusters_and_handles_edge_cases():
    key = jax.random.PRNGKey(123)
    true_centers = jnp.array([[-5.0, -5.0], [5.0, -5.0], [0.0, 6.0]], dtype=jnp.float64)
    k1, k2, k3, k_run = jax.random.split(key, 4)
    X = jnp.concatenate(
        [
            true_centers[0] + 0.1 * jax.random.normal(k1, (40, 2)),
            true_centers[1] + 0.1 * jax.random.normal(k2, (40, 2)),
            true_centers[2] + 0.1 * jax.random.normal(k3, (40, 2)),
        ],
        axis=0,
    )
    labels, centers = kmeans(X, 3, k_run, max_iter=100, replicates=3)
    assert labels.shape == (120,)
    assert centers.shape == (3, 2)
    c_sorted = centers[jnp.argsort(centers[:, 0])]
    t_sorted = true_centers[jnp.argsort(true_centers[:, 0])]
    _assert_allclose(c_sorted, t_sorted, atol=0.1)

    small = X[:5]
    lbl_s, c_s = kmeans(small, 5, k_run)
    assert c_s.shape == (5, 2)
    assert lbl_s.shape == (5,)
    _assert_allclose(c_s, small, atol=1e-14)
    with pytest.raises(ValueError, match="cannot exceed"):
        kmeans(small, 10, k_run)
