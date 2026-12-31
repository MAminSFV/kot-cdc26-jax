"""Tests for Equinox EDMDc models, Safetensors serialization, autodiff MPC gradients, and JAX solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from safetensors import safe_open

import kot_jax  # noqa: F401
from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import (
    FITTERS,
    MODEL_NAMES,
    fit_bilinear,
    fit_geko,
    fit_kcf,
    fit_linear,
    load_koopman_bundle,
    predict_step,
    rollout,
    save_koopman_bundle,
)
from kot_jax.mpc import (
    dcmotor_mpc_cost,
    duffing_mpc_cost,
    make_mpc_step_solver,
)


def _assert_allclose(
    actual: jax.Array | float,
    expected: jax.Array | float,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    msg: str = "",
) -> None:
    a = jnp.asarray(actual, dtype=jnp.float64)
    b = jnp.asarray(expected, dtype=jnp.float64)
    if not bool(jnp.allclose(a, b, rtol=rtol, atol=atol)):
        max_err = float(jnp.max(jnp.abs(a - b)))
        raise AssertionError(f"{msg} Arrays not close (max abs diff = {max_err:.3e}):\n  actual={a}\n  expected={b}")


def _make_synthetic_dataset(nz: int = 6, nv: int = 4, n_pairs: int = 120):
    key = jax.random.PRNGKey(99)
    k1, k2, k3 = jax.random.split(key, 3)
    Z = jax.random.normal(k1, (nz, n_pairs))
    U = jax.random.uniform(k2, (1, n_pairs), minval=-1.0, maxval=1.0)
    V = cheb_lift_input(U[0], nv - 1)
    A_true = 0.7 * jnp.eye(nz) + 0.05 * jax.random.normal(k3, (nz, nz))
    B_true = jnp.linspace(-0.2, 0.2, nz)
    Zp = A_true @ Z + B_true[:, None] * U + 0.03 * (Z * U)
    return Z, V, U, Zp


def test_edmdc_kronecker_matches_explicit_kron():
    Z, V, U, Zp = _make_synthetic_dataset(nz=6, nv=4, n_pairs=150)
    gamma = 1e-4
    couple_idx = jnp.array([0, 1, 2], dtype=jnp.int32)

    m_lin = fit_linear(Z, V, U, Zp, gamma)
    m_bil = fit_bilinear(Z, V, U, Zp, gamma)
    m_geko = fit_geko(Z, V, U, Zp, gamma)
    m_kcf = fit_kcf(Z, V, U, Zp, gamma, couple_idx)

    z = Z[:, 0]
    v = V[:, 0]
    u = U[0, 0]

    _assert_allclose(predict_step(m_lin, z, v, u), m_lin.A @ z + m_lin.B * u, atol=1e-13)
    _assert_allclose(
        predict_step(m_bil, z, v, u), m_bil.A @ z + m_bil.B * u + m_bil.N @ (z * u), atol=1e-13
    )
    _assert_allclose(predict_step(m_geko, z, v, u), m_geko.K @ jnp.kron(z, v), atol=1e-13)
    assert m_kcf.v_const_dropped is True
    _assert_allclose(
        predict_step(m_kcf, z, v, u),
        m_kcf.A11 @ z + m_kcf.A12 @ jnp.kron(v[1:], z[couple_idx]),
        atol=1e-13,
    )

    Z_hat = rollout(m_kcf, Z[:, 0], V[:, :10], U[0, :10])
    assert Z_hat.shape == (6, 11)
    z_curr = Z[:, 0]
    for t in range(10):
        z_curr = predict_step(m_kcf, z_curr, V[:, t], U[0, t])
        _assert_allclose(Z_hat[:, t + 1], z_curr, atol=1e-13)


def test_autodiff_mpc_gradients_match_jacfwd_and_finite_differences():
    Z, V, U, Zp = _make_synthetic_dataset(nz=6, nv=4, n_pairs=150)
    gamma = 1e-3
    couple_idx = jnp.array([0, 1, 2], dtype=jnp.int32)
    models = [f(Z, V, U, Zp, gamma, couple_idx) for f in FITTERS]

    Hp = 8
    deg_cheb_u = 3
    Su = 0.3
    z0 = Z[:, 0]
    z_ref = jnp.zeros_like(z0)
    D_lin = jnp.eye(6)[:2, :]
    Q_z = D_lin.T @ jnp.diag(jnp.array([10.0, 1.0])) @ D_lin
    H_lift = jnp.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    r_win = jnp.linspace(-40.0, -30.0, Hp)
    u_prev = jnp.asarray(0.25)
    u_seq = jnp.linspace(-0.8, 0.9, Hp)
    eps = 1e-5

    for name, mod in zip(MODEL_NAMES, models):
        duf_fn = lambda u: duffing_mpc_cost(u, z0, z_ref, mod, Q_z, 0.1, 0.01, u_prev, deg_cheb_u, Su)
        _, g_duf = jax.value_and_grad(duf_fn)(u_seq)
        g_duf_fwd = jax.jacfwd(duf_fn)(u_seq)
        _assert_allclose(g_duf, g_duf_fwd, rtol=1e-12, atol=1e-12, msg=f"Duffing AD ({name})")

        fd_duf = jnp.array(
            [
                (duf_fn(u_seq.at[k].add(eps)) - duf_fn(u_seq.at[k].add(-eps))) / (2.0 * eps)
                for k in range(Hp)
            ]
        )
        _assert_allclose(g_duf, fd_duf, rtol=1e-5, atol=1e-5, msg=f"Duffing FD ({name})")

        dc_fn = lambda u: dcmotor_mpc_cost(u, z0, r_win, mod, H_lift, 4.0, 0.1, 0.01, u_prev, deg_cheb_u, Su)
        _, g_dc = jax.value_and_grad(dc_fn)(u_seq)
        g_dc_fwd = jax.jacfwd(dc_fn)(u_seq)
        _assert_allclose(g_dc, g_dc_fwd, rtol=1e-12, atol=1e-12, msg=f"DC motor AD ({name})")

        fd_dc = jnp.array(
            [
                (dc_fn(u_seq.at[k].add(eps)) - dc_fn(u_seq.at[k].add(-eps))) / (2.0 * eps)
                for k in range(Hp)
            ]
        )
        _assert_allclose(g_dc, fd_dc, rtol=1e-5, atol=1e-5, msg=f"DC motor FD ({name})")


def test_pure_jax_solvers_agree_across_pnewton_optimistix_and_optax():
    Z, V, U, Zp = _make_synthetic_dataset(nz=6, nv=4, n_pairs=150)
    couple_idx = jnp.array([0, 1, 2], dtype=jnp.int32)
    models = [f(Z, V, U, Zp, 1e-2, couple_idx) for f in FITTERS]

    Hp = 8
    lb = jnp.full((Hp,), -1.5)
    ub = jnp.full((Hp,), 1.5)
    u_init = jnp.zeros((Hp,))
    z0 = Z[:, 0]
    z_ref = jnp.zeros_like(z0)
    D_lin = jnp.eye(6)[:2, :]
    Q_z = D_lin.T @ jnp.diag(jnp.array([10.0, 1.0])) @ D_lin
    u_prev = jnp.asarray(0.0)

    for name, mod in zip(MODEL_NAMES, models):
        cost_fn = lambda u: duffing_mpc_cost(u, z0, z_ref, mod, Q_z, 0.1, 0.01, u_prev, 3, 1.0 / 3.0)
        s_pn = make_mpc_step_solver(cost_fn, lb, ub, solver="pnewton", gtol=1e-7, xtol=1e-9)
        s_optx_b = make_mpc_step_solver(cost_fn, lb, ub, solver="optimistix_bfgs", gtol=1e-7, xtol=1e-9)
        s_optx_l = make_mpc_step_solver(cost_fn, lb, ub, solver="optimistix_lbfgs", gtol=1e-7, xtol=1e-9)
        s_optax = make_mpc_step_solver(cost_fn, lb, ub, solver="optax_lbfgs", gtol=1e-7)

        u_pn, f_pn = s_pn(u_init)
        u_ob, f_ob = s_optx_b(u_init)
        u_ol, f_ol = s_optx_l(u_init)
        u_oa, f_oa = s_optax(u_init)

        assert bool(jnp.all(u_pn >= -1.5 - 1e-12)) and bool(jnp.all(u_pn <= 1.5 + 1e-12))
        _assert_allclose(f_pn, f_ob, rtol=1e-4, atol=1e-5, msg=f"pnewton vs optimistix_bfgs ({name})")
        _assert_allclose(f_pn, f_ol, rtol=1e-4, atol=1e-5, msg=f"pnewton vs optimistix_lbfgs ({name})")
        _assert_allclose(f_pn, f_oa, rtol=1e-4, atol=1e-5, msg=f"pnewton vs optax_lbfgs ({name})")
        _assert_allclose(u_pn, u_ob, atol=2e-3, msg=f"u mismatch ({name})")


def test_solvers_active_box_bounds_with_large_outward_gradient():
    """Active bounds with huge outward multipliers must not shrink free-variable steps."""
    lb = jnp.array([-3.0, -3.0, -3.0, -3.0], dtype=jnp.float64)
    ub = jnp.array([3.0, 3.0, 3.0, 3.0], dtype=jnp.float64)
    # Coords 0 & 3 are strongly active at ub / lb; coords 1 & 2 are strictly interior.
    target = jnp.array([1000.0, 0.5, -1.25, -1000.0], dtype=jnp.float64)
    weights = jnp.array([10.0, 1.0, 2.0, 10.0], dtype=jnp.float64)
    cost_fn = lambda u: jnp.sum(weights * (u - target) ** 2)
    u_expected = jnp.clip(target, lb, ub)
    u_init = jnp.array([3.0, -2.0, 2.5, -3.0], dtype=jnp.float64)

    for sname in ("pnewton", "optimistix_bfgs", "optimistix_lbfgs", "optax_lbfgs"):
        solve = make_mpc_step_solver(
            cost_fn, lb, ub, solver=sname, max_iter=150, gtol=1e-6, xtol=1e-8
        )
        u_opt, f_opt = solve(u_init)
        _assert_allclose(u_opt, u_expected, rtol=1e-3, atol=1e-3, msg=f"active-bound ({sname})")
        _assert_allclose(f_opt, float(cost_fn(u_expected)), rtol=1e-5, atol=1e-4, msg=f"active-cost ({sname})")


def test_solvers_escape_warm_started_boundary():
    """Warm-starting directly on lb must still escape cleanly to an interior optimum."""
    lb = jnp.array([-3.0, -3.0], dtype=jnp.float64)
    ub = jnp.array([3.0, 3.0], dtype=jnp.float64)
    target = jnp.array([0.5, 0.5], dtype=jnp.float64)
    cost_fn = lambda u: 10.0 * jnp.sum((u - target) ** 2)
    u_init = jnp.array([-3.0, -3.0], dtype=jnp.float64)

    for sname in ("pnewton", "optimistix_bfgs", "optimistix_lbfgs", "optax_lbfgs"):
        solve = make_mpc_step_solver(
            cost_fn, lb, ub, solver=sname, max_iter=150, gtol=1e-6, xtol=1e-8
        )
        u_opt, f_opt = solve(u_init)
        _assert_allclose(u_opt, target, rtol=1e-3, atol=1e-3, msg=f"boundary-escape ({sname})")
        _assert_allclose(f_opt, 0.0, atol=1e-4, msg=f"boundary-escape cost ({sname})")


def test_safetensors_koopman_bundle_roundtrip(tmp_path):
    Z, V, U, Zp = _make_synthetic_dataset(nz=6, nv=4, n_pairs=100)
    couple_idx = jnp.array([0, 1, 2], dtype=jnp.int32)
    M_ms = [f(Z, V, U, Zp, 1e-3, couple_idx) for f in FITTERS]
    M_1s = [f(Z, V, U, Zp, 2e-3, couple_idx) for f in FITTERS]
    D_lin = jnp.eye(6)[:2, :]
    C_x = jnp.ones((2, 6))

    path = save_koopman_bundle(
        tmp_path / "bundle.safetensors",
        M_ms=M_ms,
        M_1s=M_1s,
        D_lin=D_lin,
        C_x=C_x,
        metadata={"KERNEL_TYPE": 1, "nz": 6, "nv": 4, "model_names": list(MODEL_NAMES)},
    )
    assert path.suffix == ".safetensors"
    with safe_open(str(path), framework="flax") as sf:
        assert "metadata_json" in (sf.metadata() or {})
        assert "D_lin" in sf.keys()

    loaded = load_koopman_bundle(path)
    assert isinstance(loaded["D_lin"], jax.Array)
    _assert_allclose(loaded["D_lin"], D_lin, atol=1e-15)
    _assert_allclose(loaded["C_x"], C_x, atol=1e-15)
    for i in range(4):
        z = Z[:, 0]
        v = V[:, 0]
        u = U[0, 0]
        _assert_allclose(
            predict_step(loaded["M_ms"][i], z, v, u),
            predict_step(M_ms[i], z, v, u),
            atol=1e-14,
        )
        _assert_allclose(
            predict_step(loaded["M_1s"][i], z, v, u),
            predict_step(M_1s[i], z, v, u),
            atol=1e-14,
        )
