"""Tests for Diffrax ODE integrators and dynamical system simulators (pure JAX)."""

from __future__ import annotations

import diffrax
import jax
import jax.numpy as jnp

import kot_jax  # noqa: F401
from kot_jax.ode import (
    DCMotorParams,
    DuffingMPCParams,
    dcmotor_input_nonlinearity,
    ode23_integrate,
    ode45_integrate,
    rollout_duffing_autonomous_batch,
    simulate_dcmotor,
    simulate_duffing_mpc,
    step_dcmotor,
    step_duffing_autonomous,
    step_duffing_autonomous_batch,
    step_duffing_mpc,
)


def _assert_allclose(actual: jax.Array, expected: jax.Array, *, rtol: float = 1e-7, atol: float = 1e-8) -> None:
    a = jnp.asarray(actual)
    b = jnp.asarray(expected)
    ok = bool(jnp.allclose(a, b, rtol=rtol, atol=atol))
    if not ok:
        max_err = float(jnp.max(jnp.abs(a - b)))
        raise AssertionError(f"Arrays not close (max abs diff = {max_err:.3e}):\n  actual={a}\n  expected={b}")


def _dopri8_ref(rhs, y0: jax.Array, t1: float) -> jax.Array:
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Dopri8(),
        t0=0.0,
        t1=t1,
        dt0=None,
        y0=y0,
        stepsize_controller=diffrax.PIDController(rtol=1e-12, atol=1e-14),
    )
    assert sol.ys is not None
    return sol.ys[-1]


def test_ode45_matches_dopri8_on_duffing():
    params = DuffingMPCParams(delta=0.5, alpha=-1.0, beta=1.0, Ts=0.05)
    x0 = jnp.array([1.5, -0.8], dtype=jnp.float64)
    u = 2.1

    def rhs(_t, s, _args):
        return jnp.array([s[1], -params.delta * s[1] - params.alpha * s[0] - params.beta * s[0] ** 3 + u])

    x_ref = _dopri8_ref(rhs, x0, params.Ts)
    x_jax = step_duffing_mpc(x0, u, params)
    _assert_allclose(x_jax, x_ref, rtol=1e-7, atol=1e-8)


def test_ode23_matches_dopri8_on_autonomous_duffing():
    x0 = jnp.array([-1.25, 1.4], dtype=jnp.float64)
    dt = 0.25

    def rhs(_t, s, _args):
        return jnp.array([s[1], -0.5 * s[1] - s[0] * (-1.0 + 1.0 * s[0] ** 2)])

    x_ref = _dopri8_ref(rhs, x0, dt)
    x_jax = step_duffing_autonomous(x0, dt=dt)
    _assert_allclose(x_jax, x_ref, rtol=1e-3, atol=1e-5)


def test_dcmotor_matches_exact_jax_matrix_exponential():
    for nonlin in (1, 2):
        params = DCMotorParams(input_nonlinearity=nonlin)
        x0 = jnp.array([3.0, -40.0], dtype=jnp.float64)
        u = 1.7
        fu = dcmotor_input_nonlinearity(jnp.asarray(u, dtype=jnp.float64), nonlin)

        A = jnp.array(
            [
                [-(params.Ra / params.La), -(params.km / params.La) * fu],
                [(params.km / params.J) * fu, -(params.B / params.J)],
            ],
            dtype=jnp.float64,
        )
        b = jnp.array([params.ua / params.La, -params.tau_l / params.J], dtype=jnp.float64)
        M = jnp.zeros((3, 3), dtype=jnp.float64).at[:2, :2].set(A).at[:2, 2].set(b)
        aug = jax.scipy.linalg.expm(M * params.Ts)
        x_exact = aug[:2, :2] @ x0 + aug[:2, 2]

        x_jax = step_dcmotor(x0, u, params)
        _assert_allclose(x_jax, x_exact, rtol=1e-8, atol=1e-9)


def test_batch_and_scan_simulators():
    X0 = jnp.array([[-1.0, 0.5, 1.5], [0.2, -0.7, 0.3]], dtype=jnp.float64)
    Y_batch = step_duffing_autonomous_batch(X0, dt=0.25)
    for i in range(X0.shape[1]):
        _assert_allclose(Y_batch[:, i], step_duffing_autonomous(X0[:, i], dt=0.25), atol=1e-13)

    traj = rollout_duffing_autonomous_batch(X0, horizon=4, dt=0.25)
    assert traj.shape == (5, 2, 3)
    _assert_allclose(traj[1], Y_batch, atol=1e-13)

    u_seq = jnp.linspace(-1.0, 1.0, 10)
    X_duf = simulate_duffing_mpc(jnp.array([1.0, 0.0]), u_seq, DuffingMPCParams())
    assert X_duf.shape == (2, 11)
    X_dc = simulate_dcmotor(jnp.array([0.0, 0.0]), u_seq, DCMotorParams())
    assert X_dc.shape == (2, 11)


def test_generic_ode23_ode45_harmonic_oscillator():
    def harmonic(_t, y):
        return jnp.array([y[1], -y[0]])

    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    y_rk45 = ode45_integrate(harmonic, y0, 0.0, 1.0, rtol=1e-9, atol=1e-11)
    y_rk23 = ode23_integrate(harmonic, y0, 0.0, 1.0, rtol=1e-5, atol=1e-8)
    expected = jnp.array([jnp.cos(1.0), -jnp.sin(1.0)], dtype=jnp.float64)
    _assert_allclose(y_rk45, expected, atol=1e-8)
    _assert_allclose(y_rk23, expected, atol=1e-4)
