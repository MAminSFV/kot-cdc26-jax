"""ODE integration via Diffrax & Equinox for the CDC 2026 Koopman benchmarks.

Provides:
- Bogacki-Shampine RK23 via ``diffrax.Bosh3`` (matching MATLAB ``ode23``)
- Dormand-Prince RK45 via ``diffrax.Dopri5`` (matching MATLAB ``ode45``)
- Uncontrolled Duffing oscillator (EDMD convention)
- Controlled Duffing oscillator (Koopman MPC convention, ``eqx.Module``)
- Nonlinearly actuated DC motor (Haseli & Cortes 2023, Example 9.1, ``eqx.Module``)
"""

from __future__ import annotations

from typing import Callable

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def ode23_integrate(
    rhs: Callable[[jax.Array, jax.Array], jax.Array],
    y0: jax.Array,
    t0: float,
    t1: float,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-6,
    max_steps: int = 4096,
) -> jax.Array:
    """Integrate ``dy/dt = rhs(t, y)`` from ``t0`` to ``t1`` via ``diffrax.Bosh3`` (Bogacki-Shampine RK23)."""
    y0_arr = jnp.asarray(y0, dtype=jnp.float64)
    term = diffrax.ODETerm(lambda t, y, _args: rhs(t, y))
    solver = diffrax.Bosh3()
    controller = diffrax.PIDController(rtol=rtol, atol=atol)
    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=t0,
        t1=t1,
        dt0=None,
        y0=y0_arr,
        stepsize_controller=controller,
        max_steps=max_steps,
    )
    assert sol.ys is not None
    return sol.ys[-1]


def ode45_integrate(
    rhs: Callable[[jax.Array, jax.Array], jax.Array],
    y0: jax.Array,
    t0: float,
    t1: float,
    *,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    max_steps: int = 4096,
) -> jax.Array:
    """Integrate ``dy/dt = rhs(t, y)`` from ``t0`` to ``t1`` via ``diffrax.Dopri5`` (Dormand-Prince RK45)."""
    y0_arr = jnp.asarray(y0, dtype=jnp.float64)
    term = diffrax.ODETerm(lambda t, y, _args: rhs(t, y))
    solver = diffrax.Dopri5()
    controller = diffrax.PIDController(rtol=rtol, atol=atol)
    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=t0,
        t1=t1,
        dt0=None,
        y0=y0_arr,
        stepsize_controller=controller,
        max_steps=max_steps,
    )
    assert sol.ys is not None
    return sol.ys[-1]


# =========================================================================
# Uncontrolled Duffing Oscillator (EDMD/ scripts convention)
#   dx1/dt = x2
#   dx2/dt = -delta * x2 - x1 * (beta + alpha * x1^2)
# =========================================================================


@eqx.filter_jit
def step_duffing_autonomous(
    x: jax.Array,
    *,
    dt: float = 0.25,
    delta: float = 0.5,
    beta: float = -1.0,
    alpha: float = 1.0,
) -> jax.Array:
    """Advance a single autonomous Duffing state ``x`` (shape ``(2,)``) by ``dt``."""

    def rhs(_t, s):
        return jnp.array([s[1], -delta * s[1] - s[0] * (beta + alpha * s[0] ** 2)])

    return ode23_integrate(rhs, x, 0.0, dt, rtol=1e-3, atol=1e-6)


@eqx.filter_jit
def step_duffing_autonomous_batch(
    X: jax.Array,
    *,
    dt: float = 0.25,
    delta: float = 0.5,
    beta: float = -1.0,
    alpha: float = 1.0,
) -> jax.Array:
    """Advance a batch of states ``X`` (shape ``(2, M)``) by ``dt`` via ``jax.vmap``."""
    step_fn = lambda x: step_duffing_autonomous(
        x, dt=dt, delta=delta, beta=beta, alpha=alpha
    )
    return jax.vmap(step_fn, in_axes=1, out_axes=1)(X)


@eqx.filter_jit
def rollout_duffing_autonomous_batch(
    X0: jax.Array,
    *,
    horizon: int,
    dt: float = 0.25,
    delta: float = 0.5,
    beta: float = -1.0,
    alpha: float = 1.0,
) -> jax.Array:
    """Roll out ``X0`` (shape ``(2, M)``) for ``horizon`` steps (returns ``(horizon+1, 2, M)``)."""

    def scan_step(X_curr, _):
        X_next = step_duffing_autonomous_batch(
            X_curr, dt=dt, delta=delta, beta=beta, alpha=alpha
        )
        return X_next, X_next

    _, X_rest = jax.lax.scan(scan_step, X0, None, length=horizon)
    return jnp.concatenate([X0[None, :, :], X_rest], axis=0)


# =========================================================================
# Forced Duffing Oscillator (Koopman_MPC/ scripts convention)
#   dx1/dt = x2
#   dx2/dt = -delta * x2 - alpha * x1 - beta * x1^3 + u
# =========================================================================


class DuffingMPCParams(eqx.Module):
    delta: float = eqx.field(default=0.5, static=True)
    alpha: float = eqx.field(default=-1.0, static=True)
    beta: float = eqx.field(default=1.0, static=True)
    Ts: float = eqx.field(default=0.05, static=True)


@eqx.filter_jit
def _step_duffing_mpc_jit(
    x: jax.Array, u_val: jax.Array, params: DuffingMPCParams
) -> jax.Array:
    def rhs(_t, s):
        return jnp.array(
            [
                s[1],
                -params.delta * s[1]
                - params.alpha * s[0]
                - params.beta * (s[0] ** 3)
                + u_val,
            ]
        )

    return ode45_integrate(rhs, x, 0.0, params.Ts, rtol=1e-7, atol=1e-9)


def step_duffing_mpc(
    x: jax.Array, u: jax.Array | float, params: DuffingMPCParams
) -> jax.Array:
    """Advance forced Duffing state ``x`` (shape ``(2,)``) by ``params.Ts`` under ZOH ``u``."""
    return _step_duffing_mpc_jit(
        jnp.asarray(x, dtype=jnp.float64),
        jnp.asarray(u, dtype=jnp.float64),
        params,
    )


@eqx.filter_jit
def simulate_duffing_mpc(
    x0: jax.Array, u_seq: jax.Array, params: DuffingMPCParams
) -> jax.Array:
    """Simulate forced Duffing over ``u_seq`` (length ``T``); returns ``(2, T+1)``."""
    x0_arr = jnp.asarray(x0, dtype=jnp.float64).reshape(2)
    u_arr = jnp.asarray(u_seq, dtype=jnp.float64).reshape(-1)

    def scan_step(x, u):
        x_next = step_duffing_mpc(x, u, params)
        return x_next, x_next

    _, X_rest = jax.lax.scan(scan_step, x0_arr, u_arr)
    return jnp.concatenate([x0_arr[:, None], X_rest.T], axis=1)


# =========================================================================
# DC Motor with Input Nonlinearity (Koopman_MPC/ scripts)
#   dx1/dt = -(Ra/La) x1 - (km/La) x2 f(u) + ua/La
#   dx2/dt = -(B /J ) x2 + (km/J ) x1 f(u) - tau_l/J
# =========================================================================


class DCMotorParams(eqx.Module):
    Ra: float = eqx.field(default=12.345, static=True)
    La: float = eqx.field(default=0.314, static=True)
    km: float = eqx.field(default=0.253, static=True)
    ua: float = eqx.field(default=60.0, static=True)
    B: float = eqx.field(default=0.00732, static=True)
    tau_l: float = eqx.field(default=1.47, static=True)
    J: float = eqx.field(default=0.00441, static=True)
    Ts: float = eqx.field(default=0.005, static=True)
    Sx_diag: tuple[float, float] = eqx.field(default=(0.1, 0.004), static=True)
    Su: float = eqx.field(default=0.25, static=True)
    input_nonlinearity: int = eqx.field(default=2, static=True)

    @property
    def Sx(self) -> jax.Array:
        return jnp.diag(jnp.array(self.Sx_diag, dtype=jnp.float64))

    @property
    def Sx_inv(self) -> jax.Array:
        return jnp.diag(
            jnp.array([1.0 / self.Sx_diag[0], 1.0 / self.Sx_diag[1]], dtype=jnp.float64)
        )

    @property
    def f_name(self) -> str:
        if self.input_nonlinearity == 1:
            return "saturated  f(u) = 2 tanh(u)"
        if self.input_nonlinearity == 2:
            return "non-monotone  f(u) = 2 tanh(u cos(u))"
        raise ValueError(f"input_nonlinearity must be 1 or 2 (got {self.input_nonlinearity}).")


def dcmotor_input_nonlinearity(u: jax.Array, kind: int) -> jax.Array:
    """Apply DC motor physical input nonlinearity ``f(u)``."""
    if kind == 1:
        return 2.0 * jnp.tanh(u)
    if kind == 2:
        return 2.0 * jnp.tanh(u * jnp.cos(u))
    raise ValueError(f"input_nonlinearity must be 1 or 2 (got {kind}).")


@eqx.filter_jit
def _step_dcmotor_jit(
    x: jax.Array, u_val: jax.Array, params: DCMotorParams
) -> jax.Array:
    fu = dcmotor_input_nonlinearity(u_val, params.input_nonlinearity)

    def rhs(_t, s):
        return jnp.array(
            [
                -(params.Ra / params.La) * s[0]
                - (params.km / params.La) * s[1] * fu
                + params.ua / params.La,
                -(params.B / params.J) * s[1]
                + (params.km / params.J) * s[0] * fu
                - params.tau_l / params.J,
            ]
        )

    return ode45_integrate(rhs, x, 0.0, params.Ts, rtol=1e-8, atol=1e-10)


def step_dcmotor(
    x: jax.Array, u: jax.Array | float, params: DCMotorParams
) -> jax.Array:
    """Advance DC motor physical state ``x`` (shape ``(2,)``) by ``params.Ts`` under ZOH ``u``."""
    return _step_dcmotor_jit(
        jnp.asarray(x, dtype=jnp.float64),
        jnp.asarray(u, dtype=jnp.float64),
        params,
    )


@eqx.filter_jit
def simulate_dcmotor(
    x0: jax.Array, u_seq: jax.Array, params: DCMotorParams
) -> jax.Array:
    """Simulate DC motor in physical coordinates over ``u_seq``; returns ``(2, T+1)``."""
    x0_arr = jnp.asarray(x0, dtype=jnp.float64).reshape(2)
    u_arr = jnp.asarray(u_seq, dtype=jnp.float64).reshape(-1)

    def scan_step(x, u):
        x_next = step_dcmotor(x, u, params)
        return x_next, x_next

    _, X_rest = jax.lax.scan(scan_step, x0_arr, u_arr)
    return jnp.concatenate([x0_arr[:, None], X_rest.T], axis=1)
