"""Pure-JAX 4D underactuated Cart-Pendulum physics, symmetry-preserving S^1 lift, DARE MPC, and I/O.

Designed as the bonus robotics extension to the CDC 2026 Koopman Operator Theory tutorial:
- Exact rigid-body equations of motion matching MuJoCo's cart-pole model (``diffrax.Dopri5``)
- Translation-invariant 10-dim hybrid state + ``S^1``-trig observable lift ``CartPoleLiftSpec``
  (factors out exact trapezoidal cart kinematics ``p_{k+1} = p_k + 0.5*Ts*(dp_k + dp_{k+1})``)
- 4-level KCF angle-harmonic coupling hierarchy (level 2: 15 cols vs. 20 GeKo cols, zero spurious
  velocity-input coupling)
- Exact upright linearized DARE terminal Lyapunov matrix ``P`` + differentiable MPC cost
- Zero-pickle ``.safetensors`` bundle I/O reusing ``kot_jax.edmdc`` helpers
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import (
    KoopmanModel,
    load_koopman_bundle,
    predict_step,
    save_koopman_bundle,
)
from kot_jax.ode import ode45_integrate

jax.config.update("jax_enable_x64", True)

# KCF coupling index subsets (0-indexed into the 10-dim translation-invariant lift).
# Level 2 (nc=5) couples ONLY the constant + pure angle harmonics [1, sin, 1-cos, sin*omc, omc^2],
# matching the physics where cart force u enters accelerations multiplied by cos(theta) / D(theta).
# With deg_cheb_u = 1 (nv = 2), KCF has 10 + 1*5 = 15 cols vs. GeKo 10*2 = 20 cols.
KCF_COUPLE_LEVELS: dict[int, tuple[int, ...]] = {
    1: (0, 4, 5),
    2: (0, 4, 5, 6, 7),
    3: (0, 3, 4, 5, 6, 7, 8),
    4: tuple(range(10)),
}


class CartPoleParams(eqx.Module):
    """Physical and scaling parameters for the 4D Cart-Pendulum.

    State convention: ``x = [p, dp, theta, dth]`` where ``theta = 0`` is upright
    and ``theta > 0`` leans toward ``+X``.

    With ``u_max = 35.0 N`` and ``(M, m, g) = (1.0, 0.25, 9.81)``, the static
    torque-arrest angle is ``atan(35 / (1.25 * 9.81)) = 70.7 deg``.
    """

    M: float = eqx.field(default=1.0, static=True)
    m: float = eqx.field(default=0.25, static=True)
    l: float = eqx.field(default=0.5, static=True)
    I: float = eqx.field(default=0.25 / 12.0, static=True)
    bx: float = eqx.field(default=0.1, static=True)
    bth: float = eqx.field(default=0.02, static=True)
    g: float = eqx.field(default=9.81, static=True)
    Ts: float = eqx.field(default=0.03, static=True)
    p_scale: float = eqx.field(default=2.0, static=True)
    dp_scale: float = eqx.field(default=5.0, static=True)
    dth_scale: float = eqx.field(default=5.0, static=True)
    u_max: float = eqx.field(default=35.0, static=True)

    @property
    def Su(self) -> float:
        return 1.0 / self.u_max

    def to_dict(self) -> dict[str, float]:
        return {
            "M": float(self.M),
            "m": float(self.m),
            "l": float(self.l),
            "I": float(self.I),
            "bx": float(self.bx),
            "bth": float(self.bth),
            "g": float(self.g),
            "Ts": float(self.Ts),
            "p_scale": float(self.p_scale),
            "dp_scale": float(self.dp_scale),
            "dth_scale": float(self.dth_scale),
            "u_max": float(self.u_max),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CartPoleParams":
        return cls(**{k: float(v) for k, v in d.items()})


# =========================================================================
# Exact Rigid-Body Equations of Motion (Diffrax Dopri5)
# =========================================================================


@eqx.filter_jit
def _step_cartpole_jit(
    x: jax.Array, u_val: jax.Array, params: CartPoleParams
) -> jax.Array:
    J = params.I + params.m * (params.l**2)
    M_tot = params.M + params.m
    ml = params.m * params.l

    def rhs(_t, s):
        dp = s[1]
        th = s[2]
        dth = s[3]
        c = jnp.cos(th)
        sn = jnp.sin(th)
        D = M_tot * J - (ml * c) ** 2
        rhs_p = u_val - params.bx * dp + ml * sn * (dth**2)
        rhs_th = ml * params.g * sn - params.bth * dth
        ddp = (J * rhs_p - ml * c * rhs_th) / D
        ddth = (M_tot * rhs_th - ml * c * rhs_p) / D
        return jnp.array([dp, ddp, dth, ddth], dtype=jnp.float64)

    return ode45_integrate(rhs, x, 0.0, params.Ts, rtol=1e-8, atol=1e-10)


def step_cartpole(
    x: jax.Array, u: jax.Array | float, params: CartPoleParams
) -> jax.Array:
    """Advance Cart-Pendulum state ``x = [p, dp, theta, dth]`` by ``params.Ts`` under ZOH ``u``."""
    return _step_cartpole_jit(
        jnp.asarray(x, dtype=jnp.float64).reshape(4),
        jnp.asarray(u, dtype=jnp.float64),
        params,
    )


@eqx.filter_jit
def simulate_cartpole(
    x0: jax.Array, u_seq: jax.Array, params: CartPoleParams
) -> jax.Array:
    """Simulate Cart-Pendulum over ``u_seq`` (length ``T``); returns ``(4, T+1)``."""
    x0_arr = jnp.asarray(x0, dtype=jnp.float64).reshape(4)
    u_arr = jnp.asarray(u_seq, dtype=jnp.float64).reshape(-1)

    def scan_step(x, u):
        x_next = step_cartpole(x, u, params)
        return x_next, x_next

    _, X_rest = jax.lax.scan(scan_step, x0_arr, u_arr)
    return jnp.concatenate([x0_arr[:, None], X_rest.T], axis=1)


# =========================================================================
# 10-Dim Translation-Invariant Hybrid State + S^1-Trig Observable Lift
# =========================================================================


class CartPoleLiftSpec(eqx.Module):
    """10-dim translation-invariant observable lift of ``[dp, theta, dth]``.

    Layout (all observables except ``z[0]`` vanish at upright ``(dp, theta, dth) = (0, 0, 0)``):
      - ``z[0] = 1``
      - ``z[1] = dp / dp_scale``
      - ``z[2] = theta``
      - ``z[3] = dth / dth_scale``
      - ``z[4] = sin(theta)``
      - ``z[5] = 1 - cos(theta)``
      - ``z[6] = sin(theta) * (1 - cos(theta))``
      - ``z[7] = (1 - cos(theta))^2``
      - ``z[8] = (dth / dth_scale) * sin(theta)``
      - ``z[9] = (dth / dth_scale) * (1 - cos(theta))``

    Cart position ``p`` is factored out by translation symmetry and propagated
    with exact trapezoidal kinematics ``p_{k+1} = p_k + 0.5*Ts*(dp_k + dp_{k+1})``.
    """

    p_scale: float = eqx.field(default=2.0, static=True)
    dp_scale: float = eqx.field(default=5.0, static=True)
    dth_scale: float = eqx.field(default=5.0, static=True)
    nz: int = eqx.field(default=10, static=True)

    @classmethod
    def from_params(cls, params: CartPoleParams) -> "CartPoleLiftSpec":
        return cls(
            p_scale=float(params.p_scale),
            dp_scale=float(params.dp_scale),
            dth_scale=float(params.dth_scale),
        )

    def lift(self, x: jax.Array) -> jax.Array:
        """Lift a 4D state ``x = [p, dp, theta, dth]`` (ignoring ``p``) to ``R^10``."""
        x_arr = jnp.asarray(x, dtype=jnp.float64).reshape(4)
        sdp = x_arr[1] / self.dp_scale
        th = x_arr[2]
        sdth = x_arr[3] / self.dth_scale

        sn1 = jnp.sin(th)
        omc = 1.0 - jnp.cos(th)
        return jnp.array(
            [
                1.0,
                sdp,
                th,
                sdth,
                sn1,
                omc,
                sn1 * omc,
                omc * omc,
                sdth * sn1,
                sdth * omc,
            ],
            dtype=jnp.float64,
        )

    def lift_batch(self, X: jax.Array) -> jax.Array:
        """Lift a batch ``X`` of shape ``(4, N)`` to ``(10, N)`` via ``jax.vmap``."""
        return jax.vmap(self.lift, in_axes=1, out_axes=1)(X)

    def decode_state(self, p: jax.Array | float, z: jax.Array) -> jax.Array:
        """Decode physical 4D state ``[p, dp, theta, dth]`` from cart position ``p`` and ``z``."""
        return jnp.array(
            [
                jnp.asarray(p, dtype=jnp.float64),
                z[1] * self.dp_scale,
                z[2],
                z[3] * self.dth_scale,
            ],
            dtype=jnp.float64,
        )

    def rollout_with_position(
        self,
        model: KoopmanModel,
        x0: jax.Array,
        V_seq: jax.Array,
        U_s_seq: jax.Array,
        Ts: float,
    ) -> tuple[jax.Array, jax.Array]:
        """Roll out lifted ``z`` and trapezoid-integrated ``p`` over ``T`` steps.

        Returns ``(X_pred (4, T+1), Z_pred (10, T+1))``.
        """
        x0_arr = jnp.asarray(x0, dtype=jnp.float64).reshape(4)
        z0 = self.lift(x0_arr)
        p0 = x0_arr[0]

        def scan_step(carry, inputs):
            pk, zk = carry
            v, u_s = inputs
            z_next = predict_step(model, zk, v, u_s)
            p_next = pk + 0.5 * Ts * (zk[1] + z_next[1]) * self.dp_scale
            x_next = self.decode_state(p_next, z_next)
            return (p_next, z_next), (x_next, z_next)

        _, (X_rest, Z_rest) = jax.lax.scan(
            scan_step, (p0, z0), (V_seq.T, U_s_seq.reshape(-1))
        )
        return (
            jnp.concatenate([x0_arr[:, None], X_rest.T], axis=1),
            jnp.concatenate([z0[:, None], Z_rest.T], axis=1),
        )

    def linear_decoder(self) -> jax.Array:
        """Exact matrix extracting ``[dp, theta, dth]`` from ``z`` (shape ``(3, 10)``)."""
        D = jnp.zeros((3, self.nz), dtype=jnp.float64)
        D = D.at[0, 1].set(self.dp_scale)
        D = D.at[1, 2].set(1.0)
        D = D.at[2, 3].set(self.dth_scale)
        return D


def get_kcf_couple_idx(level: int) -> jax.Array:
    """Return 0-indexed KCF coupling indices for ``level`` in ``{1, 2, 3, 4}``."""
    if level not in KCF_COUPLE_LEVELS:
        raise ValueError(f"kcf_level must be in {{1, 2, 3, 4}} (got {level}).")
    return jnp.array(KCF_COUPLE_LEVELS[level], dtype=jnp.int32)


# =========================================================================
# Exact Linearized DARE Terminal Lyapunov Matrix & Differentiable MPC Cost
# =========================================================================


def compute_cartpole_dare_terminal(
    params: CartPoleParams,
    Q4: jax.Array,
    R_u: float,
    *,
    n_iter: int = 400,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute exact ZOH upright linearization ``(A_lin, B_lin)`` and DARE matrix ``P``."""
    J = params.I + params.m * (params.l**2)
    M_tot = params.M + params.m
    ml = params.m * params.l
    D0 = M_tot * J - ml * ml

    Ac = jnp.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -J * params.bx / D0, -(ml**2) * params.g / D0, ml * params.bth / D0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, ml * params.bx / D0, M_tot * ml * params.g / D0, -M_tot * params.bth / D0],
        ],
        dtype=jnp.float64,
    )
    Bc = jnp.array([[0.0], [J / D0], [0.0], [-ml / D0]], dtype=jnp.float64)
    aug = jnp.block([[Ac, Bc], [jnp.zeros((1, 5), dtype=jnp.float64)]]) * params.Ts
    E = jax.scipy.linalg.expm(aug)
    A_lin = E[:4, :4]
    B_lin = E[:4, 4:5]

    R1 = jnp.array([[float(R_u)]], dtype=jnp.float64)

    def riccati_step(P_curr, _):
        gain = jnp.linalg.solve(R1 + B_lin.T @ P_curr @ B_lin, B_lin.T @ P_curr @ A_lin)
        P_next = Q4 + A_lin.T @ P_curr @ A_lin - (A_lin.T @ P_curr @ B_lin) @ gain
        return 0.5 * (P_next + P_next.T), None

    P, _ = jax.lax.scan(riccati_step, jnp.asarray(Q4, dtype=jnp.float64), None, length=n_iter)
    return A_lin, B_lin, P


def cartpole_mpc_cost(
    u_seq: jax.Array,
    p0: jax.Array,
    z0: jax.Array,
    u_prev0: jax.Array,
    model: KoopmanModel,
    params: CartPoleParams,
    Q4: jax.Array,
    P_term: jax.Array,
    R_u: float = 0.01,
    R_du: float = 0.002,
    deg_cheb_u: int = 1,
) -> jax.Array:
    """Symmetry-preserving Cart-Pendulum MPC cost via ``jax.lax.scan``."""
    Su = float(params.Su)
    Ts = float(params.Ts)
    dp_sc = float(params.dp_scale)
    dth_sc = float(params.dth_scale)

    def scan_step(carry, uk_phys):
        pk, zk, u_km1, j_acc = carry
        e4 = jnp.array([pk, zk[1] * dp_sc, zk[2], zk[3] * dth_sc], dtype=jnp.float64)
        stage = (
            e4 @ (Q4 @ e4)
            + R_u * (uk_phys**2)
            + R_du * ((uk_phys - u_km1) ** 2)
        )
        uk_s = Su * uk_phys
        v_k = cheb_lift_input(uk_s, deg_cheb_u)
        z_next = predict_step(model, zk, v_k, uk_s)
        p_next = pk + 0.5 * Ts * (zk[1] + z_next[1]) * dp_sc
        return (p_next, z_next, uk_phys, j_acc + stage), None

    (p_term, z_term, _, j_stages), _ = jax.lax.scan(
        scan_step,
        (p0, z0, u_prev0, jnp.asarray(0.0, dtype=jnp.float64)),
        u_seq,
    )
    e_term = jnp.array(
        [p_term, z_term[1] * dp_sc, z_term[2], z_term[3] * dth_sc], dtype=jnp.float64
    )
    return j_stages + e_term @ (P_term @ e_term)


# =========================================================================
# Safetensors Bundle Serialization
# =========================================================================


def save_cartpole_bundle(
    path: str | Path,
    *,
    M_ms: list[KoopmanModel],
    M_1s: list[KoopmanModel],
    D_lin: jax.Array,
    params: CartPoleParams,
    kcf_couple_idx: jax.Array,
    kcf_level: int,
    deg_cheb_u: int,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save trained 4D Cart-Pendulum Koopman models and metadata as ``.safetensors``."""
    meta: dict[str, Any] = {
        "system": "cartpole",
        "kernel_name": "Translation-Invariant Hybrid S1-Trig (10-dim)",
        "nz": 10,
        "nv": int(deg_cheb_u + 1),
        "deg_cheb_u": int(deg_cheb_u),
        "Su": float(params.Su),
        "u_max_phys": float(params.u_max),
        "kcf_level": int(kcf_level),
        "kcf_couple_idx": [int(v) for v in kcf_couple_idx],
        "params": params.to_dict(),
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return save_koopman_bundle(
        path, M_ms=M_ms, M_1s=M_1s, D_lin=D_lin, C_x=None, metadata=meta
    )


def load_cartpole_bundle(path: str | Path) -> dict[str, Any]:
    """Load and validate a ``.safetensors`` 4D Cart-Pendulum Koopman model bundle."""
    bundle = load_koopman_bundle(path)
    if bundle.get("system") != "cartpole":
        raise ValueError(
            f"Expected system='cartpole' in '{path}', got {bundle.get('system')!r}."
        )
    for key in ("params", "deg_cheb_u", "Su", "u_max_phys", "kcf_level", "kcf_couple_idx"):
        if key not in bundle:
            raise ValueError(f"Cart-Pendulum bundle '{path}' missing required key '{key}'.")
    bundle["cartpole_params"] = CartPoleParams.from_dict(bundle["params"])
    bundle["lift_spec"] = CartPoleLiftSpec.from_params(bundle["cartpole_params"])
    return bundle
