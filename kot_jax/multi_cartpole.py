"""Pure-JAX N-link (Double 6D & Triple 8D) Cart-Pendulum physics, S^1 lift, DARE MPC, and I/O.

Zero ``numpy``, ``scipy``, or ``mujoco`` imports — built strictly on ``jax``, ``equinox``,
``diffrax`` (via ``kot_jax.ode``), and ``safetensors`` (via ``kot_jax.edmdc``).

Generalized coordinates match MuJoCo 1-to-1:
    ``x = [p, dp, theta_1..theta_N, dtheta_1..dtheta_N]`` (length ``2 + 2N``)
where ``theta_1`` is the base hinge angle from upright ``+Z`` (``theta > 0`` leans ``+X``),
``theta_2..theta_N`` are relative hinge angles, and world angles are ``phi = cumsum(theta)``.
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


class MultiCartPoleParams(eqx.Module):
    """Physical and scaling parameters for an N-link underactuated Cart-Pendulum."""

    n_links: int = eqx.field(default=2, static=True)
    M: float = eqx.field(default=1.0, static=True)
    masses: tuple[float, ...] = eqx.field(default=(0.25, 0.20), static=True)
    lengths: tuple[float, ...] = eqx.field(default=(0.55, 0.55), static=True)
    bx: float = eqx.field(default=0.1, static=True)
    bth: tuple[float, ...] = eqx.field(default=(0.01, 0.01), static=True)
    g: float = eqx.field(default=9.81, static=True)
    Ts: float = eqx.field(default=0.02, static=True)
    p_scale: float = eqx.field(default=2.0, static=True)
    dp_scale: float = eqx.field(default=5.0, static=True)
    dth_scale: float = eqx.field(default=5.0, static=True)
    u_max: float = eqx.field(default=75.0, static=True)

    @property
    def state_dim(self) -> int:
        return 2 + 2 * self.n_links

    @property
    def Su(self) -> float:
        return 1.0 / self.u_max

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_links": int(self.n_links),
            "M": float(self.M),
            "masses": [float(v) for v in self.masses],
            "lengths": [float(v) for v in self.lengths],
            "bx": float(self.bx),
            "bth": [float(v) for v in self.bth],
            "g": float(self.g),
            "Ts": float(self.Ts),
            "p_scale": float(self.p_scale),
            "dp_scale": float(self.dp_scale),
            "dth_scale": float(self.dth_scale),
            "u_max": float(self.u_max),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MultiCartPoleParams":
        return cls(
            n_links=int(d["n_links"]),
            M=float(d["M"]),
            masses=tuple(float(v) for v in d["masses"]),
            lengths=tuple(float(v) for v in d["lengths"]),
            bx=float(d["bx"]),
            bth=tuple(float(v) for v in d["bth"]),
            g=float(d["g"]),
            Ts=float(d["Ts"]),
            p_scale=float(d["p_scale"]),
            dp_scale=float(d["dp_scale"]),
            dth_scale=float(d["dth_scale"]),
            u_max=float(d["u_max"]),
        )


def double_cartpole_params() -> MultiCartPoleParams:
    """Verified 6D Double Cart-Pendulum physical & scaling parameters."""
    return MultiCartPoleParams(
        n_links=2,
        M=1.0,
        masses=(0.25, 0.20),
        lengths=(0.55, 0.55),
        bx=0.1,
        bth=(0.01, 0.01),
        g=9.81,
        Ts=0.02,
        p_scale=2.0,
        dp_scale=5.0,
        dth_scale=5.0,
        u_max=75.0,
    )


def triple_cartpole_params() -> MultiCartPoleParams:
    """Verified 8D Triple Cart-Pendulum physical & scaling parameters."""
    return MultiCartPoleParams(
        n_links=3,
        M=1.2,
        masses=(0.25, 0.20, 0.15),
        lengths=(0.60, 0.55, 0.50),
        bx=0.1,
        bth=(0.01, 0.01, 0.01),
        g=9.81,
        Ts=0.015,
        p_scale=2.0,
        dp_scale=5.0,
        dth_scale=5.0,
        u_max=120.0,
    )


# =========================================================================
# Exact Autodiff Euler-Lagrange Equations of Motion (Matches MuJoCo 1-to-1)
# =========================================================================


def multi_cartpole_rhs(
    x: jax.Array, u: jax.Array | float, params: MultiCartPoleParams
) -> jax.Array:
    """Compute continuous-time state derivative ``dx/dt`` via exact Euler-Lagrange autodiff."""
    N = params.n_links
    masses = jnp.array(params.masses, dtype=jnp.float64)
    lengths = jnp.array(params.lengths, dtype=jnp.float64)
    inertias = masses * (lengths**2) / 12.0
    damp = jnp.array([params.bx] + list(params.bth), dtype=jnp.float64)
    u_val = jnp.asarray(u, dtype=jnp.float64)

    def kinetic(q: jax.Array, dq: jax.Array) -> jax.Array:
        dp = dq[0]
        th = q[1:]
        dth = dq[1:]
        phi = jnp.cumsum(th)
        dphi = jnp.cumsum(dth)
        vx_links = lengths * jnp.cos(phi) * dphi
        vz_links = -lengths * jnp.sin(phi) * dphi
        vx_base = dp + jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(vx_links)[:-1]])
        vz_base = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(vz_links)[:-1]])
        vxc = vx_base + 0.5 * vx_links
        vzc = vz_base + 0.5 * vz_links
        t_cart = 0.5 * params.M * dp * dp
        t_links = 0.5 * jnp.sum(masses * (vxc**2 + vzc**2) + inertias * (dphi**2))
        return t_cart + t_links

    def potential(q: jax.Array) -> jax.Array:
        phi = jnp.cumsum(q[1:])
        z_links = lengths * jnp.cos(phi)
        z_base = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(z_links)[:-1]])
        zc = z_base + 0.5 * z_links
        return jnp.sum(masses * params.g * zc)

    q = jnp.concatenate([x[0:1], x[2 : 2 + N]])
    dq = jnp.concatenate([x[1:2], x[2 + N : 2 + 2 * N]])

    grad_T_dq = jax.grad(kinetic, argnums=1)
    H = jax.hessian(kinetic, argnums=1)(q, dq)
    _, d_p_dq_dot_q = jax.jvp(lambda q_: grad_T_dq(q_, dq), (q,), (dq,))
    grad_T_q = jax.grad(kinetic, argnums=0)(q, dq)
    grad_V_q = jax.grad(potential, argnums=0)(q)
    tau_bias = d_p_dq_dot_q - grad_T_q + grad_V_q + damp * dq
    tau_ext = jnp.zeros((N + 1,), dtype=jnp.float64).at[0].set(u_val)
    ddq = jnp.linalg.solve(H, tau_ext - tau_bias)
    return jnp.concatenate([dq[0:1], ddq[0:1], dq[1:], ddq[1:]])


@eqx.filter_jit
def _step_multi_cartpole_jit(
    x: jax.Array, u_val: jax.Array, params: MultiCartPoleParams
) -> jax.Array:
    return ode45_integrate(
        lambda _t, s: multi_cartpole_rhs(s, u_val, params),
        x,
        0.0,
        params.Ts,
        rtol=1e-8,
        atol=1e-10,
    )


def step_multi_cartpole(
    x: jax.Array, u: jax.Array | float, params: MultiCartPoleParams
) -> jax.Array:
    """Advance N-link Cart-Pendulum state by ``params.Ts`` under ZOH force ``u`` [N]."""
    return _step_multi_cartpole_jit(
        jnp.asarray(x, dtype=jnp.float64).reshape(params.state_dim),
        jnp.asarray(u, dtype=jnp.float64),
        params,
    )


@eqx.filter_jit
def simulate_multi_cartpole(
    x0: jax.Array, u_seq: jax.Array, params: MultiCartPoleParams
) -> jax.Array:
    """Simulate N-link Cart-Pendulum over ``u_seq`` (length ``T``); returns ``(2+2N, T+1)``."""
    x0_arr = jnp.asarray(x0, dtype=jnp.float64).reshape(params.state_dim)
    u_arr = jnp.asarray(u_seq, dtype=jnp.float64).reshape(-1)

    def scan_step(x, u):
        x_next = step_multi_cartpole(x, u, params)
        return x_next, x_next

    _, X_rest = jax.lax.scan(scan_step, x0_arr, u_arr)
    return jnp.concatenate([x0_arr[:, None], X_rest.T], axis=1)


# =========================================================================
# Compact Bounded Translation-Invariant S^1-Trig Observable Lift
# =========================================================================


class MultiCartPoleLiftSpec(eqx.Module):
    """Compact bounded translation-invariant lift for N-link Cart-Pendulum.

    Layout (``nz = 2 + 2N + 2*(2N - 1)`` -> ``12`` for Double, ``18`` for Triple):
      - ``z[0] = 1``
      - ``z[1] = dp / dp_scale``
      - ``z[2 : 2+N] = theta_1..theta_N``
      - ``z[2+N : 2+2N] = dtheta_1..dtheta_N / dth_scale``
      - ``z[n_core : n_core + n_even] = [1 - cos(phi_1..N), 1 - cos(theta_2..N)]``
      - ``z[n_core + n_even : nz] = [sin(phi_1..N), sin(theta_2..N)]``
    """

    n_links: int = eqx.field(default=2, static=True)
    p_scale: float = eqx.field(default=2.0, static=True)
    dp_scale: float = eqx.field(default=5.0, static=True)
    dth_scale: float = eqx.field(default=5.0, static=True)

    @property
    def n_core(self) -> int:
        return 2 + 2 * self.n_links

    @property
    def n_even(self) -> int:
        return 2 * self.n_links - 1

    @property
    def nz(self) -> int:
        return self.n_core + 2 * self.n_even

    @classmethod
    def from_params(cls, params: MultiCartPoleParams) -> "MultiCartPoleLiftSpec":
        return cls(
            n_links=int(params.n_links),
            p_scale=float(params.p_scale),
            dp_scale=float(params.dp_scale),
            dth_scale=float(params.dth_scale),
        )

    def lift(self, x: jax.Array) -> jax.Array:
        """Lift state ``x`` of length ``2 + 2N`` (ignoring ``p``) to ``R^nz``."""
        N = self.n_links
        x_arr = jnp.asarray(x, dtype=jnp.float64).reshape(2 + 2 * N)
        sdp = x_arr[1] / self.dp_scale
        th = x_arr[2 : 2 + N]
        sdth = x_arr[2 + N : 2 + 2 * N] / self.dth_scale
        phi = jnp.cumsum(th)
        return jnp.concatenate(
            [
                jnp.array([1.0, sdp], dtype=jnp.float64),
                th,
                sdth,
                1.0 - jnp.cos(phi),
                1.0 - jnp.cos(th[1:]),
                jnp.sin(phi),
                jnp.sin(th[1:]),
            ]
        )

    def lift_batch(self, X: jax.Array) -> jax.Array:
        """Lift a batch ``X`` of shape ``(2+2N, M)`` to ``(nz, M)`` via ``jax.vmap``."""
        return jax.vmap(self.lift, in_axes=1, out_axes=1)(X)

    def decode_state(self, p: jax.Array | float, z: jax.Array) -> jax.Array:
        """Decode physical state ``[p, dp, theta_1..N, dtheta_1..N]`` from ``(p, z)``."""
        N = self.n_links
        return jnp.concatenate(
            [
                jnp.array([jnp.asarray(p, dtype=jnp.float64), z[1] * self.dp_scale], dtype=jnp.float64),
                z[2 : 2 + N],
                z[2 + N : 2 + 2 * N] * self.dth_scale,
            ]
        )

    def rollout_with_position(
        self,
        model: KoopmanModel,
        x0: jax.Array,
        V_seq: jax.Array,
        U_s_seq: jax.Array,
        Ts: float,
    ) -> tuple[jax.Array, jax.Array]:
        """Roll out lifted ``z`` and trapezoid-integrated ``p`` over ``T`` steps."""
        x0_arr = jnp.asarray(x0, dtype=jnp.float64).reshape(2 + 2 * self.n_links)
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
        """Exact matrix extracting ``[dp, theta_1..N, dtheta_1..N]`` from ``z``."""
        N = self.n_links
        D = jnp.zeros((1 + 2 * N, self.nz), dtype=jnp.float64)
        D = D.at[0, 1].set(self.dp_scale)
        for i in range(N):
            D = D.at[1 + i, 2 + i].set(1.0)
            D = D.at[1 + N + i, 2 + N + i].set(self.dth_scale)
        return D


def get_multi_kcf_couple_idx(n_links: int, level: int) -> jax.Array:
    """Return 0-indexed KCF coupling subset indices for ``level`` in ``{1, 2, 3}``.

    - ``level = 1``: ``[1]`` + pure even-cosine harmonics (``nc=4`` Double, ``nc=6`` Triple).
    - ``level = 2``: ``[1]`` + all pure angle harmonics (``nc=7`` Double, ``nc=11`` Triple).
    - ``level = 3``: full lifted state (= GeKo: ``nc=12`` Double, ``nc=18`` Triple).
    """
    n_core = 2 + 2 * n_links
    n_even = 2 * n_links - 1
    nz = n_core + 2 * n_even
    if level == 1:
        idx = [0] + list(range(n_core, n_core + n_even))
    elif level == 2:
        idx = [0] + list(range(n_core, nz))
    elif level == 3:
        idx = list(range(nz))
    else:
        raise ValueError(f"kcf_level must be in {{1, 2, 3}} (got {level}).")
    return jnp.array(idx, dtype=jnp.int32)


# =========================================================================
# Exact Linearized DARE Terminal Matrix, LQR Gain & Prestabilized MPC Cost
# =========================================================================


def compute_multi_cartpole_dare(
    params: MultiCartPoleParams,
    Q: jax.Array,
    R_u: float,
    *,
    n_iter: int = 600,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ZOH upright linearization ``(Ad, Bd)``, DARE ``P_term``, and LQR gain ``K_lqr``."""
    dim = params.state_dim
    x_eq = jnp.zeros((dim,), dtype=jnp.float64)
    Ac = jax.jacfwd(lambda x: multi_cartpole_rhs(x, 0.0, params))(x_eq)
    Bc = jax.jacfwd(lambda u: multi_cartpole_rhs(x_eq, u, params))(
        jnp.asarray(0.0, dtype=jnp.float64)
    ).reshape(dim, 1)

    aug = jnp.block([[Ac, Bc], [jnp.zeros((1, dim + 1), dtype=jnp.float64)]]) * params.Ts
    E = jax.scipy.linalg.expm(aug)
    Ad = E[:dim, :dim]
    Bd = E[:dim, dim : dim + 1]

    Q_arr = jnp.asarray(Q, dtype=jnp.float64)
    R1 = jnp.array([[float(R_u)]], dtype=jnp.float64)

    def riccati_step(P_curr, _):
        gain = jnp.linalg.solve(R1 + Bd.T @ P_curr @ Bd, Bd.T @ P_curr @ Ad)
        P_next = Q_arr + Ad.T @ P_curr @ Ad - (Ad.T @ P_curr @ Bd) @ gain
        return 0.5 * (P_next + P_next.T), None

    P_term, _ = jax.lax.scan(riccati_step, Q_arr, None, length=n_iter)
    K_lqr = jnp.linalg.solve(R1 + Bd.T @ P_term @ Bd, Bd.T @ P_term @ Ad)[0]
    return Ad, Bd, P_term, K_lqr


def multi_cartpole_mpc_cost(
    c_seq: jax.Array,
    p0: jax.Array,
    z0: jax.Array,
    model: KoopmanModel,
    params: MultiCartPoleParams,
    Q: jax.Array,
    P_term: jax.Array,
    K_lqr: jax.Array,
    R_u: float,
    R_c: float = 2e-4,
    deg_cheb_u: int = 1,
) -> jax.Array:
    """Prestabilized shooting Koopman MPC cost: ``u_k = u_max * tanh((-K_lqr @ e_k + c_k) / u_max)``."""
    N = params.n_links
    Su = float(params.Su)
    u_max = float(params.u_max)
    Ts = float(params.Ts)
    dp_sc = float(params.dp_scale)
    dth_sc = float(params.dth_scale)

    def _decode(pk: jax.Array, zk: jax.Array) -> jax.Array:
        return jnp.concatenate(
            [
                jnp.array([pk, zk[1] * dp_sc], dtype=jnp.float64),
                zk[2 : 2 + N],
                zk[2 + N : 2 + 2 * N] * dth_sc,
            ]
        )

    def scan_step(carry, ck):
        pk, zk, j_acc = carry
        e = _decode(pk, zk)
        uk = u_max * jnp.tanh((-jnp.dot(K_lqr, e) + ck) / u_max)
        stage = e @ (Q @ e) + R_u * (uk**2) + R_c * (ck**2)
        us = Su * uk
        v_k = cheb_lift_input(us, deg_cheb_u)
        z_next = predict_step(model, zk, v_k, us)
        p_next = pk + 0.5 * Ts * (zk[1] + z_next[1]) * dp_sc
        return (p_next, z_next, j_acc + stage), None

    (p_term, z_term, j_stages), _ = jax.lax.scan(
        scan_step, (p0, z0, jnp.asarray(0.0, dtype=jnp.float64)), c_seq
    )
    e_term = _decode(p_term, z_term)
    return j_stages + e_term @ (P_term @ e_term)


# =========================================================================
# Safetensors Bundle Serialization
# =========================================================================


def save_multi_cartpole_bundle(
    path: str | Path,
    *,
    M_ms: list[KoopmanModel],
    M_1s: list[KoopmanModel],
    D_lin: jax.Array,
    params: MultiCartPoleParams,
    kcf_couple_idx: jax.Array,
    kcf_level: int,
    deg_cheb_u: int,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save trained N-link Cart-Pendulum Koopman models and metadata as ``.safetensors``."""
    spec = MultiCartPoleLiftSpec.from_params(params)
    meta: dict[str, Any] = {
        "system": f"cartpole_{params.n_links}link",
        "kernel_name": f"Compact Bounded S1-Trig ({spec.nz}-dim, {params.n_links}-link)",
        "n_links": int(params.n_links),
        "nz": int(spec.nz),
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


def load_multi_cartpole_bundle(path: str | Path) -> dict[str, Any]:
    """Load and validate a ``.safetensors`` N-link Cart-Pendulum Koopman model bundle."""
    bundle = load_koopman_bundle(path)
    sys_name = str(bundle.get("system", ""))
    if not sys_name.startswith("cartpole_") or not sys_name.endswith("link"):
        raise ValueError(
            f"Expected system='cartpole_<N>link' in '{path}', got {sys_name!r}."
        )
    for key in ("params", "deg_cheb_u", "Su", "u_max_phys", "kcf_level", "kcf_couple_idx"):
        if key not in bundle:
            raise ValueError(f"Multi Cart-Pendulum bundle '{path}' missing required key '{key}'.")
    params = MultiCartPoleParams.from_dict(bundle["params"])
    bundle["multi_cartpole_params"] = params
    bundle["lift_spec"] = MultiCartPoleLiftSpec.from_params(params)
    return bundle
