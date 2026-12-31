"""State-space grids, dictionaries, kernels, and Chebyshev input lifts in JAX & Equinox.

Preserves exact ordering conventions of both parts of the CDC 2026 toolbox:
- ``EDMD/``: ``generate_n_d_grid``, ``poly_dict`` (degree-1 monomials first),
  random Fourier features, and Gaussian RBF features with unit lengthscale.
- ``Koopman_MPC/``: Gaussian RBF, Rational Quadratic, Matérn 5/2 kernels with
  ``sqrt(2/nz)`` scaling and optional ``[1; x1; x2]`` prepend, 2D monomial
  lift ordered by total degree ``0..d``, and Chebyshev input lift ``T_0..T_d``.
"""

from __future__ import annotations

from math import comb
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp

from kot_jax.kmeans import kmeans

jax.config.update("jax_enable_x64", True)


# =========================================================================
# Part 1 (EDMD/): N-D Grid and Autonomous EDMD Dictionaries
# =========================================================================


def generate_n_d_grid(
    ranges: jax.Array | list[list[float]], counts: list[int] | tuple[int, ...]
) -> jax.Array:
    """Generate an N-dimensional Cartesian grid matching MATLAB ``generate_n_d_grid``."""
    ranges_arr = jnp.asarray(ranges, dtype=jnp.float64)
    if ranges_arr.ndim != 2 or ranges_arr.shape[1] != 2:
        raise ValueError(f"ranges must have shape (dim, 2), got {ranges_arr.shape}.")
    if len(counts) != ranges_arr.shape[0]:
        raise ValueError("len(counts) must match ranges.shape[0].")

    axes = [
        jnp.linspace(ranges_arr[i, 0], ranges_arr[i, 1], int(counts[i]))
        for i in range(len(counts))
    ]
    grids = jnp.meshgrid(*axes, indexing="ij")
    return jnp.stack([g.ravel(order="F") for g in grids], axis=0)


def poly_exponents_edmd(degree: int, dim: int) -> jax.Array:
    """Return exponent matrix ``(dim, n_terms)`` matching ``EDMD/poly_dict.m``."""
    ranges = jnp.tile(jnp.array([[0.0, float(degree)]]), (dim, 1))
    counts = [degree + 1] * dim
    exps = jnp.rint(generate_n_d_grid(ranges, counts)).astype(jnp.int32)
    totals = jnp.sum(exps, axis=0)
    keep = totals <= degree
    exps = exps[:, keep]
    totals = totals[keep]

    first_mask = totals == 1
    return jnp.concatenate([exps[:, first_mask], exps[:, ~first_mask]], axis=1)


def poly_dict(degree: int, dim: int) -> Callable[[jax.Array], jax.Array]:
    """Build polynomial dictionary callable matching ``EDMD/poly_dict.m``."""
    exps = poly_exponents_edmd(degree, dim)  # (dim, n_terms)

    def psi(x: jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float64)
        squeeze_out = x_arr.ndim == 1
        if squeeze_out:
            x_arr = x_arr[:, None]
        vals = jnp.prod(x_arr[:, None, :] ** exps[:, :, None], axis=0)
        return vals[:, 0] if squeeze_out else vals

    return psi


def make_edmd_dictionary(
    dictionary_type: str,
    X_train: jax.Array,
    *,
    num_feat: int = 100,
    degree: int = 4,
    include_state: bool = True,
    key: jax.Array | None = None,
) -> tuple[Callable[[jax.Array], jax.Array], bool]:
    """Construct an autonomous EDMD dictionary (``poly``, ``fourier``, or ``rbf``)."""
    dim = X_train.shape[0]
    if key is None:
        key = jax.random.PRNGKey(0)

    if dictionary_type == "poly":
        return poly_dict(degree, dim), include_state

    if dictionary_type == "fourier":
        omegas = jax.random.normal(key, shape=(dim, num_feat), dtype=jnp.float64)

        def psi_fourier(x: jax.Array) -> jax.Array:
            x_arr = jnp.asarray(x, dtype=jnp.float64)
            squeeze_out = x_arr.ndim == 1
            if squeeze_out:
                x_arr = x_arr[:, None]
            proj = omegas.T @ x_arr
            feats = jnp.concatenate([jnp.sin(proj), jnp.cos(proj)], axis=0)
            if include_state:
                feats = jnp.concatenate([x_arr, feats], axis=0)
            return feats[:, 0] if squeeze_out else feats

        return psi_fourier, include_state

    if dictionary_type == "rbf":
        k_eff = min(num_feat, X_train.shape[1])
        _, centers = kmeans(X_train.T, k_eff, key, max_iter=100, replicates=1)

        def psi_rbf(x: jax.Array) -> jax.Array:
            x_arr = jnp.asarray(x, dtype=jnp.float64)
            squeeze_out = x_arr.ndim == 1
            if squeeze_out:
                x_arr = x_arr[:, None]
            d2 = jnp.sum((x_arr[None, :, :] - centers[:, :, None]) ** 2, axis=1)
            feats = jnp.exp(-0.5 * d2)
            if include_state:
                feats = jnp.concatenate([x_arr, feats], axis=0)
            return feats[:, 0] if squeeze_out else feats

        return psi_rbf, include_state

    raise ValueError(
        f"Unknown dictionary_type '{dictionary_type}'. Expected 'poly', 'fourier', or 'rbf'."
    )


# =========================================================================
# Part 2 (Koopman_MPC/): Kernel, Polynomial, and Chebyshev Lifts
# =========================================================================

KERNEL_NAMES = {
    1: "Gaussian RBF",
    2: "Rational Quadratic",
    3: "Matérn 5/2",
    4: "Polynomial",
}

KERNEL_TAGS = {
    1: "rbf",
    2: "rq",
    3: "matern",
    4: "poly",
}


def rbf_kernel_matrix(X: jax.Array, C_x: jax.Array, sigma: float) -> jax.Array:
    """Gaussian RBF Gram matrix ``(n_centres, M)``."""
    d2 = jnp.sum((X[None, :, :] - C_x.T[:, :, None]) ** 2, axis=1)
    return jnp.exp(-d2 / (2.0 * sigma**2))


def rq_kernel_matrix(X: jax.Array, C_x: jax.Array, ell: float, alpha: float) -> jax.Array:
    """Rational Quadratic Gram matrix ``(n_centres, M)``."""
    d2 = jnp.sum((X[None, :, :] - C_x.T[:, :, None]) ** 2, axis=1)
    return (1.0 + d2 / (2.0 * alpha * ell**2)) ** (-alpha)


def matern52_kernel_matrix(X: jax.Array, C_x: jax.Array, ell: float) -> jax.Array:
    """Matérn 5/2 Gram matrix ``(n_centres, M)``."""
    d2 = jnp.maximum(jnp.sum((X[None, :, :] - C_x.T[:, :, None]) ** 2, axis=1), 0.0)
    r = jnp.sqrt(d2)
    rs = jnp.sqrt(5.0) * r / ell
    return (1.0 + rs + (5.0 / 3.0) * (d2 / (ell**2))) * jnp.exp(-rs)


def lift_state_kernel(
    X: jax.Array,
    C_x: jax.Array,
    hp_x: tuple[float, ...],
    kernel_type: int,
    prepend_state: bool = False,
) -> jax.Array:
    """Lift state(s) ``X`` (``(2,)`` or ``(2, M)``) using kernel centres ``C_x`` ``(2, n_c)``."""
    x_arr = jnp.asarray(X, dtype=jnp.float64)
    squeeze_out = x_arr.ndim == 1
    if squeeze_out:
        x_arr = x_arr[:, None]

    nzc = C_x.shape[1]
    if kernel_type == 1:
        Zk = rbf_kernel_matrix(x_arr, C_x, hp_x[0])
    elif kernel_type == 2:
        Zk = rq_kernel_matrix(x_arr, C_x, hp_x[0], hp_x[1])
    elif kernel_type == 3:
        Zk = matern52_kernel_matrix(x_arr, C_x, hp_x[0])
    else:
        raise ValueError(f"kernel_type must be 1, 2, or 3 for kernel lift (got {kernel_type}).")

    Zk = jnp.sqrt(2.0 / nzc) * Zk
    if prepend_state:
        M = x_arr.shape[1]
        Z = jnp.concatenate([jnp.ones((1, M), dtype=jnp.float64), x_arr, Zk], axis=0)
    else:
        Z = Zk
    return Z[:, 0] if squeeze_out else Z


def poly_lift_exponents_2d(degree: int) -> tuple[jax.Array, jax.Array]:
    """Return ``(i_exps, j_exps)`` ordered identically to ``Koopman_MPC`` ``poly_lift_state``."""
    i_list: list[int] = []
    j_list: list[int] = []
    for total in range(degree + 1):
        for i in range(total, -1, -1):
            i_list.append(i)
            j_list.append(total - i)
    return jnp.array(i_list, dtype=jnp.int32), jnp.array(j_list, dtype=jnp.int32)


def poly_lift_state(X: jax.Array, degree: int) -> jax.Array:
    """2D polynomial state lift matching ``Koopman_MPC`` (ordered by total degree ``0..d``)."""
    x_arr = jnp.asarray(X, dtype=jnp.float64)
    squeeze_out = x_arr.ndim == 1
    if squeeze_out:
        x_arr = x_arr[:, None]

    i_exp, j_exp = poly_lift_exponents_2d(degree)
    x1 = x_arr[0:1, :]
    x2 = x_arr[1:2, :]
    Z = (x1 ** i_exp[:, None]) * (x2 ** j_exp[:, None])
    return Z[:, 0] if squeeze_out else Z


def cheb_lift_input(U: jax.Array | float, degree: int) -> jax.Array:
    """Evaluate Chebyshev polynomials ``T_0..T_degree`` via three-term recurrence."""
    u_arr = jnp.asarray(U, dtype=jnp.float64)
    is_scalar = u_arr.ndim == 0
    if not is_scalar:
        u_arr = u_arr.reshape(-1)

    t0 = jnp.ones_like(u_arr)
    if degree == 0:
        return t0[None] if is_scalar else t0[None, :]

    terms = [t0, u_arr]
    for _ in range(2, degree + 1):
        terms.append(2.0 * u_arr * terms[-1] - terms[-2])
    return jnp.stack(terms, axis=0)


def cheb_lift_and_deriv(u: jax.Array | float, degree: int) -> tuple[jax.Array, jax.Array]:
    """Evaluate Chebyshev vector ``v(u)`` and exact autodiff derivative ``dv/du`` for scalar ``u``."""
    u_val = jnp.asarray(u, dtype=jnp.float64)
    v = cheb_lift_input(u_val, degree)
    dv = jax.jacfwd(lambda s: cheb_lift_input(s, degree))(u_val)
    return v, dv


class StateLiftSpec(eqx.Module):
    """Equinox PyTree configuration for state lifting in Koopman MPC."""

    kernel_type: int = eqx.field(static=True)
    use_centres_x: bool = eqx.field(static=True)
    deg_poly_x: int = eqx.field(static=True)
    prepend_state: bool = eqx.field(static=True)
    hp_x: tuple[float, ...] = eqx.field(static=True)
    nz: int = eqx.field(static=True)
    C_x: jax.Array | None = None

    def lift(self, X: jax.Array) -> jax.Array:
        if self.use_centres_x:
            assert self.C_x is not None
            return lift_state_kernel(
                X, self.C_x, self.hp_x, self.kernel_type, self.prepend_state
            )
        return poly_lift_state(X, self.deg_poly_x)


def state_lift_dim(kernel_type: int, n_centres: int, deg_poly_x: int, prepend_state: bool) -> int:
    """Compute lifted state dimension ``nz``."""
    if kernel_type == 4:
        return comb(2 + deg_poly_x, deg_poly_x)
    return n_centres + (3 if prepend_state else 0)
