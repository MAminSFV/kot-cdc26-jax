"""Autonomous EDMD (Extended Dynamic Mode Decomposition) in JAX & Equinox."""

from __future__ import annotations

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp

from kot_jax.dictionaries import generate_n_d_grid
from kot_jax.ode import (
    rollout_duffing_autonomous_batch,
    step_duffing_autonomous_batch,
)

jax.config.update("jax_enable_x64", True)


class DuffingEDMDParams(eqx.Module):
    """Uncontrolled Duffing oscillator parameters (Williams et al. 2015)."""

    delta: float = eqx.field(default=0.5, static=True)
    beta: float = eqx.field(default=-1.0, static=True)
    alpha: float = eqx.field(default=1.0, static=True)
    dt: float = eqx.field(default=0.25, static=True)


def generate_edmd_data(
    data_type: str,
    ranges: list[list[float]] | jax.Array,
    counts: list[int] | tuple[int, ...],
    params: DuffingEDMDParams,
    *,
    horizon: int = 10,
) -> tuple[jax.Array, jax.Array]:
    """Generate ``(X_train, Y_train)`` pairs for the autonomous Duffing oscillator."""
    if data_type == "grid":
        X_train = generate_n_d_grid(ranges, counts)
        Y_train = step_duffing_autonomous_batch(
            X_train,
            dt=params.dt,
            delta=params.delta,
            beta=params.beta,
            alpha=params.alpha,
        )
        return X_train, Y_train

    if data_type == "trajectory":
        X0 = generate_n_d_grid(ranges, counts)
        traj = rollout_duffing_autonomous_batch(
            X0,
            horizon=horizon - 1,
            dt=params.dt,
            delta=params.delta,
            beta=params.beta,
            alpha=params.alpha,
        )
        dim = X0.shape[0]
        X_pairs = jnp.transpose(traj[:-1, :, :], (1, 2, 0)).reshape(dim, -1)
        Y_pairs = jnp.transpose(traj[1:, :, :], (1, 2, 0)).reshape(dim, -1)
        return X_pairs, Y_pairs

    raise ValueError(f"Unknown data_type '{data_type}'. Expected 'grid' or 'trajectory'.")


def fit_edmd(
    psi_X: jax.Array,
    psi_Y: jax.Array,
    Y_train: jax.Array,
    *,
    include_state: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute Koopman matrix ``A`` and state output matrix ``C`` via EDMD."""
    dim = Y_train.shape[0]
    n_dict = psi_X.shape[0]
    G_x = psi_X @ psi_X.T
    rtol_x = float(max(G_x.shape) * jnp.finfo(jnp.float64).eps)
    A = (psi_Y @ psi_X.T) @ jnp.linalg.pinv(G_x, rtol=rtol_x)

    if include_state:
        C = jnp.concatenate(
            [jnp.eye(dim, dtype=jnp.float64), jnp.zeros((dim, n_dict - dim), dtype=jnp.float64)],
            axis=1,
        )
    else:
        G_y = psi_Y @ psi_Y.T
        rtol_y = float(max(G_y.shape) * jnp.finfo(jnp.float64).eps)
        C = (Y_train @ psi_Y.T) @ jnp.linalg.pinv(G_y, rtol=rtol_y)
    return A, C


def evaluate_edmd_errors(
    A: jax.Array,
    C: jax.Array,
    psi: Callable[[jax.Array], jax.Array],
    X: jax.Array,
    Y: jax.Array,
) -> dict[str, jax.Array]:
    """Evaluate squared one-step prediction, propagation, and projection errors."""
    psi_X = psi(X)
    psi_Y = psi(Y)
    psi_next_hat = A @ psi_X
    Y_pred = C @ psi_next_hat
    err = jnp.sum((Y_pred - Y) ** 2, axis=0)
    e_prop = jnp.sum((psi_Y - psi_next_hat) ** 2, axis=0)
    e_proj = jnp.sum((X - C @ psi_X) ** 2, axis=0)
    return {
        "Y_pred": Y_pred,
        "err": err,
        "e_prop": e_prop,
        "e_proj": e_proj,
    }


def rollout_edmd_reprojected(
    A: jax.Array,
    C: jax.Array,
    psi: Callable[[jax.Array], jax.Array],
    X0: jax.Array,
    *,
    hor_pred: int,
    reproj_after: int,
) -> jax.Array:
    """Multi-step EDMD rollout from ``X0`` ``(dim, M)`` with periodic reprojection."""
    X0 = jnp.asarray(X0, dtype=jnp.float64)
    psi_aux = psi(X0)
    traj = [X0]

    for step in range(1, hor_pred + 1):
        psi_aux = A @ psi_aux
        x_hat = C @ psi_aux
        traj.append(x_hat)
        if reproj_after > 0 and (step % reproj_after == 0):
            psi_aux = psi(x_hat)

    return jnp.stack(traj, axis=0)


class EigenAnalysisResult(eqx.Module):
    eigvals: jax.Array
    eigvecs: jax.Array
    Rinv: jax.Array
    vhat: jax.Array
    idx_near_one: jax.Array
    eigvals_near_one: jax.Array
    eigfun_vals: jax.Array
    num_sig: int = eqx.field(static=True)


def compute_eigen_analysis(
    A: jax.Array,
    C: jax.Array,
    psi: Callable[[jax.Array], jax.Array],
    X_test: jax.Array,
    *,
    imag_tol: float = 1e-3,
    sig_tol: float = 1e-2,
) -> EigenAnalysisResult:
    """Compute Koopman eigenvalues, eigenfunctions, and the two modes closest to ``1``."""
    eigvals, eigvecs = jnp.linalg.eig(A)
    Rinv = jnp.linalg.inv(eigvecs)
    vhat = eigvecs @ C.T

    real_mask = jnp.abs(jnp.imag(eigvals)) < imag_tol
    real_indices = jnp.where(real_mask)[0]
    if real_indices.shape[0] < 2:
        raise ValueError(
            f"Expected at least 2 eigenvalues with |imag| < {imag_tol}, "
            f"found {int(real_indices.shape[0])}."
        )
    real_parts = jnp.real(eigvals[real_indices])
    order = jnp.argsort(jnp.abs(real_parts - 1.0))
    idx_near_one = real_indices[order[:2]]
    eigvals_near_one = real_parts[order[:2]]

    psi_test = psi(X_test).astype(jnp.complex128)
    eigfun_all = Rinv @ psi_test
    eigfun_vals = jnp.real(eigfun_all[idx_near_one, :])
    num_sig = int(jnp.sum(jnp.abs(eigvals) > sig_tol))

    return EigenAnalysisResult(
        eigvals=eigvals,
        eigvecs=eigvecs,
        Rinv=Rinv,
        vhat=vhat,
        idx_near_one=idx_near_one,
        eigvals_near_one=eigvals_near_one,
        eigfun_vals=eigfun_vals,
        num_sig=num_sig,
    )
