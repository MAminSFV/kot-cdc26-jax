"""Pure-JAX k-means++ clustering with Lloyd iterations and empty-cluster repair.

Matches MATLAB's ``kmeans(X, k, 'MaxIter', ..., 'Replicates', ...)`` semantics
(k-means++ seeding, singleton reassignment for empty clusters, multi-replicate
best-inertia selection) while staying fully JIT-compiled in JAX.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnames=("k",))
def _kmeans_pp_init(X: jax.Array, k: int, key: jax.Array) -> jax.Array:
    """k-means++ center initialization for ``X`` of shape ``(N, D)``."""
    n_samples, dim = X.shape
    key0, key_loop = jax.random.split(key)
    first_idx = jax.random.randint(key0, shape=(), minval=0, maxval=n_samples)
    first_center = X[first_idx]
    min_d2 = jnp.sum((X - first_center[None, :]) ** 2, axis=1)

    if k == 1:
        return first_center[None, :]

    keys = jax.random.split(key_loop, k - 1)

    def scan_step(carry_min_d2, subkey):
        weights = jnp.maximum(carry_min_d2, 0.0)
        total = jnp.sum(weights)
        probs = jnp.where(
            total > 0.0,
            weights / jnp.where(total > 0.0, total, 1.0),
            jnp.full((n_samples,), 1.0 / n_samples, dtype=X.dtype),
        )
        # Cumulative categorical draw (fast and numerically clean in float64)
        cdf = jnp.cumsum(probs)
        cdf = cdf / cdf[-1]
        u = jax.random.uniform(subkey, dtype=X.dtype)
        idx = jnp.clip(jnp.searchsorted(cdf, u), 0, n_samples - 1)
        center = X[idx]
        d2_new = jnp.sum((X - center[None, :]) ** 2, axis=1)
        return jnp.minimum(carry_min_d2, d2_new), center

    _, rest_centers = jax.lax.scan(scan_step, min_d2, keys)
    return jnp.concatenate([first_center[None, :], rest_centers], axis=0)


@partial(jax.jit, static_argnames=("k", "max_iter"))
def _kmeans_single(
    X: jax.Array,
    k: int,
    key: jax.Array,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run one k-means++ + Lloyd replicate on ``X`` of shape ``(N, D)``."""
    n_samples, dim = X.shape
    x_norm2 = jnp.sum(X**2, axis=1)  # (N,)
    centers0 = _kmeans_pp_init(X, k, key)

    def assign(centers: jax.Array) -> tuple[jax.Array, jax.Array]:
        c_norm2 = jnp.sum(centers**2, axis=1)  # (k,)
        d2 = jnp.maximum(x_norm2[:, None] + c_norm2[None, :] - 2.0 * (X @ centers.T), 0.0)
        labels = jnp.argmin(d2, axis=1)
        min_d2 = d2[jnp.arange(n_samples), labels]
        return labels, min_d2

    def cond_fn(state):
        _centers, _labels, _min_d2, shift, it = state
        return (it < max_iter) & (shift > tol)

    def body_fn(state):
        centers, _labels, _min_d2, _shift, it = state
        labels, min_d2 = assign(centers)

        counts = jnp.zeros((k,), dtype=X.dtype).at[labels].add(1.0)
        sums = jnp.zeros((k, dim), dtype=X.dtype).at[labels].add(X)
        safe_counts = jnp.where(counts > 0.0, counts, 1.0)
        new_centers = sums / safe_counts[:, None]

        # Repair empty clusters with farthest points (MATLAB EmptyAction='singleton')
        is_empty = counts == 0.0
        farthest_order = jnp.argsort(-min_d2)
        empty_rank = jnp.cumsum(is_empty.astype(jnp.int32)) - 1
        replacement = X[farthest_order[jnp.mod(jnp.maximum(empty_rank, 0), n_samples)]]
        new_centers = jnp.where(is_empty[:, None], replacement, new_centers)

        shift = jnp.max(jnp.linalg.norm(new_centers - centers, axis=1))
        return (new_centers, labels, min_d2, shift, it + 1)

    labels0, min_d2_0 = assign(centers0)
    init_state = (centers0, labels0, min_d2_0, jnp.asarray(jnp.inf, dtype=X.dtype), 0)
    centers, _, _, _, _ = jax.lax.while_loop(cond_fn, body_fn, init_state)
    labels, min_d2 = assign(centers)
    inertia = jnp.sum(min_d2)
    return labels, centers, inertia


def kmeans(
    X: jax.Array,
    k: int,
    key: jax.Array,
    *,
    max_iter: int = 200,
    replicates: int = 3,
    tol: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Cluster rows of ``X`` (shape ``(N, D)``) into ``k`` clusters.

    Returns ``(labels, centers)`` where ``labels`` has shape ``(N,)`` and
    ``centers`` has shape ``(k, D)``.
    """
    X = jnp.asarray(X, dtype=jnp.float64)
    n_samples = X.shape[0]
    if k <= 0:
        raise ValueError(f"k must be positive (got {k}).")
    if k > n_samples:
        raise ValueError(f"Number of clusters k ({k}) cannot exceed number of samples ({n_samples}).")
    if k == n_samples:
        return jnp.arange(n_samples, dtype=jnp.int32), X

    keys = jax.random.split(key, replicates)
    best_labels = None
    best_centers = None
    best_inertia = jnp.inf

    for subkey in keys:
        labels, centers, inertia = _kmeans_single(X, k, subkey, max_iter=max_iter, tol=tol)
        if float(inertia) < float(best_inertia):
            best_inertia = inertia
            best_labels = labels
            best_centers = centers

    assert best_labels is not None and best_centers is not None
    return best_labels, best_centers
