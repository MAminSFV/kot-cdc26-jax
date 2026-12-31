"""EDMD-with-control (EDMDc): Equinox PyTree models, ridge regression, and Safetensors I/O.

Implements the four structures from Section IV & VI-C of the CDC 2026 tutorial paper:
1. ``LinearModel``   : ``z+ = A z + B u``
2. ``BilinearModel`` : ``z+ = A z + B u + N (z * u)``
3. ``GeKoModel``     : ``z+ = K (z (x) v)``
4. ``KCFModel``      : ``z+ = A11 z + A12 (v_eff (x) z[couple_idx])``

All models are ``equinox.Module`` PyTrees, and trained bundles are serialized as
``.safetensors`` files (zero ``numpy`` or ``pickle`` usage).
"""

from __future__ import annotations

import json
from math import comb, floor
from pathlib import Path
from typing import Any, Union

import equinox as eqx
import jax
import jax.numpy as jnp
from safetensors import safe_open
from safetensors.flax import save_file

from kot_jax.kmeans import kmeans

jax.config.update("jax_enable_x64", True)


def _round_half_up(val: float) -> int:
    """MATLAB-compatible ``round`` for non-negative half-integers."""
    return int(floor(val + 0.5))


# =========================================================================
# Equinox PyTree Model Classes
# =========================================================================


class LinearModel(eqx.Module):
    A: jax.Array  # (nz, nz)
    B: jax.Array  # (nz,)
    kind: str = eqx.field(default="linear", static=True)


class BilinearModel(eqx.Module):
    A: jax.Array  # (nz, nz)
    B: jax.Array  # (nz,)
    N: jax.Array  # (nz, nz)
    kind: str = eqx.field(default="bilinear", static=True)


class GeKoModel(eqx.Module):
    K: jax.Array  # (nz, nz * nv)
    nz: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    kind: str = eqx.field(default="geko", static=True)


class KCFModel(eqx.Module):
    A11: jax.Array         # (nz, nz)
    A12: jax.Array         # (nz, nv_eff * nc)
    couple_idx: jax.Array  # (nc,) int32, 0-indexed
    v_const_dropped: bool = eqx.field(default=True, static=True)
    nv_eff: int = eqx.field(default=0, static=True)
    nc: int = eqx.field(default=0, static=True)
    kind: str = eqx.field(default="kcf", static=True)


KoopmanModel = Union[LinearModel, BilinearModel, GeKoModel, KCFModel]

MODEL_NAMES = ("Linear", "Bilinear", "GeKo", "KCF")
MODEL_KINDS = ("linear", "bilinear", "geko", "kcf")


# =========================================================================
# Ridge Regression Helper & Fitters
# =========================================================================


@jax.jit
def _ridge_solve(Phi: jax.Array, Zp: jax.Array, gamma: float) -> jax.Array:
    """Solve ``Theta = (Zp @ Phi.T) @ inv(Phi @ Phi.T + gamma * I)`` via SPD Cholesky solve."""
    d = Phi.shape[0]
    gram = Phi @ Phi.T + gamma * jnp.eye(d, dtype=jnp.float64)
    rhs = Phi @ Zp.T
    return jax.scipy.linalg.solve(gram, rhs, assume_a="pos").T


def fit_linear(
    Z: jax.Array,
    _V: jax.Array,
    U: jax.Array,
    Zp: jax.Array,
    gamma: float,
    _couple_idx: jax.Array | None = None,
) -> LinearModel:
    nz = Z.shape[0]
    U_row = U.reshape(1, -1)
    Phi = jnp.concatenate([Z, U_row], axis=0)
    Theta = _ridge_solve(Phi, Zp, gamma)
    return LinearModel(A=Theta[:, :nz], B=Theta[:, nz])


def fit_bilinear(
    Z: jax.Array,
    _V: jax.Array,
    U: jax.Array,
    Zp: jax.Array,
    gamma: float,
    _couple_idx: jax.Array | None = None,
) -> BilinearModel:
    nz = Z.shape[0]
    U_row = U.reshape(1, -1)
    Phi = jnp.concatenate([Z, U_row, Z * U_row], axis=0)
    Theta = _ridge_solve(Phi, Zp, gamma)
    return BilinearModel(A=Theta[:, :nz], B=Theta[:, nz], N=Theta[:, nz + 1 :])


def fit_geko(
    Z: jax.Array,
    V: jax.Array,
    _U: jax.Array,
    Zp: jax.Array,
    gamma: float,
    _couple_idx: jax.Array | None = None,
) -> GeKoModel:
    nz, n_pairs = Z.shape
    nv = V.shape[0]
    Phi = (Z[:, None, :] * V[None, :, :]).reshape(nz * nv, n_pairs)
    K = _ridge_solve(Phi, Zp, gamma)
    return GeKoModel(K=K, nz=nz, nv=nv)


def fit_kcf(
    Z: jax.Array,
    V: jax.Array,
    _U: jax.Array,
    Zp: jax.Array,
    gamma: float,
    couple_idx: jax.Array | None = None,
) -> KCFModel:
    nz, n_pairs = Z.shape
    if couple_idx is None:
        ci = jnp.arange(nz, dtype=jnp.int32)
    else:
        ci = jnp.asarray(couple_idx, dtype=jnp.int32).reshape(-1)
    if int(jnp.max(ci)) >= nz or int(jnp.min(ci)) < 0:
        raise ValueError(f"couple_idx out of bounds for nz={nz}.")

    v_var = float(jnp.var(V[0, :], ddof=1))
    if v_var < 1e-10:
        v_const = True
        V_eff = V[1:, :]
    else:
        v_const = False
        V_eff = V

    nv_eff = V_eff.shape[0]
    nc = int(ci.shape[0])
    Zc = Z[ci, :]
    kron_v_zc = (V_eff[:, None, :] * Zc[None, :, :]).reshape(nv_eff * nc, n_pairs)
    Phi = jnp.concatenate([Z, kron_v_zc], axis=0)
    Theta = _ridge_solve(Phi, Zp, gamma)
    return KCFModel(
        A11=Theta[:, :nz],
        A12=Theta[:, nz:],
        couple_idx=ci,
        v_const_dropped=v_const,
        nv_eff=nv_eff,
        nc=nc,
    )


FITTERS = (fit_linear, fit_bilinear, fit_geko, fit_kcf)


# =========================================================================
# Predictors and Multi-Step Rollouts (Differentiable & JIT-Compiled)
# =========================================================================


def predict_step(model: KoopmanModel, z: jax.Array, v: jax.Array, u: jax.Array) -> jax.Array:
    """One-step lifted prediction ``z+ = f_model(z, v, u)`` for any of the 4 forms."""
    if isinstance(model, LinearModel):
        return model.A @ z + model.B * u
    if isinstance(model, BilinearModel):
        return model.A @ z + model.B * u + model.N @ (z * u)
    if isinstance(model, GeKoModel):
        kron_zv = (z[:, None] * v[None, :]).reshape(-1)
        return model.K @ kron_zv
    if isinstance(model, KCFModel):
        v_eff = v[1:] if model.v_const_dropped else v
        zc = z[model.couple_idx]
        kron_vz = (v_eff[:, None] * zc[None, :]).reshape(-1)
        return model.A11 @ z + model.A12 @ kron_vz
    raise TypeError(f"Unsupported model type: {type(model)}")


@eqx.filter_jit
def rollout(
    model: KoopmanModel, z0: jax.Array, V_seq: jax.Array, U_seq: jax.Array
) -> jax.Array:
    """Open-loop rollout of ``model`` from ``z0`` ``(nz,)`` over ``T`` steps."""

    def scan_step(z, inputs):
        v, u = inputs
        z_next = predict_step(model, z, v, u)
        return z_next, z_next

    _, Z_rest = jax.lax.scan(scan_step, z0, (V_seq.T, U_seq.reshape(-1)))
    return jnp.concatenate([z0[:, None], Z_rest.T], axis=1)


# =========================================================================
# Decoder, KCF Coupling Selection, and Multi-Step Window Selection
# =========================================================================


def fit_linear_decoder(
    X_all: jax.Array, Z_all: jax.Array, gamma: float, prepend_state: bool
) -> jax.Array:
    """Fit or construct linear decoder ``D_lin : z -> x`` (shape ``(d, nz)``)."""
    n_state = X_all.shape[0]
    nz = Z_all.shape[0]
    if prepend_state:
        return jnp.concatenate(
            [
                jnp.zeros((n_state, 1), dtype=jnp.float64),
                jnp.eye(n_state, dtype=jnp.float64),
                jnp.zeros((n_state, nz - 1 - n_state), dtype=jnp.float64),
            ],
            axis=1,
        )
    return _ridge_solve(Z_all, X_all, gamma)


def compute_kcf_couple_idx(
    Z_all: jax.Array,
    *,
    use_centres_x: bool,
    deg_poly_x: int,
    nv: int,
    prepend_state: bool,
    kcf_couple_deg: int,
    kcf_s_ratio: float,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute 0-indexed KCF coupling feature indices and optional variance ordering."""
    nz = Z_all.shape[0]
    nv_eff = nv - 1
    if not use_centres_x:
        if kcf_couple_deg < 1 or kcf_couple_deg > deg_poly_x:
            raise ValueError(
                f"kcf_couple_deg must be in 1..{deg_poly_x} (got {kcf_couple_deg})."
            )
        n_couple = comb(2 + kcf_couple_deg, kcf_couple_deg)
        return jnp.arange(n_couple, dtype=jnp.int32), None

    if kcf_s_ratio <= 1.0:
        raise ValueError(f"kcf_s_ratio must be > 1 (got {kcf_s_ratio}).")

    if prepend_state:
        var_k = jnp.var(Z_all[3:, :], axis=1, ddof=1)
        ord_k = jnp.argsort(-var_k) + 3
        p_couple = max(3, min(nz, _round_half_up((kcf_s_ratio - 1.0) * nz / nv_eff)))
        chosen = jnp.concatenate(
            [jnp.array([0, 1, 2], dtype=jnp.int32), ord_k[: p_couple - 3].astype(jnp.int32)]
        )
        return jnp.sort(chosen), ord_k.astype(jnp.int32)

    var_all = jnp.var(Z_all, axis=1, ddof=1)
    ord_all = jnp.argsort(-var_all).astype(jnp.int32)
    p_couple = max(1, min(nz, _round_half_up((kcf_s_ratio - 1.0) * nz / nv_eff)))
    return jnp.sort(ord_all[:p_couple]), ord_all


class TrainingPairs(eqx.Module):
    Z_ms: jax.Array
    V_ms: jax.Array
    U_ms: jax.Array
    Zp_ms: jax.Array
    Z_1s: jax.Array
    V_1s: jax.Array
    U_1s: jax.Array
    Zp_1s: jax.Array
    M_raw: int = eqx.field(static=True)
    M_selected: int = eqx.field(static=True)
    M_aug: int = eqx.field(static=True)
    M_one_pool: int = eqx.field(static=True)
    M_one: int = eqx.field(static=True)


def build_training_pairs(
    Z_trajs: list[jax.Array],
    V_trajs: list[jax.Array],
    U_trajs: list[jax.Array],
    *,
    N: int,
    M_raw_max: int,
    M_target: int,
    key: jax.Array,
) -> TrainingPairs:
    """Extract multi-step windows, select diverse subset via k-means on ``[z_0; z_mid; z_N]``,
    and build matched-size multi-step and one-step training pair matrices.
    """
    L = len(Z_trajs)
    Z_stack = jnp.stack(Z_trajs, axis=0)
    V_stack = jnp.stack(V_trajs, axis=0)
    U_stack = jnp.stack([u.reshape(-1) for u in U_trajs], axis=0)

    T_len = V_stack.shape[2]
    n_win_per_traj = T_len - N
    traj_ids = jnp.repeat(jnp.arange(L, dtype=jnp.int32), n_win_per_traj)
    t_starts = jnp.tile(jnp.arange(n_win_per_traj, dtype=jnp.int32), L)
    M_raw = int(traj_ids.shape[0])

    key_sub, key_km, key_1s = jax.random.split(key, 3)
    if M_raw > M_raw_max:
        keep = jax.random.choice(key_sub, M_raw, shape=(M_raw_max,), replace=False)
        traj_ids = traj_ids[keep]
        t_starts = t_starts[keep]
        M_raw = M_raw_max

    offset_mid = _round_half_up(N / 2.0)
    z0_desc = Z_stack[traj_ids, :, t_starts]
    zmid_desc = Z_stack[traj_ids, :, t_starts + offset_mid]
    zN_desc = Z_stack[traj_ids, :, t_starts + N]
    desc_all = jnp.concatenate([z0_desc, zmid_desc, zN_desc], axis=1)

    k_clusters = min(M_target, M_raw)
    _, C_km = kmeans(desc_all, k_clusters, key_km, max_iter=200, replicates=3)

    d2 = (
        jnp.sum(desc_all**2, axis=1)[None, :]
        + jnp.sum(C_km**2, axis=1)[:, None]
        - 2.0 * (C_km @ desc_all.T)
    )
    nearest = jnp.argmin(d2, axis=1)
    sel = jnp.unique(nearest)
    M_sel = int(sel.shape[0])
    M_aug = N * M_sel

    sel_traj = traj_ids[sel]
    sel_t0 = t_starts[sel]

    k_offsets = jnp.arange(N, dtype=jnp.int32)
    pair_traj = jnp.repeat(sel_traj[None, :], N, axis=0).reshape(-1)
    pair_t = (sel_t0[None, :] + k_offsets[:, None]).reshape(-1)

    Z_ms = Z_stack[pair_traj, :, pair_t].T
    V_ms = V_stack[pair_traj, :, pair_t].T
    U_ms = U_stack[pair_traj, pair_t].reshape(1, -1)
    Zp_ms = Z_stack[pair_traj, :, pair_t + 1].T

    Z_pool = jnp.concatenate([Zl[:, :-1] for Zl in Z_trajs], axis=1)
    V_pool = jnp.concatenate(V_trajs, axis=1)
    U_pool = jnp.concatenate([u.reshape(1, -1) for u in U_trajs], axis=1)
    Zp_pool = jnp.concatenate([Zl[:, 1:] for Zl in Z_trajs], axis=1)

    M_one_pool = int(Z_pool.shape[1])
    M_one = min(M_aug, M_one_pool)
    idx_one = jax.random.choice(key_1s, M_one_pool, shape=(M_one,), replace=False)

    return TrainingPairs(
        Z_ms=Z_ms,
        V_ms=V_ms,
        U_ms=U_ms,
        Zp_ms=Zp_ms,
        Z_1s=Z_pool[:, idx_one],
        V_1s=V_pool[:, idx_one],
        U_1s=U_pool[:, idx_one],
        Zp_1s=Zp_pool[:, idx_one],
        M_raw=M_raw,
        M_selected=M_sel,
        M_aug=M_aug,
        M_one_pool=M_one_pool,
        M_one=M_one,
    )


def format_operator_norms(models: list[KoopmanModel]) -> list[str]:
    """Return formatted Frobenius-norm diagnostic lines matching Section 7."""
    lines: list[str] = []
    for m in models:
        if isinstance(m, LinearModel):
            lines.append(
                f"   Linear      :  ||A||_F = {float(jnp.linalg.norm(m.A, 'fro')):.4e}   "
                f"||B||_F = {float(jnp.linalg.norm(m.B)):.4e}"
            )
        elif isinstance(m, BilinearModel):
            lines.append(
                f"   Bilinear    :  ||A||_F = {float(jnp.linalg.norm(m.A, 'fro')):.4e}   "
                f"||B||_F = {float(jnp.linalg.norm(m.B)):.4e}   "
                f"||N||_F = {float(jnp.linalg.norm(m.N, 'fro')):.4e}"
            )
        elif isinstance(m, GeKoModel):
            lines.append(
                f"   GeKo        :  ||K||_F = {float(jnp.linalg.norm(m.K, 'fro')):.4e}"
            )
        elif isinstance(m, KCFModel):
            lines.append(
                f"   KCF         :  ||A_11||_F = {float(jnp.linalg.norm(m.A11, 'fro')):.4e}   "
                f"||A_12||_F = {float(jnp.linalg.norm(m.A12, 'fro')):.4e}"
            )
    return lines


# =========================================================================
# Safetensors Model Bundle Serialization (native jax.Array + JSON header)
# =========================================================================


def _pack_model(
    prefix: str, m: KoopmanModel, tensors: dict[str, jax.Array], meta: dict[str, Any]
) -> None:
    if isinstance(m, LinearModel):
        tensors[f"{prefix}.A"] = jnp.asarray(m.A, dtype=jnp.float64)
        tensors[f"{prefix}.B"] = jnp.asarray(m.B, dtype=jnp.float64)
        meta[prefix] = {"kind": "linear"}
    elif isinstance(m, BilinearModel):
        tensors[f"{prefix}.A"] = jnp.asarray(m.A, dtype=jnp.float64)
        tensors[f"{prefix}.B"] = jnp.asarray(m.B, dtype=jnp.float64)
        tensors[f"{prefix}.N"] = jnp.asarray(m.N, dtype=jnp.float64)
        meta[prefix] = {"kind": "bilinear"}
    elif isinstance(m, GeKoModel):
        tensors[f"{prefix}.K"] = jnp.asarray(m.K, dtype=jnp.float64)
        meta[prefix] = {"kind": "geko", "nz": int(m.nz), "nv": int(m.nv)}
    elif isinstance(m, KCFModel):
        tensors[f"{prefix}.A11"] = jnp.asarray(m.A11, dtype=jnp.float64)
        tensors[f"{prefix}.A12"] = jnp.asarray(m.A12, dtype=jnp.float64)
        tensors[f"{prefix}.couple_idx"] = jnp.asarray(m.couple_idx, dtype=jnp.int32)
        meta[prefix] = {
            "kind": "kcf",
            "v_const_dropped": bool(m.v_const_dropped),
            "nv_eff": int(m.nv_eff),
            "nc": int(m.nc),
        }
    else:
        raise TypeError(f"Unsupported model type: {type(m)}")


def _unpack_model(prefix: str, tensors: dict[str, jax.Array], m_meta: dict[str, Any]) -> KoopmanModel:
    kind = m_meta["kind"]
    if kind == "linear":
        return LinearModel(A=tensors[f"{prefix}.A"], B=tensors[f"{prefix}.B"])
    if kind == "bilinear":
        return BilinearModel(
            A=tensors[f"{prefix}.A"],
            B=tensors[f"{prefix}.B"],
            N=tensors[f"{prefix}.N"],
        )
    if kind == "geko":
        return GeKoModel(
            K=tensors[f"{prefix}.K"],
            nz=int(m_meta["nz"]),
            nv=int(m_meta["nv"]),
        )
    if kind == "kcf":
        return KCFModel(
            A11=tensors[f"{prefix}.A11"],
            A12=tensors[f"{prefix}.A12"],
            couple_idx=tensors[f"{prefix}.couple_idx"].astype(jnp.int32),
            v_const_dropped=bool(m_meta["v_const_dropped"]),
            nv_eff=int(m_meta["nv_eff"]),
            nc=int(m_meta["nc"]),
        )
    raise ValueError(f"Unknown saved model kind '{kind}'.")


def save_koopman_bundle(
    path: str | Path,
    *,
    M_ms: list[KoopmanModel],
    M_1s: list[KoopmanModel],
    D_lin: jax.Array,
    C_x: jax.Array | None,
    metadata: dict[str, Any],
) -> Path:
    """Save trained Koopman models, decoder, centres, and JSON metadata to ``.safetensors``."""
    out_path = Path(path)
    tensors: dict[str, jax.Array] = {
        "D_lin": jnp.asarray(D_lin, dtype=jnp.float64),
    }
    if C_x is not None:
        tensors["C_x"] = jnp.asarray(C_x, dtype=jnp.float64)

    models_meta: dict[str, Any] = {}
    for idx, m in enumerate(M_ms):
        _pack_model(f"ms_{idx}", m, tensors, models_meta)
    for idx, m in enumerate(M_1s):
        _pack_model(f"1s_{idx}", m, tensors, models_meta)

    full_meta = dict(metadata)
    full_meta["has_C_x"] = C_x is not None
    full_meta["models_meta"] = models_meta

    save_file(tensors, str(out_path), metadata={"metadata_json": json.dumps(full_meta)})
    return out_path


def load_koopman_bundle(path: str | Path) -> dict[str, Any]:
    """Load a ``.safetensors`` Koopman model bundle directly into ``jax.Array``s."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Model file not found: {in_path}")

    tensors: dict[str, jax.Array] = {}
    with safe_open(str(in_path), framework="flax") as f:
        header_meta = f.metadata() or {}
        if "metadata_json" not in header_meta:
            raise ValueError(f"Safetensors file '{in_path}' is missing 'metadata_json' header.")
        meta = json.loads(header_meta["metadata_json"])
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    models_meta = meta["models_meta"]
    M_ms = [_unpack_model(f"ms_{i}", tensors, models_meta[f"ms_{i}"]) for i in range(4)]
    M_1s = [_unpack_model(f"1s_{i}", tensors, models_meta[f"1s_{i}"]) for i in range(4)]
    D_lin = jnp.asarray(tensors["D_lin"], dtype=jnp.float64)
    C_x = (
        jnp.asarray(tensors["C_x"], dtype=jnp.float64)
        if meta.get("has_C_x", False)
        else None
    )

    result = dict(meta)
    result["M_ms"] = M_ms
    result["M_1s"] = M_1s
    result["D_lin"] = D_lin
    result["C_x"] = C_x
    return result
