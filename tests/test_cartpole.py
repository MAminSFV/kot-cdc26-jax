"""Tests for the bonus 4D Cart-Pendulum module (pure-JAX + MuJoCo physics parity)."""

from __future__ import annotations

import importlib.util
import sys
from math import pi
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.cartpole import (
    CartPoleLiftSpec,
    CartPoleParams,
    get_kcf_couple_idx,
    load_cartpole_bundle,
    save_cartpole_bundle,
    simulate_cartpole,
    step_cartpole,
)
from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import FITTERS, rollout

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cartpole_lift_periodicity_and_decode():
    params = CartPoleParams()
    spec = CartPoleLiftSpec.from_params(params)

    # Upright equilibrium maps to [1, 0, ..., 0]
    z_eq = spec.lift(jnp.zeros((4,), dtype=jnp.float64))
    assert z_eq.shape == (10,)
    assert float(z_eq[0]) == pytest.approx(1.0, abs=1e-14)
    assert float(jnp.max(jnp.abs(z_eq[1:]))) == pytest.approx(0.0, abs=1e-14)

    # Translation invariance in cart position p + exact 2*pi periodicity in trig features z[4..9]
    x = jnp.array([0.45, -1.2, 0.92, 2.3], dtype=jnp.float64)
    x_shift_p = x.at[0].add(3.7)
    assert jnp.allclose(spec.lift(x), spec.lift(x_shift_p), atol=1e-13)

    z = spec.lift(x)
    assert jnp.allclose(z[4:], spec.lift(x.at[2].add(2.0 * pi))[4:], atol=1e-12)
    assert jnp.allclose(z[4:], spec.lift(x.at[2].add(-2.0 * pi))[4:], atol=1e-12)

    # Exact decode roundtrip
    x_dec = spec.decode_state(x[0], z)
    assert jnp.allclose(x_dec, x, atol=1e-12)


def test_cartpole_diffrax_matches_mujoco_physics():
    pytest.importorskip("mujoco")
    from Robotics_CartPole.mujoco_cartpole import MuJoCoCartPolePlant

    params = CartPoleParams()
    plant = MuJoCoCartPolePlant(params)
    x0 = jnp.array([-0.2, 0.35, 0.85, -0.6], dtype=jnp.float64)
    u_seq = jnp.array([18.0, -14.0, 28.0, 10.0, -22.0, 0.0, 16.5, -20.0, 12.0, -8.5], dtype=jnp.float64)

    x_jax = x0
    x_mj = plant.reset(x0)
    for u in u_seq:
        x_jax = step_cartpole(x_jax, u, params)
        x_mj = plant.step(float(u))
        assert jnp.allclose(x_jax, x_mj, atol=1e-4, rtol=1e-4)


def test_cartpole_edmdc_bundle_and_kcf_stabilizes_60deg(tmp_path: Path):
    learn_mod = _load_mod("learn_koopman_cartpole", "Robotics_CartPole/learn_koopman_cartpole.py")
    mpc_mod = _load_mod("mpc_koopman_cartpole", "Robotics_CartPole/mpc_koopman_cartpole.py")

    params = CartPoleParams()
    spec = CartPoleLiftSpec.from_params(params)
    deg_cheb_u = 1
    ci = get_kcf_couple_idx(2)
    assert int(ci.shape[0]) == 5
    # KCF has 10 + 1*5 = 15 cols vs GeKo 10*2 = 20 cols
    assert 10 + deg_cheb_u * int(ci.shape[0]) == 15

    X_sn, U_sn, Xp_sn = learn_mod._generate_snapshot_dataset(params, n_wide=6000, n_near=2500, seed=42)
    Z = spec.lift_batch(X_sn)
    Zp = spec.lift_batch(Xp_sn)
    V = cheb_lift_input(params.Su * U_sn, deg_cheb_u)
    U_s = (params.Su * U_sn).reshape(1, -1)

    M_ms = [f(Z, V, U_s, Zp, 1e-6, ci) for f in FITTERS]
    M_1s = list(M_ms)

    bundle_path = tmp_path / "koopman_cartpole_model_s1trig.safetensors"
    save_cartpole_bundle(
        bundle_path,
        M_ms=M_ms,
        M_1s=M_1s,
        D_lin=spec.linear_decoder(),
        params=params,
        kcf_couple_idx=ci,
        kcf_level=2,
        deg_cheb_u=deg_cheb_u,
    )
    loaded = load_cartpole_bundle(bundle_path)
    assert loaded["system"] == "cartpole"
    assert jnp.allclose(loaded["M_ms"][3].A11, M_ms[3].A11, atol=1e-13)
    assert jnp.allclose(loaded["M_ms"][3].A12, M_ms[3].A12, atol=1e-13)

    # Wide-angle open-loop catch rollout: KCF beats Linear sharply
    x0_ev = jnp.array([-0.35, 0.0, 52.0 * pi / 180.0, 0.0], dtype=jnp.float64)
    u_ev = jnp.array([35.0] * 8 + [15.0, 5.0, 0.0, -5.0, -10.0, -10.0, -5.0], dtype=jnp.float64)
    X_ev = simulate_cartpole(x0_ev, u_ev, params)
    V_ev = cheb_lift_input(params.Su * u_ev, deg_cheb_u)
    X_lin, _ = spec.rollout_with_position(M_ms[0], x0_ev, V_ev, params.Su * u_ev, params.Ts)
    X_kcf, _ = spec.rollout_with_position(M_ms[3], x0_ev, V_ev, params.Su * u_ev, params.Ts)
    rmse_lin = float(jnp.sqrt(jnp.mean((X_lin - X_ev) ** 2)))
    rmse_kcf = float(jnp.sqrt(jnp.mean((X_kcf - X_ev) ** 2)))
    assert rmse_kcf < rmse_lin

    # KCF MPC catches from 60 deg, survives +2.0 rad/s impulse kick, and settles upright
    run_kcf = mpc_mod.run_single_cartpole_mpc(
        "KCF",
        loaded["M_ms"][3],
        loaded["lift_spec"],
        loaded["cartpole_params"],
        x0=jnp.array([-0.35, 0.0, pi / 3.0, 0.0], dtype=jnp.float64),
        Hp=18,
        T_mpc=200,
        impulse_step=90,
        impulse_d_dth=2.0,
        deg_cheb_u=deg_cheb_u,
        solver_name="pnewton",
        plant="diffrax",
    )
    assert run_kcf.recovered, (
        f"KCF failed to recover from 60 deg + kick: "
        f"end_th={float(jnp.rad2deg(run_kcf.X[2,-1])):.2f} deg, end_p={float(run_kcf.X[0,-1]):.2f} m"
    )
