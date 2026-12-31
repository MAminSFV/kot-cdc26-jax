"""Tests for the bonus 6D Double and 8D Triple Cart-Pendulum modules (pure-JAX + MuJoCo parity)."""

from __future__ import annotations

import importlib.util
import sys
from math import radians
from pathlib import Path

import jax.numpy as jnp
import pytest

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import cheb_lift_input
from kot_jax.edmdc import FITTERS
from kot_jax.multi_cartpole import (
    MultiCartPoleLiftSpec,
    double_cartpole_params,
    get_multi_kcf_couple_idx,
    load_multi_cartpole_bundle,
    save_multi_cartpole_bundle,
    step_multi_cartpole,
    triple_cartpole_params,
)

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


def test_multi_cartpole_lift_invariants():
    for params, exp_nz, exp_l1, exp_l2 in (
        (double_cartpole_params(), 12, 4, 7),
        (triple_cartpole_params(), 18, 6, 11),
    ):
        spec = MultiCartPoleLiftSpec.from_params(params)
        assert spec.nz == exp_nz

        z_eq = spec.lift(jnp.zeros((params.state_dim,), dtype=jnp.float64))
        assert z_eq.shape == (exp_nz,)
        assert float(z_eq[0]) == pytest.approx(1.0, abs=1e-14)
        assert float(jnp.max(jnp.abs(z_eq[1:]))) == pytest.approx(0.0, abs=1e-14)

        N = params.n_links
        x = jnp.array(
            [0.35, -0.8]
            + [0.28 * ((-1.0) ** i) for i in range(N)]
            + [0.6 * ((-1.0) ** (i + 1)) for i in range(N)],
            dtype=jnp.float64,
        )
        assert jnp.allclose(spec.lift(x), spec.lift(x.at[0].add(4.2)), atol=1e-13)
        z = spec.lift(x)
        assert jnp.allclose(spec.decode_state(x[0], z), x, atol=1e-12)

        assert int(get_multi_kcf_couple_idx(N, 1).shape[0]) == exp_l1
        assert int(get_multi_kcf_couple_idx(N, 2).shape[0]) == exp_l2
        assert int(get_multi_kcf_couple_idx(N, 3).shape[0]) == exp_nz


def test_multi_cartpole_diffrax_matches_mujoco_physics():
    pytest.importorskip("mujoco")
    from Robotics_CartPole.mujoco_multi_cartpole import MuJoCoMultiCartPolePlant

    u_seq = jnp.array([25.0, -35.0, 18.0, 42.0, -22.0, 0.0, 30.0, -28.0, 15.0, -12.0], dtype=jnp.float64)
    for params, x0_vals in (
        (double_cartpole_params(), [0.1, -0.2, 0.25, -0.22, 0.3, -0.4]),
        (triple_cartpole_params(), [0.1, -0.2, 0.20, -0.18, 0.14, 0.25, -0.35, 0.20]),
    ):
        plant = MuJoCoMultiCartPolePlant(params)
        x0 = jnp.array(x0_vals, dtype=jnp.float64)
        x_jax = x0
        x_mj = plant.reset(x0)
        for u in u_seq:
            x_jax = step_multi_cartpole(x_jax, u, params)
            x_mj = plant.step(float(u))
            assert jnp.allclose(x_jax, x_mj, atol=1e-4, rtol=1e-4)


def test_double_and_triple_kcf_stabilize(tmp_path: Path):
    learn_mod = _load_mod("learn_koopman_multi_cartpole", "Robotics_CartPole/learn_koopman_multi_cartpole.py")
    mpc_mod = _load_mod("mpc_koopman_multi_cartpole", "Robotics_CartPole/mpc_koopman_multi_cartpole.py")

    for n_links in (2, 3):
        lcfg = learn_mod.default_multi_config(n_links)
        mcfg = mpc_mod.default_mpc_config(n_links)
        params = lcfg["params"]
        spec = MultiCartPoleLiftSpec.from_params(params)
        level = int(lcfg["kcf_level"])
        ci = get_multi_kcf_couple_idx(n_links, level)

        X_sn, U_sn, Xp_sn = learn_mod._generate_snapshot_dataset(
            params,
            n_near=5000,
            n_wide=7000,
            th_wide=float(lcfg["th_wide"]),
            dth_wide=float(lcfg["dth_wide"]),
            seed=42,
        )
        Z = spec.lift_batch(X_sn)
        Zp = spec.lift_batch(Xp_sn)
        V = cheb_lift_input(params.Su * U_sn, 1)
        U_s = (params.Su * U_sn).reshape(1, -1)

        M_ms = [f(Z, V, U_s, Zp, 1e-6, ci) for f in FITTERS]
        bundle_path = tmp_path / str(lcfg["bundle_name"])
        save_multi_cartpole_bundle(
            bundle_path,
            M_ms=M_ms,
            M_1s=list(M_ms),
            D_lin=spec.linear_decoder(),
            params=params,
            kcf_couple_idx=ci,
            kcf_level=level,
            deg_cheb_u=1,
        )
        loaded = load_multi_cartpole_bundle(bundle_path)
        assert loaded["system"] == f"cartpole_{n_links}link"
        assert jnp.allclose(loaded["M_ms"][3].A11, M_ms[3].A11, atol=1e-13)
        assert jnp.allclose(loaded["M_ms"][3].A12, M_ms[3].A12, atol=1e-13)

        x0 = jnp.array(mcfg["x0"], dtype=jnp.float64)
        run_lin = mpc_mod.run_single_multi_cartpole_mpc(
            "Linear",
            loaded["M_ms"][0],
            loaded["lift_spec"],
            loaded["multi_cartpole_params"],
            x0=x0,
            Q_diag=mcfg["Q_diag"],
            R_u=float(mcfg["R_u"]),
            R_c=float(mcfg["R_c"]),
            Hp=int(mcfg["Hp"]),
            T_mpc=int(mcfg["T_mpc"]),
            impulse_step=int(mcfg["impulse_step"]),
            impulse_joint=int(mcfg["impulse_joint"]),
            impulse_d_dth=float(mcfg["impulse_d_dth"]),
            deg_cheb_u=1,
            solver_name="pnewton",
            plant="diffrax",
        )
        run_kcf = mpc_mod.run_single_multi_cartpole_mpc(
            "KCF",
            loaded["M_ms"][3],
            loaded["lift_spec"],
            loaded["multi_cartpole_params"],
            x0=x0,
            Q_diag=mcfg["Q_diag"],
            R_u=float(mcfg["R_u"]),
            R_c=float(mcfg["R_c"]),
            Hp=int(mcfg["Hp"]),
            T_mpc=int(mcfg["T_mpc"]),
            impulse_step=int(mcfg["impulse_step"]),
            impulse_joint=int(mcfg["impulse_joint"]),
            impulse_d_dth=float(mcfg["impulse_d_dth"]),
            deg_cheb_u=1,
            solver_name="pnewton",
            plant="diffrax",
        )
        assert not run_lin.recovered, f"{n_links}-link Linear unexpectedly recovered"
        assert run_kcf.recovered, (
            f"{n_links}-link KCF failed: end_th={run_kcf.end_max_th_deg:.2f} deg, "
            f"end_p={run_kcf.end_max_p:.2f} m, max_p={run_kcf.max_p:.2f} m"
        )
        assert run_kcf.end_max_th_deg < 4.0 and run_kcf.max_p < 2.5
        assert radians(run_kcf.end_max_th_deg) < 0.08
