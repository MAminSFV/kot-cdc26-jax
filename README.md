# Koopman Operator Theory for Control — Pure-JAX Rewrite & Robotics Extensions

> **Open-Source Rewrite & Democratization Notice**
>
> This repository is an independent **pure-JAX rewrite** (plus bonus underactuated robotics extensions) of the official IEEE CDC 2026 Koopman Operator Theory tutorial toolbox: [**`KOT-tutorial/CDC26`**](https://github.com/KOT-tutorial/CDC26) by Armin Lederer and Mircea Lazar.
>
> **Why this rewrite exists:** The original tutorial code requires proprietary **MATLAB** along with paid add-on toolboxes (**Optimization Toolbox** for `fmincon` and **Statistics and Machine Learning Toolbox** for `kmeans`), which are not open source and are unavailable to many students, independent researchers, and practitioners. We rewrote it in the free, open-source Python/JAX ecosystem — **`jax`**, **`equinox`**, **`diffrax`**, **`optax`**, **`optimistix`**, and **`safetensors`** (with optional **`mujoco`** for robotics physics-in-the-loop) — running in **64-bit floating point (`jax_enable_x64=True`)** to **democratize** this tutorial and make every experiment reproducible without commercial licenses.
>
> *No original `.m` files are included here. For a complete file-by-file and toolbox-by-toolbox mapping to the upstream repository, see [`docs/matlab_mapping.md`](docs/matlab_mapping.md). This rewrite is independent and not endorsed by the original authors.*

---

## Featured Extension: 4D Single, 6D Double & 8D Triple Cart-Pendulums (MuJoCo-in-the-Loop)

Beyond the upstream Duffing and DC Motor benchmarks, [`Robotics_CartPole/`](Robotics_CartPole/) extends the tutorial to underactuated multi-link cart-pendulums with **real MuJoCo `mj_step` physics in the closed loop**, root-cause diagnostics, and a controlled shooting/LQR ablation.

**[Read the full Cart-Pendulum & Ablation Study → `docs/cartpole_study/README.md`](docs/cartpole_study/README.md)**

![Single 4D 60-degree ablation comparing KCF Raw, KCF Prestab, Bilinear Raw, and DARE LQR in MuJoCo](docs/cartpole_study/media/video9_ablation_single60_3d.gif)

| System | Dim | Lift `nz` | KCF Cols | Best Mode | `KCF ISE_θ` | `KCF CPU [ms]` | Nonlinear Recovered |
| --- | :---: | :---: | :---: | --- | ---: | ---: | --- |
| **Single Cart-Pendulum** | 4D | 10 | `15 / 20` | Raw shooting | `5.2174` | `0.422` | `KCF` only (`60° → 184°` catch) |
| **Double Cart-Pendulum** | 6D | 12 | `16 / 24` | Prestab / Raw | **`0.0930`** | **`0.221`** | `Bilinear`, `GeKo`, **`KCF`** *(~40% lower ISE)* |
| **Triple Cart-Pendulum** | 8D | 18 | `29 / 36` | Prestab shooting | `0.3029` | `0.501` | `Bilinear`, `GeKo`, **`KCF`** (`0/4` raw → `3/4` prestab) |

Pure `DARE_LQR(c=0)` crashes on all three benchmark operating points (`ISE_θ = 538.97`, `1051.26`, `2596.05`). See [`docs/cartpole_study/README.md`](docs/cartpole_study/README.md) for all videos, plots, tables, and the portable [`ablation_shooting_and_angles.py`](docs/cartpole_study/ablation_shooting_and_angles.py) script.

---

## Pure-JAX Ecosystem Architecture

Core [`kot_jax/`](kot_jax/) has **zero `numpy`, `scipy`, or `mujoco` imports** and runs entirely in **64-bit JAX** (`jax_enable_x64=True`):

| Module | Stack | Role |
| --- | --- | --- |
| [`kot_jax/ode.py`](kot_jax/ode.py) | `diffrax` (`Bosh3` / `Dopri5`) | Adaptive RK23/RK45 integration with `eqx.filter_jit` & `jax.vmap` |
| [`kot_jax/kmeans.py`](kot_jax/kmeans.py) | Pure JAX | k-means++ seeding, Lloyd iterations, empty-cluster repair |
| [`kot_jax/dictionaries.py`](kot_jax/dictionaries.py) | `equinox` + JAX | Column-major grids, Poly / RBF / RQ / Matérn 5/2, Chebyshev $T_0 \dots T_d$ |
| [`kot_jax/edmd.py`](kot_jax/edmd.py) | Pure JAX | Autonomous EDMD fitting, error breakdown, RoA eigenfunctions |
| [`kot_jax/edmdc.py`](kot_jax/edmdc.py) | `equinox` + `safetensors` | Linear, Bilinear, GeKo, KCF models & zero-pickle `.safetensors` I/O |
| [`kot_jax/mpc.py`](kot_jax/mpc.py) | `optax` + `optimistix` | Exact autodiff `grad`/`hessian` MPC through `jax.lax.scan` (~0.1–1.1 ms/step) |
| [`kot_jax/cartpole.py`](kot_jax/cartpole.py) | Pure JAX | 4D Single Cart-Pendulum physics, $S^1$-trig lift & DARE terminal cost |
| [`kot_jax/multi_cartpole.py`](kot_jax/multi_cartpole.py) | Pure JAX | N-link (6D Double & 8D Triple) Euler–Lagrange autodiff & prestabilized MPC |

Included pure-JAX box-constrained MPC solvers (`--solver`):
- `pnewton` *(default)*: Levenberg–Marquardt Bertsekas Projected Newton (`optax.projections.projection_box`)
- `optimistix_bfgs`: `optimistix.minimise(..., optimistix.BFGS)`
- `optimistix_lbfgs`: `optimistix.minimise(..., optimistix.LBFGS)`
- `optax_lbfgs`: `optax.lbfgs()` with Wolfe zoom line search

See [`docs/matlab_mapping.md`](docs/matlab_mapping.md) for the exact correspondence to the original upstream MATLAB files and toolboxes.

---

## Setup

Using [`uv`](https://docs.astral.sh/uv/) (recommended, Python 3.11+):

```bash
uv sync

# Optional: install MuJoCo for real mj_step robotics plants & 3D rendering
uv sync --extra viz
```

Or with `pip`:

```bash
pip install -e .
# or: pip install -e ".[viz]"
```

---

## Quick Start

### Part A: Autonomous EDMD (Duffing Oscillator)

```bash
# One-step error, vector field, and reprojected multi-step rollout
uv run python EDMD/run_edmd_demo.py

# Dictionary-size ablation study (fourier, rbf, or poly)
uv run python EDMD/eval_dictionary_size.py --dictionary-type fourier

# Approximate eigenfunctions and Region of Attraction (RoA) estimation
uv run python EDMD/run_edmd_eigen_demo.py --dictionary-type rbf
```

### Part B: Koopman MPC (Forced Duffing & Nonlinear DC Motor)

Part 1 saves `koopman_<system>_model_<kernel>.safetensors`; Part 2 auto-detects and loads it:

```bash
# --- Forced Duffing oscillator (regulation to unstable saddle at origin) ---
uv run python Koopman_MPC/learn_koopman_duffing.py
uv run python Koopman_MPC/mpc_koopman_duffing.py --solver pnewton

# --- Nonlinear DC motor (non-monotone f(u) = 2 tanh(u cos u) tracking) ---
uv run python Koopman_MPC/learn_koopman_dcmotor.py
uv run python Koopman_MPC/mpc_koopman_dcmotor.py --solver pnewton
```

### Part C: Bonus Robotics — 4D, 6D & 8D Cart-Pendulums

```bash
# --- 4D Single Cart-Pendulum ---
uv run python Robotics_CartPole/learn_koopman_cartpole.py
uv run python Robotics_CartPole/mpc_koopman_cartpole.py --plant mujoco --solver pnewton

# --- 6D Double Cart-Pendulum ---
uv run python Robotics_CartPole/learn_koopman_multi_cartpole.py --links 2
uv run python Robotics_CartPole/mpc_koopman_multi_cartpole.py --links 2 --plant mujoco --solver pnewton

# --- 8D Triple Cart-Pendulum ---
uv run python Robotics_CartPole/learn_koopman_multi_cartpole.py --links 3
uv run python Robotics_CartPole/mpc_koopman_multi_cartpole.py --links 3 --plant mujoco --solver pnewton

# --- Controlled shooting, angle-regime & DARE LQR ablation ---
uv run python docs/cartpole_study/ablation_shooting_and_angles.py --train-missing
# (add --plant diffrax to run without MuJoCo)
```

Common CLI flags (pass `--help` to any script):
- `--kernel-type {1,2,3,4}` (`1`: RBF, `2`: Rational Quadratic, `3`: Matérn 5/2, `4`: Polynomial)
- `--prepend-state`, `--kcf-couple-deg`, `--kcf-s-ratio`
- `--mpc-mode {1,2,3}`, `--mpc-form {1,2,3,4}`
- `--solver {pnewton,optimistix_bfgs,optimistix_lbfgs,optax_lbfgs}`
- `--no-show`, `--save-dir` / `--save-figs-dir` for headless runs

---

## Verification & Test Suite

```bash
uv run pytest -v
```

All **27/27 tests** pass in 64-bit JAX, covering ODE parity (`diffrax` vs. reference & MuJoCo `mj_step`), dictionaries and k-means++, autonomous EDMD & RoA, EDMDc `.safetensors` round-trips, box-constrained MPC solvers, and 4D/6D/8D Cart-Pendulum invariants and closed-loop stabilization.

---

## Citation & Attribution

If you use this work, please cite the **IEEE CDC 2026 tutorial paper** and credit the **original MATLAB toolbox**:

```bibtex
@inproceedings{mezic2026koopman,
  author    = {Mezić, Igor and Cortés, Jorge and Worthmann, Karl and Lazar, Mircea and Lederer, Armin},
  title     = {Koopman Operator Theory: Fundamentals, Control, and Applications},
  booktitle = {Proc. 65th IEEE Conference on Decision and Control (CDC)},
  year      = {2026},
  note      = {Tutorial paper},
  pages     = {},
  doi       = {},
}
```

- **Original upstream repository**: [`https://github.com/KOT-tutorial/CDC26`](https://github.com/KOT-tutorial/CDC26) (BSD 3-Clause, Copyright 2026 Mircea Lazar, Armin Lederer).
- **Upstream file & toolbox mapping**: [`docs/matlab_mapping.md`](docs/matlab_mapping.md).
