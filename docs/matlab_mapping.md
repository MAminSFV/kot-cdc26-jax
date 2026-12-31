# Original MATLAB-to-JAX Mapping

This repository is an independent, open-source pure-JAX rewrite of the IEEE CDC 2026 Koopman Operator Theory tutorial toolbox: [**`KOT-tutorial/CDC26`**](https://github.com/KOT-tutorial/CDC26).

No original `.m` files are bundled here; the tables below map every upstream MATLAB file and proprietary toolbox dependency to its free, open-source pure-JAX equivalent in this repository.

---

## 1. Proprietary MATLAB Dependencies → Open-Source Pure-JAX Equivalents

| Upstream MATLAB Requirement | Open-Source Pure-JAX Replacement | Implementation |
| --- | --- | --- |
| MATLAB `ode23` (Bogacki–Shampine RK23) | `diffrax.Bosh3` + `diffrax.PIDController` | [`kot_jax/ode.py`](../kot_jax/ode.py) |
| MATLAB `ode45` (Dormand–Prince RK45) | `diffrax.Dopri5` + `diffrax.PIDController` | [`kot_jax/ode.py`](../kot_jax/ode.py) |
| Statistics & Machine Learning Toolbox `kmeans` | Pure-JAX k-means++ (multi-replicate, empty-cluster repair) | [`kot_jax/kmeans.py`](../kot_jax/kmeans.py) |
| Optimization Toolbox `fmincon` (+ manual adjoints) | Autodiff `jax.value_and_grad` / `jax.hessian` through `jax.lax.scan` with `pnewton`, `optimistix.BFGS`/`LBFGS`, and `optax.lbfgs` | [`kot_jax/mpc.py`](../kot_jax/mpc.py) |
| MATLAB `save(..., '-v7.3')` `.mat` files | Zero-pickle `safetensors.flax` + JSON metadata header | [`kot_jax/edmdc.py`](../kot_jax/edmdc.py) |
| IEEE 754 `double` default precision | `jax.config.update("jax_enable_x64", True)` | [`kot_jax/__init__.py`](../kot_jax/__init__.py) |

---

## 2. File-by-File Mapping

### Part I — EDMD for Autonomous Systems

| Original MATLAB (`KOT-tutorial/CDC26`) | Pure-JAX Equivalent | Description |
| --- | --- | --- |
| `EDMD/run_EDMD_demo.m` | [`EDMD/run_edmd_demo.py`](../EDMD/run_edmd_demo.py) | One-step prediction/propagation/projection error, quiver field, and reprojected rollouts |
| `EDMD/eval_dictionary_size.m` | [`EDMD/eval_dictionary_size.py`](../EDMD/eval_dictionary_size.py) | Dictionary-size ablation study (`fourier`, `rbf`, `poly`) |
| `EDMD/run_EDMD_eigen_demo.m` | [`EDMD/run_edmd_eigen_demo.py`](../EDMD/run_edmd_eigen_demo.py) | Approximate Koopman eigenfunctions and Region of Attraction (RoA) estimation |
| `EDMD/poly_dict.m` | [`EDMD/poly_dict.py`](../EDMD/poly_dict.py) | Multivariate polynomial dictionary generator |
| `EDMD/generate_n_d_grid.m` | [`EDMD/generate_n_d_grid.py`](../EDMD/generate_n_d_grid.py) | Column-major N-dimensional Cartesian grid generator |
| *(shared helpers)* | [`kot_jax/edmd.py`](../kot_jax/edmd.py), [`kot_jax/dictionaries.py`](../kot_jax/dictionaries.py) | Reusable EDMD fitting, evaluation, and dictionary modules |

*Upstream maintainer (original MATLAB toolbox): Armin Lederer (National University of Singapore), armin.lederer@nus.edu.sg.*

### Part II — Koopman MPC (Forced Duffing & Nonlinear DC Motor)

| Original MATLAB (`KOT-tutorial/CDC26`) | Pure-JAX Equivalent | Description |
| --- | --- | --- |
| `Koopman_MPC/learn_koopman_duffing.m` | [`Koopman_MPC/learn_koopman_duffing.py`](../Koopman_MPC/learn_koopman_duffing.py) | Part 1: train Linear, Bilinear, GeKo, and KCF + open-loop eval (forced Duffing) |
| `Koopman_MPC/mpc_koopman_duffing.m` | [`Koopman_MPC/mpc_koopman_duffing.py`](../Koopman_MPC/mpc_koopman_duffing.py) | Part 2: regulating Koopman MPC to the unstable origin (forced Duffing) |
| `Koopman_MPC/learn_koopman_dcmotor.m` | [`Koopman_MPC/learn_koopman_dcmotor.py`](../Koopman_MPC/learn_koopman_dcmotor.py) | Part 1: train + open-loop eval (nonlinear DC motor with non-monotone $f(u)$) |
| `Koopman_MPC/mpc_koopman_dcmotor.m` | [`Koopman_MPC/mpc_koopman_dcmotor.py`](../Koopman_MPC/mpc_koopman_dcmotor.py) | Part 2: reference-tracking Koopman MPC (nonlinear DC motor) |
| *(shared helpers)* | [`kot_jax/edmdc.py`](../kot_jax/edmdc.py), [`kot_jax/mpc.py`](../kot_jax/mpc.py), [`kot_jax/plotting.py`](../kot_jax/plotting.py) | Reusable EDMDc models, `.safetensors` I/O, autodiff MPC solvers, and plotting |

*Upstream maintainer (original MATLAB toolbox): Mircea Lazar (TU Eindhoven), m.lazar@tue.nl.*

---

## 3. Additional Robotics Extensions (Not in Upstream MATLAB Repo)

| Module | Description |
| --- | --- |
| [`kot_jax/cartpole.py`](../kot_jax/cartpole.py) | Pure-JAX 4D Single Cart-Pendulum physics, 10-dim $S^1$-trig lift, DARE terminal cost, and I/O |
| [`kot_jax/multi_cartpole.py`](../kot_jax/multi_cartpole.py) | Pure-JAX N-link (6D Double & 8D Triple) autodiff Euler–Lagrange physics, bounded lifts, and prestabilized MPC |
| [`Robotics_CartPole/`](../Robotics_CartPole/) | Training scripts, closed-loop MPC scripts, and optional MuJoCo `mj_step` plants & 3D specs |
| [`docs/cartpole_study/README.md`](cartpole_study/README.md) | Full 4D/6D/8D benchmark write-up, root-cause diagnostics, videos, and controlled shooting/LQR ablation |

---

## Upstream Attribution

Original MATLAB tutorial toolbox: [`https://github.com/KOT-tutorial/CDC26`](https://github.com/KOT-tutorial/CDC26) (arising from the IEEE CDC 2026 tutorial paper by Mezić, Cortés, Worthmann, Lazar, and Lederer).
