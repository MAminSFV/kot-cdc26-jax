# Underactuated Cart-Pendulum Study (4D Single, 6D Double & 8D Triple)

This study extends the pure-JAX port of the IEEE CDC 2026 Koopman Operator Theory tutorial ([`KOT-tutorial/CDC26`](https://github.com/KOT-tutorial/CDC26)) into underactuated multi-link robotics with **real MuJoCo `mj_step`-in-the-loop physics**.

While the core library ([`kot_jax/`](../../kot_jax/)) remains **100% pure-JAX** (zero `numpy`, `scipy`, or `mujoco` imports), the optional [`Robotics_CartPole/`](../../Robotics_CartPole/) suite evaluates **Linear**, **Bilinear**, **GeKo**, and **KCF** Koopman MPC controllers across three escalating underactuated plants:

| Benchmark | State Dim | Input Coupling Structure | Best Structure | Key Lesson |
| --- | :---: | --- | --- | --- |
| **Forced Duffing** *(upstream)* | 2D | Additive $u$ | All 4 work | Linear handles control-affine plants well |
| **Nonlinear DC Motor** *(upstream)* | 2D | Non-monotone $f(u)$ | **GeKo / KCF** | Chebyshev input lifting captures sign reversals |
| **Single Cart-Pendulum** *(extension)* | 4D | State-dependent $\cos\theta \cdot u$ | **KCF** (`15/20` cols) | Sparse angle-only coupling survives `60° → 184°` catch |
| **Double Cart-Pendulum** *(extension)* | 6D | Coupled $H(\theta)^{-1}e_1 \cdot u$ | **KCF** (`16/24` cols) | ~40% lower `ISE_θ` than Bilinear/GeKo; works raw or prestab |
| **Triple Cart-Pendulum** *(extension)* | 8D | Coupled $H(\theta)^{-1}e_1 \cdot u$ | **Bilinear / GeKo / KCF** | Prestabilized shooting unlocks `0/4 → 3/4` stabilization |

---

## 1. Physics Parity & Symmetry-Preserving Observable Design

### Exact Autodiff Euler–Lagrange vs. MuJoCo `RK4`

- **Single (4D)** ([`kot_jax/cartpole.py`](../../kot_jax/cartpole.py)): $M=1.0\text{ kg}$, $m=0.25\text{ kg}$, $l=0.5\text{ m}$, $I=m/12$, $b_x=0.1$, $b_\theta=0.02$, $T_s=0.03\text{ s}$, $u_{\max}=35\text{ N}$ (static torque-arrest limit $\arctan(35/(1.25\cdot 9.81)) = 70.7^\circ$).
- **Double (6D) & Triple (8D)** ([`kot_jax/multi_cartpole.py`](../../kot_jax/multi_cartpole.py)): generalized Euler–Lagrange dynamics derived via `jax.grad`, `jax.hessian`, and `jax.jvp`, verified 1-to-1 against MuJoCo `mj_step` (`RK4`, `dt = 0.002 s`):
  - **Double 6D** max state discrepancy: **`1.51e-9`** ($M=1.0$, $m=[0.25, 0.20]$, $L=[0.55, 0.55]$, $T_s=0.020\text{ s}$, $u_{\max}=75\text{ N}$).
  - **Triple 8D** max state discrepancy: **`1.26e-9`** ($M=1.2$, $m=[0.25, 0.20, 0.15]$, $L=[0.60, 0.55, 0.50]$, $T_s=0.015\text{ s}$, $u_{\max}=120\text{ N}$).

### Translation-Invariant Bounded $S^1$-Trig Lifts

All three systems factor out cart position $p$ using exact trapezoidal kinematics $p_{k+1} = p_k + \frac{T_s}{2}(\dot{p}_k + \dot{p}_{k+1})$ and keep $\theta_i$ linearly readable to avoid `atan2` branch cuts and `sin(θ)` folding past `90°`:

- **Single 4D (`nz = 10`)**:
  $$\Psi_x(x) = \bigl[1,\; s_{\dot{p}},\; \theta,\; s_{\dot{\theta}},\; \sin\theta,\; 1-\cos\theta,\; \sin\theta(1-\cos\theta),\; (1-\cos\theta)^2,\; s_{\dot{\theta}}\sin\theta,\; s_{\dot{\theta}}(1-\cos\theta)\bigr]^\top$$
- **Double 6D (`nz = 12`) & Triple 8D (`nz = 18`)**:
  $$\Psi_x(x) = \bigl[1,\; \dot{p}/s_{\dot{p}},\; \theta_{1..N},\; \dot{\theta}_{1..N}/s_{\dot{\theta}},\; 1-\cos(\phi_{1..N}),\; 1-\cos(\theta_{2..N}),\; \sin(\phi_{1..N}),\; \sin(\theta_{2..N})\bigr]^\top$$
  where $\phi = \operatorname{cumsum}(\theta)$ are world link angles. Earlier prototypes that added un-reprojected cubic or centrifugal terms exploded open-loop (`max|z| → 53`); dropping those cross-products kept every lifted trajectory bounded and well-conditioned.

With `deg_cheb_u = 1` ($v_{\text{eff}} = u_s$), **KCF** masks the input-coupling columns to pure angle harmonics:
- **Single (`kcf_level = 2`)**: 5 features `[0, 4, 5, 6, 7]` → **`15 / 20` columns** (no velocity-input terms).
- **Double (`kcf_level = 1`)**: 4 even-cosine features → **`16 / 24` columns**.
- **Triple (`kcf_level = 2`)**: 11 pure angle harmonics → **`29 / 36` columns**.

---

## 2. Real MuJoCo `mj_step` Closed-Loop Benchmarks (4D → 6D → 8D)

All runs below use `solver="pnewton"` (64-bit JAX autodiff Bertsekas Projected Newton) directly against **real MuJoCo `mj_step` physics**:

| System | Dim | Lift `nz` | KCF Cols | Shooting | `u_max` [N] | `Ts` [s] | L1 Impulse Kick | KCF `ISE_θ` | KCF CPU [ms] | Recovered |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | --- | ---: | ---: | --- |
| **Single** | 4D | 10 | `15 / 20` | Raw | 35 | 0.030 | `+2.00 rad/s @ 2.70 s` | `5.2174` | `0.422` | `KCF` only |
| **Double** | 6D | 12 | `16 / 24` | Prestab | 75 | 0.020 | `+0.80 rad/s @ 2.20 s` | **`0.0930`** | **`0.221`** | `Bilinear`, `GeKo`, **`KCF`** |
| **Triple** | 8D | 18 | `29 / 36` | Prestab | 120 | 0.015 | `+0.50 rad/s @ 2.10 s` | `0.3029` | `0.501` | `Bilinear`, `GeKo`, **`KCF`** |

### 2.1 Single Cart-Pendulum (4D, `θ₀ = 60°`, `p₀ = −0.35 m`, `Hp = 18`, `T = 200`)

![4D Single Cart-Pendulum real MuJoCo mj_step Koopman MPC 2x2 comparison](media/video6_mujoco_cartpole_3d.gif)

- **HD Video**: [video6_mujoco_cartpole_3d.mp4](media/video6_mujoco_cartpole_3d.mp4) · **Plots**: [state error](media/cartpole/fig2_state_error.png) · [open-loop trajectories](media/cartpole/fig3_state_trajectories.png) · [closed-loop all 4](media/cartpole/mpc_closed_loop_cartpole_all4.png)

| Form | Open-Loop RMSE (`T=15`) | Closed-Loop `ISE_θ` | `max|p|` [m] | Mean CPU [ms] | Median [ms] | Worst [ms] | Recovered? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Linear** | `2.41587` | `101.6829` | `309.85` | **0.148** | **0.140** | **0.300** | NO |
| **Bilinear** | `0.43084` | `164.1242` | `21.52` | `1.890` | `1.093` | `15.459` | NO |
| **GeKo** | `0.43084` | `172.3529` | `22.59` | `1.245` | `0.788` | `4.456` | NO |
| **KCF** | **`0.36245`** | **`5.2174`** | **`1.62`** | `0.422` | `0.231` | `4.969` | **YES** |

**KCF coupling-level sweep (`nz = 10`, GeKo cols = `20`):** `level=1` (`nc=3`, `13/20`): `0.38877` · `level=2` *(operative)* (`nc=5`, `15/20`): `0.36245` · `level=3` (`nc=7`, `17/20`): **`0.32256`** · `level=4` *(= GeKo)* (`nc=10`, `20/20`): `0.43084`.

### 2.2 Double Cart-Pendulum (6D, `θ₀ = [25°, −22°]`, `p₀ = −0.25 m`, `Hp = 14`, `T = 260`)

![6D Double Cart-Pendulum real MuJoCo mj_step Koopman MPC 2x2 comparison](media/video7_mujoco_double_cartpole_3d.gif)

- **HD Video**: [video7_mujoco_double_cartpole_3d.mp4](media/video7_mujoco_double_cartpole_3d.mp4) · **Plots**: [state error](media/double_cartpole/fig2_state_error.png) · [open-loop trajectories](media/double_cartpole/fig3_state_trajectories.png) · [closed-loop all 4](media/double_cartpole/mpc_closed_loop_double_cartpole_all4.png)

| Form | Open-Loop RMSE (`T=12`) | Closed-Loop `ISE_θ` | `max|p|` [m] | `end max|θ|` [°] | Mean CPU [ms] | Median [ms] | Worst [ms] | Recovered? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Linear** | **`1.18155`** | `1103.2011` | `354.19` | `1110.86` | `0.201` | `0.199` | **`0.663`** | NO |
| **Bilinear** | `1.40849` | `0.1534` | `0.93` | **`1.04`** | `0.209` | `0.161` | `2.030` | **YES** |
| **GeKo** | `1.40849` | `0.1534` | `0.93` | **`1.04`** | **`0.198`** | `0.152` | `1.722` | **YES** |
| **KCF** | `1.76488` | **`0.0930`** | **`0.73`** | `1.18` | `0.221` | **`0.148`** | `2.318` | **YES** |

**KCF coupling-level sweep (`nz = 12`, GeKo cols = `24`):** `level=1` *(operative)* (`nc=4`, `16/24`): `1.76488` · `level=2` (`nc=7`, `19/24`): `1.42415` · `level=3` *(= GeKo)* (`nc=12`, `24/24`): **`1.40849`**.

### 2.3 Triple Cart-Pendulum (8D, `θ₀ = [16°, +11°, −9°]`, `p₀ = −0.20 m`, `Hp = 14`, `T = 360`)

![8D Triple Cart-Pendulum real MuJoCo mj_step Koopman MPC 2x2 comparison](media/video8_mujoco_triple_cartpole_3d.gif)

- **HD Video**: [video8_mujoco_triple_cartpole_3d.mp4](media/video8_mujoco_triple_cartpole_3d.mp4) · **Plots**: [state error](media/triple_cartpole/fig2_state_error.png) · [open-loop trajectories](media/triple_cartpole/fig3_state_trajectories.png) · [closed-loop all 4](media/triple_cartpole/mpc_closed_loop_triple_cartpole_all4.png)

| Form | Open-Loop RMSE (`T=12`) | Closed-Loop `ISE_θ` | `max|p|` [m] | `end max|θ|` [°] | Mean CPU [ms] | Median [ms] | Worst [ms] | Recovered? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Linear** | **`1.40199`** | `1567.0378` | `283.64` | `1585.09` | **`0.131`** | **`0.075`** | **`0.726`** | NO |
| **Bilinear** | `1.68645` | **`0.2815`** | **`1.45`** | `3.20` | `0.582` | `0.300` | `5.684` | **YES** |
| **GeKo** | `1.68645` | `0.2957` | `1.48` | **`2.55`** | `0.409` | `0.194` | `3.102` | **YES** |
| **KCF** | `1.67635` | `0.3029` | **`1.45`** | `2.91` | `0.501` | `0.253` | `3.635` | **YES** |

**KCF coupling-level sweep (`nz = 18`, GeKo cols = `36`):** `level=1` (`nc=6`, `24/36`): `1.99769` · `level=2` *(operative)* (`nc=11`, `29/36`): **`1.67635`** · `level=3` *(= GeKo)* (`nc=18`, `36/36`): `1.68645`.

> **Note on the Triple operating point:** An earlier test at `(18°, +12°, −10°)` sat directly on a chaotic separatrix where floating-point rounding flipped nonlinear models unpredictably between recovery and tumbling. At `(16°, +11°, −9°)` all three nonlinear models recover robustly on both `diffrax` and real MuJoCo `mj_step`.

---

## 3. Root-Cause Diagnosis: Why Linear, Bilinear & GeKo Failed on Single 4D (`60°`)

Inspecting the trained operator matrices on the 4D Single Cart-Pendulum reveals why only **KCF** survived the `60° → 184°` dynamic catch:

1. **Linear (`z⁺ = Az + Bu`)**: uses a constant input gain (`−0.2089`) that assumes the pole stays near `0°`. Once the pendulum swings past `90°`, the physical input gain $\cos\theta$ flips sign, so `Linear` pushes the cart the wrong way and accelerates off-rail (`max|p| = 309.85 m`).
2. **Bilinear (`z⁺ = Az + Bu + N(zu)`) & GeKo (`z⁺ = K(z ⊗ v)`)**: couple input $u$ to the **non-periodic** linear angle $\theta$ (`||N[:, 2]|| = 0.5584`) and spurious velocity-input cross-terms (`dθ·sin(θ)·u`, `dθ·(1−cos(θ))·u`). Because $\theta$ and $\sin\theta$ are collinear inside the training region, ridge regression splits input weight across both — then `θ·u` blows up past `90°` and corrupts the MPC gradient.
3. **KCF (`kcf_level = 2`)**: hard-masks input coupling strictly to pure periodic angle harmonics `[1, sin θ, 1−cos θ, sin θ(1−cos θ), (1−cos θ)²]` (`15/20` columns). Even when the pole swings cleanly through `~184°`, the control effectiveness stays periodic, bounded, and physically faithful.

---

## 4. Controlled Ablation: Prestabilized vs. Raw Shooting, Angle Regime & DARE LQR

Why did `Bilinear` and `GeKo` fail on Single 4D (`60°`) yet succeed alongside `KCF` on Double 6D and Triple 8D? To isolate **angle regime**, **shooting parameterization** (`u_k` directly vs. prestabilized $u_k = u_{\max}\tanh((-K_{\text{LQR}} e_k + c_k)/u_{\max})$), and the contribution of **pure DARE LQR ($c_k \equiv 0$)**, [`ablation_shooting_and_angles.py`](ablation_shooting_and_angles.py) runs all 4 models plus `DARE_LQR(c=0)` on the exact saved `.safetensors` bundles against real MuJoCo `mj_step` physics:

### 4.1 Single Cart-Pendulum (4D) — Angle Regime Dominates

![Single 4D 60-degree ablation comparing KCF Raw, KCF Prestab, Bilinear Raw, and DARE LQR in MuJoCo](media/video9_ablation_single60_3d.gif)

- **HD Video**: [video9_ablation_single60_3d.mp4](media/video9_ablation_single60_3d.mp4)

| Case | Model | Rec | `ISE_θ` | `max|p|` [m] | `max|θ|` [°] | `end|θ|` [°] | `cpu_ms` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `S1_60deg_raw` *(orig)* | Linear | NO | `101.6829` | `309.85` | `392.07` | `255.40` | `0.121` |
| `S1_60deg_raw` *(orig)* | Bilinear | NO | `164.1242` | `21.52` | `768.76` | `768.76` | `1.355` |
| `S1_60deg_raw` *(orig)* | GeKo | NO | `172.3529` | `22.59` | `765.54` | `765.54` | `1.114` |
| `S1_60deg_raw` *(orig)* | **KCF** | **YES** | **`5.2174`** | **`1.62`** | `184.47` | **`1.67`** | `0.360` |
| `S2_60deg_prestab` | Linear | NO | `1495.3301` | `196.06` | `1463.99` | `1293.87` | `0.208` |
| `S2_60deg_prestab` | Bilinear | NO | `108.5653` | `324.21` | `399.33` | `235.53` | `0.601` |
| `S2_60deg_prestab` | GeKo | NO | `108.5653` | `324.21` | `399.33` | `235.53` | `0.475` |
| `S2_60deg_prestab` | KCF | NO | `95.4713` | `216.57` | `396.95` | `313.33` | `0.459` |
| `S_60deg_LQR` | DARE_LQR(c=0) | NO | `538.9746` | `323.56` | `751.72` | `695.44` | `0.000` |
| `S3_25deg_raw` | Linear | **YES** | `0.0515` | `1.00` | `25.00` | `1.58` | `0.116` |
| `S3_25deg_raw` | Bilinear | **YES** | `0.0647` | `1.03` | `25.00` | `2.03` | `0.208` |
| `S3_25deg_raw` | GeKo | **YES** | `0.0647` | `1.03` | `25.00` | `2.03` | `0.193` |
| `S3_25deg_raw` | KCF | **YES** | `0.0640` | `1.06` | `25.00` | `2.03` | `0.256` |
| `S4_25deg_prestab` | Linear | **YES** | `0.0518` | `1.01` | `25.00` | `1.59` | `0.198` |
| `S4_25deg_prestab` | Bilinear | **YES** | `0.0634` | `1.03` | `25.00` | `2.02` | `0.438` |
| `S4_25deg_prestab` | GeKo | **YES** | `0.0634` | `1.03` | `25.00` | `2.02` | `0.283` |
| `S4_25deg_prestab` | KCF | **YES** | `0.0628` | `1.05` | `25.00` | `2.01` | `0.374` |
| `S_25deg_LQR` | DARE_LQR(c=0) | **YES** | `0.0685` | `0.76` | `25.00` | `0.90` | `0.000` |

### 4.2 Double Cart-Pendulum (6D) — Nonlinear Koopman Works Even Raw

![Double 6D ablation comparing KCF Prestab, KCF Raw, Linear Prestab, and DARE LQR in MuJoCo](media/video10_ablation_double_3d.gif)

- **HD Video**: [video10_ablation_double_3d.mp4](media/video10_ablation_double_3d.mp4)

| Case | Model | Rec | `ISE_θ` | `max|p|` [m] | `max|θ|` [°] | `end|θ|` [°] | `cpu_ms` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `D1_double_prestab` *(orig)* | Linear | NO | `1103.2011` | `354.19` | `1110.86` | `1110.86` | `0.311` |
| `D1_double_prestab` *(orig)* | Bilinear | **YES** | `0.1534` | `0.93` | `26.00` | `1.04` | `0.202` |
| `D1_double_prestab` *(orig)* | GeKo | **YES** | `0.1534` | `0.93` | `26.00` | `1.04` | `0.189` |
| `D1_double_prestab` *(orig)* | **KCF** | **YES** | **`0.0930`** | **`0.73`** | `25.23` | `1.18` | `0.239` |
| `D2_double_raw` | Linear | NO | `618.4021` | `481.61` | `750.07` | `670.27` | `0.111` |
| `D2_double_raw` | Bilinear | **YES** | `0.1408` | `0.84` | `26.80` | `1.06` | `0.225` |
| `D2_double_raw` | GeKo | **YES** | `0.1408` | `0.84` | `26.80` | `1.06` | `0.186` |
| `D2_double_raw` | **KCF** | **YES** | **`0.1085`** | **`0.81`** | `27.00` | `1.32` | `0.161` |
| `D_double_LQR` | DARE_LQR(c=0) | NO | `1051.2626` | `244.48` | `1711.58` | `1711.58` | `0.000` |

### 4.3 Triple Cart-Pendulum (8D) — Prestabilization Is Essential

![Triple 8D ablation comparing KCF Prestab, KCF Raw, Bilinear Raw, and DARE LQR in MuJoCo](media/video11_ablation_triple_3d.gif)

- **HD Video**: [video11_ablation_triple_3d.mp4](media/video11_ablation_triple_3d.mp4)

| Case | Model | Rec | `ISE_θ` | `max|p|` [m] | `max|θ|` [°] | `end|θ|` [°] | `cpu_ms` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `T1_triple_prestab` *(orig)* | Linear | NO | `1567.0378` | `283.64` | `1645.47` | `1585.09` | `0.129` |
| `T1_triple_prestab` *(orig)* | **Bilinear** | **YES** | **`0.2815`** | **`1.45`** | `28.31` | `3.20` | `0.574` |
| `T1_triple_prestab` *(orig)* | GeKo | **YES** | `0.2957` | `1.48` | `28.41` | **`2.55`** | `0.381` |
| `T1_triple_prestab` *(orig)* | KCF | **YES** | `0.3029` | **`1.45`** | `29.84` | `2.91` | `0.453` |
| `T2_triple_raw` | Linear | NO | `1974.7266` | `487.15` | `1238.89` | `1146.28` | `0.123` |
| `T2_triple_raw` | Bilinear | NO | `0.3881` | `1.54` | `30.18` | `6.37` | `0.341` |
| `T2_triple_raw` | GeKo | NO | `0.3881` | `1.54` | `30.18` | `6.37` | `0.324` |
| `T2_triple_raw` | KCF | NO | `486.4432` | `61.56` | `1750.51` | `1750.51` | `1.418` |
| `T_triple_LQR` | DARE_LQR(c=0) | NO | `2596.0522` | `659.06` | `2321.63` | `990.75` | `0.000` |

### Key Takeaways

1. **Angle regime (`60° → 184°` vs. `< 30°`)** explains why `Bilinear`/`GeKo` failed on Single while succeeding on Double & Triple: at `25°`, all 4 models and pure LQR pass on Single (`ISE_θ ≈ 0.052–0.069`).
2. **Prestabilized shooting is not universally better**: it actively **hurts** Single at `60°` (breaking even `KCF`, `5.22 → 95.47`, because `-K_lqr e` fights the wide-angle catch), leaves Double 6D unchanged (`KCF` wins both ways: `0.0930` prestab, `0.1085` raw), and is **essential** on Triple 8D (`0/4` raw → `3/4` prestab).
3. **Pure DARE LQR (`c = 0`) crashes on all three benchmarks** (`538.97`, `1051.26`, `2596.05`), proving the nonlinear Koopman MPC layer provides essential stabilization beyond linear feedback.

---

## 5. Reproducing Every Experiment

```bash
# Install optional MuJoCo extra for real mj_step closed-loop physics
uv sync --extra viz

# 4D Single Cart-Pendulum
uv run python Robotics_CartPole/learn_koopman_cartpole.py
uv run python Robotics_CartPole/mpc_koopman_cartpole.py --plant mujoco --solver pnewton

# 6D Double Cart-Pendulum
uv run python Robotics_CartPole/learn_koopman_multi_cartpole.py --links 2
uv run python Robotics_CartPole/mpc_koopman_multi_cartpole.py --links 2 --plant mujoco --solver pnewton

# 8D Triple Cart-Pendulum
uv run python Robotics_CartPole/learn_koopman_multi_cartpole.py --links 3
uv run python Robotics_CartPole/mpc_koopman_multi_cartpole.py --links 3 --plant mujoco --solver pnewton

# Full controlled ablation (Single 60°/25°, Double 6D, Triple 8D vs. DARE LQR)
uv run python docs/cartpole_study/ablation_shooting_and_angles.py --train-missing

# Pure-JAX plant (no MuJoCo needed): add --plant diffrax
```
