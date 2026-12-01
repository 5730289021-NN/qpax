# Test results

Benchmark and accuracy results for qpax. For what the solver options mean, see the [README](README.md).

1. [Synthetic batched QPs: CPU vs GPU and baseline solvers](#1-synthetic-batched-qps-cpu-vs-gpu-and-baseline-solvers)
2. [HRP-5P whole-body control QPs (Tasks), compared with QLD](#2-hrp-5p-whole-body-control-qps-tasks-compared-with-qld)
3. [Archive: qpax e64, i64, i32 with `tol_mode="absolute"`](#archive-qpax-e64-i64-i32-with-tol_modeabsolute)

## 1. Synthetic batched QPs: CPU vs GPU and baseline solvers

### The problem being solved

Every timing below solves a batch of independent, randomly generated QPs with 32 variables, 64 inequality constraints and $m \in \{0, 8, 16\}$ equality constraints:

$$
\begin{align*}
\underset{x \in \mathbb{R}^{32}}{\text{minimize}} & \quad \tfrac{1}{2}\|x\|^2 + q^Tx \\
\text{s.t.} & \quad Ax = b, \\
& \quad Gx \leq h
\end{align*}
$$

The data for each QP in the batch is drawn as follows (`_make_problem_bank` in `benchmarks/benchmark_batch_forward_backward.py`):

| data | shape | how it is generated |
|---|---|---|
| $Q$ | $32 \times 32$ | identity, $Q = I$ |
| $q$ | $32$ | $q = -\xi$, $\xi \sim \mathcal{N}(0, I)$ |
| $G$ | $64 \times 32$ | entries $\sim \mathcal{U}[-4, 4]$ |
| $h$ | $64$ | $h = G z_0 + s_0$, with $z_0 = 0.5 \cdot \mathbf{1}$ and $s_0 \sim \mathcal{U}[0.5, 1.5]^{64}$ |
| $A$ | $m \times 32$ | entries $\sim \mathcal{N}(0, 1)$ |
| $b$ | $m$ | $b = A z_0$ |

Because $Q = I$, each QP is the **Euclidean projection of a random point $p = -q$ onto a random polytope** $\{x : Ax = b,\ Gx \le h\}$. The point $z_0$ satisfies every equality and strictly satisfies every inequality, so every problem is feasible and has a unique solution, and some inequalities are typically active at it. The random seed is fixed (`PRNG_KEY = 7`), so QP number $i$ in a batch is identical on every device and in every solver.

### What is timed

- **qpax**: `solve_qp` alone (`solver_tol=1e-5`, `max_iter=100`, `tol_mode="scaled"`), `jit`-compiled and `vmap`-ed over the batch, in float32. This is the time to get a solution, the same work OSQP and eigen-qld do. `relax_qp` and the backward pass, which are only needed for gradients, are not timed. Matmuls run at `jax.default_matmul_precision("highest")`: by default, NVIDIA GPUs compute float32 matmuls in TF32 (about 10 mantissa bits), and with TF32 only 68–75% of problems converged. Run with `JAX_PLATFORMS=cuda`, and with `JAX_PLATFORMS=cpu` on one core like OSQP and eigen-qld: pinned with `taskset -c 2` (a P-core) and `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"` (run `e32s` with `benchmarks/baselines/run_qpax.py`).
- **OSQP** 1.1.3: `setup` + `solve` for each QP in turn, called from Python, with `eps_abs = eps_rel = 1e-5` and polishing on. CPU only, one thread.
- **eigen-qld** ([jrl-umi3218/eigen-qld](https://github.com/jrl-umi3218/eigen-qld) at commit `2cd9592`, Fortran QL backend): `QLD::solve` for each QP in turn, called from a C++ program built with `-O3`, default accuracy (`eps = 1e-12`). CPU only, one thread.
- Every number is the median of 3 timed runs after one warm-up run (11 for qpax on the CPU).

Hardware: Intel Core Ultra 9 185H (CPU), NVIDIA RTX 4070 Laptop 8 GB, NVIDIA RTX 5080 16 GB. JAX 0.10.0, CUDA 13.

To reproduce these numbers, follow [`benchmarks/baselines/README.md`](benchmarks/baselines/README.md).

### Results

Wall time in ms for the whole batch. Each qpax cell is **CPU / RTX 4070 / RTX 5080 (GPU speedup over qpax on CPU for the 4070, 5080)**. OSQP and eigen-qld run on the CPU only. All three CPU solvers use one core.

`qpax e32` is the explicit backend in float32 with `tol_mode="scaled"` and full-precision matmuls (see [What is timed](#what-is-timed)). It converged on 100% of problems at every batch size, on every device, with a median of 9 iterations and at most 20. Earlier results for `e64`, `i64` and `i32` with the default `tol_mode="absolute"` are in the [archive](#archive-qpax-e64-i64-i32-with-tol_modeabsolute).

**0 equality constraints**

| batch | qpax e32 | OSQP | eigen-qld |
|---:|---|---:|---:|
| 1 | 0.148 / 1.53 / 1.07 (0.10x, 0.14x) | 0.80 | 0.057 |
| 8 | 0.653 / 2.12 / 1.43 (0.31x, 0.46x) | 5.42 | 0.45 |
| 64 | 5.02 / 2.68 / 1.43 (1.9x, 3.5x) | 43.0 | 3.62 |
| 512 | 51.7 / 4.74 / 1.88 (10.9x, 27.5x) | 344 | 30.0 |
| 4096 | 901 / 47.1 / 10.9 (19.1x, 82.4x) | 2740 | 245 |

**8 equality constraints**

| batch | qpax e32 | OSQP | eigen-qld |
|---:|---|---:|---:|
| 1 | 0.195 / 3.09 / 2.01 (0.06x, 0.10x) | 0.80 | 0.065 |
| 8 | 0.984 / 4.83 / 2.80 (0.20x, 0.35x) | 6.31 | 0.58 |
| 64 | 7.97 / 5.54 / 2.76 (1.4x, 2.9x) | 53.0 | 4.64 |
| 512 | 85.4 / 10.0 / 3.80 (8.5x, 22.5x) | 425 | 37.3 |
| 4096 | 1361 / 72.2 / 17.8 (18.8x, 76.3x) | 3421 | 302 |

**16 equality constraints**

| batch | qpax e32 | OSQP | eigen-qld |
|---:|---|---:|---:|
| 1 | 0.194 / 2.85 / 2.00 (0.07x, 0.10x) | 0.96 | 0.069 |
| 8 | 1.19 / 4.70 / 3.15 (0.25x, 0.38x) | 7.27 | 0.59 |
| 64 | 11.6 / 6.78 / 3.89 (1.7x, 3.0x) | 65.5 | 5.25 |
| 512 | 118 / 11.9 / 4.55 (9.9x, 25.9x) | 529 | 44.3 |
| 4096 | 1952 / 95.7 / 26.3 (20.4x, 74.1x) | 4209 | 355 |

### Observations

- **On the RTX 5080, qpax `e32` is faster than eigen-qld from batch 64** (1.43 vs 3.62 ms with no equalities, 2.76 vs 4.64 ms with 8, 3.89 vs 5.25 ms with 16), and 13–22x faster at batch 4096 (10.9 vs 245 ms, 17.8 vs 302 ms, 26.3 vs 355 ms).
- **On the RTX 4070, it overtakes eigen-qld from batch 64 with no equalities (2.68 vs 3.62 ms) and from batch 512 with 8 or 16,** and is 3.7–5.2x faster at batch 4096.
- **eigen-qld is the fastest option below batch 64 everywhere.** On one CPU core it is 1.4–5.5x faster than qpax at every batch size, and about 2.6–3x faster on a single QP (0.057–0.069 vs 0.15–0.20 ms), close to the 3.3x gap on the HRP-5P QPs in [section 2](#2-hrp-5p-whole-body-control-qps-tasks-compared-with-qld).
- **The GPU beats one CPU core from batch 64.** Below that, a fixed per-iteration GPU launch cost makes a single solve take 1.1–3.1 ms on a GPU versus 0.15–0.20 ms on the CPU. From batch 512 the speedup is 8.5–20x (RTX 4070) and 22–82x (RTX 5080).
- **qpax `e32` on one CPU core is 2–9x faster than OSQP** at every batch size; OSQP is about 11x slower than eigen-qld on these small dense problems.
- **Equality constraints** make each iteration more expensive, not the solve longer: the median stays at 9 iterations.

Caveats for the comparison with OSQP and eigen-qld:

- qpax times are `solve_qp` only. Getting gradients also needs `relax_qp`, an extra smoothing solve, and the backward pass; OSQP and eigen-qld do not provide gradients.
- On the CPU, every solver ran on one core. Spreading the batch over the 16 CPU threads could cut any of their times by up to ~16x.
- OSQP and eigen-qld agree with each other to within 1e-4. On the same float64 problems rounded to float32, qpax `e32` `solve_qp` solutions differ from eigen-qld by a median of 3–5e-5 and at most 3e-3 per problem, about the same as `e64` (median 7e-5, at most 2e-3), consistent with the `1e-5` stopping tolerance. On those rounded problems, 1 of 4096 did not converge with 0 and with 8 equalities.

## 2. HRP-5P whole-body control QPs (Tasks), compared with QLD

These QPs come from a real controller rather than a random generator, and are solved the way a controller solves them: one QP per control step, on the CPU.

### Setup

* **Controller:** [Tasks](https://github.com/jrl-umi3218/Tasks) 1.10.0 (the fork [5730289021-NN/Tasks](https://github.com/5730289021-NN/Tasks), identical to upstream `master`), built from source. Its default QP solver is [eigen-qld](https://github.com/jrl-umi3218/eigen-qld) (QLD).
* **Robot:** HRP-5P from the `hrp5_p_description` URDF (same model as [hrp5p_mj_description](https://github.com/5730289021-NN/hrp5p_mj_description)) with the lidar spindle removed: 104.4 kg, 53 actuated joints, free-floating base, so $n_q = 60$ and $n_v = 59$.
* **Controller setup (mc_rtc style):** both feet in contact (4 sole corners each, friction cones with 4 generators, $\mu = 0.7$); full dynamics with the URDF torque limits; contact forces $\ge 0$; damped joint position and velocity limits. Tasks: posture (stiffness 1, weight 10), CoM shifting over each foot in turn and squatting 5 cm (stiffness 10, weight 1000), both hands reaching forward and tracing circles (stiffness 10, weight 500), chest kept upright (stiffness 10, weight 100). No self-collision constraints.
* **Run:** 2 ms control steps for 10 s, giving **5000 QPs**. Each QP has **91 variables** (59 accelerations and 32 contact-force generators), 12 contact equalities, 118 torque-limit rows and 138 finite variable bounds. In the QPs the other solvers receive, the six two-sided "zero torque" rows of the unactuated base become equalities, leaving 18 equalities and 244 one-sided inequality rows (`Gx <= h` for qpax).
* **Capture:** after each step, the exact QP Tasks passed to QLD is rebuilt with Tasks' own fill routines. Re-solving it with QLD reproduces Tasks' answer.
* **Timing:** every solver solves the 5000 QPs in order, one per step, pinned to one performance core of an Intel Core Ultra 9 185H. Each time is the median of 3 passes for that step (1 pass for the qpax `i64`/`i32` "scaled" rows), and XLA is limited to one thread. Times are per QP, in µs.
* **Accuracy:** the largest difference in the 59 accelerations from Tasks' own solution, over all 5000 steps. Tasks itself solves with QLD at `eps = 1e-6`, so every solver, including QLD re-solving the same QP, differs from it by about 2.5e-4. The contact-force split, which is nearly free in the cost (weight 1e-4), is not compared.

### The problem being solved

At every control step Tasks solves one QP for the generalized acceleration $\dot\alpha \in \mathbb{R}^{59}$ (6 for the free-floating base, 53 for the joints) and the contact-force generator weights $\lambda \in \mathbb{R}^{32}$ (2 feet $\times$ 4 sole corners $\times$ 4 friction-cone generators), so $x = (\dot\alpha, \lambda) \in \mathbb{R}^{91}$. Here $q$ and $\alpha$ are the robot's current configuration and velocity, $\alpha_j, q_j$ their 53 joint components, and $\Delta t = 2$ ms:

$$
\begin{align*}
\underset{\dot\alpha,\ \lambda}{\text{minimize}} & \quad \sum_{k} \frac{w_k}{2} \left\| J_k \dot\alpha - a_k^\star \right\|^2 + \frac{\epsilon}{2} \|\lambda\|^2 \\
\text{s.t.} & \quad J_c \dot\alpha = -\dot J_c \alpha - \tfrac{1}{\Delta t} J_c \alpha \\
& \quad \tau_{\min} \le M(q)\,\dot\alpha + N(q, \alpha) - J_\lambda(q)^T \lambda \le \tau_{\max} \\
& \quad \dot\alpha_{j,\min} \le \dot\alpha_j \le \dot\alpha_{j,\max} \\
& \quad \lambda \ge 0
\end{align*}
$$

**Cost.** Each task $k$ asks its Jacobian $J_k$ to produce the acceleration $a_k^\star$ of a critically damped spring toward its target, $a_k^\star = \kappa_k e_k - 2\sqrt{\kappa_k}\, J_k \alpha - \dot J_k \alpha$, where $e_k$ is the target minus the current value and $\kappa_k$ the stiffness. For the posture task, $J_k = S$ selects the 53 joints, $e_k = q_j^\star - q_j$ and $\dot J_k = 0$. Tasks adds $\epsilon = 10^{-4}$ to every diagonal entry of the Hessian below $10^{-4}$; here those are exactly the $\lambda$ entries, so the split of each contact force among its generators is nearly free.

| task $k$ | dim | $J_k$ | target | $\kappa_k$ | $w_k$ |
|---|---:|---|---|---:|---:|
| posture | 53 | $S$ | the initial posture (knees and elbows bent) | 1 | 10 |
| CoM | 3 | CoM Jacobian | sways over each foot in turn (0.2 Hz) and squats 5 cm (0.1 Hz) | 10 | 1000 |
| right, left hand | 3 + 3 | position Jacobian of each wrist link | reach 30 cm forward and 20 cm up over 2 s, then trace 8 cm circles (0.5 Hz) | 10 | 500 each |
| chest | 3 | angular Jacobian of `Chest_Link2` | the initial orientation (upright) | 10 | 100 |

**Constraints.**

* **Contacts (12 equalities):** $J_c$ stacks the 6D Jacobians of both soles. The right-hand side cancels the soles' current velocity within one step, so the feet stay fixed on the ground.
* **Dynamics and torque limits (59 two-sided rows):** $M$ is the joint-space inertia matrix, $N$ the Coriolis and gravity terms, and $J_\lambda^T \lambda = \sum_p J_p^T G_p \lambda_p$ the joint torques produced by the contact forces: $J_p$ is the translational Jacobian of sole corner $p$, and the 4 columns of $G_p \in \mathbb{R}^{3 \times 4}$ span a pyramid inscribed in the friction cone ($\mu = 0.7$). The 53 actuated rows are bounded by the URDF torque limits; the 6 base rows have $\tau_{\min} = \tau_{\max} = 0$, because the base is unactuated.
* **Joint limits (53 two-sided bounds):** $\dot\alpha_{j,\min} = (-v_{\max} - \alpha_j)/\Delta t$ and $\dot\alpha_{j,\max} = (v_{\max} - \alpha_j)/\Delta t$ keep each joint within its velocity limit after one step. Within 10% of its range from a position limit, a velocity damper tightens the bound so the joint slows to rest 1% of its range before the limit. The base accelerations are unbounded.
* **Contact forces (32 bounds):** $\lambda \ge 0$ keeps each contact force inside its friction pyramid and pushing, not pulling.

### Forward solve, one QP per control step

"× QLD" is the median time relative to standalone eigen-qld (359 µs), measured under the same conditions. The control period is 2 ms.

| solver | median | p99 | max | steps over 2 ms | × QLD | converged | iterations (median) | acceleration error (max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eigen-qld inside Tasks (Tasks' own timer) | 239 | 309 | 522 | 0% | 0.67 | 100% | – | – |
| **eigen-qld standalone** | **359** | 438 | 462 | 0% | **1.00** | 100% | – | 2.5e-4 |
| OSQP 1.1.3, warm-started (update + solve) | 373 | 477 | 779 | 0% | 1.04 | 100% | 25 | 2.5e-4 |
| OSQP 1.1.3, cold (setup + solve) | 1268 | 2025 | 2710 | 1.1% | 3.54 | 100% | 125 | 2.5e-4 |
| qpax `e32`, `tol_mode="scaled"` | 1193 | 1699 | 1801 | 0% | 3.33 | 100% | 9 | 3.0e-4 |
| qpax `e64`, `tol_mode="scaled"` | 2417 | 3574 | 3940 | 88.4% | 6.74 | 100% | 10 | 2.5e-4 |
| qpax `e64`, absolute, `solver_tol=1e-4` (hand-tuned) | 2299 | 2736 | 2922 | 76.2% | 6.41 | 100% | 10 | 2.5e-4 |
| qpax `i32`, `tol_mode="scaled"` | 9340 | 14132 | 15427 | 100% | 26.0 | 100% | 16 | 2.5e-4 |
| qpax `i64`, `tol_mode="scaled"` | 15253 | 22980 | 24244 | 100% | 42.5 | 100% | 17 | 2.5e-4 |
| qpax `e32`, absolute (default) | 10019 | 10362 | 10906 | 100% | 27.9 | 0% | 100 (cap) | 2.5e-4 |
| qpax `i64`, absolute (default) | 15765 | 22148 | 22919 | 100% | 44.0 | 100% | 18 | 2.5e-4 |
| qpax `e64`, absolute (default) | 18841 | 19441 | 19926 | 100% | 52.5 | 0% | 100 (cap) | 2.5e-4 |
| qpax `i32`, absolute (default) | 52108 | 53852 | 55286 | 100% | 145 | 1.9% | 100 (cap) | 2.5e-4 |

qpax rows use `max_iter=100` and the default `solver_tol=1e-5` unless stated. "Converged" is each solver's own flag. With the absolute test, `e64`, `e32` and `i32` reach the same accuracy but never confirm it.

### Gradients through `solve_qp_primal`

100 evenly spaced QPs from the same run, explicit backend, `max_iter=30`. The time is one `jax.value_and_grad` call of $w^T x^*$ with respect to $q$ (random $w$). Gradient error is relative to a float64 reference solved with `solver_tol=1e-9`.

| | `relax_qp` converged | `relax_qp` iterations (median) | value + gradient (median) | gradient error (median / max) |
|---|---:|---:|---:|---:|
| `e64`, absolute | 100% | 6 | 7.24 ms | 3.1e-8 / 2.2e-6 |
| `e64`, scaled | 100% | 6 | 3.67 ms | 3.1e-8 / 2.2e-6 |
| `e32`, absolute | 1% | 30 (cap) | 5.62 ms | 3.7e-7 / 8.5e-7 |
| `e32`, scaled | 100% | 6 | 1.79 ms | 4.0e-7 / 2.1e-6 |

QLD and OSQP do not provide gradients.

### Observations

* **QLD is the fastest solver for this controller.** It takes 0.24 ms inside Tasks and 0.36 ms standalone. Only up to 4 contact-force bounds are active at a time (apart from the base's zero-torque rows), which suits an active-set method. The ~30% gap between inside-Tasks and standalone is not explained by cache warmth: 348 µs with each QP's data pre-loaded.
* **OSQP matches QLD only when warm-started** (25 iterations instead of 125 cold).
* **qpax `e32` with `tol_mode="scaled"` is the only qpax configuration that meets the 2 ms period on every step** (max 1.8 ms), at 3.3× QLD's time. With the default absolute test it never confirms convergence on these QPs.
* **The cost of each qpax iteration (0.1–0.9 ms on the CPU) sets its speed,** not the iteration count. A standalone JAX prototype that handles variable bounds and two-sided rows natively, instead of as rows of `G`, took 0.70 ms (`f32`) and 1.10 ms (`f64`) on the same QPs. That prototype is not part of qpax.

### Reproducing

The capture harness (Tasks + RBDyn, C++) and the per-step benchmark scripts were run outside this repository and are not included yet. The synthetic results in section 1 can be reproduced with [`benchmarks/baselines/`](benchmarks/baselines/README.md).

## Archive: qpax e64, i64, i32 with `tol_mode="absolute"`

These results predate `tol_mode="scaled"`. They use the same problems, hardware, OSQP and eigen-qld runs as [section 1](#1-synthetic-batched-qps-cpu-vs-gpu-and-baseline-solvers), with qpax at the default `tol_mode="absolute"` and default matmul precision, and qpax's times include `relax_qp` after `solve_qp`. Unlike section 1, qpax on the CPU ran with XLA's default thread pool, not pinned, and with only 3 timed runs, so its batch-1 CPU times are noisy. `e` = explicit backend, `i` = implicit backend; `32`/`64` = float32/float64. Each qpax cell is **CPU / RTX 4070 / RTX 5080 (GPU speedup over qpax on CPU for the 4070, 5080)**, in ms for the whole batch.

**0 equality constraints**

| batch | qpax e64 | qpax i64 | qpax i32 | OSQP | eigen-qld |
|---:|---|---|---|---:|---:|
| 1 | 0.70 / 4.95 / 2.82 (0.14x, 0.25x) | 1.28 / 6.97 / 5.57 (0.18x, 0.23x) | 1.16 / 5.04 / 4.05 (0.23x, 0.29x) | 0.80 | 0.057 |
| 8 | 1.20 / 7.58 / 4.45 (0.16x, 0.27x) | 6.29 / 18.5 / 12.2 (0.34x, 0.52x) | 6.06 / 11.4 / 5.83 (0.53x, 1.0x) | 5.42 | 0.45 |
| 64 | 14.0 / 8.51 / 4.75 (1.6x, 3.0x) | 33.4 / 23.8 / 13.9 (1.4x, 2.4x) | 26.8 / 11.5 / 7.09 (2.3x, 3.8x) | 43.0 | 3.62 |
| 512 | 150 / 33.2 / 10.8 (4.5x, 13.9x) | 390 / 140 / 48.8 (2.8x, 8.0x) | 239 / 42.6 / 15.2 (5.6x, 15.7x) | 344 | 30.0 |
| 4096 | 1363 / 225 / 65.5 (6.1x, 20.8x) | 3037 / 1087 / 309 (2.8x, 9.8x) | 2151 / 416 / 112 (5.2x, 19.1x) | 2740 | 245 |

**8 equality constraints**

| batch | qpax e64 | qpax i64 | qpax i32 | OSQP | eigen-qld |
|---:|---|---|---|---:|---:|
| 1 | 1.04 / 9.91 / 5.96 (0.11x, 0.18x) | 2.40 / 10.4 / 6.99 (0.23x, 0.34x) | 1.14 / 5.77 / 4.09 (0.20x, 0.28x) | 0.80 | 0.065 |
| 8 | 2.30 / 15.4 / 8.02 (0.15x, 0.29x) | 8.09 / 27.4 / 15.1 (0.30x, 0.54x) | 6.69 / 13.6 / 7.48 (0.49x, 0.89x) | 6.31 | 0.58 |
| 64 | 17.8 / 16.6 / 8.62 (1.1x, 2.1x) | 42.5 / 31.4 / 18.2 (1.4x, 2.3x) | 36.2 / 17.4 / 8.73 (2.1x, 4.1x) | 53.0 | 4.64 |
| 512 | 198 / 52.4 / 17.9 (3.8x, 11.1x) | 404 / 172 / 59.1 (2.4x, 6.8x) | 282 / 54.9 / 18.9 (5.1x, 15.0x) | 425 | 37.3 |
| 4096 | 1792 / 403 / 119 (4.4x, 15.1x) | 3276 / 1344 / 383 (2.4x, 8.6x) | 2400 / 512 / 135 (4.7x, 17.8x) | 3421 | 302 |

**16 equality constraints**

| batch | qpax e64 | qpax i64 | qpax i32 | OSQP | eigen-qld |
|---:|---|---|---|---:|---:|
| 1 | 0.89 / 9.81 / 5.66 (0.09x, 0.16x) | 1.75 / 9.71 / 6.65 (0.18x, 0.26x) | 2.42 / 7.38 / 4.63 (0.33x, 0.52x) | 0.96 | 0.069 |
| 8 | 2.49 / 16.0 / 8.45 (0.16x, 0.30x) | 8.44 / 21.3 / 14.8 (0.40x, 0.57x) | 7.05 / 12.7 / 6.78 (0.56x, 1.0x) | 7.27 | 0.59 |
| 64 | 21.8 / 20.8 / 10.1 (1.1x, 2.2x) | 43.3 / 38.6 / 17.6 (1.1x, 2.5x) | 30.4 / 18.8 / 8.37 (1.6x, 3.6x) | 65.5 | 5.25 |
| 512 | 255 / 63.6 / 22.2 (4.0x, 11.5x) | 512 / 194 / 69.5 (2.6x, 7.4x) | 304 / 62.6 / 19.9 (4.8x, 15.3x) | 529 | 44.3 |
| 4096 | 2178 / 484 / 143 (4.5x, 15.2x) | 3838 / 1531 / 431 (2.5x, 8.9x) | 2542 / 533 / 138 (4.8x, 18.4x) | 4209 | 355 |

Observations at the time:


- **eigen-qld is the fastest option up to batch 64 everywhere**, and faster than qpax on the CPU at every batch size, despite solving one QP at a time on one core.
- **qpax clearly overtakes eigen-qld only on the RTX 5080, from batch 512.** At batch 4096, qpax `e64` on the 5080 is 3.7x faster than eigen-qld with no equalities (65.5 vs 245 ms) and 2.5x faster with 8 or 16 (119 vs 302 ms, 143 vs 355 ms). On the RTX 4070, qpax `e64` is only slightly faster at batch 4096 with no equalities (225 vs 245 ms) and slower once equalities are added.
- **qpax `e64` on the CPU is about 2x faster than OSQP** at large batches; OSQP is about 11x slower than eigen-qld on these small dense problems.
- **The GPU only beats qpax on the CPU from around batch 64** (`i32` on the RTX 5080 breaks even at batch 8). Below that, a fixed per-iteration GPU launch cost makes a single solve take 2.8–10 ms on a GPU versus 0.7–2.4 ms on the CPU.
- **float32 benefits most from the GPU.** Consumer GPUs have low float64 throughput, so `i64` tops out at 2.4–2.8x (RTX 4070) and 8.6–9.8x (RTX 5080), versus 4.7–5.6x and 15–19x for `i32`.
- **Equality constraints** make each iteration more expensive, not the solve longer: median iteration counts stay at 14 (`e64`) and 21–22 (`i64`, `i32`). At batch 4096, 16 equalities add 18–60% on the CPU, 23–41% for the implicit backend on the GPUs, and about 115% for `e64` on the GPUs.

Caveats for the comparison with OSQP and eigen-qld:

- qpax's forward time includes `relax_qp`, an extra smoothing solve that produces informative gradients; OSQP and eigen-qld only solve the QP.
- On the CPU, every solver ran on one core. Spreading the batch over the 16 CPU threads could cut any of their times by up to ~16x.
- OSQP and eigen-qld agree with each other to within 1e-4. qpax `e64` `solve_qp` solutions differ from them by a median of 7e-5 and at most 2e-3 per problem, consistent with its `1e-5` stopping tolerance.
- `e32` was not shown: with `tol_mode="absolute"` it converged on 0% of problems on every device, using all 200 iterations on both GPUs but stopping at about 105 on the CPU, so its timings were not comparable. With `tol_mode="scaled"` and full-precision matmuls it converges on all of them (section 1).
