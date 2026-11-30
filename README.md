<p align="center">
  <img src="https://raw.githubusercontent.com/qpax-solver/qpax/main/docs/assets/images/logo_nobackground_cropped.png" alt="qpax logo">
</p>

<p align="center"><strong>Differentiable, batched, single-precision quadratic programming in JAX</strong></p>

<p align="center">
  <a href="https://pypi.org/project/qpax/"><img src="https://img.shields.io/pypi/v/qpax.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/qpax/"><img src="https://img.shields.io/pypi/pyversions/qpax.svg" alt="Python versions"></a>
  <a href="https://github.com/qpax-solver/qpax/actions/workflows/build.yaml"><img src="https://github.com/qpax-solver/qpax/actions/workflows/build.yaml/badge.svg" alt="Build status"></a>
  <a href="https://qpax-solver.github.io/qpax"><img src="https://img.shields.io/badge/docs-online-brightgreen" alt="Documentation"></a>
  <a href="https://arxiv.org/abs/2605.17913"><img src="https://img.shields.io/badge/arXiv-2605.17913-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="https://qpax-solver.github.io/qpax/installation/">Installation</a> •
  <a href="https://qpax-solver.github.io/qpax">Documentation</a> •
  <a href="https://arxiv.org/pdf/2605.17913">Paper</a>
</p>

This package can be used for solving and differentiating (batched) convex quadratic programs of the following form:

$$
\begin{align*}
\underset{x}{\text{minimize}} & \quad \frac{1}{2}x^TQx + q^Tx \\
\text{s.t.} & \quad  Ax = b,\\ 
                  & \quad  Gx \leq h
\end{align*}
$$


with decision variables $x \in \mathbb{R}^n$, and data matrices $Q \succeq 0$, $q \in \mathbb{R}^n$, $A \in \mathbb{R}^{m \times n}$, $b \in \mathbb{R}^m$, $G \in \mathbb{R}^{p \times n}$ and $h \in \mathbb{R}^p$.



## Features
* __Differentiable__: Backpropagate through QPs and obtain smooth informative subgradients, even at active inequality constraints.
* __Single Precision__: Runs in `f32`, allowing for larger batch sizes and higher throughput.
* __Batchable__: Solves and differentiates lots of QPs in parallel with shared structure.
* __Infeasibility avoidance__: Avoids generating infeasible problems by solving an always-feasible "elastic" QP and providing informative gradients to encourage feasibility.
* __Scale-aware stopping__: An opt-in stopping test (`tol_mode="scaled"`) judges convergence relative to the problem's own magnitudes, so badly scaled or `f32` problems converge without tuning `solver_tol`.


## Installation

To install directly from github using `pip`:

* CPU: `pip install qpax`
* NVIDIA GPU (cuda 12): `pip install "qpax[cuda12]"`
* NVIDIA GPU (cuda 13): `pip install "qpax[cuda13]"`

For further details, check [our documentation](https://qpax-solver.github.io/qpax/installation/).

## Stopping test (`tol_mode`)

`solve_qp`, `relax_qp` and `solve_qp_primal` accept a `tol_mode` argument that chooses how convergence is judged:

* `"absolute"` (default): stop when the largest KKT residual is below `solver_tol`. This works well when the data is of order one.
* `"scaled"`: judge each residual against the magnitudes in the problem itself, in the spirit of the QL/QLD active-set solver:
  * **feasibility** per constraint, as a distance: $|g_i^T x + s_i - h_i| \le \text{tol} \cdot \|g_i\|$, plus an allowance for residuals lost in floating-point rounding;
  * **stationarity** per component, relative to the terms $|Qx|$, $|q|$, $|A^Ty|$, $|G^Tz|$ that produce it;
  * **complementarity**, active-set style: the summed forces of the inactive constraints must be negligible in every component. (In `relax_qp`, the distance to the target $s_i z_i = \kappa$ stays absolute, because `target_kappa` is itself absolute.)

  None of these checks changes when a constraint row or the objective is rescaled.

Use `"scaled"` when the data has large or mixed magnitudes (e.g. torque limits in the hundreds next to unit-scale costs), or in `f32`, where an absolute tolerance of `1e-5` can be smaller than the rounding error of the residuals themselves:

```python
import qpax

x, s, z, y, converged, iters = qpax.solve_qp(Q, q, A, b, G, h, tol_mode="scaled")
x = qpax.solve_qp_primal(Q, q, A, b, G, h, tol_mode="scaled")  # differentiable
```

The default stays `"absolute"`, so existing results do not change.

**Example: whole-body control QPs.** QPs captured from a [Tasks](https://github.com/jrl-umi3218/Tasks) whole-body controller on the HRP-5P humanoid (53 joints; each QP has 91 variables, 18 equalities and 244 inequalities), solved one at a time on one core of an Intel Core Ultra 9 185H with the default `solver_tol=1e-5`:

| | `tol_mode="absolute"` | `tol_mode="scaled"` |
|---|---|---|
| `solve_qp`, explicit `f64` | 0% converged (stops at `max_iter=100`), 18.8 ms | 100% converged, 10 iterations, 2.4 ms |
| `solve_qp`, explicit `f32` | 0% converged, ~10 ms | 100% converged, 9 iterations, 1.2 ms (max 1.8 ms) |
| `solve_qp`, implicit `f32` | ~2–4% converged, 52 ms | 100% converged, 16 iterations, 9.3 ms |
| `solve_qp_primal` value + gradient, explicit `f64` | 7.2 ms | 3.7 ms |
| `solve_qp_primal` value + gradient, explicit `f32` | 5.6 ms (`relax_qp` converges on 1%) | 1.8 ms (`relax_qp` converges on 100%) |

Forward results are over 5000 QPs and gradient results over 100. In every case the solutions match the reference to the same accuracy in both modes; with `"absolute"` the solver simply never confirms it. On badly scaled synthetic problems, `f32` gradients at the default tolerance agree with `f64` to within a few percent; pass a smaller `solver_tol` (e.g. `1e-7`) if you need them tighter.

## CPU vs GPU performance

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

- **qpax** (forward pass): `solve_qp` (`solver_tol=1e-5`, `max_iter=100`, default `tol_mode="absolute"`) followed by `relax_qp` (`target_kappa=1e-3`), `jit`-compiled and `vmap`-ed over the batch. The backward pass (gradient of $\sum x^\star$ with respect to $q$ through `solve_qp_primal`) took within ±20% of the forward time, usually within ±10%, so it is not listed separately. Run with `JAX_PLATFORMS=cpu` and `JAX_PLATFORMS=cuda`.
- **OSQP** 1.1.3: `setup` + `solve` for each QP in turn, called from Python, with `eps_abs = eps_rel = 1e-5` and polishing on. CPU only, one thread.
- **eigen-qld** ([jrl-umi3218/eigen-qld](https://github.com/jrl-umi3218/eigen-qld) at commit `2cd9592`, Fortran QL backend): `QLD::solve` for each QP in turn, called from a C++ program built with `-O3`, default accuracy (`eps = 1e-12`). CPU only, one thread.
- Every number is the median of 3 timed runs after one warm-up run.

Hardware: Intel Core Ultra 9 185H (CPU), NVIDIA RTX 4070 Laptop 8 GB, NVIDIA RTX 5080 16 GB. JAX 0.10.0, CUDA 13.

To reproduce these numbers, follow [`benchmarks/baselines/README.md`](benchmarks/baselines/README.md).

### Results

Wall time in ms for the whole batch. Each qpax cell is **CPU / RTX 4070 / RTX 5080 (GPU speedup over qpax on CPU for the 4070, 5080)**. OSQP and eigen-qld run on the CPU only. `e` = explicit backend, `i` = implicit backend; `32`/`64` = float32/float64.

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

### Observations

- **eigen-qld is the fastest option up to batch 64 everywhere**, and faster than qpax on the CPU at every batch size, despite solving one QP at a time on one core.
- **qpax clearly overtakes eigen-qld only on the RTX 5080, from batch 512.** At batch 4096, qpax `e64` on the 5080 is 3.7x faster than eigen-qld with no equalities (65.5 vs 245 ms) and 2.5x faster with 8 or 16 (119 vs 302 ms, 143 vs 355 ms). On the RTX 4070, qpax `e64` is only slightly faster at batch 4096 with no equalities (225 vs 245 ms) and slower once equalities are added.
- **qpax `e64` on the CPU is about 2x faster than OSQP** at large batches; OSQP is about 11x slower than eigen-qld on these small dense problems.
- **The GPU only beats qpax on the CPU from around batch 64** (`i32` on the RTX 5080 breaks even at batch 8). Below that, a fixed per-iteration GPU launch cost makes a single solve take 2.8–10 ms on a GPU versus 0.7–2.4 ms on the CPU.
- **float32 benefits most from the GPU.** Consumer GPUs have low float64 throughput, so `i64` tops out at 2.4–2.8x (RTX 4070) and 8.6–9.8x (RTX 5080), versus 4.7–5.6x and 15–19x for `i32`.
- **Equality constraints** make each iteration more expensive, not the solve longer: median iteration counts stay at 14 (`e64`) and 21–22 (`i64`, `i32`). At batch 4096, 16 equalities add 18–60% on the CPU, 23–41% for the implicit backend on the GPUs, and about 115% for `e64` on the GPUs.

Caveats for the comparison with OSQP and eigen-qld:

- qpax's forward time includes `relax_qp`, an extra smoothing solve that produces informative gradients; OSQP and eigen-qld only solve the QP.
- OSQP and eigen-qld were run sequentially on one thread. Spreading the batch over the 16 CPU threads could cut their time by up to ~16x.
- OSQP and eigen-qld agree with each other to within 1e-4. qpax `e64` `solve_qp` solutions differ from them by a median of 7e-5 and at most 2e-3 per problem, consistent with its `1e-5` stopping tolerance.
- `e32` is not shown: it converged on 0% of problems on every device, using all 200 iterations on both GPUs but stopping at about 105 on the CPU, so its timings are not comparable.

## Examples
Browse the [quickstart examples](https://qpax-solver.github.io/qpax/quickstart/) in the documentation, and explore end-to-end applications in the [examples repository](https://github.com/qpax-solver/qpax-examples).

If you are using `qpax` in an interesting application and would like it featured, please open an [issue](https://github.com/qpax-solver/qpax-examples/issues) or [pull request](https://github.com/qpax-solver/qpax-examples/pulls) in the examples repository.

## License
This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.


## Citing
If you use this solver, please cite our work(s):

```
@misc{arrizabalaga2026differentiableinteriorpointmethodsingle,
      title={A Differentiable Interior-Point Method in Single Precision}, 
      author={Jon Arrizabalaga and Kevin Tracy and Zachary Manchester},
      year={2026},
      eprint={2605.17913},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2605.17913}, 
}
```
```
@misc{tracy2024differentiability,
    title={On the Differentiability of the Primal-Dual Interior-Point Method},
    author={Kevin Tracy and Zachary Manchester},
    year={2024},
    eprint={2406.11749},
    archivePrefix={arXiv},
    primaryClass={math.OC}
}
```
