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


## Installation

To install directly from github using `pip`:

* CPU: `pip install qpax`
* NVIDIA GPU (cuda 12): `pip install "qpax[cuda12]"`
* NVIDIA GPU (cuda 13): `pip install "qpax[cuda13]"`

For further details, check [our documentation](https://qpax-solver.github.io/qpax/installation/).

## CPU vs GPU performance

Forward pass (`solve_qp` + `relax_qp`) wall time from `benchmarks/benchmark_batch_forward_backward.py`, run with `JAX_PLATFORMS=cpu` and with `JAX_PLATFORMS=cuda` on each GPU. The backward pass (gradient through `solve_qp_primal`) was within ~5% of the forward time in every case.

Setup: NX=32, 64 inequality constraints, no equalities; median of 3 runs. CPU: Intel Core Ultra 9 185H. GPUs: NVIDIA RTX 4070 Laptop (8 GB) and NVIDIA RTX 5080 (16 GB). JAX 0.10.0, CUDA 13.

Each cell is CPU ms / RTX 4070 ms / RTX 5080 ms (speedup over CPU for 4070, 5080):

| batch | e64 | i64 | i32 |
|---:|---|---|---|
| 1 | 0.70 / 4.95 / 2.82 (0.14x, 0.25x) | 1.28 / 6.97 / 5.57 (0.18x, 0.23x) | 1.16 / 5.04 / 4.05 (0.23x, 0.29x) |
| 8 | 1.20 / 7.58 / 4.45 (0.16x, 0.27x) | 6.29 / 18.5 / 12.2 (0.34x, 0.52x) | 6.06 / 11.4 / 5.83 (0.53x, 1.0x) |
| 64 | 14.0 / 8.51 / 4.75 (1.6x, 3.0x) | 33.4 / 23.8 / 13.9 (1.4x, 2.4x) | 26.8 / 11.5 / 7.09 (2.3x, 3.8x) |
| 512 | 150 / 33.2 / 10.8 (4.5x, 13.9x) | 390 / 140 / 48.8 (2.8x, 8.0x) | 239 / 42.6 / 15.2 (5.6x, 15.7x) |
| 4096 | 1363 / 225 / 65.5 (6.1x, 20.8x) | 3037 / 1087 / 309 (2.8x, 9.8x) | 2151 / 416 / 112 (5.2x, 19.1x) |

`e` = explicit backend, `i` = implicit backend; `32`/`64` = float32/float64.

- The GPU only pays off from around batch 64 (batch 8 for `i32` on the RTX 5080). Below that, a fixed per-iteration launch cost makes a single solve 3–7 ms on either GPU versus about 1 ms on the CPU.
- At large batches the RTX 5080 is 3–4x faster than the RTX 4070, reaching about 20x over the CPU for `e64` and `i32`.
- float32 benefits most from the GPU. Consumer GPUs have low float64 throughput, so `i64` tops out at 2.8x (RTX 4070) and 9.8x (RTX 5080).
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
