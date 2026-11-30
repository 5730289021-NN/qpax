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

Forward pass (`solve_qp` + `relax_qp`) wall time from `benchmarks/benchmark_batch_forward_backward.py`, run once with `JAX_PLATFORMS=cpu` and once with `JAX_PLATFORMS=cuda`. The backward pass (gradient through `solve_qp_primal`) was within ~5% of the forward time in every case.

Setup: NX=32, 64 inequality constraints, no equalities; median of 3 runs. CPU: Intel Core Ultra 9 185H. GPU: NVIDIA RTX 4070 Laptop (8 GB). JAX 0.10.0, CUDA 13.

Each cell is CPU ms / GPU ms (GPU speedup):

| batch | e64 | i64 | i32 |
|---:|---|---|---|
| 1 | 0.70 / 4.9 (0.14x) | 1.3 / 7.0 (0.18x) | 1.2 / 5.0 (0.23x) |
| 8 | 1.2 / 7.6 (0.16x) | 6.3 / 18.5 (0.34x) | 6.1 / 11.4 (0.53x) |
| 64 | 14 / 8.5 (1.7x) | 33 / 24 (1.4x) | 27 / 11.5 (2.3x) |
| 512 | 150 / 33 (4.5x) | 390 / 140 (2.8x) | 239 / 43 (5.6x) |
| 4096 | 1363 / 225 (6.1x) | 3037 / 1087 (2.8x) | 2151 / 416 (5.2x) |

`e` = explicit backend, `i` = implicit backend; `32`/`64` = float32/float64.

- The GPU only pays off from around batch 64. Below that, a fixed per-iteration launch cost (~0.3 ms) makes a single solve about 5 ms on the GPU versus about 1 ms on the CPU.
- float32 benefits most (`i32` is 5–6x faster at large batches). Laptop GPUs have low float64 throughput, so `i64` reaches only 2.8x.
- `e32` is not shown: it converged on 0% of problems on both devices, using all 200 iterations on the GPU but stopping at about 105 on the CPU, so its timings are not comparable.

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
