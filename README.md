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
  * **stationarity** per component, relative to the terms $|Qx|$, $|q|$, $|A^Ty|$, $|G^Tz|$ that produce it, plus the same rounding allowance (taken over $|Q||x|$, $|A|^T|y|$, $|G|^T|z|$, the magnitudes before they cancel);
  * **complementarity**, active-set style: the summed forces of the inactive constraints must be negligible in every component. (In `relax_qp`, the distance to the target $s_i z_i = \kappa$ stays absolute, because `target_kappa` is itself absolute.)

  None of these checks changes when a constraint row or the objective is rescaled.

Use `"scaled"` when the data has large or mixed magnitudes (e.g. torque limits in the hundreds next to unit-scale costs), or in `f32`, where an absolute tolerance of `1e-5` can be smaller than the rounding error of the residuals themselves:

```python
import qpax

x, s, z, y, converged, iters = qpax.solve_qp(Q, q, A, b, G, h, tol_mode="scaled")
x = qpax.solve_qp_primal(Q, q, A, b, G, h, tol_mode="scaled")  # differentiable
```

For `f32` on an NVIDIA GPU, also run at full matmul precision. By default, JAX computes `f32` matmuls there in TF32 (about 10 mantissa bits), which is too coarse for an interior-point solve to converge:

```python
with jax.default_matmul_precision("highest"):
    x = jax.jit(jax.vmap(lambda *a: qpax.solve_qp_primal(*a, tol_mode="scaled")))(Q, q, A, b, G, h)
```

The default stays `"absolute"`, so existing results do not change.

On QPs from a Tasks whole-body controller on HRP-5P (91 variables, 244 inequalities), `"scaled"` lets the explicit `f64` solver confirm convergence in 10 iterations (2.4 ms), where `"absolute"` runs to `max_iter` (18.8 ms). It also lets `f32` converge at all (1.2 ms, 9 iterations), with the same accuracy. See [TESTS.md](TESTS.md#2-hrp-5p-whole-body-control-qps-tasks-compared-with-qld) for the full comparison with QLD and OSQP. On badly scaled synthetic problems, `f32` gradients at the default tolerance agree with `f64` to within a few percent; pass a smaller `solver_tol` (e.g. `1e-7`) if you need them tighter.

## Benchmarks

CPU vs GPU timings, comparisons with OSQP and eigen-qld, and results on QPs from a Tasks whole-body controller on the HRP-5P humanoid are in [TESTS.md](TESTS.md).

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
