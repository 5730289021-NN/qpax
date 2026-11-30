import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qpax import solve_qp

from .misc_test_utils import check_kkt_conditions, generate_random_qp

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("backend", ["e", "i"])
def test_qp_solver(backend):
    np.random.seed(1)

    nx = 15
    ns = 10
    ny = 3

    jit_solve_qp = jax.jit(solve_qp, static_argnames=("backend",))
    solver_tol = 1e-6
    for first_test_iter in range(100):
        Q, q, A, b, G, h, x_true, s_true, z_true, y_true = generate_random_qp(
            nx, ns, ny
        )
        x, s, z, y, converged, iters = jit_solve_qp(
            Q, q, A, b, G, h, backend=backend, solver_tol=solver_tol
        )
        print(
            "test iter: ", first_test_iter, "converged: ", converged, "iters: ", iters
        )
        print("x - xreal: ", jnp.linalg.norm(x - x_true))

        del s_true, z_true, y_true

        assert converged == 1
        assert iters <= 20

        check_kkt_conditions(Q, q, A, b, G, h, x, s, z, y, solver_tol=solver_tol)

    ny = 0

    for second_test_iter in range(100):
        Q, q, A, b, G, h, x_true, s_true, z_true, y_true = generate_random_qp(
            nx, ns, ny
        )
        x, s, z, y, converged, iters = jit_solve_qp(
            Q, q, A, b, G, h, backend=backend, solver_tol=solver_tol
        )

        print(
            "test iter: ", second_test_iter, "converged: ", converged, "iters: ", iters
        )
        print("x - xreal: ", jnp.linalg.norm(x - x_true))

        del s_true, z_true, y_true

        assert converged == 1
        assert iters <= 20

        check_kkt_conditions(Q, q, A, b, G, h, x, s, z, y, solver_tol=solver_tol)


def test_explicit_converges_below_sqrt_eps():
    """Regression: the explicit backend floors s, z at sqrt(eps) (~1.5e-8 in
    f64) before each step. The convergence check used to read the floored
    values, so r3 = Gx + s - h stayed >= sqrt(eps) on active constraints and
    a solver_tol below that never fired (30 iterations, converged=0)."""
    np.random.seed(3)
    jit_solve_qp = jax.jit(solve_qp, static_argnames=("backend",))
    solver_tol = 1e-8  # just below the old sqrt(eps) floor of 1.49e-8
    for _ in range(20):
        Q, q, A, b, G, h, *_ = generate_random_qp(15, 10, 3)
        x, s, z, y, converged, iters = jit_solve_qp(
            Q, q, A, b, G, h, backend="e", solver_tol=solver_tol
        )
        assert converged == 1
        assert iters < 30
        check_kkt_conditions(Q, q, A, b, G, h, x, s, z, y, solver_tol=solver_tol)
