import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qpax import solve_qp

from .misc_test_utils import check_kkt_conditions, generate_random_qp

jax.config.update("jax_enable_x64", True)

BACKENDS = ["e", "i"]
jit_solve_qp = jax.jit(solve_qp, static_argnames=("backend", "tol_mode", "max_iter"))


def _badly_scaled(Q, q, A, b, G, h, obj_scale=1e4, row_scale=1e3, seed=0):
    """Same QP (same solution x) with a scaled objective and rescaled rows."""
    rng = np.random.default_rng(seed)
    rows = row_scale ** rng.uniform(-1, 1, size=G.shape[0])
    eq_rows = row_scale ** rng.uniform(-1, 1, size=A.shape[0])
    return (
        obj_scale * Q,
        obj_scale * q,
        eq_rows[:, None] * A,
        eq_rows * b,
        rows[:, None] * G,
        rows * h,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_is_absolute(backend):
    np.random.seed(3)
    Q, q, A, b, G, h, *_ = generate_random_qp(12, 8, 3)
    out_default = jit_solve_qp(Q, q, A, b, G, h, backend=backend)
    out_abs = jit_solve_qp(Q, q, A, b, G, h, backend=backend, tol_mode="absolute")
    for a, c in zip(out_default, out_abs, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(c))


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_on_well_scaled_problems(backend):
    np.random.seed(1)
    for _ in range(50):
        Q, q, A, b, G, h, x_true, *_ = generate_random_qp(15, 10, 3)
        x, s, z, y, converged, iters = jit_solve_qp(
            Q, q, A, b, G, h, backend=backend, solver_tol=1e-6, tol_mode="scaled"
        )
        assert converged == 1
        assert iters <= 20
        np.testing.assert_allclose(x, x_true, atol=1e-4)
        check_kkt_conditions(Q, q, A, b, G, h, x, s, z, y, solver_tol=1e-4)


def test_scaled_converges_on_badly_scaled_problems():
    """Explicit backend: objective x1e4, rows rescaled by up to 1e3 either way."""
    np.random.seed(2)
    for k in range(20):
        Q, q, A, b, G, h, x_true, *_ = generate_random_qp(15, 10, 3)
        Qb, qb, Ab, bb, Gb, hb = _badly_scaled(Q, q, A, b, G, h, seed=k)
        x, _, _, _, conv, it = jit_solve_qp(
            Qb,
            qb,
            Ab,
            bb,
            Gb,
            hb,
            backend="e",
            solver_tol=1e-6,
            tol_mode="scaled",
            max_iter=60,
        )
        assert conv == 1
        assert it <= 30
        np.testing.assert_allclose(x, x_true, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_never_reports_false_convergence(backend):
    """Whenever the scaled test says converged, the solution is accurate.

    (The implicit backend often needs more than 60 iterations on these
    problems; the test must then report "not converged", not a wrong answer.)
    """
    np.random.seed(2)
    for k in range(20):
        Q, q, A, b, G, h, x_true, *_ = generate_random_qp(15, 10, 3)
        Qb, qb, Ab, bb, Gb, hb = _badly_scaled(Q, q, A, b, G, h, seed=k)
        for max_iter in (8, 15, 30, 60):
            x, _, _, _, conv, _ = jit_solve_qp(
                Qb,
                qb,
                Ab,
                bb,
                Gb,
                hb,
                backend=backend,
                solver_tol=1e-6,
                tol_mode="scaled",
                max_iter=max_iter,
            )
            if conv == 1:
                np.testing.assert_allclose(x, x_true, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_ignores_infinite_rows(backend):
    np.random.seed(4)
    Q, q, A, b, G, h, x_true, *_ = generate_random_qp(10, 6, 2)
    G2 = jnp.vstack([G, jnp.ones((2, G.shape[1]))])
    h2 = jnp.concatenate([h, jnp.array([jnp.inf, jnp.inf])])
    x, s, z, _, converged, _ = jit_solve_qp(
        Q, q, A, b, G2, h2, backend=backend, solver_tol=1e-6, tol_mode="scaled"
    )
    assert converged == 1
    np.testing.assert_allclose(x, x_true, atol=1e-4)
    assert jnp.all(z[-2:] == 0) and jnp.all(jnp.isinf(s[-2:]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_under_vmap_and_f32(backend):
    np.random.seed(5)
    probs = [generate_random_qp(10, 6, 2) for _ in range(16)]
    stack = [jnp.stack([p[i] for p in probs]).astype(jnp.float32) for i in range(6)]
    x_true = jnp.stack([p[6] for p in probs])
    solve = jax.jit(
        jax.vmap(
            lambda *a: solve_qp(*a, backend=backend, solver_tol=1e-3, tol_mode="scaled")
        )
    )
    x, _, _, _, converged, _ = solve(*stack)
    assert jnp.all(converged == 1)
    np.testing.assert_allclose(x, x_true, atol=5e-2)


def _weak_block_qp(seed, nx=20, ns=60, ny=3, nweak=8, w=1e-3):
    """Many inequalities plus a block of weakly weighted variables (curvature
    ``w``), like the contact forces in a whole-body controller QP."""
    np.random.seed(seed)
    Q, q, A, b, G, h, x, *_ = generate_random_qp(nx, ns, ny)
    D = np.ones(nx)
    D[-nweak:] = np.sqrt(w)
    Dm = np.diag(D)
    QP = (
        Dm @ np.asarray(Q) @ Dm,
        D * np.asarray(q),
        np.asarray(A) @ Dm,
        np.asarray(b),
        np.asarray(G) @ Dm,
        np.asarray(h),
    )
    return QP, np.asarray(x) / D


def test_scaled_converges_in_f32_despite_floor():
    """The explicit backend floors s, z at sqrt(eps) (3.4e-4 in f32). Judged on
    floored values, the inactive constraints' phantom forces exceed the
    tolerance on weakly weighted variables and the solver never stops; the
    scaled test judges the stored iterate instead."""
    for seed in range(6):
        QP, x_true = _weak_block_qp(seed)
        args = [jnp.asarray(v, jnp.float32) for v in QP]
        x, _, _, _, conv, it = jit_solve_qp(
            *args, backend="e", solver_tol=1e-4, tol_mode="scaled", max_iter=60
        )
        assert conv == 1
        assert it <= 15
        rel_err = (
            np.abs(np.asarray(x, np.float64) - x_true).max() / np.abs(x_true).max()
        )
        assert rel_err < 1e-4


def test_unknown_tol_mode_raises():
    Q, q, A, b, G, h, *_ = generate_random_qp(4, 3, 1)
    with pytest.raises(ValueError, match="tol_mode"):
        solve_qp(Q, q, A, b, G, h, tol_mode="relative")
