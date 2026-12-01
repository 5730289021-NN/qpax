import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qpax import solve_qp, solve_qp_primal
from qpax.explicit.pdip_relaxed import relax_qp as relax_qp_e
from qpax.implicit.pdip_relaxed import relax_qp as relax_qp_i

from .misc_test_utils import check_kkt_conditions, finite_difference, generate_random_qp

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


# --------------------------------------------------------------- gradients
def _loss(backend, tol_mode, max_iter=30):
    def f(Q, q, A, b, G, h):
        x = solve_qp_primal(
            Q, q, A, b, G, h, backend=backend, tol_mode=tol_mode, max_iter=max_iter
        )
        return jnp.sum((x - 1.0) ** 2)

    return f


@pytest.mark.parametrize("backend", BACKENDS)
def test_primal_default_is_absolute(backend):
    np.random.seed(3)
    Q, q, A, b, G, h, *_ = generate_random_qp(12, 8, 3)
    g_default = jax.grad(
        lambda *a: jnp.sum((solve_qp_primal(*a, backend=backend) - 1.0) ** 2),
        argnums=(0, 1, 2, 3, 4, 5),
    )(Q, q, A, b, G, h)
    g_abs = jax.grad(_loss(backend, "absolute"), argnums=(0, 1, 2, 3, 4, 5))(
        Q, q, A, b, G, h
    )
    for a, c in zip(g_default, g_abs, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(c))


@pytest.mark.parametrize("backend", BACKENDS)
def test_primal_scaled_matches_finite_differences(backend):
    np.random.seed(3)
    inputs = generate_random_qp(15, 10, 3)[:6]
    f = jax.jit(_loss(backend, "scaled"))
    grads = jax.jit(jax.grad(f, argnums=(0, 1, 2, 3, 4, 5)))(*inputs)
    for i in range(6):

        def f_i(X, _i=i):
            return f(*(X if j == _i else v for j, v in enumerate(inputs)))

        fd = finite_difference(f_i, inputs[i])
        assert jnp.linalg.norm(grads[i] - fd) < 0.2 * jnp.linalg.norm(fd)


@pytest.mark.parametrize("backend", BACKENDS)
def test_primal_scaled_on_badly_scaled_problems(backend):
    """Gradients from the scaled forward solve match the absolute-mode
    gradients computed with a generous iteration cap."""
    np.random.seed(2)
    for k in range(5):
        P = generate_random_qp(15, 10, 3)
        Pb = _badly_scaled(*P[:6], seed=k)
        g_scaled = jax.grad(_loss(backend, "scaled", 100), argnums=(1, 5))(*Pb)
        g_ref = jax.grad(_loss(backend, "absolute", 200), argnums=(1, 5))(*Pb)
        for a, c in zip(g_scaled, g_ref, strict=True):
            assert jnp.linalg.norm(a - c) <= 1e-3 * (1 + jnp.linalg.norm(c))


# ---------------------------------------------------------------- relax_qp
@pytest.mark.parametrize("backend", BACKENDS)
def test_relax_default_is_absolute(backend):
    relax = relax_qp_e if backend == "e" else relax_qp_i
    np.random.seed(3)
    P = generate_random_qp(12, 8, 3)[:6]
    x, s, z, y, *_ = solve_qp(*P, backend=backend)
    out_default = relax(*P, x, s, z, y)
    out_abs = relax(*P, x, s, z, y, tol_mode="absolute")
    for a, c in zip(out_default[:6], out_abs[:6], strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(c))


def _f32_rounding_problem(k):
    """Rows and objective scaled so that float32 rounding of the residuals
    exceeds an absolute 1e-5 (as in whole-body control QPs)."""
    np.random.seed(2 + k)
    P = generate_random_qp(15, 10, 3)
    return _badly_scaled(*P[:6], obj_scale=1e2, row_scale=1e1, seed=k)


def test_relax_scaled_converges_in_f32():
    for k in range(5):
        QP = _f32_rounding_problem(k)
        a64 = [jnp.asarray(v, jnp.float64) for v in QP]
        a32 = [jnp.asarray(v, jnp.float32) for v in QP]
        x, s, z, y, *_ = solve_qp(*a64, tol_mode="scaled", max_iter=100)
        x_ref = relax_qp_e(*a64, x, s, z, y, max_iter=100)[0]
        x, s, z, y, *_ = solve_qp(*a32, tol_mode="scaled", max_iter=100)
        xr, _, _, _, conv, it = relax_qp_e(
            *a32, x, s, z, y, max_iter=60, tol_mode="scaled"
        )
        assert conv == 1
        assert it <= 10
        rel = jnp.abs(xr.astype(jnp.float64) - x_ref).max() / jnp.abs(x_ref).max()
        assert rel < 1e-5


def test_primal_scaled_f32_gradients_match_f64():
    """float32 gradients with the scaled test agree with float64 to a few
    percent at the default tolerance, and to under 1% at solver_tol=1e-7
    (relax_qp still converges there thanks to the rounding allowance)."""

    def loss(tol):
        def f(Q, q, A, b, G, h):
            x = solve_qp_primal(
                Q, q, A, b, G, h, tol_mode="scaled", solver_tol=tol, max_iter=100
            )
            return jnp.sum((x - 1.0) ** 2)

        return f

    for k in range(5):
        QP = _f32_rounding_problem(k)
        a64 = [jnp.asarray(v, jnp.float64) for v in QP]
        a32 = [jnp.asarray(v, jnp.float32) for v in QP]
        g64 = jax.grad(loss(1e-8), argnums=1)(*a64)
        for tol, bound in ((1e-5, 5e-2), (1e-7, 1e-2)):
            g32 = jax.grad(loss(tol), argnums=1)(*a32)
            assert jnp.linalg.norm(g32 - g64) <= bound * jnp.linalg.norm(g64)


def _projection_qps(seed, batch=512, nx=32, ns=64):
    """Projections of random points onto random polytopes, as in the synthetic
    benchmark: about 10 of 64 constraints active at the solution."""
    rng = np.random.default_rng(seed)
    Q = np.broadcast_to(np.eye(nx), (batch, nx, nx))
    q = -rng.standard_normal((batch, nx))
    G = rng.uniform(-4.0, 4.0, (batch, ns, nx))
    h = G @ np.full(nx, 0.5) + rng.uniform(0.5, 1.5, (batch, ns))
    A, b = np.zeros((batch, 0, nx)), np.zeros((batch, 0))
    return [jnp.asarray(v, jnp.float32) for v in (Q, q, A, b, G, h)]


def test_scaled_f32_stationarity_rounding_allowance():
    """In float32, stationarity components whose terms nearly cancel stall
    just above tol * (1 + |Qx| + |q| + |A'y| + |G'z|); the rounding allowance
    over the uncancelled magnitudes lets every lane converge (without it, 2
    of these 512 stall at max_iter and hold up the whole vmapped batch)."""
    solve = jax.jit(
        jax.vmap(
            lambda *a: solve_qp(
                *a, backend="e", solver_tol=1e-5, max_iter=100, tol_mode="scaled"
            )
        )
    )
    *_, converged, iters = solve(*_projection_qps(0))
    assert jnp.all(converged == 1)
    assert jnp.max(iters) <= 30
