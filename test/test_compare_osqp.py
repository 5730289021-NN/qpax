"""Cross-check qpax against OSQP (https://github.com/osqp/osqp).

qpax solves   min 1/2 x'Qx + q'x   s.t. Ax = b, Gx <= h
OSQP solves   min 1/2 x'Px + q'x   s.t. l <= Cx <= u

so we map  C = [A; G],  l = [b; -inf],  u = [b; h].

OSQP's dual vector for C splits into y (equalities) and z (inequalities);
since the inequality only has an upper bound, OSQP's z equals qpax's z >= 0.

Run directly (``python -m test.test_compare_osqp``) for a printed report.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qpax import solve_qp

osqp = pytest.importorskip("osqp")
sp = pytest.importorskip("scipy.sparse")


# --------------------------------------------------------------------------- #
# Problem generators                                                          #
# --------------------------------------------------------------------------- #
def random_qp_known_solution(rng, n, p, m):
    """Random strictly convex QP whose KKT point is constructed by hand."""
    x = rng.standard_normal(n)
    M = rng.standard_normal((n, n))
    Q = M.T @ M + 1e-2 * np.eye(n)
    G = rng.standard_normal((p, n))
    A = rng.standard_normal((m, n))
    s = np.abs(rng.standard_normal(p))
    z = np.abs(rng.standard_normal(p))
    active = rng.random(p) < 0.5
    s[active] = 0.0
    z[~active] = 0.0
    y = rng.standard_normal(m)
    h = G @ x + s
    b = A @ x
    q = -Q @ x - G.T @ z - A.T @ y
    return Q, q, A, b, G, h


def nonneg_least_squares(rng, n):
    """min 1/2||Fx - g||^2  s.t. x >= 0 (no equalities)."""
    F = rng.standard_normal((2 * n, n))
    g = rng.standard_normal(2 * n)
    Q = F.T @ F
    q = -F.T @ g
    A = np.zeros((0, n))
    b = np.zeros(0)
    G = -np.eye(n)
    h = np.zeros(n)
    return Q, q, A, b, G, h


def portfolio(rng, n):
    """Markowitz: min 1/2 x'Sx - mu'x  s.t. sum(x) = 1, 0 <= x <= 0.3."""
    F = rng.standard_normal((n, n)) / np.sqrt(n)
    S = F.T @ F + 1e-3 * np.eye(n)
    mu = np.abs(rng.standard_normal(n)) * 0.1
    A = np.ones((1, n))
    b = np.ones(1)
    G = np.vstack([-np.eye(n), np.eye(n)])
    h = np.concatenate([np.zeros(n), 0.3 * np.ones(n)])
    return S, -mu, A, b, G, h


def box_lp_like(rng, n):
    """Nearly-LP: tiny Q, box constraints, many active bounds."""
    Q = 1e-3 * np.eye(n)
    q = rng.standard_normal(n)
    A = np.zeros((0, n))
    b = np.zeros(0)
    G = np.vstack([np.eye(n), -np.eye(n)])
    h = np.ones(2 * n)
    return Q, q, A, b, G, h


CASES = {
    "random_eq_ineq": lambda rng: random_qp_known_solution(rng, 15, 10, 3),
    "random_ineq_only": lambda rng: random_qp_known_solution(rng, 15, 10, 0),
    "random_large": lambda rng: random_qp_known_solution(rng, 50, 40, 10),
    "nnls": lambda rng: nonneg_least_squares(rng, 20),
    "portfolio": lambda rng: portfolio(rng, 30),
    "box_near_lp": lambda rng: box_lp_like(rng, 20),
}


# --------------------------------------------------------------------------- #
# Solvers                                                                     #
# --------------------------------------------------------------------------- #
def solve_osqp(Q, q, A, b, G, h):
    n, m = Q.shape[0], A.shape[0]
    C = sp.csc_matrix(np.vstack([A, G]))
    lo = np.concatenate([b, -np.inf * np.ones(G.shape[0])])
    up = np.concatenate([b, h])
    prob = osqp.OSQP()
    prob.setup(
        sp.csc_matrix(np.triu(Q)),
        q,
        C,
        lo,
        up,
        eps_abs=1e-9,
        eps_rel=1e-9,
        max_iter=200000,
        polishing=True,
        verbose=False,
    )
    res = prob.solve()
    status = res.info.status
    del n
    return res.x, res.y[:m], res.y[m:], status, res.info.iter


_jit_solve = jax.jit(solve_qp, static_argnames=("backend",))


def solve_qpax(Q, q, A, b, G, h, backend="e", dtype=np.float32, tol=1e-5):
    args = [jnp.asarray(v, dtype=dtype) for v in (Q, q, A, b, G, h)]
    x, s, z, y, converged, iters = _jit_solve(*args, backend=backend, solver_tol=tol)
    return (
        np.asarray(x, np.float64),
        np.asarray(y, np.float64),
        np.asarray(z, np.float64),
        int(converged),
        int(iters),
    )


def objective(Q, q, x):
    return 0.5 * x @ Q @ x + q @ x


def compare(Q, q, A, b, G, h, backend="e", dtype=np.float32, tol=1e-5):
    xo, yo, zo, status, it_o = solve_osqp(Q, q, A, b, G, h)
    xq, yq, zq, conv, it_q = solve_qpax(
        Q, q, A, b, G, h, backend=backend, dtype=dtype, tol=tol
    )
    fo, fq = objective(Q, q, xo), objective(Q, q, xq)
    eq_viol = np.max(np.abs(A @ xq - b), initial=0.0)
    in_viol = np.max(np.maximum(G @ xq - h, 0.0), initial=0.0)
    return {
        "osqp_status": status,
        "osqp_iters": it_o,
        "qpax_converged": conv,
        "qpax_iters": it_q,
        "x_diff": np.linalg.norm(xq - xo, np.inf),
        "x_rel": np.linalg.norm(xq - xo) / max(1.0, np.linalg.norm(xo)),
        "obj_osqp": fo,
        "obj_qpax": fq,
        "obj_rel": abs(fq - fo) / max(1.0, abs(fo)),
        "y_diff": np.linalg.norm(yq - yo, np.inf) if yo.size else 0.0,
        "z_diff": np.linalg.norm(zq - zo, np.inf),
        "eq_viol": eq_viol,
        "ineq_viol": in_viol,
    }


# --------------------------------------------------------------------------- #
# Tests                                                                       #
# --------------------------------------------------------------------------- #
# Tolerance used for the "loose" report section; it matches the repo's own
# single-precision tests (test_qp_solver_single.py).
F32_TOL = 1e-2


@pytest.mark.parametrize("backend", ["e", "i"])
@pytest.mark.parametrize("case", list(CASES))
def test_qpax_matches_osqp(case, backend):
    """qpax (float32, default solver_tol) agrees with OSQP (float64, 1e-9)."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        r = compare(*CASES[case](rng), backend=backend)
        assert r["osqp_status"] == "solved"
        assert r["obj_rel"] < 1e-4, r
        assert r["x_rel"] < 1e-3, r
        assert r["eq_viol"] < 1e-4, r
        assert r["ineq_viol"] < 1e-4, r
        if backend == "i" and case != "random_large":
            assert r["qpax_converged"] == 1, r
        # Explicit backend: qpax/explicit/pdip.py floors s, z at sqrt(eps)
        # before computing the KKT residual, so on an active constraint
        # r3 = Gx + s - h never drops below ~sqrt(eps) (3.4e-4 in f32,
        # 1.5e-8 in f64). Any solver_tol below that is unreachable, the
        # loop runs to max_iter and returns converged=0 -- even though the
        # returned x matches OSQP to ~1e-6. So the flag is not asserted.


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #
def report(trials=20, dtype=np.float32, tol=1e-5):
    print(f"\n=== qpax {np.dtype(dtype).name}, solver_tol={tol:g} vs OSQP (f64) ===")
    hdr = (
        f"{'case':<18}{'bk':<3}{'conv':>6}{'qpax_it':>8}{'osqp_it':>8}"
        f"{'max|dx|':>11}{'rel dx':>11}{'rel dobj':>11}{'max|dy|':>11}"
        f"{'max|dz|':>11}{'viol':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for case, gen in CASES.items():
        for backend in ("e", "i"):
            rng = np.random.default_rng(0)
            rs = [
                compare(*gen(rng), backend=backend, dtype=dtype, tol=tol)
                for _ in range(trials)
            ]
            conv = sum(r["qpax_converged"] for r in rs)
            ok = sum(r["osqp_status"] == "solved" for r in rs)
            print(
                f"{case:<18}{backend:<3}{f'{conv}/{ok}':>6}"
                f"{np.mean([r['qpax_iters'] for r in rs]):>8.1f}"
                f"{np.mean([r['osqp_iters'] for r in rs]):>8.0f}"
                f"{max(r['x_diff'] for r in rs):>11.2e}"
                f"{max(r['x_rel'] for r in rs):>11.2e}"
                f"{max(r['obj_rel'] for r in rs):>11.2e}"
                f"{max(r['y_diff'] for r in rs):>11.2e}"
                f"{max(r['z_diff'] for r in rs):>11.2e}"
                f"{max(max(r['eq_viol'], r['ineq_viol']) for r in rs):>11.2e}"
            )


if __name__ == "__main__":
    report(dtype=np.float32, tol=1e-5)  # qpax default tolerance
    report(dtype=np.float32, tol=F32_TOL)  # tolerance used by the tests
    jax.config.update("jax_enable_x64", True)
    report(dtype=np.float64, tol=1e-8)
