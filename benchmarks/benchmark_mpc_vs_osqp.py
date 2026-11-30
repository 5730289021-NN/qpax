"""Closed-loop MPC timing: qpax vs OSQP's update + warm-started solve.

Robot-style use: the QP structure is fixed, and each control step only the
measured state x0 changes, which moves the equality RHS (the initial-state
constraint). OSQP is set up once and then, per step, gets ``update(l, u)`` and
a solve warm-started from the previous step (its recommended MPC workflow).
qpax has no warm start and solves each step from scratch (jit-compiled).

Plant: 2D point mass (double integrator), state [px, py, vx, vy], input
[ax, ay], driven from a random start to the origin with box limits on inputs
and velocities. Sparse MPC formulation, variables z = [x_0..x_N, u_0..u_{N-1}].

Run:  python -m benchmarks.benchmark_mpc_vs_osqp
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import osqp
import scipy.sparse as sp

from qpax import solve_qp

DT = 0.1
U_MAX = 2.0
V_MAX = 1.5
STEPS = 100
HORIZONS = (10, 20, 40)

Ad = np.block([[np.eye(2), DT * np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
Bd = np.vstack([0.5 * DT**2 * np.eye(2), DT * np.eye(2)])
NX, NU = 4, 2
Qx = np.diag([10.0, 10.0, 1.0, 1.0])
Ru = 0.1 * np.eye(NU)


def build_mpc(N):
    """Return dense (Q, q, A, b(x0), G, h) for the sparse MPC formulation."""
    nz = (N + 1) * NX + N * NU
    Q = sp.block_diag([sp.kron(sp.eye(N + 1), Qx), sp.kron(sp.eye(N), Ru)]).toarray()
    q = np.zeros(nz)
    # Dynamics: x_{k+1} = Ad x_k + Bd u_k, x_0 = x0.
    Ax = sp.kron(sp.eye(N + 1), -sp.eye(NX)) + sp.kron(sp.eye(N + 1, k=-1), Ad)
    Bu = sp.kron(sp.vstack([sp.csc_matrix((1, N)), sp.eye(N)]), Bd)
    A = sp.hstack([Ax, Bu]).toarray()

    def b_of(x0):
        b = np.zeros((N + 1) * NX)
        b[:NX] = -x0
        return b

    # Box limits on velocities (x_1..x_N) and inputs, as G z <= h.
    sel = np.zeros((N * 2, nz))
    for k in range(N):
        sel[2 * k : 2 * k + 2, (k + 1) * NX + 2 : (k + 1) * NX + 4] = np.eye(2)
    Gu = np.hstack([np.zeros((N * NU, (N + 1) * NX)), np.eye(N * NU)])
    G = np.vstack([sel, -sel, Gu, -Gu])
    h = np.concatenate([V_MAX * np.ones(4 * N), U_MAX * np.ones(2 * N * NU)])
    return Q, q, A, b_of, G, h


def u0_of(z, N):
    return z[(N + 1) * NX : (N + 1) * NX + NU]


def run(N):
    Q, q, A, b_of, G, h = build_mpc(N)
    rng = np.random.default_rng(0)
    x_start = np.concatenate([rng.uniform(-3, 3, 2), rng.uniform(-1, 1, 2)])
    p = G.shape[0]
    C = sp.csc_matrix(np.vstack([A, G]))
    results = {}

    # ---- OSQP: setup once, update(l, u) + warm-started solve per step ----
    for label, warm in (
        ("osqp update+solve, warm", True),
        ("osqp update+solve, cold", False),
    ):
        b0 = b_of(x_start)
        prob = osqp.OSQP()
        prob.setup(
            sp.csc_matrix(np.triu(Q)), q, C,
            np.concatenate([b0, -np.inf * np.ones(p)]), np.concatenate([b0, h]),
            eps_abs=1e-4, eps_rel=1e-4, warm_starting=warm, verbose=False,
        )  # fmt: skip
        x, ts, its, us = x_start.copy(), [], [], []
        for _ in range(STEPS):
            b = b_of(x)
            t0 = time.perf_counter()
            prob.update(
                l=np.concatenate([b, -np.inf * np.ones(p)]), u=np.concatenate([b, h])
            )
            res = prob.solve()
            ts.append(time.perf_counter() - t0)
            its.append(res.info.iter)
            u = u0_of(res.x, N)
            us.append(u)
            x = Ad @ x + Bd @ u
        results[label] = (ts, its, np.array(us), x)

    # ---- qpax: jit-compiled, cold start every step ----
    jQ, jq, jA, jG, jh = (jnp.asarray(v, jnp.float32) for v in (Q, q, A, G, h))
    for bk in ("e", "i"):
        fn = jax.jit(lambda b, bk=bk: solve_qp(jQ, jq, jA, b, jG, jh, backend=bk))
        jax.block_until_ready(fn(jnp.asarray(b_of(x_start), jnp.float32)))
        x, ts, its, us = x_start.copy(), [], [], []
        for _ in range(STEPS):
            jb = jnp.asarray(b_of(x), jnp.float32)
            t0 = time.perf_counter()
            out = jax.block_until_ready(fn(jb))
            ts.append(time.perf_counter() - t0)
            its.append(int(out[5]))
            u = np.asarray(u0_of(out[0], N), np.float64)
            us.append(u)
            x = Ad @ x + Bd @ u
        results[f"qpax {bk} f32"] = (ts, its, np.array(us), x)
    return Q.shape[0], A.shape[0], p, results


if __name__ == "__main__":
    print(f"JAX device: {jax.devices()[0]}  |  osqp {osqp.__version__}")
    print(f"closed loop, {STEPS} steps; times per control step\n")
    for N in HORIZONS:
        n, m, p, res = run(N)
        ref_u = res["osqp update+solve, warm"][2]
        print(f"=== horizon N={N}: n={n} vars, m={m} eq, p={p} ineq ===")
        print(
            f"{'solver':<28}{'median us':>11}{'p95 us':>10}{'max us':>10}"
            f"{'mean it':>9}{'max|du| vs osqp':>17}{'|x_final|':>11}"
        )
        for label, (ts, its, us, xf) in res.items():
            ts = np.array(ts) * 1e6
            du = np.abs(us - ref_u).max()
            print(
                f"{label:<28}{np.median(ts):>11.1f}{np.percentile(ts, 95):>10.1f}"
                f"{ts.max():>10.1f}{np.mean(its):>9.1f}{du:>17.1e}"
                f"{np.linalg.norm(xf):>11.1e}"
            )
        print()
