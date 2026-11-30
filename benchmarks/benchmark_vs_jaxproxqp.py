"""Compare qpax against jaxproxqp (https://github.com/oswinso/jaxproxqp).

Both are JAX, jit/vmap-able QP solvers; qpax is a primal-dual interior point
method, jaxproxqp is a JAX port of ProxQP (proximal augmented Lagrangian).
Everything runs in float32 on the active JAX device. Accuracy is measured
against OSQP at eps=1e-9.

Sections:
  1. accuracy + single-solve latency on six QP families (20 instances each)
  2. batch scaling with jit(vmap(...))
  3. closed-loop MPC (per-step latency spread, i.e. real-time jitter)

jaxproxqp has no one-sided form, so Gx <= h is passed as -1e9 <= Gx <= h with
box bounds of +-1e9 (its own default for a missing lower bound).

Run:  python -m benchmarks.benchmark_vs_jaxproxqp     (needs jaxproxqp, osqp)
"""

from __future__ import annotations

import time

import attrs
import jax
import jax.numpy as jnp
import numpy as np
from jaxproxqp.jaxproxqp import JaxProxQP
from jaxproxqp.qp_problems import QPModel
from jaxproxqp.settings import Settings

from benchmarks.benchmark_mpc_vs_osqp import Ad, Bd, build_mpc, u0_of
from qpax import solve_qp
from test.test_compare_osqp import CASES, objective, solve_osqp

F32 = jnp.float32
BIG = 1e9
PQP_DEFAULT = Settings.default_float32()
PQP_TIGHT = attrs.evolve(
    PQP_DEFAULT,
    eps_abs=1e-5,
    eps_in_min=1e-5,
    pri_res_thresh_abs=1e-5,
    dua_res_thresh_abs=1e-5,
    max_iter=50,
)


def _pqp(Q, q, A, b, G, h, settings):
    n = Q.shape[0]
    has_eq = A.shape[0] > 0
    qp = QPModel.create(
        H=Q,
        g=q,
        C=G,
        u=h,
        l=jnp.full(h.shape, -BIG, Q.dtype),
        l_box=jnp.full(n, -BIG, Q.dtype),
        u_box=jnp.full(n, BIG, Q.dtype),
        A=A if has_eq else None,
        b=b if has_eq else None,
    )
    sol = JaxProxQP(qp, settings).solve()
    return sol.x, sol.info.iter_inner


def _qpax(Q, q, A, b, G, h, backend, max_iter):
    out = solve_qp(Q, q, A, b, G, h, backend=backend, max_iter=max_iter)
    return out[0], out[5]


SOLVERS = {
    "qpax e": lambda *a: _qpax(*a, "e", 30),
    "qpax e max_iter=12": lambda *a: _qpax(*a, "e", 12),
    "qpax i": lambda *a: _qpax(*a, "i", 30),
    "jaxproxqp default": lambda *a: _pqp(*a, PQP_DEFAULT),
    "jaxproxqp tight": lambda *a: _pqp(*a, PQP_TIGHT),
}


def best_of(fn, k):
    best = np.inf
    for _ in range(k):
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn())
        best = min(best, time.perf_counter() - t0)
    return best, out


# --------------------------------------------------------------------------- #
def section_accuracy(trials=20, reps=20):
    print("\n=== 1. accuracy and single-solve latency (worst over instances) ===")
    print(
        f"{'case':<18}{'solver':<21}{'median us':>10}{'worst dobj':>12}"
        f"{'worst viol':>12}{'iters':>8}"
    )
    print("-" * 81)
    for case, gen in CASES.items():
        rng = np.random.default_rng(0)
        probs = [gen(rng) for _ in range(trials)]
        refs = [objective(p[0], p[1], solve_osqp(*p)[0]) for p in probs]
        for name, solver in SOLVERS.items():
            fn = jax.jit(solver)
            ts, errs, viols, its = [], [], [], []
            for p, f_ref in zip(probs, refs, strict=True):
                args = [jnp.asarray(v, F32) for v in p]
                jax.block_until_ready(fn(*args))
                t, (x, it) = best_of(lambda fn=fn, a=args: fn(*a), reps)
                Q, q, A, b, G, h = p
                x = np.asarray(x, np.float64)
                ts.append(t)
                errs.append(abs(objective(Q, q, x) - f_ref) / max(1.0, abs(f_ref)))
                viols.append(
                    max(
                        np.max(G @ x - h, initial=0.0),
                        np.max(np.abs(A @ x - b), initial=0.0),
                    )
                )
                its.append(int(it))
            print(
                f"{case:<18}{name:<21}{np.median(ts) * 1e6:>10.0f}"
                f"{max(errs):>12.1e}{max(viols):>12.1e}"
                f"{f'{min(its)}-{max(its)}':>8}"
            )


# --------------------------------------------------------------------------- #
def section_batch(sizes=(1, 64, 512)):
    print("\n=== 2. batch scaling, jit(vmap) — ms per batch (us per problem) ===")
    rng = np.random.default_rng(1)
    Q, q, A, b_of, G, h = build_mpc(20)
    mpc = [
        (Q, q, A, b_of(np.r_[rng.uniform(-3, 3, 2), rng.uniform(-1, 1, 2)]), G, h)
        for _ in range(max(sizes))
    ]
    sets = {
        "random_eq_ineq": [CASES["random_eq_ineq"](rng) for _ in range(max(sizes))],
        "mpc N=20": mpc,
    }
    print(f"{'problem':<16}{'solver':<21}" + "".join(f"{f'B={B}':>20}" for B in sizes))
    for pname, probs in sets.items():
        for name, solver in SOLVERS.items():
            fn = jax.jit(jax.vmap(solver))
            row = f"{pname:<16}{name:<21}"
            for B in sizes:
                stk = [
                    jnp.asarray(np.stack([p[k] for p in probs[:B]]), F32)
                    for k in range(6)
                ]
                jax.block_until_ready(fn(*stk))
                t, _ = best_of(lambda fn=fn, s=stk: fn(*s), 3 if B < 512 else 1)
                row += f"{t * 1e3:>10.1f} ({t / B * 1e6:>6.0f})"
            print(row)


# --------------------------------------------------------------------------- #
def section_mpc(horizons=(10, 20, 40), steps=100, reps=5):
    print("\n=== 3. closed-loop MPC, per-step latency (best of 5 per step) ===")
    for N in horizons:
        Q, q, A, b_of, G, h = build_mpc(N)
        rng = np.random.default_rng(0)
        x0 = np.concatenate([rng.uniform(-3, 3, 2), rng.uniform(-1, 1, 2)])
        jQ, jq, jA, jG, jh = (jnp.asarray(v, F32) for v in (Q, q, A, G, h))
        # Reference inputs: OSQP (eps 1e-9) along each solver's own trajectory.
        print(f"--- N={N} (n={Q.shape[0]}, m={A.shape[0]}, p={G.shape[0]}) ---")
        print(
            f"{'solver':<21}{'median ms':>10}{'p95 ms':>9}{'max ms':>9}"
            f"{'max/med':>9}{'iters':>8}{'max|du|':>10}{'|x_N|':>10}"
        )
        for name, solver in SOLVERS.items():
            data = (jQ, jq, jA, jG, jh)
            fn = jax.jit(lambda b, s=solver, d=data: s(d[0], d[1], d[2], b, d[3], d[4]))
            jax.block_until_ready(fn(jnp.asarray(b_of(x0), F32)))
            x, ts, its, dus = x0.copy(), [], [], []
            for _ in range(steps):
                b = b_of(x)
                jb = jnp.asarray(b, F32)
                t, (z, it) = best_of(lambda fn=fn, jb=jb: fn(jb), reps)
                u = np.asarray(u0_of(z, N), np.float64)
                u_ref = u0_of(solve_osqp(Q, q, A, b, G, h)[0], N)
                ts.append(t * 1e3)
                its.append(int(it))
                dus.append(np.abs(u - u_ref).max())
                x = Ad @ x + Bd @ u
            ts = np.array(ts)
            print(
                f"{name:<21}{np.median(ts):>10.2f}{np.percentile(ts, 95):>9.2f}"
                f"{ts.max():>9.2f}{ts.max() / np.median(ts):>9.2f}"
                f"{f'{min(its)}-{max(its)}':>8}{max(dus):>10.1e}"
                f"{np.linalg.norm(x):>10.1e}"
            )


if __name__ == "__main__":
    print(f"JAX device: {jax.devices()[0]}")
    section_accuracy()
    section_batch()
    section_mpc()
