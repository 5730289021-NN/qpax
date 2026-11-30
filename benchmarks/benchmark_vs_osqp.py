"""Wall-clock comparison of qpax against OSQP (https://github.com/osqp/osqp).

Two scenarios, on the active JAX device:

* single: one QP per call. qpax is jit-compiled and warmed up; OSQP is
  timed for setup+solve (qpax also receives fresh dense data each call) and
  for solve-only on an already set-up workspace.
* batch: N independent QPs. qpax solves them in one ``jit(vmap(...))`` call;
  OSQP solves them in a Python loop (setup+solve each).

Each row also reports accuracy: worst relative objective error against a
reference OSQP solve at eps=1e-9, so speed is compared at known accuracy.

Run:  python -m benchmarks.benchmark_vs_osqp
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import osqp
import scipy.sparse as sp

from qpax import solve_qp
from test.test_compare_osqp import CASES

QPAX_TOL = 1e-5  # qpax default
OSQP_SETTINGS = {
    "osqp eps=1e-3 (default)": {"eps_abs": 1e-3, "eps_rel": 1e-3},
    "osqp eps=1e-6": {"eps_abs": 1e-6, "eps_rel": 1e-6, "max_iter": 100000},
}
SINGLE_REPS = 200
BATCH_CASES = ("random_eq_ineq", "random_large", "portfolio")
BATCH_SIZES = (1, 10, 100, 1000)


def osqp_setup(Q, q, A, b, G, h, **settings):
    C = sp.csc_matrix(np.vstack([A, G]))
    lo = np.concatenate([b, -np.inf * np.ones(G.shape[0])])
    up = np.concatenate([b, h])
    prob = osqp.OSQP()
    prob.setup(sp.csc_matrix(np.triu(Q)), q, C, lo, up, verbose=False, **settings)
    return prob


def osqp_solve(Q, q, A, b, G, h, **settings):
    return osqp_setup(Q, q, A, b, G, h, **settings).solve().x


def reference_obj(prob):
    x = osqp_solve(*prob, eps_abs=1e-9, eps_rel=1e-9, max_iter=200000)
    Q, q = prob[0], prob[1]
    return 0.5 * x @ Q @ x + q @ x


def obj_err(prob, x, f_ref):
    Q, q = prob[0], prob[1]
    return abs(0.5 * x @ Q @ x + q @ x - f_ref) / max(1.0, abs(f_ref))


def median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


_single = {
    bk: jax.jit(lambda *a, bk=bk: solve_qp(*a, backend=bk, solver_tol=QPAX_TOL))
    for bk in ("e", "i")
}
_batch = {
    bk: jax.jit(
        jax.vmap(lambda *a, bk=bk: solve_qp(*a, backend=bk, solver_tol=QPAX_TOL))
    )
    for bk in ("e", "i")
}


def run_single():
    print(f"\n=== single QP, median of {SINGLE_REPS} calls (us/solve) ===")
    print(f"{'case':<18}{'solver':<34}{'time [us]':>12}{'worst rel dobj':>16}")
    print("-" * 80)
    for case, gen in CASES.items():
        rng = np.random.default_rng(0)
        prob = gen(rng)
        f_ref = reference_obj(prob)
        jargs = [jnp.asarray(v, jnp.float32) for v in prob]
        for bk, fn in _single.items():
            jax.block_until_ready(fn(*jargs))  # compile
            t = median_time(
                lambda fn=fn, a=jargs: jax.block_until_ready(fn(*a)), SINGLE_REPS
            )
            x = np.asarray(fn(*jargs)[0], np.float64)
            label = f"qpax {bk} f32"
            print(
                f"{case:<18}{label:<34}{t * 1e6:>12.1f}{obj_err(prob, x, f_ref):>16.1e}"
            )
        for name, st in OSQP_SETTINGS.items():
            t = median_time(lambda st=st, p=prob: osqp_solve(*p, **st), SINGLE_REPS)
            x = osqp_solve(*prob, **st)
            print(
                f"{case:<18}{name + ' setup+solve':<34}{t * 1e6:>12.1f}"
                f"{obj_err(prob, x, f_ref):>16.1e}"
            )
            ws = osqp_setup(*prob, **st)
            t = median_time(ws.solve, SINGLE_REPS)  # warm-started re-solve
            print(f"{case:<18}{name + ' solve only':<34}{t * 1e6:>12.1f}{'':>16}")


def run_batch():
    print("\n=== batch of N QPs, total wall time (ms) ===")
    osqp_names = list(OSQP_SETTINGS)
    hdr = f"{'case':<16}{'N':>6}{'qpax e':>10}{'qpax i':>10}"
    hdr += "".join(f"{n.split(' (')[0]:>18}" for n in osqp_names)
    hdr += f"{'e conv':>8}{'worst dobj e/i/osqp1e-3':>28}"
    print(hdr)
    print("-" * len(hdr))
    for case in BATCH_CASES:
        gen = CASES[case]
        for N in BATCH_SIZES:
            rng = np.random.default_rng(1)
            probs = [gen(rng) for _ in range(N)]
            refs = [reference_obj(p) for p in probs]
            stacked = [
                jnp.asarray(np.stack([p[k] for p in probs]), jnp.float32)
                for k in range(6)
            ]
            times, errs, conv = {}, {}, None
            for bk, fn in _batch.items():
                jax.block_until_ready(fn(*stacked))  # compile for this N
                reps = 20 if N <= 100 else 5
                times[bk] = median_time(
                    lambda fn=fn, a=stacked: jax.block_until_ready(fn(*a)), reps
                )
                out = fn(*stacked)
                xs = np.asarray(out[0], np.float64)
                errs[bk] = max(
                    obj_err(p, x, f) for p, x, f in zip(probs, xs, refs, strict=True)
                )
                if bk == "e":
                    conv = int(np.sum(out[4]))
            for name, st in OSQP_SETTINGS.items():
                reps = 5 if N <= 100 else 1
                times[name] = median_time(
                    lambda st=st, ps=probs: [osqp_solve(*p, **st) for p in ps], reps
                )
            xs = [osqp_solve(*p, **OSQP_SETTINGS[osqp_names[0]]) for p in probs]
            errs["o"] = max(
                obj_err(p, x, f) for p, x, f in zip(probs, xs, refs, strict=True)
            )
            row = f"{case:<16}{N:>6}{times['e'] * 1e3:>10.2f}{times['i'] * 1e3:>10.2f}"
            row += "".join(f"{times[n] * 1e3:>18.2f}" for n in osqp_names)
            row += f"{f'{conv}/{N}':>8}"
            row += f"{errs['e']:>10.1e}{errs['i']:>9.1e}{errs['o']:>9.1e}"
            print(row)


if __name__ == "__main__":
    print(f"JAX device: {jax.devices()[0]}  |  osqp {osqp.__version__}")
    run_single()
    run_batch()
