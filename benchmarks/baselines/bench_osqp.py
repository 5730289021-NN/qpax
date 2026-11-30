"""Time OSQP on the problems written by dump_problems.py.

Each QP gets its own `setup` + `solve` (every QP has different matrices), one
after another on a single thread. Only setup + solve is timed; building the
sparse matrices happens beforehand.

    python benchmarks/baselines/bench_osqp.py --neq 8

Requires `pip install osqp scipy`.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp

BENCH_DIR = Path(__file__).resolve().parent.parent
BATCH_SIZES = (1, 8, 64, 512, 4096)
SETTINGS = {
    "eps_abs": 1e-5,
    "eps_rel": 1e-5,
    "max_iter": 100_000,
    "polishing": True,
    "verbose": False,
}


def load_problems(path):
    raw = path.read_bytes()
    B, NX, NEQ, NCON = (int(v) for v in np.frombuffer(raw[:16], dtype=np.int32))
    flat = np.frombuffer(raw[16:], dtype=np.float64)
    shapes = [(B, NX, NX), (B, NX), (B, NEQ, NX), (B, NEQ), (B, NCON, NX), (B, NCON)]
    arrays, offset = [], 0
    for shape in shapes:
        n = int(np.prod(shape))
        arrays.append(flat[offset : offset + n].reshape(shape))
        offset += n
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--neq", type=int, default=0)
    parser.add_argument("--dir", type=Path, default=BENCH_DIR / "data" / "baselines")
    args = parser.parse_args()

    Q, q, A, b, G, h = load_problems(args.dir / f"problems_neq{args.neq}.bin")
    ncon = G.shape[1]
    problems = [
        (
            sp.csc_matrix(np.triu(Q[i])),
            q[i].copy(),
            sp.csc_matrix(np.vstack([A[i], G[i]])),
            np.concatenate([b[i], np.full(ncon, -np.inf)]),
            np.concatenate([b[i], h[i]]),
        )
        for i in range(len(q))
    ]

    def run(n):
        xs, solved = [], 0
        for P, qq, C, lo, hi in problems[:n]:
            solver = osqp.OSQP()
            solver.setup(P, qq, C, lo, hi, **SETTINGS)
            result = solver.solve()
            solved += result.info.status_val == 1
            xs.append(result.x)
        return np.array(xs), solved

    out = {
        "solver": f"osqp {osqp.__version__}",
        "neq": args.neq,
        "batches": [],
        "ms": [],
        "solved_frac": [],
    }
    for n in BATCH_SIZES:
        run(n)  # warm-up
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            x, solved = run(n)
            times.append(1e3 * (time.perf_counter() - t0))
        out["batches"].append(n)
        out["ms"].append(float(np.median(times)))
        out["solved_frac"].append(solved / n)
        print(
            f"osqp neq={args.neq} batch={n:5d} ms={np.median(times):9.3f} "
            f"solved={100 * solved / n:5.1f}%",
            flush=True,
        )

    ref = np.load(args.dir / f"qpax_e64_x_neq{args.neq}.npy")
    out["max_abs_diff_vs_qpax"] = float(np.max(np.abs(x - ref)))
    print(f"osqp neq={args.neq} max |x - x_qpax| = {out['max_abs_diff_vs_qpax']:.2e}")

    path = args.dir / f"osqp_neq{args.neq}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
