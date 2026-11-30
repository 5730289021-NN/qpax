"""Save the qpax benchmark problems so OSQP and eigen-qld solve exactly the same QPs.

Writes, for each NEQ:
  problems_neq<N>.bin    the float64 problem bank (format below)
  qpax_e64_x_neq<N>.npy  qpax e64 `solve_qp` solutions, used to check accuracy

Binary format (little-endian):
  int32   B, NX, NEQ, NCON
  float64 Q[B,NX,NX], q[B,NX], A[B,NEQ,NX], b[B,NEQ], G[B,NCON,NX], h[B,NCON]

    JAX_PLATFORMS=cpu python benchmarks/baselines/dump_problems.py
"""

import argparse
import sys
from pathlib import Path

import jax
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH_DIR))
import benchmark_batch_forward_backward as fb  # noqa: E402

KEYS = ("Q", "q", "A", "b", "G", "h")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--neq", type=int, nargs="+", default=[0, 8, 16])
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument(
        "--out-dir", type=Path, default=BENCH_DIR / "data" / "baselines"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dtype = fb._dtype(True)  # float64; also enables jax_enable_x64
    solve = jax.jit(
        jax.vmap(
            lambda *a: fb.BACKENDS["e"][0](
                *a, solver_tol=fb.SOLVER_TOL, max_iter=fb.MAX_ITER
            )
        )
    )

    for neq in args.neq:
        fb.NEQ = neq
        bank = fb._make_problem_bank(args.batch, dtype)
        with open(args.out_dir / f"problems_neq{neq}.bin", "wb") as f:
            np.array([args.batch, fb.NX, neq, fb.NCON], dtype=np.int32).tofile(f)
            for k in KEYS:
                np.ascontiguousarray(bank[k], dtype=np.float64).tofile(f)

        x, *_, converged, _ = solve(*(bank[k] for k in KEYS))
        np.save(args.out_dir / f"qpax_e64_x_neq{neq}.npy", np.asarray(x))
        print(
            f"neq={neq}: wrote {args.batch} problems; qpax e64 converged on "
            f"{100 * np.mean(np.asarray(converged)):.1f}%"
        )


if __name__ == "__main__":
    main()
