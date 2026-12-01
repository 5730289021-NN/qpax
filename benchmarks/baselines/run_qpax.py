"""Run qpax's forward/backward benchmark at the README's batch sizes.

By default only `solve_qp` is timed (the time to get a solution, like OSQP
and eigen-qld). Pass --relax to time `solve_qp` + `relax_qp` and the backward
pass, i.e. a differentiable solve.

The device is whatever JAX selects; choose it with JAX_PLATFORMS:

    JAX_PLATFORMS=cpu  python benchmarks/baselines/run_qpax.py --neq 8
    JAX_PLATFORMS=cuda python benchmarks/baselines/run_qpax.py --neq 8

Results go to benchmarks/data/baselines/qpax_<device>_neq<N>.json.
"""

import argparse
import json
import sys
from pathlib import Path

import jax
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH_DIR))
import benchmark_batch_forward_backward as fb  # noqa: E402

BATCH_SIZES = (1, 8, 64, 512, 4096)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--neq", type=int, default=0, help="number of equalities")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="names of the runs in RUNS to time (default: all enabled)",
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed runs per batch size"
    )
    parser.add_argument(
        "--relax",
        action="store_true",
        help="also run relax_qp and time the backward pass",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=BENCH_DIR / "data" / "baselines"
    )
    args = parser.parse_args()

    fb.NEQ = args.neq
    fb.N_WARMUP, fb.N_REPEATS = 1, args.repeats
    fb.RELAX = args.relax
    batches = np.asarray(BATCH_SIZES, dtype=np.int32)
    device = jax.devices()[0]

    out = {
        "device": str(device),
        "neq": fb.NEQ,
        "stages": "solve_qp+relax_qp" if fb.RELAX else "solve_qp",
        "batches": list(BATCH_SIZES),
        "runs": {},
    }
    for cfg in fb.RUNS:
        if args.runs is not None and cfg["name"] not in args.runs:
            continue
        results = fb._benchmark_run(cfg, batches)
        out["runs"][cfg["name"]] = {
            k: [None if x != x else x for x in np.asarray(v).tolist()]
            for k, v in results.items()
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if args.runs is None else "_" + "_".join(args.runs)
    tag += "_relax" if fb.RELAX else ""
    path = args.out_dir / f"qpax_{device.platform}_neq{fb.NEQ}{tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
