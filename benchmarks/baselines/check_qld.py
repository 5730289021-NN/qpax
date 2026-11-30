"""Compare eigen-qld solutions (written by bench_qld) with qpax e64 solutions.

python benchmarks/baselines/check_qld.py --neq 8
"""

import argparse
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--neq", type=int, default=0)
    parser.add_argument("--dir", type=Path, default=BENCH_DIR / "data" / "baselines")
    args = parser.parse_args()

    ref = np.load(args.dir / f"qpax_e64_x_neq{args.neq}.npy")
    x = np.fromfile(args.dir / f"qld_x_neq{args.neq}.bin").reshape(ref.shape)
    per_problem = np.max(np.abs(x - ref), axis=1)
    print(
        f"qld neq={args.neq} |x - x_qpax| per problem: "
        f"median {np.median(per_problem):.1e}, max {per_problem.max():.1e}"
    )


if __name__ == "__main__":
    main()
