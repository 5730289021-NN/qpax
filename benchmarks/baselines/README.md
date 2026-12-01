# Reproducing the CPU vs GPU and baseline-solver results

These scripts produce the numbers in section 1 of [TESTS.md](../../TESTS.md) (synthetic QPs: CPU vs GPU and baseline solvers). Run every command from the repository root. Outputs go to `benchmarks/data/baselines/`, which git ignores.

| file | what it does |
|---|---|
| `run_qpax.py` | qpax `solve_qp` timings at batch sizes 1, 8, 64, 512 and 4096, on the device `JAX_PLATFORMS` selects (`--relax` adds `relax_qp` and the backward pass) |
| `dump_problems.py` | saves the exact float64 problems (and qpax `e64` solutions) so the other solvers get identical QPs |
| `bench_osqp.py` | OSQP timings: `setup` + `solve` per QP, one thread |
| `bench_qld.cpp` + `CMakeLists.txt` | eigen-qld timings: `QLD::solve` per QP from C++, one thread |
| `check_qld.py` | compares eigen-qld solutions with qpax |

## 1. qpax on CPU and GPU

```bash
pip install -e ".[cuda13]"   # or ".[cuda12]"; plain "." for CPU only
pip install numpy matplotlib

for neq in 0 8 16; do
  JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
    taskset -c 2 python benchmarks/baselines/run_qpax.py --neq $neq --runs e32s --repeats 11
  JAX_PLATFORMS=cuda python benchmarks/baselines/run_qpax.py --neq $neq --runs e32s
done
```

The CPU run is pinned to one core with XLA single-threaded, like OSQP and eigen-qld; pick a performance core for `taskset`.

`run_qpax.py` times every enabled run in `RUNS` (in `benchmarks/benchmark_batch_forward_backward.py`). The table in TESTS.md is the `e32s` run (float32, `tol_mode="scaled"`, full-precision matmuls); time only that one with `--runs e32s`. The archived `e64`, `i64` and `i32` results are the runs of the same names, timed with `--relax`.

On a machine with several GPUs, pick one with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index>`. The output file is named after the platform (`qpax_cpu_neq8_e32s.json`, `qpax_gpu_neq8_e32s.json`), so rename it before running on a second GPU.

## 2. Shared problems for the baseline solvers

```bash
JAX_PLATFORMS=cpu python benchmarks/baselines/dump_problems.py   # NEQ = 0, 8, 16
```

## 3. OSQP

```bash
pip install osqp scipy
for neq in 0 8 16; do python benchmarks/baselines/bench_osqp.py --neq $neq; done
```

## 4. eigen-qld

Build and install [eigen-qld](https://github.com/jrl-umi3218/eigen-qld) (needs CMake, a C++ compiler, gfortran and Eigen 3). The Python binding is not needed:

```bash
git clone --recursive https://github.com/jrl-umi3218/eigen-qld.git
cmake -S eigen-qld -B eigen-qld/build -DCMAKE_BUILD_TYPE=Release -DPYTHON_BINDING=OFF \
      -DBUILD_TESTING=OFF -DINSTALL_DOCUMENTATION=OFF -DCMAKE_INSTALL_PREFIX=$HOME/.local/eigen-qld
cmake --build eigen-qld/build -j && cmake --install eigen-qld/build
```

Then build and run the benchmark:

```bash
cmake -S benchmarks/baselines -B benchmarks/baselines/build -DCMAKE_PREFIX_PATH=$HOME/.local/eigen-qld
cmake --build benchmarks/baselines/build
for neq in 0 8 16; do
  benchmarks/baselines/build/bench_qld benchmarks/data/baselines/problems_neq$neq.bin \
                                       benchmarks/data/baselines/qld_x_neq$neq.bin
  python benchmarks/baselines/check_qld.py --neq $neq
done
```

The README results used OSQP 1.1.3 and eigen-qld commit `2cd9592`.
