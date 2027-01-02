# Tutorial 0: install and check

## 1. Build

```bash
git clone https://github.com/ramc77/SoftFlow.git
cd SoftFlow
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

This compiles the C++ engine (3-6 minutes the first time). Platform notes and
troubleshooting are in [INSTALL.md](../../INSTALL.md).

To build only the C++ engine and the tests with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=ON -DBUILD_TESTS=ON
cmake --build build -j
```

For results that are bit-identical across machines, add
`-DSOFTFLOW_STRICT_FP=ON` (slower: no fast-math, no `-march=native`).

### Optional builds for 3D

```bash
pip install -C cmake.define.SOFTFLOW_ENABLE_KOKKOS=ON .   # "gpu" / "kokkos" backends (docs/3d/backends.md)
pip install -C cmake.define.SOFTFLOW_ENABLE_MPI=ON .      # mpirun (docs/3d/mpi.md)
```

## 2. Check

```bash
ctest --test-dir build --output-on-failure -E "convergence|taylor_dispersion"   # ~2 min
OMP_NUM_THREADS=1 ctest --test-dir build -j4                                  # all, ~10-20 min
pytest tests/python -q
```

All tests should pass. The long ones (capsule shear convergence, Taylor
dispersion) take 10-20 minutes each.

## 3. Where things go

- `PYTHONPATH=build/python` makes `import softflow_core` work without pip.
- Every run writes `<output>/config/run_manifest.json`: version, git hash,
  compiler flags, threads, all parameters, the seed, and the derived
  dimensionless numbers. Keep it with your data.
- `OMP_NUM_THREADS` sets the number of threads. Results do not depend on it
  (v1.2), so use what your machine has; when you run several jobs at once,
  give each one thread.
