// Speed of the 3D fluid in million lattice-node updates per second (MLUPS).
//
//   cmake --build build --target bench_fluid3d
//   OMP_NUM_THREADS=4 ./build/tools/bench/bench_fluid3d [N=96] [steps=30] [fused=1] [device=0]
//
// A cube of N^3 nodes, walls in y, periodic x and z, a body force; for
// D3Q19 BGK, TRT and MRT and D3Q27 TRT it times whole steps, the collision
// with streaming, and the macroscopic update. fused=0 runs collision and
// streaming as two passes (the stage 1 to 5 kernel), fused=1 as one
// vectorised pass; both give the same populations (tests/v30/test_fused.cpp).
// device=1 runs the step on Kokkos' default space (the GPU in a GPU build),
// device=2 on Kokkos' host space (builds with SOFTFLOW_ENABLE_KOKKOS).
// docs/3d/performance.md has the numbers and how to read them.
#include "nd/fluid.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace softflow;
using namespace softflow::nd;

namespace {

template <class L>
void bench(const char* name, Index N, LBCollision c, int steps, bool fused, int device) {
    LBFluidParams p;
    p.nx = p.ny = p.nz = N;
    p.tau = 0.8;
    p.collision = c;
    p.faces[2] = p.faces[3] = LBFace::WALL;
    p.body_force = {1e-6, 0.0, 0.0};
    LBFluid<L> f(p);
    f.initialize();
    f.setFusedStreaming(fused);
    f.setDevice(static_cast<LBDeviceSpace>(device));
    f.step();
    f.step();
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
    auto t0 = clk::now();
    for (int s = 0; s < steps; ++s) f.step();
    const double ts = secs(t0);
    t0 = clk::now();
    for (int s = 0; s < steps; ++s) f.collideAndStream();
    const double tc = secs(t0);
    t0 = clk::now();
    for (int s = 0; s < steps; ++s) f.updateMacroscopic();
    const double tm = secs(t0);
    const double nn = static_cast<double>(N) * N * N * steps / 1e6;
    const char* cn = c == LBCollision::BGK ? "BGK" : c == LBCollision::TRT ? "TRT" : "MRT";
    std::printf("%s %s: step %6.1f MLUPS   collision+streaming %6.1f   macroscopic %6.1f\n", name, cn, nn / ts, nn / tc,
                nn / tm);
}

}  // namespace

int main(int argc, char** argv) {
    const Index N = argc > 1 ? std::atol(argv[1]) : 96;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 30;
    const bool fused = argc > 3 ? std::atoi(argv[3]) != 0 : true;
    const int device = argc > 4 ? std::atoi(argv[4]) : 0;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("N = %ld, %d steps, %d threads, %s, fast-math %s\n", static_cast<long>(N), steps, threads,
                device ? "Kokkos" : fused ? "one pass" : "two passes", builtWithFastMath() ? "on" : "off");
    if (device) std::printf("Kokkos space: %s\n", kokkosSpaceName(device).c_str());
    bench<D3Q19Lattice>("D3Q19", N, LBCollision::BGK, steps, fused, device);
    bench<D3Q19Lattice>("D3Q19", N, LBCollision::TRT, steps, fused, device);
    bench<D3Q19Lattice>("D3Q19", N, LBCollision::MRT, steps, fused, device);
    bench<D3Q27Lattice>("D3Q27", N, LBCollision::TRT, steps, fused, device);
    kokkosFinalize();
    return 0;
}
