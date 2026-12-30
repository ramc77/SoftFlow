#pragma once
// SoftFlow 3.0: the simulation dimension and the compute backend.
// "gpu" is in the list when the Kokkos backend was built for CUDA or HIP
// (SOFTFLOW_ENABLE_KOKKOS, stage 5); MPI comes with stage 6.
#include <string>
#include <vector>

#include "fluid.h"

namespace softflow::nd {

enum class Dimension : int { Two = 2, Three = 3 };

/// Backends compiled into this build, in the order they are preferred.
inline std::vector<std::string> compiledBackends() {
    std::vector<std::string> b;
#ifdef _OPENMP
    b.push_back("openmp");
#endif
    b.push_back("serial");
    if (kokkosEnabled()) b.push_back("kokkos");   // the GPU kernels on the CPU cores
    if (kokkosHasGPU()) b.push_back("gpu");
    return b;
}

/// Dimensions this build can run.
inline std::vector<int> supportedDimensions() { return {2, 3}; }

}  // namespace softflow::nd
