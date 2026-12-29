#pragma once
// SoftFlow 3.0 groundwork: the simulation mode and the compute backend.
// Stage 0 only describes them; the 3D mode and the GPU and MPI backends
// arrive in later stages.
#include <string>
#include <vector>

namespace softflow::nd {

enum class Dimension : int { Two = 2, Three = 3 };

/// Backends compiled into this build, in the order they are preferred.
inline std::vector<std::string> compiledBackends() {
    std::vector<std::string> b;
#ifdef _OPENMP
    b.push_back("openmp");
#endif
    b.push_back("serial");
    return b;
}

/// Dimensions this build can run.
inline std::vector<int> supportedDimensions() { return {2}; }

}  // namespace softflow::nd
