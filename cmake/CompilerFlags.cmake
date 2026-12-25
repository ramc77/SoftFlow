# Compiler flags for SoftFlow
# Auto-detects Intel vs Apple Silicon and optimizes accordingly.
#
# Every flag is added via softflow_add_flag(), which both calls
# add_compile_options() AND appends to SOFTFLOW_CXX_FLAGS. The latter is
# read at configure time by build_info.h.in so the run_manifest.json
# carries the exact set of flags used to compile libsoftflow.
#
# Note on -ffast-math: it allows the compiler to assume IEEE behavior
# is irrelevant, which can defeat std::isnan checks in checkStability().
# v1.2 adds -fno-finite-math-only (NaN checks work again) and the option
# -DSOFTFLOW_STRICT_FP=ON, which drops -ffast-math and -march=native.

option(SOFTFLOW_STRICT_FP "Portable IEEE floating point (no fast-math, no -march=native)" OFF)
# -march=native tunes the code for the CPU that compiles it, and the binary
# may then stop with "illegal instruction" on another CPU.  Wheels built by
# pip / scikit-build-core run elsewhere, so they default to the portable
# baseline; a local CMake build keeps the native tuning.
if(SKBUILD)
    set(_softflow_native_default OFF)
else()
    set(_softflow_native_default ON)
endif()
option(SOFTFLOW_NATIVE_ARCH "Tune for this machine's CPU (-march=native)" ${_softflow_native_default})
set(SOFTFLOW_CXX_FLAGS "" CACHE INTERNAL "Resolved compile flags for run_manifest.json")

function(softflow_add_flag)
    add_compile_options(${ARGN})
    foreach(flag IN LISTS ARGN)
        set(SOFTFLOW_CXX_FLAGS "${SOFTFLOW_CXX_FLAGS} ${flag}" CACHE INTERNAL "")
    endforeach()
endfunction()

# Detect Apple Silicon vs Intel
if(APPLE)
    execute_process(COMMAND uname -m OUTPUT_VARIABLE ARCH OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(ARCH STREQUAL "arm64")
        set(SOFTFLOW_APPLE_SILICON TRUE)
        message(STATUS "  Platform: Apple Silicon (${ARCH}) — using NEON SIMD")
    else()
        set(SOFTFLOW_APPLE_SILICON FALSE)
        message(STATUS "  Platform: Intel Mac (${ARCH}) — using AVX2/SSE SIMD")
    endif()
else()
    set(SOFTFLOW_APPLE_SILICON FALSE)
    message(STATUS "  Platform: ${CMAKE_SYSTEM_NAME} (${CMAKE_SYSTEM_PROCESSOR})")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    softflow_add_flag(-Wall -Wextra -Wpedantic)

    if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "")
        softflow_add_flag(-O3 -DNDEBUG)

        # v1.2: -ffast-math implies -ffinite-math-only, under which the
        # compiler deletes every std::isnan / std::isfinite test, so v1.1
        # could never detect a NaN. Keep the fast-math speed-ups but restore
        # IEEE NaN/Inf semantics. SOFTFLOW_STRICT_FP=ON drops fast-math and
        # -march=native altogether (same results on different machines).
        if(SOFTFLOW_STRICT_FP)
            softflow_add_flag(-ffp-contract=off)
        elseif(SOFTFLOW_APPLE_SILICON)
            softflow_add_flag(-mcpu=apple-m1 -ffast-math -fno-finite-math-only)
        elseif(SOFTFLOW_NATIVE_ARCH)
            softflow_add_flag(-march=native -ffast-math -fno-finite-math-only)
        else()
            softflow_add_flag(-ffast-math -fno-finite-math-only)
        endif()
    else()
        softflow_add_flag(-O2)
    endif()

elseif(MSVC)
    softflow_add_flag(/W3 /O2 /fp:fast)
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        softflow_add_flag(/Ox /GL /arch:AVX2)
    endif()
endif()
