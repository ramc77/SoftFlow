find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    include(FetchContent)
    FetchContent_Declare(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.12.0
    )
    FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(softflow_core bindings.cpp)
target_link_libraries(softflow_core PRIVATE softflow)

# pip install / wheel (scikit-build-core): install the compiled module at the
# top of site-packages, next to the pysoftflow package, which imports it as
# `softflow_core`.  Without this rule the wheel held only the Python files
# and `import pysoftflow` failed outside a build directory.
if(SKBUILD)
    install(TARGETS softflow_core LIBRARY DESTINATION .)
endif()
