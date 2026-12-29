find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    include(FetchContent)
    FetchContent_Declare(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.12.0
    )
    FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(softflow_core bindings.cpp bindings_fluid3d.cpp)
target_link_libraries(softflow_core PRIVATE softflow)

# Wheel and editable installs (pip install ., pip install -e .; scikit-build-core
# sets SKBUILD): put the extension at the wheel root, next to the pysoftflow
# package, so that `import softflow_core` works from site-packages with no
# PYTHONPATH. A plain `cmake --install` leaves it alone.
if(SKBUILD)
    install(TARGETS softflow_core
            LIBRARY DESTINATION .
            RUNTIME DESTINATION .)
endif()
