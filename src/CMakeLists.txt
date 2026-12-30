set(SOFTFLOW_SOURCES
    core/parameters.cpp
    core/insertion/region.cpp
    core/insertion/size_distribution.cpp
    core/insertion/inserter.cpp
    core/insertion/lattice_inserter.cpp
    core/insertion/rsa_inserter.cpp
    core/insertion/dynamic_inserter.cpp
    core/insertion/image_mask_region.cpp
    membrane/capsule.cpp
    membrane/capsule_system.cpp
    membrane/repulsion.cpp
    membrane/lubrication.cpp
    membrane/adhesion.cpp
    lbm/lattice_field.cpp
    lbm/bgk_collision.cpp
    lbm/mrt_collision.cpp
    lbm/regularized_bgk.cpp
    lbm/zou_he_boundary.cpp
    lbm/bounce_back.cpp
    lbm/moving_wall.cpp
    lbm/interpolated_bounce_back.cpp
    lbm/advection_diffusion.cpp
    lbm/free_surface.cpp
    lbm/lbm_solver.cpp
    lbm/hele_shaw.cpp
    lbm/quasi2d_columns.cpp
    lbm/shan_chen.cpp
    coupling/immersed_boundary.cpp
    coupling/viscosity_field.cpp
    geometry/channel_builder.cpp
    geometry/polygon_obstacle.cpp
    analysis/segregation_metrics.cpp
    analysis/clog_monitor.cpp
    ml/simple_nn.cpp
    ml/training_data.cpp
    io/vtk_writer.cpp
    io/csv_writer.cpp
    io/fluid_probe_writer.cpp
    io/global_stats_writer.cpp
    io/checkpoint.cpp
    engine/simulation.cpp
    nd/fluid.cpp
    nd/spheres.cpp
    nd/membrane3d.cpp
    nd/contact3d.cpp
    nd/adhesion3d.cpp
    nd/scalar3d.cpp
)

add_library(softflow STATIC ${SOFTFLOW_SOURCES})
target_include_directories(softflow
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        # Generated build_info.h lives under build/generated/softflow/.
        # The engine includes it as <softflow/build_info.h>.
        ${CMAKE_BINARY_DIR}/generated)

if(USE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(softflow PUBLIC OpenMP::OpenMP_CXX)
endif()

# Kokkos backend: one file of kernels, compiled the Kokkos way (nvcc or hipcc
# for a GPU build); the rest of the library is unchanged.
if(SOFTFLOW_ENABLE_KOKKOS)
    target_sources(softflow PRIVATE nd/fluid_device.cpp)
    target_link_libraries(softflow PUBLIC Kokkos::kokkos)
    target_compile_definitions(softflow PUBLIC SOFTFLOW_HAVE_KOKKOS=1)
    # A GPU build compiles the kernels with the GPU compiler: as a CUDA or HIP
    # source when Kokkos uses CMake's language support, through Kokkos'
    # launcher with an installed Kokkos, or with CMAKE_CXX_COMPILER set to
    # Kokkos' nvcc_wrapper (docs/3d/backends.md).
    if(Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE AND Kokkos_ENABLE_CUDA)
        set_source_files_properties(nd/fluid_device.cpp PROPERTIES LANGUAGE CUDA)
    elseif(Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE AND Kokkos_ENABLE_HIP)
        set_source_files_properties(nd/fluid_device.cpp PROPERTIES LANGUAGE HIP)
    elseif(Kokkos_FOUND AND COMMAND kokkos_compilation AND (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP))
        kokkos_compilation(SOURCE nd/fluid_device.cpp)
    endif()
endif()

# MPI: the z-slab decomposition of the 3D fluid
if(SOFTFLOW_ENABLE_MPI)
    target_sources(softflow PRIVATE nd/fluid_mpi.cpp)
    target_link_libraries(softflow PUBLIC MPI::MPI_CXX)
    target_compile_definitions(softflow PUBLIC SOFTFLOW_HAVE_MPI=1)
endif()
