# Benchmarks (not tests): built on request, e.g. --target bench_fluid3d.
add_executable(bench_fluid3d EXCLUDE_FROM_ALL bench_fluid3d.cpp)
target_link_libraries(bench_fluid3d PRIVATE softflow)
target_compile_features(bench_fluid3d PRIVATE cxx_std_20)
