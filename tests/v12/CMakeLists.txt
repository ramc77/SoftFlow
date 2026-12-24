# v1.2 tests: one per fix of the clogging review (see docs/clogging.md).
softflow_add_test(test_v12_adhesion_resolution   test_adhesion_resolution.cpp)
softflow_add_test(test_v12_obstacle_adhesion     test_obstacle_adhesion.cpp)
softflow_add_test(test_v12_static_friction       test_static_friction.cpp)
softflow_add_test(test_v12_reproducibility       test_reproducibility.cpp)
softflow_add_test(test_v12_clog_monitor          test_clog_monitor.cpp)
softflow_add_test(test_v12_ibm_wall_momentum     test_ibm_wall_momentum.cpp)
softflow_add_test(test_v12_mrt_wall_position     test_mrt_wall_position.cpp)
softflow_add_test(test_v12_fail_loudly           test_fail_loudly.cpp)
