# CMake generated Testfile for 
# Source directory: /home/ppl_project/v0
# Build directory: /home/ppl_project/v1/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[core_contract]=] "/home/ppl_project/v1/build/ppl_core_tests")
set_tests_properties([=[core_contract]=] PROPERTIES  _BACKTRACE_TRIPLES "/home/ppl_project/v0/CMakeLists.txt;53;add_test;/home/ppl_project/v0/CMakeLists.txt;0;")
add_test([=[gpu_harness_contract]=] "/usr/bin/python3" "/home/ppl_project/v0/tests/integration.py" "/home/ppl_project/v1/build/ppl_fixture_runner" "/home/ppl_project/v1/build/ppl_bench" "/home/ppl_project/v1/build/test-results")
set_tests_properties([=[gpu_harness_contract]=] PROPERTIES  SKIP_RETURN_CODE "77" TIMEOUT "180" _BACKTRACE_TRIPLES "/home/ppl_project/v0/CMakeLists.txt;57;add_test;/home/ppl_project/v0/CMakeLists.txt;0;")
