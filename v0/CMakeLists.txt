cmake_minimum_required(VERSION 3.24)
project(ppl_v0 VERSION 1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# The lab GTX 1660 SUPER has compute capability 7.5.
set(PPL_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures for all project targets")
set(CMAKE_CUDA_ARCHITECTURES "${PPL_CUDA_ARCHITECTURES}")
set(PPL_KERNEL_SOURCES "" CACHE STRING "Semicolon-separated adapter/registry and kernel sources")
find_package(CUDAToolkit REQUIRED)
include(CTest)

string(TOUPPER "${CMAKE_BUILD_TYPE}" _build_type)
set(PPL_CUDA_OPTIONS -lineinfo)
if(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo)$")
  list(APPEND PPL_CUDA_OPTIONS -O3)
endif()
string(JOIN " " PPL_CUDA_OPTIONS_TEXT ${PPL_CUDA_OPTIONS})
set(PPL_RECORDED_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_build_type}}")
set(PPL_RECORDED_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${_build_type}} ${PPL_CUDA_OPTIONS_TEXT}")
configure_file(include/ppl/build_config.hpp.in generated/ppl/build_config.hpp @ONLY)

add_library(ppl_core src/core.cpp)
target_include_directories(ppl_core PUBLIC include "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_options(ppl_core PRIVATE -Wall -Wextra -Wpedantic)

add_library(ppl_gpu src/gpu.cu)
target_link_libraries(ppl_gpu PUBLIC ppl_core CUDA::cudart)
target_compile_options(ppl_gpu PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${PPL_CUDA_OPTIONS}>")

function(add_ppl_runner target)
  add_executable(${target} src/main.cpp ${ARGN})
  target_link_libraries(${target} PRIVATE ppl_gpu)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
    "$<$<COMPILE_LANGUAGE:CUDA>:${PPL_CUDA_OPTIONS}>")
endfunction()

if(PPL_KERNEL_SOURCES)
  add_ppl_runner(ppl_bench ${PPL_KERNEL_SOURCES})
else()
  add_ppl_runner(ppl_bench src/registry.cpp)
endif()

if(BUILD_TESTING)
  add_executable(ppl_core_tests tests/core_tests.cpp)
  target_link_libraries(ppl_core_tests PRIVATE ppl_core)
  add_test(NAME core_contract COMMAND ppl_core_tests)
  # Test fixtures are deliberately isolated from the production runner.
  add_ppl_runner(ppl_fixture_runner tests/fixture_adapter.cu)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME gpu_harness_contract
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration.py
      $<TARGET_FILE:ppl_fixture_runner> $<TARGET_FILE:ppl_bench>
      ${CMAKE_CURRENT_BINARY_DIR}/test-results)
  set_tests_properties(gpu_harness_contract PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
