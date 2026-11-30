cmake_minimum_required(VERSION 3.16)
project(qpax_baselines CXX)

# Needs eigen-qld installed (https://github.com/jrl-umi3218/eigen-qld).
# Point CMAKE_PREFIX_PATH at its install prefix if it is not system-wide.
find_package(eigen-qld REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(bench_qld bench_qld.cpp)
target_compile_features(bench_qld PRIVATE cxx_std_17)
target_link_libraries(bench_qld PRIVATE eigen-qld::eigen-qld)
