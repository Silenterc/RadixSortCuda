cmake_minimum_required(VERSION 3.24)

project(radix_sort_on_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

option(RADIX_BUILD_SEQ "Build sequential C++ executable" ON)
option(RADIX_BUILD_CUDA "Build CUDA executable" ON)
option(RADIX_ENABLE_TESTS "Build tests" OFF)

add_library(radix_common STATIC
  src/common/common.cpp
)
target_include_directories(radix_common PUBLIC include)
target_compile_features(radix_common PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(radix_common PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(RADIX_BUILD_SEQ)
  add_executable(radix_seq
    src/sequential/main.cpp
    src/sequential/radix_sort_cpu.cpp
  )
  target_link_libraries(radix_seq PRIVATE radix_common)
endif()

if(RADIX_BUILD_CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_executable(radix_cuda
    src/cuda/main.cu
    src/cuda/radix_sort_cuda.cu
  )
  target_link_libraries(radix_cuda PRIVATE radix_common CUDA::cudart)
  set_target_properties(radix_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
  )
endif()

if(RADIX_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
