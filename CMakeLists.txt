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
  set(CMAKE_CUDA_ARCHITECTURES "75;80")
endif()

option(RADIX_BUILD_SEQ "Build sequential C++ executable" ON)
option(RADIX_BUILD_CUDA "Build CUDA executable" ON)
option(RADIX_BUILD_CUB "Build CUB reference executable" ON)
option(RADIX_ENABLE_TESTS "Build tests" OFF)

# Sources
# Auto-collect sources so new files are picked up without touching CMakeLists.txt.
file(GLOB RADIX_COMMON_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/common/*.cpp"
)
file(GLOB RADIX_SEQ_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sequential/*.cpp"
)
file(GLOB RADIX_CUDA_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/detail/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/kernels/*.cu"
)
file(GLOB RADIX_CUB_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cub/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cub/*.cu"
)

# Common library
add_library(radix_common STATIC ${RADIX_COMMON_SOURCES})
target_include_directories(radix_common PUBLIC src src/common)
target_compile_features(radix_common PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(radix_common PRIVATE -Wall -Wextra -Wpedantic)
endif()

# CUDA toolkit (needed by CUDA and CUB targets)
if(RADIX_BUILD_CUDA OR RADIX_BUILD_CUB)
  find_package(CUDAToolkit REQUIRED)
endif()

if(RADIX_BUILD_SEQ)
  add_executable(radix_seq ${RADIX_SEQ_SOURCES})
  target_link_libraries(radix_seq PRIVATE radix_common)
endif()

add_executable(radix_generate_data
  "${CMAKE_CURRENT_SOURCE_DIR}/src/generate/main.cpp"
)
target_link_libraries(radix_generate_data PRIVATE radix_common)

if(RADIX_BUILD_CUDA)
  add_executable(radix_cuda ${RADIX_CUDA_SOURCES})
  target_link_libraries(radix_cuda PRIVATE radix_common CUDA::cudart)
  set_target_properties(radix_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
  )
endif()

if(RADIX_BUILD_CUB)
  add_executable(radix_cub ${RADIX_CUB_SOURCES})
  target_link_libraries(radix_cub PRIVATE radix_common CUDA::cudart)
endif()

if(RADIX_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
