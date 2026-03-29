add_executable(radix_sort_cpu_tests
  radixSortCpu.test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/sequential/radixSortCpu.cpp
)

target_include_directories(radix_sort_cpu_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/sequential
)

target_link_libraries(radix_sort_cpu_tests PRIVATE radix_common)

add_test(NAME radix_sort_cpu_tests COMMAND radix_sort_cpu_tests)

add_executable(radix_sort_cuda_kernel1_tests
  radixSortCudaKernel1.test.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/kernels/radixSortCudaKernels.cu
)

target_include_directories(radix_sort_cuda_kernel1_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src
)

target_link_libraries(radix_sort_cuda_kernel1_tests PRIVATE
  radix_common
  CUDA::cudart
)

add_test(NAME radix_sort_cuda_kernel1_tests COMMAND radix_sort_cuda_kernel1_tests)

add_executable(radix_sort_cuda_prefix_sum_tests
  radixSortCudaPrefixSum.test.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/detail/radixSortCudaDetail.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/kernels/radixSortCudaKernels.cu
)

target_include_directories(radix_sort_cuda_prefix_sum_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src
)

target_link_libraries(radix_sort_cuda_prefix_sum_tests PRIVATE
  radix_common
  CUDA::cudart
)

add_test(NAME radix_sort_cuda_prefix_sum_tests COMMAND radix_sort_cuda_prefix_sum_tests)
