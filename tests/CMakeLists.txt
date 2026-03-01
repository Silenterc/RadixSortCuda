add_executable(radix_sort_cpu_tests
  radixSortCpu.test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/sequential/radixSortCpu.cpp
)

target_include_directories(radix_sort_cpu_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src/sequential
)

target_link_libraries(radix_sort_cpu_tests PRIVATE radix_common)

add_test(NAME radix_sort_cpu_tests COMMAND radix_sort_cpu_tests)
