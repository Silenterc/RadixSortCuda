#include "radixSortCub.cuh"

#include <cub/device/device_radix_sort.cuh>

namespace radix {

void radixSortCub(std::uint32_t* data, std::uint64_t count) {
  if (count < 2) {
    return;
  }

  std::uint32_t* d_in = nullptr;
  std::uint32_t* d_out = nullptr;
  void* d_temp_storage = nullptr;
  std::size_t temp_storage_bytes = 0;

  cudaMalloc(&d_in, count * sizeof(std::uint32_t));
  cudaMalloc(&d_out, count * sizeof(std::uint32_t));

  cudaMemcpy(
      d_in,
      data,
      count * sizeof(std::uint32_t),
      cudaMemcpyHostToDevice);

  cub::DeviceRadixSort::SortKeys(
      nullptr,
      temp_storage_bytes,
      d_in,
      d_out,
      count);

  cudaMalloc(&d_temp_storage, temp_storage_bytes);

  cub::DeviceRadixSort::SortKeys(
      d_temp_storage,
      temp_storage_bytes,
      d_in,
      d_out,
      count);

  cudaMemcpy(
      data,
      d_out,
      count * sizeof(std::uint32_t),
      cudaMemcpyDeviceToHost);

  cudaFree(d_temp_storage);
  cudaFree(d_out);
  cudaFree(d_in);
}

} // namespace radix
