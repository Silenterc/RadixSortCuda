#include "radixSortCuda.cuh"
#include "detail/radixSortCudaDetail.cuh"
#include <cstdint>

namespace radix
{

  void radixSortCuda(std::uint32_t* data, std::uint64_t count)
  {
    if (count < 2)
      return;

    std::uint32_t *d_keys;
    cudaMalloc(&d_keys, count * sizeof(std::uint32_t));
    cudaMemcpy(d_keys, data,
               count * sizeof(std::uint32_t),
               cudaMemcpyHostToDevice);
    
    detail::radixSortDevice(d_keys, count);

    cudaMemcpy(data, d_keys,
               count * sizeof(std::uint32_t),
               cudaMemcpyDeviceToHost);

    cudaFree(d_keys);
  }

}
