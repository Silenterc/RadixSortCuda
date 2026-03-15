#include "radixSortCuda.cuh"
#include "detail/radixSortCudaDetail.cuh"
#include <cstdint>
#include <vector>

namespace radix
{

  void radixSortCuda(std::vector<std::uint32_t> &data)
  {
    if (data.size() < 2)
      return;

    std::uint32_t *d_keys;
    cudaMalloc(&d_keys, data.size() * sizeof(std::uint32_t));
    cudaMemcpy(d_keys, data.data(),
               data.size() * sizeof(std::uint32_t),
               cudaMemcpyHostToDevice);
    
    detail::radixSortDevice(d_keys, data.size());

    cudaMemcpy(data.data(), d_keys,
               data.size() * sizeof(std::uint32_t),
               cudaMemcpyDeviceToHost);

    cudaFree(d_keys);
  }

}
