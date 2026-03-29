#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace radix::detail {

// Kernel 1 - Block-local stable sort by current radix digit
// Kernel 2 - Compute counts for each of the kRadix buckets, storing them
// to global memory in column-major order
__global__ void blockLocalSortAndComputeCountsKernel(
    const std::uint32_t* d_in,
    std::uint32_t* d_stage,
    std::uint32_t* d_bucketCounts,
    std::size_t count,
    int shift
);

}
