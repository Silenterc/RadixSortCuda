#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace radix::detail {

// Kernel 1 - Block-local stable sort by current radix digit
// Kernel 2 - Compute starts and counts for each of the kRadix buckets, storing them
// to global memory in column-major order
__global__ void blockLocalSortAndComputeCountsKernel(
    const std::uint32_t* d_in,
    std::uint32_t* d_stage,
    std::uint32_t* d_bucketCounts,
    std::uint32_t* d_localBucketStarts,
    std::size_t count,
    int shift
);

// Kernel 3 - Global scatter to memory using local and global offsets
__global__ void globalScatterKernel(
    const std::uint32_t* d_stage,
    const std::uint32_t* d_localBucketStarts,
    const std::uint32_t* d_bucketStarts,
    std::uint32_t* d_out,
    std::size_t count,
    int shift
);

}
