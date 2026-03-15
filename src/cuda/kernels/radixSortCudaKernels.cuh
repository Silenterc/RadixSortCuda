#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace radix::detail {

// Kernel 1 - block-local stable sort by current radix digit
__global__ void blockLocalSortKernel(
    const std::uint32_t* d_in,
    std::uint32_t* d_stage,
    std::size_t count,
    int shift
);

}