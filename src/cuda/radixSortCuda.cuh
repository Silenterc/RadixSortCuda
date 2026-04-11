#pragma once

#include <cstdint>

namespace radix {
    void radixSortCuda(std::uint32_t* data, std::uint64_t count);
};