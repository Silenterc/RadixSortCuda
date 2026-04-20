#pragma once

#include <memory>
#include <cstdint>

class MeasuredSorter;

namespace radix {
    void radixSortCuda(std::uint32_t* data, std::uint64_t count);
    std::unique_ptr<MeasuredSorter> makeRadixSortCudaMeasured();
};
