#pragma once

#include <cstddef>
#include <cstdint>

namespace radix::detail {

    struct Config {
        static constexpr int kBitsPerPass = 4;
        static constexpr int kRadix = 1 << kBitsPerPass;
        static constexpr int kBlockThreads = 256;
        static constexpr int kItemsPerThread = 4;
        static constexpr int kTileSize = kBlockThreads * kItemsPerThread;
    };

    void radixSortDevice(std::uint32_t* d_keys, std::size_t count);
};