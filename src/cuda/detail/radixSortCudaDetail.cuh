#pragma once

#include <cstddef>
#include <cstdint>

namespace radix::detail {

    struct Config {
        static constexpr int kBitsPerPass = 4; // How many bits we compare/process each pass
        static constexpr int kRadix = 1 << kBitsPerPass; // 16, how many buckets
        static constexpr int kThreadsPerBlock = 256; // How many threads inside a block
        static constexpr int kItemsPerThread = 4; // How many items/keys inside a thread
        static constexpr int kItemsPerBlock = kThreadsPerBlock * kItemsPerThread; // How many items/keys inside 1 block
    };

    struct DeviceBuffers {
        std::uint32_t* d_stage = nullptr; // block-local sorted result
        std::uint32_t* d_out = nullptr; // pass output

        std::uint32_t* d_bucketCounts = nullptr; // [kRadix * numBlocks], column-major
        std::uint32_t* d_localBucketStarts = nullptr; // [kRadix * numBlocks], column-major local starts
        std::uint32_t* d_bucketStarts = nullptr; // [kRadix * numBlocks], scanned counts (offsets)

        void* d_scanTemp = nullptr;
        std::size_t scanTempBytes = 0;

        size_t numBlocks = 0;
    };

    void allocateDeviceBuffers(DeviceBuffers& buffers, std::size_t count);
    void freeDeviceBuffers(DeviceBuffers& buffers);
    /*
    For each bucket, we go through all of its entries from each block
    And write it back to the correct place (the offset(exclusive))
    | Bucket 0 | Bucket 1 | ... -> | Bucket 0 | Bucket 1 | ...
    | 2, 4, 5  | 2, 0, 7  | ... -> | 0, 2, 6  | 11, 13, 13| ...
    */
    void prefixSumBucketCounts(DeviceBuffers& buffers);

    void radixSortDevice(
        std::uint32_t* d_keys,
        std::size_t count,
        int endBit,
        DeviceBuffers& buffers);

    void radixSortDevice(std::uint32_t* d_keys, std::size_t count);
};
