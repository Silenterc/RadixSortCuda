#include "radixSortCudaKernels.cuh"
#include "../detail/radixSortCudaDetail.cuh"

#include <cub/block/block_scan.cuh>
#include <cstddef>
#include <cstdint>

namespace radix::detail
{
    namespace
    {

        __device__
            std::uint32_t
            extractDigit(std::uint32_t key, int shift)
        {
            return (key >> shift) & (Config::kRadix - 1u);
        }

        __device__ unsigned int extractDigitBit(std::uint32_t key, int shift, int bitInDigit)
        {
            return (extractDigit(key, shift) >> bitInDigit) & 1u;
        }

        __device__ int threadBaseIndex()
        {
            return static_cast<int>(threadIdx.x) * Config::kItemsPerThread;
        }

        __device__ void loadBlockKeysToShared(
            const std::uint32_t *d_in,
            std::uint32_t *s_keys,
            std::size_t blockBase,
            int validCount)
        {
            const int threadBase = threadBaseIndex();

            for (int item = 0; item < Config::kItemsPerThread; ++item)
            {
                const int local = threadBase + item;
                if (local < validCount)
                {
                    s_keys[local] = d_in[blockBase + static_cast<std::size_t>(local)];
                }
            }

            __syncthreads();
        }

        __device__ void storeBlockKeysFromShared(
            const std::uint32_t *s_keys,
            std::uint32_t *d_stage,
            std::size_t blockBase,
            int validCount)
        {
            const int threadBase = threadBaseIndex();

            for (int item = 0; item < Config::kItemsPerThread; ++item)
            {
                const int local = threadBase + item;
                if (local < validCount)
                {
                    d_stage[blockBase + static_cast<std::size_t>(local)] = s_keys[local];
                }
            }
        }

    }

    __global__ void blockLocalSortKernel(
        const std::uint32_t *d_in,
        std::uint32_t *d_stage,
        std::size_t count,
        int shift)
    {
        // Current working order of this block.
        __shared__ std::uint32_t s_keys[Config::kItemsPerBlock];

        // Temporary buffer for one split pass.
        __shared__ std::uint32_t s_temp[Config::kItemsPerBlock];

        // Number of zeros in the current split pass.
        __shared__ unsigned int s_falseTotal;

        // Temporary shared memory for CUB block scan.
        __shared__ typename cub::BlockScan<unsigned int, Config::kBlockThreads>::TempStorage s_blockScanTemp;

        const std::size_t blockBase = static_cast<std::size_t>(blockIdx.x) * Config::kItemsPerBlock;

        if (blockBase >= count)
            return;

        int validCount = static_cast<int>(count - blockBase);
        // If we have an incomplete block (last one), we use its count, otherwise its full
        // This is an edge case for ugly counts
        if (validCount > Config::kItemsPerBlock)
        {
            validCount = Config::kItemsPerBlock;
        }

        // Load this blocks chunk into shared memory in parallel by each thread
        loadBlockKeysToShared(d_in, s_keys, blockBase, validCount);

        // TODO SPLIT AND SCAN

        storeBlockKeysFromShared(s_keys, d_stage, blockBase, validCount);
    }

}
