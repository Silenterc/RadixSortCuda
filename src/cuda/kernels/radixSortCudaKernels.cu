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
            std::size_t validCount)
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
            const std::uint32_t *current,
            std::uint32_t *d_stage,
            std::size_t blockBase,
            std::size_t validCount)
        {
            const int threadBase = threadBaseIndex();

            for (int item = 0; item < Config::kItemsPerThread; ++item)
            {
                const int local = threadBase + item;
                if (local < validCount)
                {
                    d_stage[blockBase + static_cast<std::size_t>(local)] = current[local];
                }
            }
        }

        __device__ void stableSplitByBit(
            std::uint32_t* inputKeys,
            std::uint32_t* outputKeys,
            std::size_t validCount,
            int shift,
            int bitInDigit,
            typename cub::BlockScan<unsigned int, Config::kBlockThreads>::TempStorage& s_blockScanTemp,
            unsigned int& s_falseTotal
        ) {
            const int threadBase = threadBaseIndex();

            // One predicate per thread-owned item.
            unsigned int threadPred[Config::kItemsPerThread];
            unsigned int threadScan[Config::kItemsPerThread];

            // Build predicates for this bit of the current radix digit.
            // pred = 0 -> goes to front
            // pred = 1 -> goes after all zeros
            for (int item = 0; item < Config::kItemsPerThread; ++item) {
                const int local = threadBase + item;

                if (local < validCount) {
                    threadPred[item] = extractDigitBit(inputKeys[local], shift, bitInDigit);
                } else {
                    // For the partial last block we do not want any behaviour
                    threadPred[item] = 0u;
                }
            }

            unsigned int blockTrueTotal = 0u;

            // Exclusive scan over all predicates in threadPred
            // threadScan[item] = number of earlier items with pred == 1
            // blockTrueTotal = total number of items with pred == 1
            // Works ACROSS the block
            cub::BlockScan<unsigned int, Config::kBlockThreads>(s_blockScanTemp).ExclusiveSum(
                threadPred,
                threadScan,
                blockTrueTotal
            );

            __syncthreads();

            // Master computes the total of false predicates
            if (threadIdx.x == 0) {
                s_falseTotal = static_cast<unsigned int>(validCount) - blockTrueTotal;
            }

            __syncthreads();

            // The split step - Compute the stable destination index for each valid key
            // 0s first and 1s second
            for (int item = 0; item < Config::kItemsPerThread; ++item) {
                const int local = threadBase + item;

                if (local < validCount) {
                    unsigned int trueBefore = threadScan[item];
                    unsigned int rank = 0;

                    if (threadPred[item]) {
                        // I amt he next 1 in line
                        rank = s_falseTotal + trueBefore;
                    } else {
                        // I am the next 0 in line
                        rank = static_cast<unsigned int>(local - trueBefore);
                    }

                    outputKeys[rank] = inputKeys[local];
                }
            }

            __syncthreads();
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

        // Which block does my thread belong to/start from
        const std::size_t blockBase = static_cast<std::size_t>(blockIdx.x) * Config::kItemsPerBlock;

        if (blockBase >= count)
            return;

        size_t validCount = count - blockBase;
        // If we have an incomplete block (last one), we use its count, otherwise its full
        // So f.e. if the last count is 567 elements and itemsPerBlock are 1024
        if (validCount > Config::kItemsPerBlock)
        {
            validCount = Config::kItemsPerBlock;
        }

        // Load this blocks chunk into shared memory in parallel by each thread
        loadBlockKeysToShared(d_in, s_keys, blockBase, validCount);

        std::uint32_t* current = s_keys;
        std::uint32_t* next = s_temp;

        for (int bitInDigit = 0; bitInDigit < Config::kBitsPerPass; ++bitInDigit) {
            stableSplitByBit(
                current,
                next,
                validCount,
                shift,
                bitInDigit,
                s_blockScanTemp,
                s_falseTotal
            );

            // Swap pointers
            std::uint32_t* tmp = current;
            current = next;
            next = tmp;
        }

        storeBlockKeysFromShared(current, d_stage, blockBase, validCount);
    }

}
