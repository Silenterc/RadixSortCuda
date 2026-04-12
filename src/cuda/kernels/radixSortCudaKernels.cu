#include "radixSortCudaKernels.cuh"
#include "../detail/radixSortCudaDetail.cuh"

#include <cub/block/block_scan.cuh>
#include <cstddef>
#include <cstdint>

namespace radix::detail
{
    namespace
    {

        __device__ std::uint32_t extractDigit(std::uint32_t key, int shift)
        {
            return (key >> shift) & (Config::kRadix - 1u);
        }

        __device__ unsigned int extractDigitBit(std::uint32_t key, int shift, int bitInDigit)
        {
            // The bitInDigits are extracted from the digit in this order: 3 2 1 0
            return (extractDigit(key, shift) >> bitInDigit) & 1u;
        }

        __device__ std::size_t localThreadBaseIndex()
        {
            return static_cast<std::size_t>(threadIdx.x) * Config::kItemsPerThread;
        }

        __device__ std::size_t globalBlockBaseIndex()
        {
            return static_cast<std::size_t>(blockIdx.x) * Config::kItemsPerBlock;
        }

        __device__ void loadBlockDataToShared(
            const std::uint32_t *d_in,
            std::uint32_t *s_keys,
            std::size_t maxCount)
        {
            const auto localThreadBase = localThreadBaseIndex();
            const auto globalBlockBase = globalBlockBaseIndex();

            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = localThreadBase + item;
                if (local < maxCount)
                {
                    s_keys[local] = d_in[globalBlockBase + static_cast<std::size_t>(local)];
                }
            }

            __syncthreads();
        }

        __device__ void storeBlockDataFromShared(
            const std::uint32_t *s_currentKeys,
            const std::uint32_t *s_counts,
            std::uint32_t *d_stage,
            std::uint32_t *d_bucketCounts,
            std::size_t maxCount)
        {
            const auto localThreadBase = localThreadBaseIndex();
            const auto globalBlockBase = globalBlockBaseIndex();

            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                // Store the digits
                const size_t local = localThreadBase + item;
                if (local < maxCount)
                {
                    d_stage[globalBlockBase + local] = s_currentKeys[local];
                }
            }

            // Store the counts in Column major order
            if (threadIdx.x < Config::kRadix)
            {
                const auto currBucket = threadIdx.x;
                // bucket * numBlocks + blockIndex
                const auto cmoIndex = currBucket * gridDim.x + blockIdx.x;
                d_bucketCounts[cmoIndex] = s_counts[currBucket];
            }
        }

        // Sorts the keys by 1 bit
        __device__ void stableSplitByBit(
            std::uint32_t *s_inputKeys,
            std::uint32_t *s_outputKeys,
            std::size_t maxCount,
            int shift,
            int bitInDigit,
            typename cub::BlockScan<unsigned int, Config::kThreadsPerBlock>::TempStorage &s_blockScanTemp,
            unsigned int &s_falseTotal)
        {
            const auto localThreadBase = localThreadBaseIndex();

            // One predicate per thread-owned item.
            unsigned int threadPred[Config::kItemsPerThread];
            unsigned int threadScan[Config::kItemsPerThread];

            // Build predicates for this bit of the s_currentKeys radix digit.
            // pred = 0 -> goes to front
            // pred = 1 -> goes after all zeros
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = localThreadBase + item;

                if (local < maxCount)
                {
                    threadPred[item] = extractDigitBit(s_inputKeys[local], shift, bitInDigit);
                } else
                {
                    // For the partial last block we do not want any behaviour
                    threadPred[item] = 0u;
                }
            }

            unsigned int blockTrueTotal = 0u;

            // Exclusive scan over all predicates in threadPred
            // threadScan[item] = number of earlier items with pred == 1
            // blockTrueTotal = total number of items with pred == 1
            // Works ACROSS the block
            cub::BlockScan<unsigned int, Config::kThreadsPerBlock>(s_blockScanTemp).ExclusiveSum(threadPred, threadScan, blockTrueTotal);

            __syncthreads();

            // Master computes the total of false predicates
            if (threadIdx.x == 0)
            {
                s_falseTotal = static_cast<unsigned int>(maxCount) - blockTrueTotal;
            }

            __syncthreads();

            // The split step - Compute the stable destination index for each valid key
            // 0s first and 1s second
            for (size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = localThreadBase + item;

                if (local < maxCount)
                {
                    unsigned int trueBefore = threadScan[item];
                    unsigned int rank = 0;

                    if (threadPred[item])
                    {
                        // I am the next 1 in line
                        rank = s_falseTotal + trueBefore;
                    }
                    else
                    {
                        // I am the next 0 in line
                        rank = static_cast<unsigned int>(local - trueBefore);
                    }

                    s_outputKeys[rank] = s_inputKeys[local];
                }
            }
            __syncthreads();
        }

        __device__ void initializeSharedCounts(std::uint32_t *s_counts)
        {
            // Initialize to 0
            // Some threads sleep here but whatever
            if (threadIdx.x < Config::kRadix)
            {
                s_counts[threadIdx.x] = 0;
            }
            __syncthreads();
        }

        // Calculates a block-wise histogram
        __device__ void computeCounts(
            const std::uint32_t *s_currentKeys,
            std::uint32_t *s_counts,
            int shift,
            std::size_t maxCount)
        {
            constexpr size_t warpSize = 32;
            const auto localThreadBase = localThreadBaseIndex();
            constexpr size_t numOfWarps = Config::kThreadsPerBlock / warpSize;
            const auto warpGroupId = threadIdx.x / warpSize;
            const auto localThreadWarpId = threadIdx.x % warpSize;

            __shared__ std::uint32_t s_warpCounts[numOfWarps][Config::kRadix];

            // !!! Since a warp is 32, the maximum radix can also be 32 -> 2^5
            if (localThreadWarpId < Config::kRadix) 
            {
                s_warpCounts[warpGroupId][localThreadWarpId] = 0;
            }
            __syncwarp();

            // Create per-warp local histograms
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = localThreadBase + item;

                if (local < maxCount)
                {
                    const auto currDigit = extractDigit(s_currentKeys[local], shift);
                    atomicAdd(&s_warpCounts[warpGroupId][currDigit], 1u);
                }
            }
            __syncthreads();
            
            // Merge those histograms, each thread gets its own radix lane
            // Thread 0 sums all the 0 counts, t1 sums the 1s ...
            if (threadIdx.x < Config::kRadix)
            {
                std::uint32_t sum = 0;
                for (size_t warp = 0; warp < numOfWarps; ++warp) 
                {
                    sum += s_warpCounts[warp][threadIdx.x];
                }
                s_counts[threadIdx.x] = sum;
            }
            __syncthreads();
        }

        __device__ void computeLocalBucketStartsFromSortedBlock(
            const std::uint32_t *s_keys,
            std::uint32_t *s_bucketStarts,
            std::size_t maxCount,
            int shift)
        {
            if (threadIdx.x < Config::kRadix)
            {
                // Initialize it with a sentinel - maxCount is one higher than the possible indices
                // Means we havent found the bucket yet
                s_bucketStarts[threadIdx.x] = static_cast<std::uint32_t>(maxCount);
            }
            __syncthreads();

            const auto localThreadBase = localThreadBaseIndex();
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = localThreadBase + item;
                if (local < maxCount)
                {
                    const auto digit = extractDigit(s_keys[local], shift);

                    // We are the first or the previous digit differs (we moved to a new bucket)
                    if (local == 0 || extractDigit(s_keys[local - 1], shift) != digit)
                    {
                        s_bucketStarts[digit] = static_cast<std::uint32_t>(local);
                    }
                }
            }
            __syncthreads();
        }

        __device__ void scatterBlockDataToGlobal(
            const std::uint32_t *s_keys,
            const std::uint32_t *s_bucketStarts,
            const std::uint32_t *d_bucketStarts,
            std::uint32_t *d_out,
            std::size_t maxCount,
            int shift)
        {
            const auto localThreadBase = localThreadBaseIndex();
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = localThreadBase + item;
                if (local < maxCount)
                {
                    const auto key = s_keys[local];
                    const auto digit = extractDigit(key, shift);

                    const auto localBucketStart = s_bucketStarts[digit];
                    // Where this element sits inside its own bucket within the curr block
                    // f.e. [0 0 3 5 5] -> b0 starts at 0, b3 starts at 2, b5 starts at 3
                    // So 0 has indices 0,1, 3 has 2 and 5 has 3,4
                    const auto localRank = local - localBucketStart;

                    // Get the start index in our Column Major Ordered global bucket starts arr
                    // digit * numBlocks + blockIndex
                    const auto globalBucketStartIndex = static_cast<std::size_t>(digit) * gridDim.x + blockIdx.x;
                    const auto globalBucketStart = d_bucketStarts[globalBucketStartIndex];
                    // Move the global index by our local one to get the correct pos
                    const auto globalIndex = static_cast<std::size_t>(globalBucketStart) + localRank;

                    d_out[globalIndex] = key;
                }
            }
        }
    }

    __global__ void blockLocalSortAndComputeCountsKernel(
        const std::uint32_t *d_in,
        std::uint32_t *d_stage,
        std::uint32_t *d_bucketCounts,
        std::size_t count,
        int shift)
    {
        // Current working order of this block.
        __shared__ std::uint32_t s_keys[Config::kItemsPerBlock];

        // Temporary buffer for one split pass.
        __shared__ std::uint32_t s_temp[Config::kItemsPerBlock];

        // Number of zeros in the s_currentKeys split pass.
        __shared__ unsigned int s_falseTotal;

        // Temporary shared memory for CUB block scan.
        __shared__ typename cub::BlockScan<unsigned int, Config::kThreadsPerBlock>::TempStorage s_blockScanTemp;

        // Which block does my thread belong to/start from
        const std::size_t globalBlockBase = globalBlockBaseIndex();

        if (globalBlockBase >= count)
            return;

        // Max count of items in the s_currentKeys block
        size_t maxCount = count - globalBlockBase;
        // If we have an incomplete block (last one), we use its count, otherwise its full
        // So f.e. if the last count is 567 elements and itemsPerBlock are 1024
        // Usually tho we just cut off f.e. 5000 remaining elements into ItemsPerBlock
        if (maxCount > Config::kItemsPerBlock)
        {
            maxCount = Config::kItemsPerBlock;
        }

        // Load this blocks chunk into shared memory in parallel by each thread
        loadBlockDataToShared(d_in, s_keys, maxCount);

        std::uint32_t *s_currentKeys = s_keys;
        std::uint32_t *s_nextKeys = s_temp;

        for (int bitInDigit = 0; bitInDigit < Config::kBitsPerPass; ++bitInDigit)
        {
            // Sort by 1 bit, from least significant to most - LSD
            stableSplitByBit(
                s_currentKeys,
                s_nextKeys,
                maxCount,
                shift,
                bitInDigit,
                s_blockScanTemp,
                s_falseTotal);

            // Swap pointers
            std::uint32_t *tmp = s_currentKeys;
            s_currentKeys = s_nextKeys;
            s_nextKeys = tmp;
        }

        // Counts array for the currentKeys block (16 slots)
        __shared__ std::uint32_t s_counts[Config::kRadix];

        // Unneeded: initializeSharedCounts(s_counts);

        // Compute counts
        computeCounts(s_currentKeys, s_counts, shift, maxCount);

        storeBlockDataFromShared(s_currentKeys, s_counts, d_stage, d_bucketCounts, maxCount);
    }

    __global__ void globalScatterKernel(
        const std::uint32_t *d_stage,
        const std::uint32_t *d_bucketStarts,
        std::uint32_t *d_out,
        std::size_t count,
        int shift)
    {
        __shared__ std::uint32_t s_keys[Config::kItemsPerBlock];
        __shared__ std::uint32_t s_bucketStarts[Config::kRadix];

        const std::size_t globalBlockBase = globalBlockBaseIndex();
        if (globalBlockBase >= count) return;

        // If we have an incomplete block (last one), we use its count, otherwise its full
        // So f.e. if the last count is 567 elements and itemsPerBlock are 1024...
        std::size_t maxCount = count - globalBlockBase;
        if (maxCount > Config::kItemsPerBlock)
        {
            maxCount = Config::kItemsPerBlock;
        }

        loadBlockDataToShared(d_stage, s_keys, maxCount);

        computeLocalBucketStartsFromSortedBlock(
            s_keys,
            s_bucketStarts,
            maxCount,
            shift);

        scatterBlockDataToGlobal(
            s_keys,
            s_bucketStarts,
            d_bucketStarts,
            d_out,
            maxCount,
            shift);
    }
}
