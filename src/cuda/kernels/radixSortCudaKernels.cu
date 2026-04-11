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

        __device__ std::size_t threadBaseIndex()
        {
            return static_cast<std::size_t>(threadIdx.x) * Config::kItemsPerThread;
        }

        __device__ std::size_t blockBaseIndex()
        {
            return static_cast<std::size_t>(blockIdx.x) * Config::kItemsPerBlock;
        }

        __device__ void loadBlockDataToShared(
            const std::uint32_t *d_in,
            std::uint32_t *s_keys,
            std::size_t validCount)
        {
            const auto threadBase = threadBaseIndex();
            const auto blockBase = blockBaseIndex();

            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = threadBase + item;
                if (local < validCount)
                {
                    s_keys[local] = d_in[blockBase + static_cast<std::size_t>(local)];
                }
            }

            __syncthreads();
        }

        __device__ void storeBlockDataFromShared(
            const std::uint32_t *current,
            const std::uint32_t *s_counts,
            std::uint32_t *d_stage,
            std::uint32_t *d_bucketCounts,
            std::size_t validCount)
        {
            const auto threadBase = threadBaseIndex();
            const auto blockBase = blockBaseIndex();

            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                // Store the digits
                const auto local = threadBase + item;
                if (local < validCount)
                {
                    d_stage[blockBase + static_cast<std::size_t>(local)] = current[local];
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

        __device__ void stableSplitByBit(
            std::uint32_t *inputKeys,
            std::uint32_t *outputKeys,
            std::size_t validCount,
            int shift,
            int bitInDigit,
            typename cub::BlockScan<unsigned int, Config::kBlockThreads>::TempStorage &s_blockScanTemp,
            unsigned int &s_falseTotal)
        {
            const auto threadBase = threadBaseIndex();

            // One predicate per thread-owned item.
            unsigned int threadPred[Config::kItemsPerThread];
            unsigned int threadScan[Config::kItemsPerThread];

            // Build predicates for this bit of the current radix digit.
            // pred = 0 -> goes to front
            // pred = 1 -> goes after all zeros
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = threadBase + item;

                if (local < validCount)
                {
                    threadPred[item] = extractDigitBit(inputKeys[local], shift, bitInDigit);
                }
                else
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
            cub::BlockScan<unsigned int, Config::kBlockThreads>(s_blockScanTemp).ExclusiveSum(threadPred, threadScan, blockTrueTotal);

            __syncthreads();

            // Master computes the total of false predicates
            if (threadIdx.x == 0)
            {
                s_falseTotal = static_cast<unsigned int>(validCount) - blockTrueTotal;
            }

            __syncthreads();

            // The split step - Compute the stable destination index for each valid key
            // 0s first and 1s second
            for (size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = threadBase + item;

                if (local < validCount)
                {
                    unsigned int trueBefore = threadScan[item];
                    unsigned int rank = 0;

                    if (threadPred[item])
                    {
                        // I amt he next 1 in line
                        rank = s_falseTotal + trueBefore;
                    }
                    else
                    {
                        // I am the next 0 in line
                        rank = static_cast<unsigned int>(local - trueBefore);
                    }

                    outputKeys[rank] = inputKeys[local];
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

        __device__ void computeCounts(
            const std::uint32_t *current,
            std::uint32_t *s_counts,
            int shift,
            std::size_t validCount)
        {
            const auto threadBase = threadBaseIndex();
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = threadBase + item;

                if (local < validCount)
                {
                    const auto currDigit = extractDigit(current[local], shift);
                    // TODO: THIS ISNT THE MOST PERFORMANT, REVISIT
                    atomicAdd(&s_counts[currDigit], 1u);
                }
            }
            __syncthreads();
        }

        __device__ void computeLocalBucketStartsFromSortedBlock(
            const std::uint32_t *s_keys,
            std::uint32_t *s_bucketStarts,
            std::size_t validCount,
            int shift)
        {
            if (threadIdx.x < Config::kRadix)
            {
                // Initialize it with a sentinel - validCount is one higher than the possible indices
                // Means we havent found the bucket yet
                s_bucketStarts[threadIdx.x] = static_cast<std::uint32_t>(validCount);
            }
            __syncthreads();

            const auto threadBase = threadBaseIndex();
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = threadBase + item;
                if (local < validCount)
                {
                    const auto digit = extractDigit(s_keys[local], shift);

                    // We are the first or the previous digit differs (we moved to a new bucket)
                    // TODO: CHECK IF LOCAL == 0 IS OK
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
            std::size_t validCount,
            int shift)
        {
            const auto threadBase = threadBaseIndex();
            for (std::size_t item = 0; item < Config::kItemsPerThread; ++item)
            {
                const auto local = threadBase + item;
                if (local < validCount)
                {
                    const auto key = s_keys[local];
                    const auto digit = extractDigit(key, shift);

                    const auto localBucketStart = s_bucketStarts[digit];
                    // Where this element sits inside its own bucket within the curr block
                    // f.e. [0 0 3 5 5] -> b0 starts at 0, b3 starts at 2, b5 starts at 3
                    // So 0 has indices 0,1, 3 has 2 and 5 has 3,4
                    const auto localRank =
                        static_cast<std::uint32_t>(local) - localBucketStart;

                    // Get the start index in our Column Major Ordered global bucket starts arr
                    const auto globalBucketStartIndex =
                        static_cast<std::size_t>(digit) * gridDim.x + blockIdx.x;
                    const auto globalBucketStart =
                        d_bucketStarts[globalBucketStartIndex];
                    // Move the global index by our local one to get the correct pos
                    const auto globalIndex =
                        static_cast<std::size_t>(globalBucketStart) + localRank;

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

        // Number of zeros in the current split pass.
        __shared__ unsigned int s_falseTotal;

        // Temporary shared memory for CUB block scan.
        __shared__ typename cub::BlockScan<unsigned int, Config::kBlockThreads>::TempStorage s_blockScanTemp;

        // Which block does my thread belong to/start from
        const std::size_t blockBase = blockBaseIndex();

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
        loadBlockDataToShared(d_in, s_keys, validCount);

        std::uint32_t *current = s_keys;
        std::uint32_t *next = s_temp;

        for (int bitInDigit = 0; bitInDigit < Config::kBitsPerPass; ++bitInDigit)
        {
            stableSplitByBit(
                current,
                next,
                validCount,
                shift,
                bitInDigit,
                s_blockScanTemp,
                s_falseTotal);

            // Swap pointers
            std::uint32_t *tmp = current;
            current = next;
            next = tmp;
        }

        // Counts array for the current block (16 slots)
        __shared__ std::uint32_t s_counts[Config::kRadix];

        initializeSharedCounts(s_counts);

        // Compute counts
        computeCounts(current, s_counts, shift, validCount);

        storeBlockDataFromShared(current, s_counts, d_stage, d_bucketCounts, validCount);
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

        const std::size_t blockBase = blockBaseIndex();
        if (blockBase >= count)
            return;

        // If we have an incomplete block (last one), we use its count, otherwise its full
        // So f.e. if the last count is 567 elements and itemsPerBlock are 1024
        std::size_t validCount = count - blockBase;
        if (validCount > Config::kItemsPerBlock)
        {
            validCount = Config::kItemsPerBlock;
        }

        loadBlockDataToShared(d_stage, s_keys, validCount);

        computeLocalBucketStartsFromSortedBlock(
            s_keys,
            s_bucketStarts,
            validCount,
            shift);

        scatterBlockDataToGlobal(
            s_keys,
            s_bucketStarts,
            d_bucketStarts,
            d_out,
            validCount,
            shift);
    }
}
