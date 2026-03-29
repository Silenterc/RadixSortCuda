#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#include "cuda/detail/radixSortCudaDetail.cuh"

namespace
{

bool checkCuda(cudaError_t status, std::string_view step)
{
    if (status != cudaSuccess)
    {
        std::cerr << step << " failed: " << cudaGetErrorString(status) << '\n';
        return false;
    }
    return true;
}

std::vector<std::uint32_t> expectedBucketStarts(
    const std::vector<std::uint32_t>& bucketCounts)
{
    std::vector<std::uint32_t> expected(bucketCounts.size(), 0u);
    std::uint32_t runningSum = 0u;

    for (std::size_t index = 0; index < bucketCounts.size(); ++index)
    {
        expected[index] = runningSum;
        runningSum += bucketCounts[index];
    }

    return expected;
}

void printValues(
    const std::vector<std::uint32_t>& values,
    std::string_view label)
{
    std::cerr << label << ": ";
    for (std::uint32_t value : values)
        std::cerr << value << ' ';
    std::cerr << '\n';
}

bool runPrefixSumCase(
    const std::vector<std::uint32_t>& bucketCounts,
    std::size_t numBlocks,
    std::string_view caseName)
{
    radix::detail::DeviceBuffers buffers{};
    buffers.numBlocks = numBlocks;

    const auto count = numBlocks * static_cast<std::size_t>(radix::detail::Config::kItemsPerBlock);
    const auto metadataBytes = bucketCounts.size() * sizeof(std::uint32_t);

    radix::detail::allocateDeviceBuffers(buffers, count);

    bool ok = checkCuda(
        cudaMemcpy(
            buffers.d_bucketCounts,
            bucketCounts.data(),
            metadataBytes,
            cudaMemcpyHostToDevice),
        "cudaMemcpy bucketCounts host->device");

    if (ok)
    {
        radix::detail::prefixSumBucketCounts(buffers);
        ok = checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }

    std::vector<std::uint32_t> actual(bucketCounts.size(), 0u);
    if (ok)
    {
        ok = checkCuda(
            cudaMemcpy(
                actual.data(),
                buffers.d_bucketStarts,
                metadataBytes,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy bucketStarts device->host");
    }

    radix::detail::freeDeviceBuffers(buffers);

    if (!ok)
        return false;

    const auto expected = expectedBucketStarts(bucketCounts);
    if (actual != expected)
    {
        std::cerr << caseName << " failed: prefix sum mismatch\n";
        printValues(expected, "Expected starts");
        printValues(actual, "Actual starts");
        return false;
    }

    return true;
}

bool testThreeBlocks()
{
    constexpr std::size_t numBlocks = 3;

    std::vector<std::uint32_t> bucketCounts(
        static_cast<std::size_t>(radix::detail::Config::kRadix) * numBlocks,
        0u);

    for (int bucket = 0; bucket < radix::detail::Config::kRadix; ++bucket)
    {
        const auto bucketOffset = static_cast<std::size_t>(bucket) * numBlocks;
        bucketCounts[bucketOffset + 0] = static_cast<std::uint32_t>((bucket + 1) % 5);
        bucketCounts[bucketOffset + 1] = static_cast<std::uint32_t>((bucket * 2 + 3) % 7);
        bucketCounts[bucketOffset + 2] = static_cast<std::uint32_t>((bucket * 3 + 1) % 6);
    }

    return runPrefixSumCase(bucketCounts, numBlocks, "testThreeBlocks");
}

bool testSingleBlock()
{
    constexpr std::size_t numBlocks = 1;

    std::vector<std::uint32_t> bucketCounts(
        static_cast<std::size_t>(radix::detail::Config::kRadix) * numBlocks,
        0u);

    for (int bucket = 0; bucket < radix::detail::Config::kRadix; ++bucket)
    {
        bucketCounts[static_cast<std::size_t>(bucket)] =
            static_cast<std::uint32_t>(bucket % 4);
    }

    return runPrefixSumCase(bucketCounts, numBlocks, "testSingleBlock");
}

bool testFourBlocksWithZeros()
{
    constexpr std::size_t numBlocks = 4;

    std::vector<std::uint32_t> bucketCounts(
        static_cast<std::size_t>(radix::detail::Config::kRadix) * numBlocks,
        0u);

    for (int bucket = 0; bucket < radix::detail::Config::kRadix; ++bucket)
    {
        const auto bucketOffset = static_cast<std::size_t>(bucket) * numBlocks;
        bucketCounts[bucketOffset + 0] = static_cast<std::uint32_t>(bucket % 2);
        bucketCounts[bucketOffset + 1] = 0u;
        bucketCounts[bucketOffset + 2] = static_cast<std::uint32_t>((bucket + 3) % 5);
        bucketCounts[bucketOffset + 3] = static_cast<std::uint32_t>((bucket * 5 + 1) % 4);
    }

    return runPrefixSumCase(bucketCounts, numBlocks, "testFourBlocksWithZeros");
}

} // namespace

int main()
{
    if (!testThreeBlocks())
        return EXIT_FAILURE;
    if (!testSingleBlock())
        return EXIT_FAILURE;
    if (!testFourBlocksWithZeros())
        return EXIT_FAILURE;

    return EXIT_SUCCESS;
}
