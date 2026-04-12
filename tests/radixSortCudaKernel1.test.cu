#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

#include "cuda/detail/radixSortCudaDetail.cuh"
#include "cuda/kernels/radixSortCudaKernels.cuh"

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

std::uint32_t extractDigit(std::uint32_t value, int shift)
{
    return (value >> shift) & (radix::detail::Config::kRadix - 1u);
}

std::vector<std::uint32_t> expectedBlockLocalDigitOrder(
    const std::vector<std::uint32_t>& input,
    int shift)
{
    std::vector<std::uint32_t> expected = input;

    for (std::size_t blockBase = 0; blockBase < expected.size();
         blockBase += radix::detail::Config::kItemsPerBlock)
    {
        const auto blockEnd =
            std::min(blockBase + radix::detail::Config::kItemsPerBlock, expected.size());
        std::stable_sort(
            expected.begin() + static_cast<std::ptrdiff_t>(blockBase),
            expected.begin() + static_cast<std::ptrdiff_t>(blockEnd),
            [shift](std::uint32_t lhs, std::uint32_t rhs) {
                return extractDigit(lhs, shift) < extractDigit(rhs, shift);
            });
    }

    return expected;
}

std::vector<std::uint32_t> expectedBucketCountsColumnMajor(
    const std::vector<std::uint32_t>& input,
    int shift)
{
    const std::size_t numBlocks =
        (input.size() + radix::detail::Config::kItemsPerBlock - 1) /
        radix::detail::Config::kItemsPerBlock;
    std::vector<std::uint32_t> expected(
        static_cast<std::size_t>(radix::detail::Config::kRadix) * numBlocks,
        0u);

    for (std::size_t block = 0; block < numBlocks; ++block)
    {
        const std::size_t blockBase = block * radix::detail::Config::kItemsPerBlock;
        const std::size_t blockEnd =
            std::min(blockBase + radix::detail::Config::kItemsPerBlock, input.size());

        for (std::size_t index = blockBase; index < blockEnd; ++index)
        {
            const auto bucket = static_cast<std::size_t>(extractDigit(input[index], shift));
            const auto columnMajorIndex = bucket * numBlocks + block;
            ++expected[columnMajorIndex];
        }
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

bool runKernelCase(
    const std::vector<std::uint32_t>& input,
    int shift,
    std::string_view caseName)
{
    std::uint32_t* d_input = nullptr;
    std::uint32_t* d_output = nullptr;
    std::uint32_t* d_bucketCounts = nullptr;
    std::uint32_t* d_localBucketStarts = nullptr;
    const std::size_t bytes = input.size() * sizeof(std::uint32_t);
    const std::size_t numBlocks =
        (input.size() + radix::detail::Config::kItemsPerBlock - 1) /
        radix::detail::Config::kItemsPerBlock;
    const std::size_t bucketCountsSize =
        static_cast<std::size_t>(radix::detail::Config::kRadix) * numBlocks;
    const std::size_t bucketCountsBytes = bucketCountsSize * sizeof(std::uint32_t);

    if (!checkCuda(cudaMalloc(&d_input, bytes), "cudaMalloc(d_input)"))
        return false;
    if (!checkCuda(cudaMalloc(&d_output, bytes), "cudaMalloc(d_output)"))
    {
        cudaFree(d_input);
        return false;
    }
    if (!checkCuda(cudaMalloc(&d_bucketCounts, bucketCountsBytes), "cudaMalloc(d_bucketCounts)"))
    {
        cudaFree(d_output);
        cudaFree(d_input);
        return false;
    }
    if (!checkCuda(cudaMalloc(&d_localBucketStarts, bucketCountsBytes), "cudaMalloc(d_localBucketStarts)"))
    {
        cudaFree(d_bucketCounts);
        cudaFree(d_output);
        cudaFree(d_input);
        return false;
    }

    bool ok = true;
    if (!checkCuda(
            cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice),
            "cudaMemcpy host->device"))
    {
        ok = false;
    }

    if (ok)
    {
        radix::detail::blockLocalSortAndComputeCountsKernel<<<numBlocks, radix::detail::Config::kThreadsPerBlock>>>(
            d_input,
            d_output,
            d_bucketCounts,
            d_localBucketStarts,
            input.size(),
            shift);

        if (!checkCuda(cudaGetLastError(), "blockLocalSortKernel launch") ||
            !checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize"))
        {
            ok = false;
        }
    }

    std::vector<std::uint32_t> actual(input.size(), 0);
    if (ok &&
        !checkCuda(
            cudaMemcpy(actual.data(), d_output, bytes, cudaMemcpyDeviceToHost),
            "cudaMemcpy device->host"))
    {
        ok = false;
    }

    std::vector<std::uint32_t> actualBucketCounts(bucketCountsSize, 0u);
    if (ok &&
        !checkCuda(
            cudaMemcpy(
                actualBucketCounts.data(),
                d_bucketCounts,
                bucketCountsBytes,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy bucketCounts device->host"))
    {
        ok = false;
    }

    cudaFree(d_localBucketStarts);
    cudaFree(d_bucketCounts);
    cudaFree(d_output);
    cudaFree(d_input);

    if (!ok)
        return false;

    const auto expectedSorted = expectedBlockLocalDigitOrder(input, shift);
    if (actual != expectedSorted)
    {
        std::cerr << caseName << " failed: block-local sort mismatch\n";
        printValues(expectedSorted, "Expected");
        printValues(actual, "Actual");
        return false;
    }

    const auto expectedBucketCounts = expectedBucketCountsColumnMajor(input, shift);
    if (actualBucketCounts != expectedBucketCounts)
    {
        std::cerr << caseName << " failed: bucket counts mismatch\n";
        printValues(expectedBucketCounts, "Expected counts");
        printValues(actualBucketCounts, "Actual counts");
        return false;
    }

    return true;
}

bool testTenNumbers()
{
    return runKernelCase(
        {29u, 3u, 18u, 7u, 14u, 31u, 8u, 1u, 20u, 11u},
        0,
        "testTenNumbers");
}

bool testTwentyNumbers()
{
    return runKernelCase(
        {0x21u, 0x14u, 0x3Bu, 0x07u, 0x18u,
         0x2Fu, 0x11u, 0x0Cu, 0x35u, 0x1Au,
         0x28u, 0x03u, 0x3Cu, 0x17u, 0x22u,
         0x0Fu, 0x30u, 0x1Du, 0x26u, 0x09u},
        4,
        "testTwentyNumbers");
}

bool testEdgeCaseValues()
{
    return runKernelCase(
        {0xFFFFFFF0u, 0x00000010u, 0x00000000u, 0xABCDEF10u,
         0x0000001Fu, 0x8000000Fu, std::numeric_limits<std::uint32_t>::max(),
         0x7FFFFFFFu, 0x12345670u, 0x0000000Fu},
        0,
        "testEdgeCaseValues");
}

bool testMultiBlockCounts()
{
    std::vector<std::uint32_t> input;
    input.reserve(static_cast<std::size_t>(radix::detail::Config::kItemsPerBlock) + 19u);

    for (std::size_t i = 0; i < static_cast<std::size_t>(radix::detail::Config::kItemsPerBlock) + 19u; ++i)
    {
        input.push_back(
            static_cast<std::uint32_t>((i * 37u) ^ (i << 8) ^ 0xABCD1234u));
    }

    return runKernelCase(input, 8, "testMultiBlockCounts");
}

} // namespace

int main()
{
    if (!testTenNumbers())
        return EXIT_FAILURE;
    if (!testTwentyNumbers())
        return EXIT_FAILURE;
    if (!testEdgeCaseValues())
        return EXIT_FAILURE;
    if (!testMultiBlockCounts())
        return EXIT_FAILURE;

    return EXIT_SUCCESS;
}
