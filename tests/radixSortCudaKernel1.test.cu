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

std::vector<std::uint32_t> expectedDigitOrder(
    const std::vector<std::uint32_t>& input,
    int shift)
{
    std::vector<std::uint32_t> expected = input;
    std::stable_sort(
        expected.begin(),
        expected.end(),
        [shift](std::uint32_t lhs, std::uint32_t rhs) {
            return extractDigit(lhs, shift) < extractDigit(rhs, shift);
        });
    return expected;
}

bool runKernelCase(
    const std::vector<std::uint32_t>& input,
    int shift,
    std::string_view caseName)
{
    std::uint32_t* d_input = nullptr;
    std::uint32_t* d_output = nullptr;
    const std::size_t bytes = input.size() * sizeof(std::uint32_t);

    if (!checkCuda(cudaMalloc(&d_input, bytes), "cudaMalloc(d_input)"))
        return false;
    if (!checkCuda(cudaMalloc(&d_output, bytes), "cudaMalloc(d_output)"))
    {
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
        radix::detail::blockLocalSortKernel<<<1, radix::detail::Config::kBlockThreads>>>(
            d_input,
            d_output,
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

    cudaFree(d_output);
    cudaFree(d_input);

    if (!ok)
        return false;

    const auto expected = expectedDigitOrder(input, shift);
    if (actual != expected)
    {
        std::cerr << caseName << " failed\nExpected: ";
        for (std::uint32_t value : expected)
            std::cerr << value << ' ';
        std::cerr << "\nActual:   ";
        for (std::uint32_t value : actual)
            std::cerr << value << ' ';
        std::cerr << '\n';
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

} // namespace

int main()
{
    if (!testTenNumbers())
        return EXIT_FAILURE;
    if (!testTwentyNumbers())
        return EXIT_FAILURE;
    if (!testEdgeCaseValues())
        return EXIT_FAILURE;

    return EXIT_SUCCESS;
}
