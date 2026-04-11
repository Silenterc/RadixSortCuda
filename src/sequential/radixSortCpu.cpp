#include <bit>
#include <cstdint>
#include <vector>

#include "radixSortCpu.hpp"
#include <algorithm>

namespace {
    /**
     * Detects the amount of bits needed to store the biggest number in the arr (therefore each one)
     * f.e. for 0001 0100 returns 5
     */
    int detectEndBit(std::uint32_t* data, std::uint64_t count) {
        const auto maxValue = std::max_element(data, data + count);
        return std::bit_width(*maxValue);
    }


}

void radixSortCpu(std::uint32_t* data, std::uint64_t count, int endBit) {
    if (!data || count < 1 || endBit < 1) return;
    // Each pass we use 8 bits
    constexpr int RADIX_BITS = 8;
    constexpr int RADIX = 256;
    constexpr std::uint32_t MASK = RADIX - 1;

    std::uint64_t hist[RADIX];
    std::uint32_t* in = data;
    std::uint32_t* tmp = new std::uint32_t[count];
    std::uint32_t* out = tmp;
    for (int shift = 0; shift < endBit; shift += RADIX_BITS) {
        // Compute the histogram according to last 8 bits
        std::fill(hist, hist + RADIX, 0);
        for (uint64_t i = 0; i < count; i++) {
            // Get the currently processed RADIX_BITS bits (these index the histogram)
            // In the first pass its the lowest 8, then bits 9-15 etc. -> LSD Radix Sort
            auto currIndex = (in[i] >> shift) & MASK;
            hist[currIndex]++;
        }

        // Compute the prefix-sum
        std::uint64_t sum = 0;
        for (int i = 0; i < RADIX; i++) {
            auto curr = hist[i];
            hist[i] = sum;
            sum += curr;
        }

        // Distribute the sorted numbers
        for (std::uint64_t i = 0; i < count; i++) {
            auto currRelevantBits = (in[i] >> shift) & MASK;
            out[hist[currRelevantBits]++] = in[i];
        }

        // Swap in & out
        std::swap(in, out);
    }

    // Make sure we return the sorted array
    if (in != data) {
        std::copy(in, in + count, data);
    }

    delete[] tmp;
    return;
}

void radixSortCpu(std::uint32_t* data, std::uint64_t count) {
    if (!data || count < 1 ) return;
    auto endBit = detectEndBit(data, count);
    radixSortCpu(data, count, endBit);
}
