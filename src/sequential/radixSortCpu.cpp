#include <bit>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "../common/benchmark.hpp"
#include "radixSortCpu.hpp"
#include "../common/fileLoader.hpp"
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

    int widthEndBit(const DatasetWidth width) {
        switch (width) {
            case DatasetWidth::U8:
                return 8;
            case DatasetWidth::U16:
                return 16;
            case DatasetWidth::U32:
                return 32;
        }
        return 32;
    }

    void radixSortCpuWithScratch(
        std::uint32_t* data,
        std::uint32_t* scratch,
        std::uint64_t count,
        int endBit) {
        if (!data || !scratch || count < 1 || endBit < 1) return;
    // Each pass we use 8 bits
    constexpr int RADIX_BITS = 8;
    constexpr int RADIX = 256;
    constexpr std::uint32_t MASK = RADIX - 1;

    std::uint64_t hist[RADIX];
    std::uint32_t* in = data;
    std::uint32_t* out = scratch;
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
    }

    class CpuMeasuredSorter final : public MeasuredSorter {
      public:
        bool prepare(
            const DatasetSpec& spec,
            const std::vector<std::uint32_t>& input,
            std::string&) override {
            original_ = input;
            working_ = input;
            scratch_.assign(input.size(), 0u);
            endBit_ = widthEndBit(spec.width);
            return true;
        }

        bool reset(std::string&) override {
            working_ = original_;
            return true;
        }

        bool runMeasured(double& elapsedMs, std::string&) override {
            const auto start = std::chrono::steady_clock::now();
            radixSortCpuWithScratch(
                working_.data(),
                scratch_.data(),
                static_cast<std::uint64_t>(working_.size()),
                endBit_);
            const auto stop = std::chrono::steady_clock::now();
            const std::chrono::duration<double, std::milli> elapsed = stop - start;
            elapsedMs = elapsed.count();
            return true;
        }

        bool fetchResult(std::vector<std::uint32_t>& output, std::string&) override {
            output = working_;
            return true;
        }

      private:
        std::vector<std::uint32_t> original_;
        std::vector<std::uint32_t> working_;
        std::vector<std::uint32_t> scratch_;
        int endBit_ = 32;
    };
}

void radixSortCpu(std::uint32_t* data, std::uint64_t count, int endBit) {
    if (!data || count < 1 || endBit < 1) return;
    std::vector<std::uint32_t> scratch(count, 0u);
    radixSortCpuWithScratch(data, scratch.data(), count, endBit);
    return;
}

void radixSortCpu(std::uint32_t* data, std::uint64_t count) {
    if (!data || count < 1 ) return;
    auto endBit = detectEndBit(data, count);
    radixSortCpu(data, count, endBit);
}

std::unique_ptr<MeasuredSorter> makeRadixSortCpuMeasured() {
    return std::make_unique<CpuMeasuredSorter>();
}
