#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>

#include "fileLoader.hpp"
#include "radixSortCpu.hpp"

bool isSorted(const std::uint32_t* data, std::uint64_t count) {
    if (data == nullptr || count < 2) return true;

    for (std::uint64_t i = 1; i < count; i++) {
        if (data[i - 1] > data[i]) {
            return false;
        }
    }
    return true;
}

struct RadixSortDatasetCase {
    DatasetSpec spec;
    std::uint64_t count;
};

bool testRadixSortCpuDatasetsLoadAndSort() {
    FileLoader loader;
    const std::filesystem::path rootDir = ".";
    const std::array<RadixSortDatasetCase, 10> cases = {{
        {{DatasetWidth::U32, DatasetDistribution::Uniform, "n2p18", 1}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::Uniform, "n2p18", 2}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::HeavyHitter, "n2p18", 3}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::HeavyHitter, "n2p18", 4}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::NearlySorted, "n2p18", 5}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::NearlySorted, "n2p18", 6}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::HeavyHitter, "n2p22", 7}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::HeavyHitter, "n2p24", 8}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::Uniform, "n2p18", 9}, (1ULL << 18)},
        {{DatasetWidth::U32, DatasetDistribution::Uniform, "n2p18", 10}, (1ULL << 18)},
    }};

    for (std::size_t i = 0; i < cases.size(); i++) {
        const auto& testCase = cases[i];
        std::uint32_t* data = loader.loadDataset(rootDir, testCase.spec);
        if (!data) {
            std::cerr << "Failed to load dataset case #" << (i + 1) << "\n";
            return false;
        }

        radixSortCpu(data, testCase.count, 32);
        const bool sorted = isSorted(data, testCase.count);
        delete[] data;

        if (!sorted) {
            std::cerr << "Dataset case #" << (i + 1) << " is not sorted\n";
            return false;
        }
    }
    return true;
}

int main() {
    if (!testRadixSortCpuDatasetsLoadAndSort()) {
        std::cerr << "testRadixSortCpuDatasetsLoadAndSort failed\n";
        return 1;
    }

    return 0;
}
