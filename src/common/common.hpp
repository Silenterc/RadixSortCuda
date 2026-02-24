#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

bool generateNumberDatasets(
    const std::string& outputDir,
    std::uint64_t valuesPerFile,
    std::size_t filesPerType = 10
);

bool generateAllDatasets(const std::string& rootDir);
