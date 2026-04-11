#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

enum class DatasetWidth {
  U8,
  U16,
  U32,
};

enum class DatasetDistribution {
  Uniform,
  NearlySorted,
  HeavyHitter,
};

struct DatasetSpec {
  DatasetWidth width;
  DatasetDistribution distribution;
  std::string countTag;
  std::size_t sampleIndex;
};

class FileLoader {
  public:
    std::uint32_t* loadDataset(
        const std::filesystem::path& rootDir,
        const DatasetSpec& spec);
 
  private:
    static const char* widthDirectory(const DatasetWidth width);
    static const char* distributionDirectory(const DatasetDistribution distribution);
    static std::string sampleFileName(std::size_t sampleIndex);
    static bool allDigits(const std::string& value);
    static std::filesystem::path makeDatasetPath(
        const std::filesystem::path& rootDir,
        const DatasetSpec& spec);
    static std::filesystem::path resolveDatasetPath(
        const std::filesystem::path& rootDir,
        const DatasetSpec& spec);
    static std::uint64_t parseDatasetCount(const std::string& countTag);

    std::uint32_t* loadDatasetFile(
        const std::filesystem::path& datasetPath,
        std::uint64_t valueCount);
    std::uint32_t* loadFile(std::ifstream& stream, std::uint64_t count);
};
