#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "fileLoader.hpp"

struct BenchmarkConfig {
  DatasetSpec spec;
  std::filesystem::path rootDir = ".";
  std::size_t runs = 3;
  std::size_t warmup = 1;
  bool verify = true;
  bool showHelp = false;
  bool compactCsv = false;
};

struct BenchmarkReport {
  std::size_t count = 0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double mean_ms = 0.0;
  double median_ms = 0.0;
  std::filesystem::path datasetPath;
};

class MeasuredSorter {
  public:
    virtual ~MeasuredSorter() = default;

    virtual bool prepare(
        const DatasetSpec& spec,
        const std::vector<std::uint32_t>& input,
        std::string& error) = 0;
    virtual bool reset(std::string& error) = 0;
    virtual bool runMeasured(double& elapsedMs, std::string& error) = 0;
    virtual bool fetchResult(std::vector<std::uint32_t>& output, std::string& error) = 0;
};

bool parseBenchmarkArgs(int argc, char** argv, BenchmarkConfig& out, std::string& error);

bool runBenchmark(
    const BenchmarkConfig& cfg,
    MeasuredSorter& sorter,
    const std::string& implLabel,
    BenchmarkReport& report,
    std::string& error);
