#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#include "fileLoader.hpp"

struct BenchmarkConfig {
  DatasetSpec spec;
  std::filesystem::path rootDir = ".";
  std::size_t runs = 5;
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

using SortFn = void (*)(std::uint32_t*, std::uint64_t);

bool parseBenchmarkArgs(int argc, char** argv, BenchmarkConfig& out, std::string& error);

bool runBenchmark(
    const BenchmarkConfig& cfg,
    SortFn sortFn,
    const std::string& implLabel,
    BenchmarkReport& report,
    std::string& error);
