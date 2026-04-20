#include <iostream>
#include <string>

#include "../common/benchmark.hpp"
#include "radixSortCpu.hpp"

int main(int argc, char** argv) {
  BenchmarkConfig cfg;
  std::string error;
  if (!parseBenchmarkArgs(argc, argv, cfg, error)) {
    std::cerr << error;
    return 1;
  }
  if (cfg.showHelp) {
    std::cout << error;
    return 0;
  }

  BenchmarkReport report;
  auto sorter = makeRadixSortCpuMeasured();
  if (!runBenchmark(cfg, *sorter, "cpu", report, error)) {
    std::cerr << error << "\n";
    return 1;
  }

  return 0;
}
