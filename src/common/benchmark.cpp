#include "benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <iostream>
#include <optional>
#include <sstream>
#include <vector>

namespace {

struct LoadedDataset {
  DatasetSpec spec;
  std::filesystem::path path;
  std::vector<std::uint32_t> values;
};

const char* widthToString(const DatasetWidth width) {
  switch (width) {
    case DatasetWidth::U8:
      return "u8";
    case DatasetWidth::U16:
      return "u16";
    case DatasetWidth::U32:
      return "u32";
  }
  return "unknown";
}

const char* distributionToString(const DatasetDistribution dist) {
  switch (dist) {
    case DatasetDistribution::Uniform:
      return "uniform";
    case DatasetDistribution::NearlySorted:
      return "nearlySorted";
    case DatasetDistribution::HeavyHitter:
      return "heavyHitter";
  }
  return "unknown";
}

bool parseWidth(const std::string& value, DatasetWidth& out) {
  if (value == "u8") {
    out = DatasetWidth::U8;
    return true;
  }
  if (value == "u16") {
    out = DatasetWidth::U16;
    return true;
  }
  if (value == "u32") {
    out = DatasetWidth::U32;
    return true;
  }
  return false;
}

bool parseDistribution(const std::string& value, DatasetDistribution& out) {
  if (value == "uniform") {
    out = DatasetDistribution::Uniform;
    return true;
  }
  if (value == "nearlySorted") {
    out = DatasetDistribution::NearlySorted;
    return true;
  }
  if (value == "heavyHitter") {
    out = DatasetDistribution::HeavyHitter;
    return true;
  }
  return false;
}

bool allDigits(const std::string& value) {
  if (value.empty()) {
    return false;
  }
  for (char ch : value) {
    if (ch < '0' || ch > '9') {
      return false;
    }
  }
  return true;
}

std::uint64_t parseDatasetCount(const std::string& countTag) {
  if (countTag.size() < 2 || countTag[0] != 'n') {
    return 0;
  }

  const std::string countPart = countTag.substr(1);
  if (countPart.rfind("2p", 0) == 0) {
    const std::string exponentPart = countPart.substr(2);
    if (!allDigits(exponentPart)) {
      return 0;
    }

    std::uint64_t exponent = 0;
    for (char ch : exponentPart) {
      exponent = exponent * 10 + static_cast<std::uint64_t>(ch - '0');
    }
    if (exponent >= 64) {
      return 0;
    }
    return (1ULL << exponent);
  }

  if (!allDigits(countPart)) {
    return 0;
  }

  std::uint64_t result = 0;
  for (char ch : countPart) {
    result = result * 10 + static_cast<std::uint64_t>(ch - '0');
  }
  return result;
}

std::filesystem::path makeDatasetPath(
    const std::filesystem::path& rootDir,
    const DatasetSpec& spec) {
  std::ostringstream out;
  out << "s" << std::setw(4) << std::setfill('0') << spec.sampleIndex << ".txt";
  return rootDir / "data" / widthToString(spec.width) /
         distributionToString(spec.distribution) / spec.countTag / out.str();
}

std::filesystem::path resolveDatasetPath(
    const std::filesystem::path& rootDir,
    const DatasetSpec& spec) {
  const std::filesystem::path requestedPath = makeDatasetPath(rootDir, spec);
  if (std::filesystem::exists(requestedPath)) {
    return requestedPath;
  }

  std::filesystem::path current = std::filesystem::current_path();
  while (true) {
    const std::filesystem::path candidate = makeDatasetPath(current, spec);
    if (std::filesystem::exists(candidate)) {
      return candidate;
    }

    const std::filesystem::path parent = current.parent_path();
    if (parent == current) {
      break;
    }
    current = parent;
  }

  return requestedPath;
}

std::optional<LoadedDataset> loadDatasetOwned(
    const std::filesystem::path& rootDir,
    const DatasetSpec& spec,
    std::string& error) {
  const std::uint64_t count = parseDatasetCount(spec.countTag);
  if (count == 0) {
    error = "Invalid count tag: " + spec.countTag;
    return std::nullopt;
  }

  FileLoader loader;
  std::uint32_t* data = loader.loadDataset(rootDir, spec);
  if (!data) {
    error = "Failed to load dataset file: " + resolveDatasetPath(rootDir, spec).string();
    return std::nullopt;
  }

  std::vector<std::uint32_t> values(data, data + count);
  delete[] data;

  LoadedDataset dataset;
  dataset.spec = spec;
  dataset.path = resolveDatasetPath(rootDir, spec);
  dataset.values = std::move(values);
  return dataset;
}

bool isSorted(const std::vector<std::uint32_t>& values) {
  if (values.size() < 2) {
    return true;
  }
  return std::is_sorted(values.begin(), values.end());
}

std::string usageString() {
  std::ostringstream out;
  out << "Usage:\n"
      << "  --root <path>            Root directory (default: .)\n"
      << "  --width <u8|u16|u32>      Dataset width (default: u32)\n"
      << "  --distribution <name>    uniform | nearlySorted | heavyHitter (default: uniform)\n"
      << "  --count <tag>            Dataset count tag, e.g. n2p24 or n1000000 (default: n2p20)\n"
      << "  --sample <index>         Dataset sample index (default: 1)\n"
      << "  --runs <n>               Timed runs (default: 5)\n"
      << "  --warmup <n>             Warmup runs (default: 1)\n"
      << "  --compact-csv            Output a single CSV summary row\n"
      << "  --no-verify              Skip sortedness check\n"
      << "  --help                   Show this help\n"
      << "Positional fallback:\n"
      << "  <count>                  If provided without flags, treated as count tag or number\n";
  return out.str();
}

bool parseUnsignedArg(const char* value, std::size_t& out) {
  try {
    std::string str(value);
    std::size_t idx = 0;
    unsigned long long parsed = std::stoull(str, &idx, 10);
    if (idx != str.size()) {
      return false;
    }
    out = static_cast<std::size_t>(parsed);
    return true;
  } catch (...) {
    return false;
  }
}

} // namespace

bool parseBenchmarkArgs(int argc, char** argv, BenchmarkConfig& out, std::string& error) {
  out.spec.width = DatasetWidth::U32;
  out.spec.distribution = DatasetDistribution::Uniform;
  out.spec.countTag = "n2p20";
  out.spec.sampleIndex = 1;
  out.rootDir = ".";
  out.runs = 5;
  out.warmup = 1;
  out.verify = true;

  bool countSet = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--help") {
      out.showHelp = true;
      error = usageString();
      return true;
    }
    if (arg == "--compact-csv") {
      out.compactCsv = true;
      continue;
    }
    if (arg == "--no-verify") {
      out.verify = false;
      continue;
    }
    if (arg.rfind("--", 0) == 0) {
      if (i + 1 >= argc) {
        error = "Missing value for " + arg + "\n" + usageString();
        return false;
      }
      const std::string value(argv[++i]);
      if (arg == "--root") {
        out.rootDir = value;
      } else if (arg == "--width") {
        if (!parseWidth(value, out.spec.width)) {
          error = "Invalid width: " + value + "\n" + usageString();
          return false;
        }
      } else if (arg == "--distribution") {
        if (!parseDistribution(value, out.spec.distribution)) {
          error = "Invalid distribution: " + value + "\n" + usageString();
          return false;
        }
      } else if (arg == "--count") {
        out.spec.countTag = value;
        countSet = true;
      } else if (arg == "--sample") {
        std::size_t sample = 0;
        if (!parseUnsignedArg(value.c_str(), sample) || sample == 0) {
          error = "Invalid sample index: " + value + "\n" + usageString();
          return false;
        }
        out.spec.sampleIndex = sample;
      } else if (arg == "--runs") {
        std::size_t runs = 0;
        if (!parseUnsignedArg(value.c_str(), runs) || runs == 0) {
          error = "Invalid runs count: " + value + "\n" + usageString();
          return false;
        }
        out.runs = runs;
      } else if (arg == "--warmup") {
        std::size_t warmup = 0;
        if (!parseUnsignedArg(value.c_str(), warmup)) {
          error = "Invalid warmup count: " + value + "\n" + usageString();
          return false;
        }
        out.warmup = warmup;
      } else {
        error = "Unknown option: " + arg + "\n" + usageString();
        return false;
      }
    } else if (!countSet) {
      if (!arg.empty() && arg[0] == 'n') {
        out.spec.countTag = arg;
      } else if (allDigits(arg)) {
        out.spec.countTag = "n" + arg;
      } else {
        error = "Invalid positional argument: " + arg + "\n" + usageString();
        return false;
      }
      countSet = true;
    } else {
      error = "Unexpected extra argument: " + arg + "\n" + usageString();
      return false;
    }
  }

  if (out.spec.sampleIndex == 0) {
    error = "Sample index must be >= 1\n" + usageString();
    return false;
  }

  return true;
}

bool runBenchmark(
    const BenchmarkConfig& cfg,
    SortFn sortFn,
    const std::string& implLabel,
    BenchmarkReport& report,
    std::string& error) {
  if (!sortFn) {
    error = "Sort function is null";
    return false;
  }

  auto datasetOpt = loadDatasetOwned(cfg.rootDir, cfg.spec, error);
  if (!datasetOpt) {
    return false;
  }
  const LoadedDataset& dataset = *datasetOpt;

  std::vector<double> timings;
  timings.reserve(cfg.runs);

  for (std::size_t run = 0; run < cfg.warmup + cfg.runs; ++run) {
    std::vector<std::uint32_t> working = dataset.values;
    const auto start = std::chrono::steady_clock::now();
    sortFn(working.data(), static_cast<std::uint64_t>(working.size()));
    const auto stop = std::chrono::steady_clock::now();

    if (cfg.verify && !isSorted(working)) {
      error = "Sortedness check failed";
      return false;
    }

    if (run >= cfg.warmup) {
      const std::chrono::duration<double, std::milli> elapsed = stop - start;
      timings.push_back(elapsed.count());
    }
  }

  if (timings.empty()) {
    error = "No timings collected";
    return false;
  }

  std::vector<double> sorted = timings;
  std::sort(sorted.begin(), sorted.end());

  const double minMs = sorted.front();
  const double maxMs = sorted.back();
  const double meanMs = std::accumulate(sorted.begin(), sorted.end(), 0.0) /
                        static_cast<double>(sorted.size());

  double medianMs = 0.0;
  const std::size_t mid = sorted.size() / 2;
  if (sorted.size() % 2 == 0) {
    medianMs = (sorted[mid - 1] + sorted[mid]) / 2.0;
  } else {
    medianMs = sorted[mid];
  }

  report.count = dataset.values.size();
  report.min_ms = minMs;
  report.max_ms = maxMs;
  report.mean_ms = meanMs;
  report.median_ms = medianMs;
  report.datasetPath = dataset.path;

  std::cout << std::fixed << std::setprecision(3);
  if (cfg.compactCsv) {
    std::cout << implLabel
              << "," << widthToString(cfg.spec.width)
              << "," << distributionToString(cfg.spec.distribution)
              << "," << cfg.spec.countTag
              << "," << cfg.spec.sampleIndex
              << "," << cfg.runs
              << "," << cfg.warmup
              << "," << report.min_ms
              << "," << report.median_ms
              << "," << report.mean_ms
              << "," << report.max_ms
              << "\n";
  } else {
    std::cout << "impl=" << implLabel
              << ",width=" << widthToString(cfg.spec.width)
              << ",distribution=" << distributionToString(cfg.spec.distribution)
              << ",count=" << cfg.spec.countTag
              << ",sample=" << cfg.spec.sampleIndex
              << ",runs=" << cfg.runs
              << ",warmup=" << cfg.warmup
              << ",min_ms=" << report.min_ms
              << ",median_ms=" << report.median_ms
              << ",mean_ms=" << report.mean_ms
              << ",max_ms=" << report.max_ms
              << "\n";
  }

  return true;
}
