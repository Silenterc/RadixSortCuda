#include "common.hpp"

#include "numberGenerator.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

static std::string makeFileName(const std::string& prefix, std::size_t index) {
  std::ostringstream out;
  out << prefix << "_" << std::setw(2) << std::setfill('0') << index << ".txt";
  return out.str();
}

static std::string makeSampleFileName(std::size_t sampleIndex) {
  std::ostringstream out;
  out << "s" << std::setw(4) << std::setfill('0') << sampleIndex << ".txt";
  return out.str();
}

bool generateNumberDatasets(
    const std::string& outputDir,
    std::uint64_t valuesPerFile,
    std::size_t filesPerType) {
  std::error_code ec;
  std::filesystem::create_directories(outputDir, ec);
  if (ec) {
    return false;
  }

  NumberGenerator generator;

  for (std::size_t i = 1; i <= filesPerType; ++i) {
    {
      std::ofstream stream(std::filesystem::path(outputDir) / makeFileName("u32", i));
      if (!stream || !generator.generate32bitToStream(stream, valuesPerFile)) {
        return false;
      }
    }

    {
      std::ofstream stream(std::filesystem::path(outputDir) / makeFileName("u16", i));
      if (!stream || !generator.generate16bitToStream(stream, valuesPerFile)) {
        return false;
      }
    }

    {
      std::ofstream stream(std::filesystem::path(outputDir) / makeFileName("u8", i));
      if (!stream || !generator.generate8bitToStream(stream, valuesPerFile)) {
        return false;
      }
    }

    {
      std::ofstream stream(std::filesystem::path(outputDir) / makeFileName("nearlySorted", i));
      if (!stream || !generator.generateNearlySortedToStream(stream, valuesPerFile)) {
        return false;
      }
    }

    {
      std::ofstream stream(std::filesystem::path(outputDir) / makeFileName("heavyHitter", i));
      if (!stream || !generator.generateHeavyHitterToStream(stream, valuesPerFile)) {
        return false;
      }
    }
  }

  return true;
}

bool generateAllDatasets(const std::string& rootDir) {
  struct WidthSpec {
    const char* dirName;
    int bits;
  };

  struct CountSpec {
    std::uint64_t value;
    const char* dirName;
  };

  constexpr std::size_t samplesPerCount = 10;
  const std::array<WidthSpec, 3> widthSpecs = {{
      {"u32", 32},
      {"u16", 16},
      {"u8", 8},
  }};
  const std::array<CountSpec, 5> countSpecs = {{
      {(1ULL << 18), "n2p18"},
      {(1ULL << 20), "n2p20"},
      {(1ULL << 22), "n2p22"},
      {(1ULL << 24), "n2p24"},
      {1000000ULL, "n1000000"},
  }};

  NumberGenerator generator;
  const std::filesystem::path baseDir = std::filesystem::path(rootDir) / "data";

  for (const WidthSpec& widthSpec : widthSpecs) {
    for (const CountSpec& countSpec : countSpecs) {
      const std::filesystem::path uniformDir =
          baseDir / widthSpec.dirName / "uniform" / countSpec.dirName;
      const std::filesystem::path nearlySortedDir =
          baseDir / widthSpec.dirName / "nearlySorted" / countSpec.dirName;
      const std::filesystem::path heavyHitterDir =
          baseDir / widthSpec.dirName / "heavyHitter" / countSpec.dirName;

      std::error_code ec;
      std::filesystem::create_directories(uniformDir, ec);
      if (ec) {
        return false;
      }
      std::filesystem::create_directories(nearlySortedDir, ec);
      if (ec) {
        return false;
      }
      std::filesystem::create_directories(heavyHitterDir, ec);
      if (ec) {
        return false;
      }

      for (std::size_t sampleIndex = 1; sampleIndex <= samplesPerCount; ++sampleIndex) {
        const std::string fileName = makeSampleFileName(sampleIndex);

        {
          std::ofstream stream(uniformDir / fileName);
          bool ok = false;
          if (widthSpec.bits == 32) {
            ok = generator.generate32bitToStream(stream, countSpec.value);
          } else if (widthSpec.bits == 16) {
            ok = generator.generate16bitToStream(stream, countSpec.value);
          } else {
            ok = generator.generate8bitToStream(stream, countSpec.value);
          }
          if (!stream || !ok) {
            return false;
          }
        }

        {
          std::ofstream stream(nearlySortedDir / fileName);
          if (!stream || !generator.generateNearlySortedToStream(stream, countSpec.value)) {
            return false;
          }
        }

        {
          std::ofstream stream(heavyHitterDir / fileName);
          if (!stream || !generator.generateHeavyHitterToStream(stream, countSpec.value)) {
            return false;
          }
        }
      }
    }
  }

  return true;
}
