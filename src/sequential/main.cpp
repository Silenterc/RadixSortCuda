#include <iostream>
#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include "../common/common.hpp"
#include "../common/numberGenerator.hpp"

namespace {

std::string makeSampleFileName(std::size_t sampleIndex) {
  char buffer[16];
  std::snprintf(buffer, sizeof(buffer), "s%04zu.txt", sampleIndex);
  return std::string(buffer);
}

bool generateAllDatasetsResumable(const std::string& rootDir) {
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
          const std::filesystem::path path = uniformDir / fileName;
          if (!std::filesystem::exists(path)) {
            std::ofstream stream(path);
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
        }

        {
          const std::filesystem::path path = nearlySortedDir / fileName;
          if (!std::filesystem::exists(path)) {
            std::ofstream stream(path);
            if (!stream || !generator.generateNearlySortedToStream(stream, countSpec.value)) {
              return false;
            }
          }
        }

        {
          const std::filesystem::path path = heavyHitterDir / fileName;
          if (!std::filesystem::exists(path)) {
            std::ofstream stream(path);
            if (!stream || !generator.generateHeavyHitterToStream(stream, countSpec.value)) {
              return false;
            }
          }
        }
      }
    }
  }

  return true;
}

} // namespace

int main() {
  return generateAllDatasetsResumable(".") ? 0 : 1;
}
