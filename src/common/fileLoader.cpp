#include "fileLoader.hpp"

#include <filesystem>
#include <iomanip>
#include <sstream>

const char* FileLoader::widthDirectory(const DatasetWidth width) {
  switch (width) {
    case DatasetWidth::U8:
      return "u8";
    case DatasetWidth::U16:
      return "u16";
    case DatasetWidth::U64:
      return "u64";
  }
  return "";
}

const char* FileLoader::distributionDirectory(const DatasetDistribution distribution) {
  switch (distribution) {
    case DatasetDistribution::Uniform:
      return "uniform";
    case DatasetDistribution::NearlySorted:
      return "nearlySorted";
    case DatasetDistribution::HeavyHitter:
      return "heavyHitter";
  }
  return "";
}

std::string FileLoader::sampleFileName(const std::size_t sampleIndex) {
  std::ostringstream out;
  out << "s" << std::setw(4) << std::setfill('0') << sampleIndex << ".txt";
  return out.str();
}

bool FileLoader::allDigits(const std::string& value) {
  if (value.empty()) {
    return false;
  }
  for (const char ch : value) {
    if (ch < '0' || ch > '9') {
      return false;
    }
  }
  return true;
}

std::filesystem::path FileLoader::makeDatasetPath(
    const std::filesystem::path& rootDir,
    const DatasetSpec& spec) {
  return rootDir / "data" / widthDirectory(spec.width) /
         distributionDirectory(spec.distribution) / spec.countTag /
         sampleFileName(spec.sampleIndex);
}

std::filesystem::path FileLoader::resolveDatasetPath(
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

std::uint64_t FileLoader::parseDatasetCount(const std::string& countTag) {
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
    for (const char ch : exponentPart) {
      const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
      exponent = exponent * 10 + digit;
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
  for (const char ch : countPart) {
    const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
    result = result * 10 + digit;
  }
  return result;
}

std::uint64_t* FileLoader::loadFile(std::ifstream& stream, const std::uint64_t count) {
  if (count < 1 || !stream) return nullptr;
  std::uint64_t* toBeRet = new std::uint64_t[count];
  char delim;

  for (std::uint64_t i = 0; i < count - 1; i++) {
    if (!(stream >> toBeRet[i] >> delim)) {
      delete[] toBeRet;
      return nullptr;
    }
  }
  if (!(stream >> toBeRet[count - 1])) {
    delete[] toBeRet;
    return nullptr;
  }
  return toBeRet;
}

std::uint64_t* FileLoader::loadDatasetFile(
    const std::filesystem::path& datasetPath,
    const std::uint64_t valueCount) {
  if (valueCount == 0) {
    return nullptr;
  }

  std::ifstream stream(datasetPath);
  if (!stream) {
    return nullptr;
  }

  return loadFile(stream, valueCount);
}

std::uint64_t* FileLoader::loadDataset(
    const std::filesystem::path& rootDir,
    const DatasetSpec& spec) {
  if (spec.sampleIndex == 0) {
    return nullptr;
  }

  const std::uint64_t valueCount = parseDatasetCount(spec.countTag);
  if (valueCount == 0) {
    return nullptr;
  }

  return loadDatasetFile(resolveDatasetPath(rootDir, spec), valueCount);
}
