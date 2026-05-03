#include "numberGenerator.hpp"

#include <algorithm>
#include <limits>

namespace {

std::uint32_t maxValueForBits(const int bits) {
    if (bits <= 8) {
        return 0xFFu;
    }
    if (bits <= 16) {
        return 0xFFFFu;
    }
    return std::numeric_limits<std::uint32_t>::max();
}

}

bool NumberGenerator::generate32bitToStream(
    std::ofstream &stream, 
    uint64_t count, 
    char delimiter
) {
    std::uniform_int_distribution<std::uint32_t> dist;
    return generateToStream(stream, count, [&](uint64_t) { return dist(engine); }, delimiter);
}

bool NumberGenerator::generate16bitToStream(
    std::ofstream &stream, 
    uint64_t count, 
    char delimiter
) {
    std::uniform_int_distribution<std::uint32_t> dist(0, 0xFFFF);
    return generateToStream(stream, count, [&](uint64_t) { return dist(engine); }, delimiter);
}

bool NumberGenerator::generate8bitToStream(
    std::ofstream &stream, 
    uint64_t count, 
    char delimiter
) {
    std::uniform_int_distribution<std::uint32_t> dist(0, 0xFF);
    return generateToStream(stream, count, [&](uint64_t) { return dist(engine); }, delimiter);
}

bool NumberGenerator::generateNearlySortedToStream(std::ofstream &stream, uint64_t count, char delimiter, uint64_t noiseMax) {
    std::uniform_int_distribution<std::uint32_t> noise(0U, static_cast<std::uint32_t>(noiseMax));
    auto gen = [&](uint64_t i)
    { return static_cast<std::uint32_t>(i) + noise(engine); };
    return generateToStream(stream, count, gen, delimiter);
}

bool NumberGenerator::generateNearlySortedToStreamForBits(
    std::ofstream &stream,
    uint64_t count,
    int bits,
    char delimiter,
    uint64_t noiseMax
) {
    const auto maxValue = maxValueForBits(bits);
    const auto signedMaxValue = static_cast<std::int64_t>(maxValue);
    const auto signedNoiseMax = static_cast<std::int64_t>(noiseMax);
    std::uniform_int_distribution<std::int64_t> noise(-signedNoiseMax, signedNoiseMax);

    auto gen = [&](uint64_t i) {
        const auto scaledIndex = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(maxValue);
        const auto base = (count > 1)
            ? static_cast<std::uint32_t>(scaledIndex / (count - 1))
            : 0u;
        const auto candidate = static_cast<std::int64_t>(base) + noise(engine);
        const auto clamped = std::clamp<std::int64_t>(candidate, 0, signedMaxValue);
        return static_cast<std::uint32_t>(clamped);
    };

    return generateToStream(stream, count, gen, delimiter);
}

bool NumberGenerator::generateHeavyHitterToStream(
    std::ofstream &stream,
    uint64_t count,
    char delimiter,
    uint64_t numHotKeys
) {
    std::bernoulli_distribution pickHot(0.9);

    std::uniform_int_distribution<std::uint32_t> hot(0, static_cast<std::uint32_t>(numHotKeys - 1));
    std::uniform_int_distribution<std::uint32_t> cold;

    auto gen = [&](uint64_t)
    { return pickHot(engine) ? hot(engine) : cold(engine); };
    return generateToStream(stream, count, gen, delimiter);
}

bool NumberGenerator::generateHeavyHitterToStreamForBits(
    std::ofstream &stream,
    uint64_t count,
    int bits,
    char delimiter,
    uint64_t numHotKeys
) {
    const auto maxValue = maxValueForBits(bits);
    std::bernoulli_distribution pickHot(0.9);

    const auto hotUpper = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(numHotKeys - 1, static_cast<std::uint64_t>(maxValue)));
    std::uniform_int_distribution<std::uint32_t> hot(0, hotUpper);
    std::uniform_int_distribution<std::uint32_t> cold(0, maxValue);

    auto gen = [&](uint64_t)
    { return pickHot(engine) ? hot(engine) : cold(engine); };
    return generateToStream(stream, count, gen, delimiter);
}
