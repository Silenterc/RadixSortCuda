#include "numberGenerator.hpp"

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
