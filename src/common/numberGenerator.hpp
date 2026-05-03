#pragma once
#include <cstdint>
#include <ctime>
#include <random>
#include <iostream>
#include <fstream>

class NumberGenerator {
    private:
        std::mt19937_64 engine;
    public:
        NumberGenerator(): engine(std::time(nullptr)){}

        template <class Generator>
        bool generateToStream(
            std::ofstream &stream, 
            uint64_t count, 
            Generator&& gen,
            char delimiter = ';'
        );

        bool generate32bitToStream(
            std::ofstream &stream, 
            uint64_t count, 
            char delimiter = ';'
        );

        bool generate16bitToStream(
            std::ofstream &stream, 
            uint64_t count, 
            char delimiter = ';' 
        );

        bool generate8bitToStream(
            std::ofstream &stream, 
            uint64_t count, 
            char delimiter = ';' 
        );

        bool generateNearlySortedToStream(
            std::ofstream &stream, 
            uint64_t count, 
            char delimiter = ';' ,
            uint64_t noiseMax = 15
        );

        bool generateNearlySortedToStreamForBits(
            std::ofstream &stream,
            uint64_t count,
            int bits,
            char delimiter = ';',
            uint64_t noiseMax = 15
        );

        /**
         * A lot of duplicate elements, difficult for Radix Sort
         * 90% elements come from numHotKeys distinct values, 10% are random 32-bit values
         */
        bool generateHeavyHitterToStream(
            std::ofstream &stream, 
            uint64_t count, 
            char delimiter = ';' ,
            uint64_t numHotkeys = 16
        );

        bool generateHeavyHitterToStreamForBits(
            std::ofstream &stream,
            uint64_t count,
            int bits,
            char delimiter = ';',
            uint64_t numHotkeys = 16
        );
};

template <class Generator>
bool NumberGenerator::generateToStream(
    std::ofstream &stream, 
    uint64_t count, 
    Generator&& gen,
    char delimiter
) {
    if (!stream) return false;

    for (uint64_t i = 0; i < count; i++) {
        stream << gen(i);
        if (i + 1 < count) {
            stream << delimiter;
        }
    }
    return stream.good();
}
