#pragma once
#include <cstdint>

/**
 * Sequential LSD Radix Sort implementation
 */
void radixSortCpu(std::uint64_t* data, std::uint64_t count);

void radixSortCpu(std::uint64_t* data, std::uint64_t count, int endBit);