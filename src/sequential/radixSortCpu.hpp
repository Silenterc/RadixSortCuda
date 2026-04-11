#pragma once
#include <cstdint>

/**
 * Sequential LSD Radix Sort implementation
 */
void radixSortCpu(std::uint32_t* data, std::uint64_t count);

void radixSortCpu(std::uint32_t* data, std::uint64_t count, int endBit);
