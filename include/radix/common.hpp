#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace radix {

std::vector<std::uint32_t> make_random_data(std::size_t count, std::uint32_t seed);
bool is_sorted_non_decreasing(const std::vector<std::uint32_t>& data);
std::size_t parse_count_or_default(int argc, char** argv, std::size_t default_count);

}  // namespace radix
