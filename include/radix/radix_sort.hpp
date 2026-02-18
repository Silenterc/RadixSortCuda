#pragma once

#include <cstdint>
#include <vector>

namespace radix {

void radix_sort_cpu(std::vector<std::uint32_t>& data);
void radix_sort_cuda(std::vector<std::uint32_t>& data);

}  // namespace radix
