#pragma once

#include <cstddef>
#include <cstdint>

namespace quiver {
std::uint32_t crc32(const void* data, std::size_t size, std::uint32_t crc = 0) noexcept;
}
