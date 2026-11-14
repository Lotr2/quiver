#pragma once

#include <cstddef>
#include <string_view>

#include "quiver/common.hpp"

namespace quiver {
using DistanceFn = float (*)(const float* a, const float* b, std::size_t dim) noexcept;

enum class SimdLevel { Scalar, AVX2 };

SimdLevel detected_simd_level() noexcept;
std::string_view to_string(SimdLevel level) noexcept;

namespace kernels {
float l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept;
float dot_scalar(const float* a, const float* b, std::size_t dim) noexcept;
#if defined(__x86_64__) || defined(_M_X64)
float l2_squared_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float dot_avx2(const float* a, const float* b, std::size_t dim) noexcept;
#endif
}  // namespace kernels

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
float dot(const float* a, const float* b, std::size_t dim) noexcept;

DistanceFn distance_function(Metric metric) noexcept;

void normalize(float* v, std::size_t dim) noexcept;
}  // namespace quiver
