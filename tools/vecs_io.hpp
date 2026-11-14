#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace quiver::tools {
template <class T>
struct Matrix {
  std::vector<T> data;
  std::size_t rows = 0;
  std::size_t cols = 0;
  const T* row(std::size_t i) const { return data.data() + i * cols; }
};

Matrix<float> read_fvecs(const std::string& path, std::size_t limit = 0);
Matrix<std::int32_t> read_ivecs(const std::string& path, std::size_t limit = 0);
}  // namespace quiver::tools
