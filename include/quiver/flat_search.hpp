#pragma once

#include <cstddef>
#include <vector>

#include "quiver/common.hpp"

namespace quiver {
std::vector<std::vector<node_id>> exact_knn(const float* data, std::size_t n, const float* queries,
                                            std::size_t nq, std::size_t dim, std::size_t k, Metric metric,
                                            std::size_t threads = 0);

double recall_at_k(const std::vector<std::vector<node_id>>& truth,
                   const std::vector<std::vector<node_id>>& found, std::size_t k);
}  // namespace quiver
