#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace quiver {
using node_id = std::uint32_t;
inline constexpr node_id kInvalidNode = std::numeric_limits<node_id>::max();

enum class Metric : std::uint8_t { L2 = 0, InnerProduct = 1, Cosine = 2 };

std::string_view to_string(Metric metric) noexcept;
Metric metric_from_string(std::string_view name);

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class InvalidArgument : public Error {
 public:
  using Error::Error;
};

class NotFound : public Error {
 public:
  using Error::Error;
};

class AlreadyExists : public Error {
 public:
  using Error::Error;
};

class CorruptionError : public Error {
 public:
  using Error::Error;
};

struct Neighbor {
  node_id id;
  float distance;

  friend bool operator<(const Neighbor& a, const Neighbor& b) noexcept {
    return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
  }
};
}  // namespace quiver
