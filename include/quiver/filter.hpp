#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace quiver {
class Filter {
 public:
  struct Clause {
    std::string field;
    std::vector<std::string> values;
  };

  static Filter parse(const nlohmann::json& spec);

  bool matches(const nlohmann::json& metadata) const;

  const std::vector<Clause>& clauses() const noexcept { return clauses_; }
  bool empty() const noexcept { return clauses_.empty(); }

  static std::string canonical(const nlohmann::json& value);
  static bool is_indexable(const nlohmann::json& value) noexcept;

 private:
  std::vector<Clause> clauses_;
};
}  // namespace quiver
