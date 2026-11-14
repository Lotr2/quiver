#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

#include "quiver/collection.hpp"

namespace quiver {
class Database {
 public:
  explicit Database(std::filesystem::path root);
  ~Database();

  std::shared_ptr<Collection> create_collection(CollectionConfig config);
  std::shared_ptr<Collection> collection(const std::string& name) const;
  bool drop_collection(const std::string& name);
  std::vector<std::string> collection_names() const;

  void checkpoint_all();

  const std::filesystem::path& root() const noexcept { return root_; }

 private:
  std::filesystem::path root_;
  mutable std::shared_mutex mutex_;
  std::map<std::string, std::shared_ptr<Collection>> collections_;
};
}  // namespace quiver
