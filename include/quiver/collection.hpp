#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "quiver/filter.hpp"
#include "quiver/hnsw_index.hpp"
#include "quiver/wal.hpp"

namespace quiver {
struct CollectionConfig {
  std::string name;
  std::size_t dim = 0;
  Metric metric = Metric::Cosine;
  std::size_t M = 16;
  std::size_t ef_construction = 200;
  std::size_t ef_search = 64;
  SyncMode sync = SyncMode::Fsync;
  std::uint64_t checkpoint_wal_bytes = 64ull << 20;
  std::size_t insert_threads = 0;

  nlohmann::json to_json() const;
  static CollectionConfig from_json(const nlohmann::json& j);
  void validate() const;
};

struct Point {
  std::string id;
  std::vector<float> vector;
  nlohmann::json metadata = nlohmann::json::object();
};

struct SearchOptions {
  std::size_t k = 10;
  std::size_t ef = 0;
  std::optional<Filter> filter;
  bool include_vectors = false;
  bool include_metadata = true;
};

struct QueryPlan {
  enum class Strategy { Graph, FilteredGraph, ExactScan };
  Strategy strategy = Strategy::Graph;
  std::size_t candidates = 0;
  std::size_t distance_computations = 0;
};
std::string_view to_string(QueryPlan::Strategy strategy) noexcept;

struct Hit {
  std::string id;
  float score = 0.f;
  nlohmann::json metadata;
  std::vector<float> vector;
};

struct SearchResult {
  std::vector<Hit> hits;
  QueryPlan plan;
};

struct CollectionInfo {
  CollectionConfig config;
  std::size_t points = 0;
  std::size_t tombstones = 0;
  std::uint64_t wal_bytes = 0;
  std::uint64_t last_lsn = 0;
  std::uint64_t checkpoint_lsn = 0;
  HnswIndex::Info index;
};

class Collection {
 public:
  static std::unique_ptr<Collection> create(const std::filesystem::path& dir, CollectionConfig config);
  static std::unique_ptr<Collection> open(const std::filesystem::path& dir);
  ~Collection();

  std::size_t upsert(const std::vector<Point>& points);
  std::size_t remove(const std::vector<std::string>& ids);

  SearchResult search(const float* query, std::size_t query_dim, const SearchOptions& options) const;
  std::optional<Point> get(const std::string& id) const;

  void checkpoint();
  void compact();
  void close();

  CollectionInfo info() const;
  const CollectionConfig& config() const noexcept { return config_; }
  const std::filesystem::path& directory() const noexcept { return dir_; }

  struct RecoveryStats {
    bool from_snapshot = false;
    std::size_t wal_records_replayed = 0;
    bool wal_tail_truncated = false;
  };
  const RecoveryStats& recovery() const noexcept { return recovery_; }

 private:
  Collection(std::filesystem::path dir, CollectionConfig config);

  void ensure_open() const;
  void apply_upsert(const std::vector<Point>& points);
  void apply_remove(const std::vector<std::string>& ids);
  void apply_record(std::string_view payload);
  void index_metadata(node_id node, const nlohmann::json& metadata);
  std::vector<node_id> filter_candidates(const Filter& filter) const;
  void checkpoint_locked();
  void write_snapshot() const;
  void load_snapshot();
  float to_score(float distance) const noexcept;

  std::filesystem::path dir_;
  CollectionConfig config_;
  mutable std::shared_mutex mutex_;
  bool closed_ = false;

  std::unique_ptr<HnswIndex> index_;
  std::vector<std::string> ids_;
  std::vector<nlohmann::json> metadata_;
  std::vector<std::uint8_t> alive_;
  std::unordered_map<std::string, node_id> nodes_;
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<node_id>>> postings_;

  std::unique_ptr<WalWriter> wal_;
  std::uint64_t last_lsn_ = 0;
  std::uint64_t checkpoint_lsn_ = 0;
  RecoveryStats recovery_;
};
}  // namespace quiver
