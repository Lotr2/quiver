#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <vector>

#include "quiver/common.hpp"
#include "quiver/distance.hpp"

namespace quiver {
using NodeFilter = std::function<bool(node_id)>;

struct SearchStats {
  std::size_t distance_computations = 0;
  std::size_t visited_nodes = 0;
};

class HnswIndex {
 public:
  struct Params {
    std::size_t dim = 0;
    Metric metric = Metric::L2;
    std::size_t M = 16;
    std::size_t ef_construction = 200;
    std::size_t initial_capacity = 1024;
    std::uint64_t seed = 42;
  };

  struct Info {
    std::size_t size = 0;
    std::size_t deleted = 0;
    std::size_t capacity = 0;
    int max_level = -1;
    double avg_degree_layer0 = 0.0;
    std::size_t memory_bytes = 0;
  };

  explicit HnswIndex(Params params);
  ~HnswIndex();
  HnswIndex(const HnswIndex&) = delete;
  HnswIndex& operator=(const HnswIndex&) = delete;

  node_id add(const float* vector);

  std::vector<node_id> add_batch(const float* vectors, std::size_t count, std::size_t threads = 0);

  std::vector<Neighbor> search(const float* query, std::size_t k, std::size_t ef,
                               const NodeFilter* filter = nullptr,
                               SearchStats* stats = nullptr) const;

  std::vector<Neighbor> search_exact(const float* query, std::size_t k,
                                     const std::vector<node_id>& candidates) const;

  void mark_deleted(node_id id);
  bool is_deleted(node_id id) const;

  const float* vector(node_id id) const;
  void copy_vector(node_id id, float* out) const;

  std::size_t size() const noexcept { return count_.load(std::memory_order_acquire); }
  std::size_t live_size() const noexcept { return size() - deleted_count_.load(); }
  std::size_t dim() const noexcept { return params_.dim; }
  const Params& params() const noexcept { return params_; }
  Info info() const;

  void save(std::ostream& out) const;
  static std::unique_ptr<HnswIndex> load(std::istream& in);

 private:
  class VisitedPool;
  struct Candidate {
    float distance;
    node_id id;
  };

  int random_level();
  void reserve_locked(std::size_t capacity);
  void insert_node(node_id id, const float* vector);
  std::mutex& lock_for(node_id id) const noexcept;

  std::uint32_t* links0(node_id id) const noexcept;
  std::uint32_t* links(node_id id, int level) const noexcept;
  std::size_t max_links(int level) const noexcept { return level == 0 ? max_m0_ : max_m_; }

  node_id greedy_closest(const float* query, node_id entry, int level, SearchStats* stats) const;

  std::vector<Candidate> search_layer(const float* query, node_id entry, std::size_t ef,
                                      int level, bool skip_deleted, const NodeFilter* admit,
                                      SearchStats* stats) const;

  std::vector<Candidate> select_neighbors(std::vector<Candidate> candidates, std::size_t m) const;

  void connect(node_id id, int level, const std::vector<Candidate>& neighbors);

  Params params_;
  DistanceFn distance_;
  std::size_t max_m_;
  std::size_t max_m0_;
  double level_mult_;

  std::size_t capacity_ = 0;
  std::unique_ptr<float[]> vectors_;
  std::vector<std::uint32_t> links0_;
  std::vector<std::unique_ptr<std::uint32_t[]>> upper_links_;
  std::vector<std::int8_t> levels_;
  std::unique_ptr<std::atomic<std::uint8_t>[]> deleted_;

  std::atomic<std::size_t> count_{0};
  std::atomic<std::size_t> deleted_count_{0};

  mutable std::shared_mutex resize_mutex_;
  std::mutex alloc_mutex_;
  std::mutex entry_mutex_;
  node_id entry_point_ = kInvalidNode;
  int max_level_ = -1;
  std::atomic<std::uint64_t> entry_snapshot_;
  void publish_entry() noexcept;
  std::pair<node_id, int> load_entry() const noexcept;

  static constexpr std::size_t kLockStripes = 4096;
  std::unique_ptr<std::mutex[]> link_locks_;

  std::mutex rng_mutex_;
  std::mt19937_64 rng_;

  std::unique_ptr<VisitedPool> visited_pool_;
};
}
