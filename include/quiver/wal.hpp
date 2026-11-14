#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string_view>

namespace quiver {
enum class SyncMode {
  Flush,
  Fsync,
};

std::string_view to_string(SyncMode mode) noexcept;
SyncMode sync_mode_from_string(std::string_view name);

class WalWriter {
 public:
  WalWriter(std::filesystem::path path, SyncMode mode);
  ~WalWriter();
  WalWriter(const WalWriter&) = delete;
  WalWriter& operator=(const WalWriter&) = delete;

  void append(std::uint64_t lsn, std::string_view payload);
  void reset();
  void close() noexcept;

  std::uint64_t size_bytes() const noexcept { return size_; }
  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
  SyncMode mode_;
  std::FILE* file_ = nullptr;
  std::uint64_t size_ = 0;
};

struct WalReplayResult {
  std::size_t records = 0;
  std::uint64_t last_lsn = 0;
  std::uint64_t valid_bytes = 0;
  bool truncated_tail = false;
};

WalReplayResult replay_wal(const std::filesystem::path& path,
                           const std::function<void(std::uint64_t lsn, std::string_view payload)>& apply);
}  // namespace quiver
