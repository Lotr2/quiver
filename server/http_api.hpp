#pragma once

#include <functional>
#include <string>

#include "metrics.hpp"
#include "quiver/database.hpp"

namespace httplib {
class Server;
struct Request;
struct Response;
}  // namespace httplib

namespace quiver {
class HttpApi {
 public:
  explicit HttpApi(Database& db) : db_(db) {}

  void register_routes(httplib::Server& server);
  Metrics& metrics() noexcept { return metrics_; }

 private:
  using Handler = std::function<void(const httplib::Request&, httplib::Response&)>;
  Handler instrument(std::string route, Handler handler);

  Database& db_;
  Metrics metrics_;
};
}  // namespace quiver
