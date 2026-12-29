// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#pragma once

#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include <KokkosComm/concepts.hpp>
#include <KokkosComm/fwd.hpp>
#include "rccl_space.hpp"

#include "impl/error_handling.hpp"

namespace KokkosComm {

/// @brief Request specialization for the RCCL communication space.
template <>
class Request<Experimental::RcclSpace> {
 public:
  using communication_space = Experimental::RcclSpace;
  using request_type        = Experimental::RcclSpace::request_type;
  using rank_type           = Experimental::RcclSpace::rank_type;

  /// @brief Constructs a `Request`.
  explicit Request() noexcept : request_(nullptr) {}

  /// @brief Implementation hook: records completion on a stream owned by the current HIP device.
  /// Requires no event to be owned. Applications and completion callbacks must not call this hook.
  /// The RCCL backend uses one device per process; the calling thread must have that device current.
  auto capture_stream_state(hipStream_t stream) noexcept -> void {
    rccl::fail_if(request_ != nullptr, "KokkosComm::Request::capture_stream_state: request is active");
    hipEvent_t event = nullptr;
    rccl::fail_if(
        hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess,
        "KokkosComm::Request::capture_stream_state: event creation failed"
    );
    rccl::fail_if(
        hipEventRecord(event, stream) != hipSuccess, "KokkosComm::Request::capture_stream_state: event recording failed"
    );
    request_ = event;
  }

  /// @brief Requires explicit completion before destruction; never waits or destroys an active event.
  ~Request() noexcept {
    rccl::fail_if(request_ != nullptr || !callbacks_.empty(), "KokkosComm::Request: destruction requires completion");
  };

  /// @brief Copy constructor is deleted because a `Request` can only be moved.
  Request(const Request&) = delete;
  /// @brief Copy assignment operator is deleted because a `Request` can only be moved.
  auto operator=(const Request&) -> Request& = delete;
  /// @brief Move constructor.
  Request(Request&& other) noexcept
      : request_(std::exchange(other.request_, nullptr)), callbacks_(std::exchange(other.callbacks_, {})) {}
  /// @brief Move assignment operator.
  /// Requires an inactive destination with no pending callbacks. Self-move is a no-op.
  auto operator=(Request&& other) noexcept -> Request& {
    if (this != &other) {
      rccl::fail_if(
          request_ != nullptr || !callbacks_.empty(),
          "KokkosComm::Request: move assignment requires an inactive destination"
      );
      request_   = std::exchange(other.request_, nullptr);
      callbacks_ = std::exchange(other.callbacks_, {});
    }
    return *this;
  }

  /// @brief Borrowed native access. Applications must not complete, free, replace, or retain an owning handle copy.
  /// Backend implementations may initialize an inactive request through this access.
  /// @return A reference to the underlying `hipEvent_t` object.
  [[nodiscard]] constexpr auto request() noexcept -> request_type& { return request_; }
  /// @return A const reference to the underlying `hipEvent_t` object.
  [[nodiscard]] constexpr auto request() const noexcept -> const request_type& { return request_; }
  /// @return A pointer to the underlying `hipEvent_t` object.
  [[nodiscard]] constexpr auto request_ptr() noexcept -> request_type* { return &request_; }
  /// @return A const pointer to the underlying `hipEvent_t` object.
  [[nodiscard]] constexpr auto request_ptr() const noexcept -> const request_type* { return &request_; }

  /// @brief Implementation hook: registers completion work; applications must not register callbacks.
  /// Callbacks must be nonempty, must not throw, and must not mutate, reactivate, or re-enter their owning request.
  /// @param cb The callback function to register.
  auto add_callback(std::function<void()>&& cb) -> void { callbacks_.push_back(std::move(cb)); }

  /// @brief Captures a Kokkos View to extend its lifetime until the request's completion.
  /// Managed allocations are retained until completion. For unmanaged Views, the application must keep the
  /// underlying user-owned allocation valid until completion; Kokkos Comm cannot retain it.
  /// @tparam V A Kokkos View type.
  /// @param view The Kokkos View to capture for lifetime extension.
  template <KokkosView V>
  auto extend_view_lifetime(const V& view) -> void {
    // Unmanaged Views do not own their allocation, so Kokkos Comm cannot retain it.
    if (view.use_count() != 0) {
      add_callback([view]() {});
    }
  }

  /// @brief Waits on the request, retires its event, and executes completion work. Empty requests are harmless.
  auto wait() -> void {
    if (request_ == nullptr) {
      execute_all_callbacks();
      return;
    }
    hipError_t err = hipEventSynchronize(request_);
    // FIXME: Do something smarter with `err` for better error reporting
    rccl::fail_if(err != hipSuccess, "KokkosComm::Request::wait: request completion failed");

    retire_event();
    execute_all_callbacks();
  }

  /// @brief Queries the request for the completion of the associated operation.
  /// If complete, destroys and nulls the event and executes callbacks, similarly to having called `wait`.
  /// @return True if the request has completed or is null/inactive, false otherwise.
  [[nodiscard]] auto test() -> bool {
    if (request_ == nullptr) {
      execute_all_callbacks();
      return true;
    }
    hipError_t err = hipEventQuery(request_);
    if (err == hipSuccess) {
      retire_event();
      execute_all_callbacks();
      return true;
    } else if (err == hipErrorNotReady) {
      return false;
    }

    // FIXME: Do something smarter with `err` for better error reporting
    rccl::fail_if(err != hipSuccess, "KokkosComm::Request::test: request query failed");
    // unreachable
    return false;
  }

 private:
  request_type request_;
  std::vector<std::function<void()>> callbacks_;

  auto retire_event() -> void {
    rccl::fail_if(hipEventDestroy(request_) != hipSuccess, "KokkosComm::Request: completed event destruction failed");
    request_ = nullptr;
  }

  /// @brief Executes all the callbacks registered on the request.
  auto execute_all_callbacks() -> void {
    for (auto& cb : callbacks_) {
      cb();
    }
    callbacks_.clear();
  }

  friend auto wait(Request<communication_space>& request) -> void;
  friend auto wait(Request<communication_space>&& request) -> void;
  friend auto wait_all(std::span<Request<communication_space>> requests) -> void;
  friend auto wait_any(std::span<Request<communication_space>> requests) -> std::optional<rank_type>;
  friend auto test(Request<communication_space>& request) -> bool;
};

/// @brief Waits on the request until completion of the associated operation.
/// @param request A reference on the request to wait for completion.
inline auto wait(Request<Experimental::RcclSpace>& request) -> void { request.wait(); }
/// @brief Waits on the request until completion of the associated operation.
/// @param request An r-value reference on the request, consumed upon completion.
inline auto wait(Request<Experimental::RcclSpace>&& request) -> void { request.wait(); }

/// @brief Waits for completion of all passed requests.
/// Retires all active events before executing any completion callbacks.
/// @param requests The list of requests to complete.
inline auto wait_all(std::span<Request<Experimental::RcclSpace>> requests) -> void {
  size_t remaining = 0;
  for (const auto& req : requests) {
    remaining += req.request() != nullptr;
  }

  // Poll without extra tracking storage. Retiring an event nulls its handle, so each completion is counted once.
  while (remaining > 0) {
    for (auto& req : requests) {
      if (req.request() == nullptr) continue;
      hipError_t err = hipEventQuery(req.request());
      if (err == hipSuccess) {
        req.retire_event();
        remaining--;
      } else {
        rccl::fail_if(err != hipErrorNotReady, "KokkosComm::Request::wait_all: request completions failed");
      }
    }
  }
  for (auto& req : requests) {
    req.execute_all_callbacks();
  }
}

/// @brief Waits for the completion of one request among all passed requests.
/// @param requests The list of requests to try to complete.
/// @return The selected index, or `std::nullopt` if the span is empty or all handles are inactive.
inline auto wait_any(std::span<Request<Experimental::RcclSpace>> requests)
    -> std::optional<typename Request<Experimental::RcclSpace>::rank_type> {
  // Poll active events only; a retired/null event must never be selected again.
  while (true) {
    bool has_active = false;
    for (size_t r = 0; r < requests.size(); ++r) {
      if (requests[r].request() == nullptr) continue;
      has_active     = true;
      hipError_t err = hipEventQuery(requests[r].request());
      if (err == hipSuccess) {
        requests[r].retire_event();
        requests[r].execute_all_callbacks();
        return static_cast<typename Request<Experimental::RcclSpace>::rank_type>(r);
      } else {
        rccl::fail_if(err != hipErrorNotReady, "KokkosComm::Request::wait_any: request completion failed");
      }
    }
    if (!has_active) return std::nullopt;
  }
}

/// @brief Queries the request for completion of the associated operation.
/// @param request A reference on the request to query its completion.
inline auto test(Request<Experimental::RcclSpace>& request) -> bool { return request.test(); }

}  // namespace KokkosComm
