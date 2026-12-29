// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#pragma once

#include <memory>
#include <mutex>

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

namespace test_utils {

class RcclCtx {
 public:
  ~RcclCtx();
  // Singleton context; access through get().
  RcclCtx(const RcclCtx&)                    = delete;
  auto operator=(const RcclCtx&) -> RcclCtx& = delete;
  RcclCtx(RcclCtx&&)                         = delete;
  auto operator=(RcclCtx&&) -> RcclCtx&      = delete;

  static auto init(bool verbose = true) -> void;
  static auto fini() -> void;
  static auto get() -> RcclCtx&;

  auto comm() const -> ncclComm_t;
  auto stream() const -> hipStream_t;
  auto size() const -> int;
  auto rank() const -> int;
  auto device() const -> int;

 private:
  RcclCtx(ncclComm_t comm, hipStream_t stream, int dev, int n_ranks, int my_rank);

  ncclComm_t comm_    = nullptr;
  hipStream_t stream_ = nullptr;
  int dev_            = -1;
  int size_           = 0;
  int rank_           = 0;

  static std::unique_ptr<RcclCtx> instance_;
  static std::once_flag init_flag_;
};

}  // namespace test_utils
