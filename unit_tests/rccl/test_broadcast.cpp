// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <cstdint>

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <KokkosComm/KokkosComm.hpp>

#include "utils.hpp"

namespace {

template <typename T>
class Broadcast : public testing::Test {
 public:
  using Scalar = T;
};
using ScalarTypes = ::testing::Types<int, int64_t, float, double>;

TYPED_TEST_SUITE(Broadcast, ScalarTypes);

template <typename Scalar>
auto broadcast_0d() -> void {
  auto& rccl_ctx  = test_utils::RcclCtx::get();
  const auto exec = Kokkos::HIP(rccl_ctx.stream());
  const auto comm = rccl_ctx.comm();
  const int size  = rccl_ctx.size();
  const int rank  = rccl_ctx.rank();
  const int root  = 0;

  Kokkos::View<Scalar> v("v");
  if (rank == root) {
    Kokkos::parallel_for(
        Kokkos::RangePolicy(exec, 0, v.extent(0)), KOKKOS_LAMBDA(const int) { v() = size; }
    );
  }

  KokkosComm::Experimental::rccl::broadcast(exec, v, root, comm).wait();

  int errs;
  Kokkos::parallel_reduce(
      v.extent(0), KOKKOS_LAMBDA(const int, int& lsum) { lsum += v() != size; }, errs
  );
  EXPECT_EQ(errs, 0);
}

template <typename Scalar>
auto broadcast_contig_1d() -> void {
  auto& rccl_ctx  = test_utils::RcclCtx::get();
  const auto exec = Kokkos::HIP(rccl_ctx.stream());
  const auto comm = rccl_ctx.comm();
  const int size  = rccl_ctx.size();
  const int rank  = rccl_ctx.rank();
  const int root  = 0;

  Kokkos::View<Scalar*> v("v", 100);
  if (rank == root) {
    Kokkos::parallel_for(
        Kokkos::RangePolicy(exec, 0, v.extent(0)), KOKKOS_LAMBDA(const int i) { v(i) = size + i; }
    );
  }

  KokkosComm::Experimental::rccl::broadcast(exec, v, root, comm).wait();

  int errs;
  Kokkos::parallel_reduce(
      v.extent(0), KOKKOS_LAMBDA(const int i, int& lsum) { lsum += (v(i) != size + i); }, errs
  );
  EXPECT_EQ(errs, 0);
}

TYPED_TEST(Broadcast, 0D) { broadcast_0d<typename TestFixture::Scalar>(); }
TYPED_TEST(Broadcast, Contiguous1D) { broadcast_contig_1d<typename TestFixture::Scalar>(); }

}  // namespace
