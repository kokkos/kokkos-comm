// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <cstdint>

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <KokkosComm/KokkosComm.hpp>

#include "utils.hpp"

namespace {

template <typename T>
class AllGather : public testing::Test {
 public:
  using Scalar = T;
};
using ScalarTypes = ::testing::Types<int, int64_t, float, double>;

TYPED_TEST_SUITE(AllGather, ScalarTypes);

template <typename Scalar>
auto allgather_0d() -> void {
  auto& rccl_ctx  = test_utils::RcclCtx::get();
  const auto exec = Kokkos::HIP(rccl_ctx.stream());
  const auto comm = rccl_ctx.comm();
  const int size  = rccl_ctx.size();
  const int rank  = rccl_ctx.rank();

  Kokkos::View<Scalar> sv("sv");
  Kokkos::View<Scalar*> rv("rv", size);

  Kokkos::parallel_for(
      Kokkos::RangePolicy(exec, 0, sv.extent(0)), KOKKOS_LAMBDA(const int) { sv() = rank; }
  );

  KokkosComm::Experimental::rccl::allgather(exec, sv, rv, comm).wait();

  int errs;
  Kokkos::parallel_reduce(
      rv.extent(0), KOKKOS_LAMBDA(const int src, int& lsum) { lsum += rv(src) != src; }, errs
  );
  EXPECT_EQ(errs, 0);
}

template <typename Scalar>
auto allgather_contig_1d() -> void {
  auto& rccl_ctx  = test_utils::RcclCtx::get();
  const auto exec = Kokkos::HIP(rccl_ctx.stream());
  const auto comm = rccl_ctx.comm();
  const int size  = rccl_ctx.size();
  const int rank  = rccl_ctx.rank();

  const int n_contrib = 100;
  Kokkos::View<Scalar*> sv("sv", n_contrib);
  Kokkos::View<Scalar*> rv("rv", size * n_contrib);

  Kokkos::parallel_for(
      Kokkos::RangePolicy(exec, 0, sv.extent(0)), KOKKOS_LAMBDA(const int i) { sv(i) = rank + i; }
  );

  KokkosComm::Experimental::rccl::allgather(exec, sv, rv, comm).wait();

  int errs;
  Kokkos::parallel_reduce(
      rv.extent(0),
      KOKKOS_LAMBDA(const int i, int& lsum) {
        const int src = i / n_contrib;
        const int j   = i % n_contrib;
        lsum += rv(i) != src + j;
      },
      errs
  );
  EXPECT_EQ(errs, 0);
}

TYPED_TEST(AllGather, 0D) { allgather_0d<typename TestFixture::Scalar>(); }
TYPED_TEST(AllGather, Contiguous1D) { allgather_contig_1d<typename TestFixture::Scalar>(); }

}  // namespace
