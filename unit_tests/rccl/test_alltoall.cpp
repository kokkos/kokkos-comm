// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <cstdint>

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <KokkosComm/KokkosComm.hpp>

#include "utils.hpp"

namespace {

template <typename T>
class AllToAll : public testing::Test {
 public:
  using Scalar = T;
};
using ScalarTypes = ::testing::Types<int, int64_t, float, double>;

TYPED_TEST_SUITE(AllToAll, ScalarTypes);

template <typename Scalar>
auto alltoall_contig_1d() -> void {
  auto& rccl_ctx  = test_utils::RcclCtx::get();
  const auto exec = Kokkos::HIP(rccl_ctx.stream());
  const auto comm = rccl_ctx.comm();
  const int size  = rccl_ctx.size();
  const int rank  = rccl_ctx.rank();

  const int n_contrib = 100;
  Kokkos::View<Scalar*> sv("sv", size * n_contrib);
  Kokkos::View<Scalar*> rv("rv", size * n_contrib);

  Kokkos::parallel_for(
      Kokkos::RangePolicy(exec, 0, sv.extent(0)), KOKKOS_LAMBDA(const int i) { sv(i) = rank + i; }
  );

  KokkosComm::Experimental::rccl::alltoall(exec, sv, rv, n_contrib, comm).wait();

  int errs;
  Kokkos::parallel_reduce(
      rv.extent(0),
      KOKKOS_LAMBDA(const int i, int& lsum) {
        const int src = i / n_contrib;
        const int j   = rank * n_contrib + (i % n_contrib);
        lsum += rv(i) != src + j;
      },
      errs
  );
  EXPECT_EQ(errs, 0);
}

TYPED_TEST(AllToAll, Contiguous1D) { alltoall_contig_1d<typename TestFixture::Scalar>(); }

}  // namespace
