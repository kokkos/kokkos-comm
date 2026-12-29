// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <cstdint>

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <rccl/rccl.h>

#include <KokkosComm/KokkosComm.hpp>

#include "utils.hpp"

namespace {

template <typename T>
class Reduce : public testing::Test {
 public:
  using Scalar = T;
};
using ScalarTypes = ::testing::Types<int, int64_t, float, double>;

TYPED_TEST_SUITE(Reduce, ScalarTypes);

template <typename Scalar>
auto reduce_contig_1d() -> void {
  auto& rccl_ctx  = test_utils::RcclCtx::get();
  const auto exec = Kokkos::HIP(rccl_ctx.stream());
  const auto comm = rccl_ctx.comm();
  const int size  = rccl_ctx.size();
  const int rank  = rccl_ctx.rank();
  const int root  = 0;

  const int n_contrib = 100;
  Kokkos::View<Scalar*> sv("sv", n_contrib);
  Kokkos::View<Scalar*> rv("rv", 0);
  if (rank == root) {
    Kokkos::resize(rv, n_contrib);
  }

  Kokkos::parallel_for(
      Kokkos::RangePolicy(exec, 0, sv.extent(0)), KOKKOS_LAMBDA(const int i) { sv(i) = rank + i; }
  );

  KokkosComm::Experimental::rccl::reduce(exec, sv, rv, ncclSum, root, rank, comm).wait();

  if (rank == root) {
    int errs;
    Kokkos::parallel_reduce(
        rv.extent(0),
        KOKKOS_LAMBDA(const int i, int& lsum) {
          Scalar acc = 0;
          for (int r = 0; r < size; ++r) {
            acc += r + i;
          }
          lsum += rv(i) != acc;
        },
        errs
    );
    ASSERT_EQ(errs, 0);
  }
}

TYPED_TEST(Reduce, Contiguous1D) { reduce_contig_1d<typename TestFixture::Scalar>(); }

}  // namespace
