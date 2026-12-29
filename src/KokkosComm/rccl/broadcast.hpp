// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#pragma once

#include <Kokkos_Core.hpp>
#include <rccl/rccl.h>

#include <KokkosComm/concepts.hpp>
#include <KokkosComm/traits.hpp>
#include <KokkosComm/datatype.hpp>
#include "rccl_space.hpp"
#include "communicator.hpp"
#include "request.hpp"

#include "impl/pack_traits.hpp"

namespace KokkosComm::Experimental {
namespace rccl {

namespace KC = KokkosComm;

template <MutKokkosView View>
auto broadcast(const Kokkos::HIP& space, View& v, int root, ncclComm_t comm) -> Request<RcclSpace> {
  using T = typename View::non_const_value_type;
  static_assert(
      KC::rank<View>() <= 1,
      "KokkosComm::Experimental::rccl::broadcast: Views with rank higher than 1 are not supported"
  );
  Kokkos::Tools::pushRegion("KokkosComm::Experimental::rccl::broadcast");

  Request<RcclSpace> req;
  if (KC::is_contiguous(v)) {
    ncclBcast(KC::data_handle(v), KC::span(v), KC::datatype<RcclSpace, T>(), root, comm, space.hip_stream());
    req.capture_stream_state(space.hip_stream());
  } else {
    Kokkos::abort("KokkosComm::Experimental::rccl::broadcast: unimplemented for non-contiguous views");
  }
  req.extend_view_lifetime(v);

  Kokkos::Tools::popRegion();
  return req;
}

}  // namespace rccl
namespace Impl {

template <MutKokkosView View>
struct Broadcast<View, Kokkos::HIP, RcclSpace> {
  static auto execute(Communicator<RcclSpace, Kokkos::HIP>& h, View v, int root) -> Request<RcclSpace> {
    return rccl::broadcast(h.exec(), v, root, h.comm());
  }
};

}  // namespace Impl
}  // namespace KokkosComm::Experimental
