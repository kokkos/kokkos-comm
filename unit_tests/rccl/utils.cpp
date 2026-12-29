#include <memory>
#include <mutex>

#include <mpi.h>
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include "utils.hpp"
#include "../logging.hpp"

namespace {

[[nodiscard]] auto get_local_rank(MPI_Comm comm, int my_rank) -> int {
  MPI_Comm node_comm;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, my_rank, MPI_INFO_NULL, &node_comm);

  int node_rank;
  MPI_Comm_rank(node_comm, &node_rank);

  MPI_Comm_free(&node_comm);
  return node_rank;
}

}  // namespace

namespace test_utils {

std::unique_ptr<RcclCtx> RcclCtx::instance_{};
std::once_flag RcclCtx::init_flag_{};

RcclCtx::RcclCtx(ncclComm_t comm, hipStream_t stream, int dev, int size, int rank)
    : comm_(comm), stream_(stream), dev_(dev), size_(size), rank_(rank) {}

RcclCtx::~RcclCtx() {
  if (stream_ != nullptr) {
    hipStreamDestroy(stream_);
  }
  if (comm_ != nullptr) {
    ncclCommDestroy(comm_);
  }
}

auto RcclCtx::init(bool verbose) -> void {
  std::call_once(init_flag_, [verbose]() {
    int flag = 0;
    KC_MPI_CHECK(MPI_Initialized(&flag));
    KC_CHECK(flag != 0, "MPI is not initialized");

    MPI_Comm mpi_comm = MPI_COMM_WORLD;

    int size = 0;
    KC_MPI_CHECK(MPI_Comm_size(mpi_comm, &size));
    int rank = 0;
    KC_MPI_CHECK(MPI_Comm_rank(mpi_comm, &rank));

    int local_rank = get_local_rank(mpi_comm, rank);

    int devs = 0;
    KC_HIP_CHECK(hipGetDeviceCount(&devs));

    if (verbose) {
      KC_INFO("P{} found {} HIP devices", rank, devs);
    }

    KC_CHECK(local_rank < devs, "P{} needs device #{} but only {} devices available", rank, local_rank, devs);

    KC_HIP_CHECK(hipSetDevice(local_rank));

    if (verbose) {
      KC_INFO("P{} assigned to HIP device #{}", rank, local_rank);
    }

    ncclUniqueId nccl_id{};
    if (rank == 0) {
      KC_RCCL_CHECK(ncclGetUniqueId(&nccl_id));
    }

    KC_MPI_CHECK(MPI_Bcast(&nccl_id, NCCL_UNIQUE_ID_BYTES, MPI_CHAR, 0, mpi_comm));

    ncclComm_t nccl_comm = nullptr;
    KC_RCCL_CHECK(ncclCommInitRank(&nccl_comm, size, nccl_id, rank));

    hipStream_t stream = nullptr;
    KC_HIP_CHECK(hipStreamCreate(&stream));

    instance_ = std::unique_ptr<RcclCtx>(new RcclCtx(nccl_comm, stream, local_rank, size, rank));
  });
}

auto RcclCtx::fini() -> void { instance_.reset(); }

auto RcclCtx::get() -> RcclCtx& {
  KC_CHECK(instance_ != nullptr, "RCCL context not initialized");
  return *instance_;
}

auto RcclCtx::comm() const -> ncclComm_t { return comm_; }

auto RcclCtx::stream() const -> hipStream_t { return stream_; }

auto RcclCtx::size() const -> int { return size_; }

auto RcclCtx::rank() const -> int { return rank_; }

auto RcclCtx::device() const -> int { return dev_; }

}  // namespace test_utils
