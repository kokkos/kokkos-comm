// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

// NOTE: This file is a RCCL smoke test and does nothing related to KokkosComm.

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

namespace {

#define RCCL_CHECK(cmd)                                                      \
  do {                                                                       \
    if (ncclResult_t res = cmd; res != ncclSuccess) {                        \
      std::cerr << "KokkosComm::unit_tests: " << __FILE__ << ":" << __LINE__ \
                << " error(RCCL): " << ncclGetErrorString(res) << "\n";      \
      std::exit(-1);                                                         \
    }                                                                        \
  } while (0)

#define HIP_CHECK(cmd)                                                       \
  do {                                                                       \
    if (hipError_t res = cmd; res != hipSuccess) {                           \
      std::cerr << "KokkosComm::unit_tests: " << __FILE__ << ":" << __LINE__ \
                << " error(HIP): " << hipGetErrorString(res) << "\n";        \
      std::exit(-1);                                                         \
    }                                                                        \
  } while (0)

std::string uid_to_string(const ncclUniqueId& id) {
  std::stringstream ss;
  ss << std::hex << std::setfill('0');
  for (size_t i = 0; i < NCCL_UNIQUE_ID_BYTES; ++i) {
    ss << std::setw(2) << int(((char*)id.internal)[i]);
  }
  return ss.str();
}

}  // namespace

int main(int argc, char* argv[]) {
  int n_devices;
  HIP_CHECK(hipGetDeviceCount(&n_devices));
  std::cout << "Found " << n_devices << " GPUs" << std::endl;

  ncclUniqueId id;
  RCCL_CHECK(ncclGetUniqueId(&id));
  std::cout << "RCCL unique ID: " << uid_to_string(id) << std::endl;

  std::vector<ncclComm_t> comms(n_devices);

  std::cerr << __FILE__ << ":" << __LINE__ << " start init...\n";
  ncclGroupStart();
  for (int i = 0; i < n_devices; i++) {
    HIP_CHECK(hipSetDevice(i));
    RCCL_CHECK(ncclCommInitRank(&comms[i], n_devices, id, i));
  }
  ncclGroupEnd();
  std::cerr << __FILE__ << ":" << __LINE__ << " finished init...\n";

  std::vector<float*> sendbuff(n_devices);
  std::vector<float*> recvbuff(n_devices);
  std::vector<hipStream_t> streams(n_devices);

  const size_t size = 2;

  for (int i = 0; i < n_devices; ++i) {
    HIP_CHECK(hipSetDevice(i));
    std::cerr << __FILE__ << ":" << __LINE__ << " gpu " << i << " allocate and create stream...\n";
    HIP_CHECK(hipMalloc(&sendbuff[i], size * sizeof(float)));
    HIP_CHECK(hipMalloc(&recvbuff[i], size * sizeof(float)));
    HIP_CHECK(hipStreamCreate(&streams[i]));

    std::vector<float> host_data(size);
    for (int j = 0; j < size; ++j) {
      host_data[j] = i * size + j;
    }
    HIP_CHECK(hipMemcpy(sendbuff[i], host_data.data(), size * sizeof(float), hipMemcpyHostToDevice));
  }

  RCCL_CHECK(ncclGroupStart());
  for (int i = 0; i < n_devices; ++i) {
    HIP_CHECK(hipSetDevice(i));
    RCCL_CHECK(ncclAllReduce(
        static_cast<const void*>(sendbuff[i]), static_cast<void*>(recvbuff[i]), size, ncclFloat, ncclSum, comms[i],
        streams[i]
    ));
  }
  RCCL_CHECK(ncclGroupEnd());

  std::vector<float> results(size);
  for (int i = 0; i < n_devices; ++i) {
    HIP_CHECK(hipSetDevice(i));
    HIP_CHECK(hipStreamSynchronize(streams[i]));

    HIP_CHECK(hipMemcpy(results.data(), recvbuff[i], size * sizeof(float), hipMemcpyDeviceToHost));

    for (int j = 0; j < size; ++j) {
      int expected = n_devices * (n_devices - 1) / 2 * size + n_devices * j;
      if (results[j] != expected) {
        std::cerr << "error on device " << i << " @ " << j << " expected=" << expected << " actual=" << results[j]
                  << "\n";
      }
    }
  }

  for (int i = 0; i < n_devices; ++i) {
    RCCL_CHECK(ncclCommDestroy(comms[i]));
    HIP_CHECK(hipStreamDestroy(streams[i]));
    HIP_CHECK(hipFree(sendbuff[i]));
    HIP_CHECK(hipFree(recvbuff[i]));
  }

  return 0;
}
