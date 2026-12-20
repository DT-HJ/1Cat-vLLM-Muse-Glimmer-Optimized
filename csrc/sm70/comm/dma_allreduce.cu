// SPDX-License-Identifier: Apache-2.0
// Copy-engine reduce-scatter + all-gather all-reduce for TP2 (FP16).
//
// The bulk data moves with cudaMemcpyPeerAsync (DMA engines), so a concurrent
// GEMM keeps all SMs; only the small add kernel runs on the SMs. Both ranks run
// in one process, so the two ranks rendezvous on the host (events are
// re-recorded only after both ranks consumed them).
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

constexpr size_t kDmaSliceBytes = 16u << 20;
constexpr size_t kDmaChunkElems = (2 * kDmaSliceBytes) / sizeof(__half);
constexpr size_t kDmaMinElems = (1u << 20) / sizeof(__half);

__global__ __launch_bounds__(256) void dma_add_fp16_kernel(
    const __half* __restrict__ a, const __half* __restrict__ b,
    __half* __restrict__ out, size_t n) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool vec =
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(out)) &
       15u) == 0u;
  size_t done = 0;
  if (vec) {
    const uint4* av = reinterpret_cast<const uint4*>(a);
    const uint4* bv = reinterpret_cast<const uint4*>(b);
    uint4* ov = reinterpret_cast<uint4*>(out);
    const size_t nv = n >> 3;
    for (size_t i = tid; i < nv; i += stride) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      unpack_u4_to_f8(av[i], a0, a1, a2, a3, a4, a5, a6, a7);
      add_u4_to_f8(bv[i], a0, a1, a2, a3, a4, a5, a6, a7);
      ov[i] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    }
    done = nv << 3;
  }
  for (size_t i = done + tid; i < n; i += stride) {
    out[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
  }
}

OnecatStatus dma_lazy_init(P2PGroup& g, int self) {
  for (int s = 0; s < 2; ++s) {
    ONECAT_CUDA_CHECK(cudaMalloc(&g.dma_in[s][self], kDmaSliceBytes));
    ONECAT_CUDA_CHECK(cudaMalloc(&g.dma_out[s][self], kDmaSliceBytes));
    ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&g.dma_rs_ev[s][self],
                                               cudaEventDisableTiming));
    ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&g.dma_ag_ev[s][self],
                                               cudaEventDisableTiming));
  }
  g.dma_ready[self] = true;
  // Peers read these pointers only after the rendezvous below.
  (void)g.dma_barrier.arrive_and_wait(g.world_size);
  return ONECAT_OK;
}

}  // namespace

OnecatStatus p2p_all_reduce_dma(OnecatComm comm, const void* send_buf,
                                void* recv_buf, size_t count, OnecatDtype dtype,
                                OnecatStream stream) {
  auto& g = *comm->p2p_group;
  if (dtype != ONECAT_DTYPE_FP16 || g.world_size != 2 || !g.all_p2p ||
      count < kDmaMinElems) {
    return p2p_all_reduce(comm, send_buf, recv_buf, count, dtype, stream);
  }
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const int self = comm->rank;
  const int peer = 1 - self;
  if (!g.dma_ready[self]) {
    OnecatStatus st = dma_lazy_init(g, self);
    if (st != ONECAT_OK) return st;
  }

  const __half* send = static_cast<const __half*>(send_buf);
  __half* recv = static_cast<__half*>(recv_buf);
  for (size_t off = 0; off < count; off += kDmaChunkElems) {
    const size_t cnt = std::min(kDmaChunkElems, count - off);
    const size_t first = (cnt / 2) & ~static_cast<size_t>(7);
    const size_t begin[2] = {0, first};
    const size_t len[2] = {first, cnt - first};
    const int slot = static_cast<int>(g.dma_seq[self]++ & 1u);

    // Reduce-scatter: ship the peer's slice of my partial into the peer's
    // staging slot.
    ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
        g.dma_in[slot][peer], g.device_ids[peer], send + off + begin[peer],
        comm->device_id, len[peer] * sizeof(__half), cu_stream));
    ONECAT_CUDA_CHECK(cudaEventRecord(g.dma_rs_ev[slot][self], cu_stream));
    (void)g.dma_barrier.arrive_and_wait(2);
    ONECAT_CUDA_CHECK(
        cudaStreamWaitEvent(cu_stream, g.dma_rs_ev[slot][peer], 0));

    const size_t nvec = (len[self] + 7) >> 3;
    const int blocks = static_cast<int>(
        std::max<size_t>(1, std::min<size_t>((nvec + 255) / 256, 32)));
    dma_add_fp16_kernel<<<blocks, 256, 0, cu_stream>>>(
        send + off + begin[self],
        static_cast<const __half*>(g.dma_in[slot][self]),
        recv + off + begin[self], len[self]);
    ONECAT_CUDA_CHECK(cudaGetLastError());

    // All-gather: ship my reduced slice to the peer, then copy the peer's slice
    // in.
    ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
        g.dma_out[slot][peer], g.device_ids[peer], recv + off + begin[self],
        comm->device_id, len[self] * sizeof(__half), cu_stream));
    ONECAT_CUDA_CHECK(cudaEventRecord(g.dma_ag_ev[slot][self], cu_stream));
    (void)g.dma_barrier.arrive_and_wait(2);
    ONECAT_CUDA_CHECK(
        cudaStreamWaitEvent(cu_stream, g.dma_ag_ev[slot][peer], 0));
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(
        recv + off + begin[peer], g.dma_out[slot][self],
        len[peer] * sizeof(__half), cudaMemcpyDeviceToDevice, cu_stream));
  }
  return ONECAT_OK;
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_all_reduce_dma(OnecatComm comm,
                                                   const void* send_buf,
                                                   void* recv_buf, size_t count,
                                                   OnecatDtype dtype,
                                                   OnecatStream stream) {
  if (!comm || count == 0) {
    return comm ? ONECAT_OK : ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat_comm_all_reduce(comm, send_buf, recv_buf, count, dtype,
                                  stream);
  }
  return onecat::comm::p2p_all_reduce_dma(comm, send_buf, recv_buf, count,
                                          dtype, stream);
}
