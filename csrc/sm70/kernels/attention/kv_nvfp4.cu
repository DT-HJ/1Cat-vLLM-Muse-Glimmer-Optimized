// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — NVFP4 KV expansion: unpacks the referenced paged KV blocks
// (e2m1 + E4M3 block scales, unit global scale) into an FP16 staging pool with
// identical block indexing so the regular FP16 paged-attention kernels can run
// unchanged.

#include "../common/sm70_common.cuh"

#include <cstdint>

namespace {

__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
  constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kLut[code & 7u];
  return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3fn_scale_to_f32(uint8_t b) {
  const uint32_t e = (b >> 3) & 0xFu;
  const uint32_t m = b & 0x7u;
  return (e == 0u) ? static_cast<float>(m) * (1.0f / 512.0f)
                   : (1.0f + static_cast<float>(m) * 0.125f) *
                         exp2f(static_cast<float>(static_cast<int>(e) - 7));
}

// Expands 8 e2m1 codes (one 32-bit word, low nibble = even element) to 8 FP16
// values.
__device__ __forceinline__ uint4 expand8(uint32_t w, float scale) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t byte = (w >> (8 * i)) & 0xFFu;
    const __half2 h2 = __floats2half2_rn(e2m1_to_f32(byte & 0xFu) * scale,
                                         e2m1_to_f32(byte >> 4) * scale);
    o[i] = *reinterpret_cast<const uint32_t*>(&h2);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// grid = (grid_blocks, num_seqs); each CTA expands one (sequence,
// logical block) for both K and V. One thread handles 16 contiguous elements
// (one scale block). With `out_table == nullptr` the output is indexed like the
// source cache (same block ids). Otherwise the output is compact: logical block
// `lb` of sequence `seq` lands in staging block `seq * stage_stride + lb`, and
// `out_table[seq * max_blocks_per_seq + lb]` receives that staging block id (-1
// for unmapped blocks) so the attention kernel can use it as its block table.
__global__ __launch_bounds__(256) void kv_nvfp4_dequant_kernel(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scales, const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, __half* __restrict__ out_k,
    __half* __restrict__ out_v, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t num_kv_heads, int32_t head_dim, int32_t* __restrict__ out_table,
    int32_t stage_stride, int32_t stage_cap_blocks) {
  const int32_t lb = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_len = __ldg(seq_lens + seq);
  if (lb * block_size >= seq_len) return;
  const int32_t phys =
      __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  int32_t dst_blk = phys;
  if (out_table != nullptr) {
    dst_blk = (phys < 0) ? -1 : seq * stage_stride + lb;
    if (dst_blk >= stage_cap_blocks) dst_blk = -1;  // host guards this; never write out of range
    if (threadIdx.x == 0) {
      out_table[static_cast<int64_t>(seq) * max_blocks_per_seq + lb] = dst_blk;
    }
  }
  if (phys < 0 || dst_blk < 0) return;
  const int32_t nblk = head_dim >> 4;
  const int64_t units = static_cast<int64_t>(block_size) * num_kv_heads * nblk;
  const int64_t base_unit = static_cast<int64_t>(phys) * units;
  const int64_t dst_unit = static_cast<int64_t>(dst_blk) * units;
  for (int64_t u = threadIdx.x; u < units; u += blockDim.x) {
    const int64_t gu =
        base_unit + u;  // slot * heads * nblk + head * nblk + blk
    const uint2 kc = __ldg(reinterpret_cast<const uint2*>(k_cache) + gu);
    const uint2 vc = __ldg(reinterpret_cast<const uint2*>(v_cache) + gu);
    const float ks = e4m3fn_scale_to_f32(__ldg(k_scales + gu));
    const float vs = e4m3fn_scale_to_f32(__ldg(v_scales + gu));
    uint4* kdst = reinterpret_cast<uint4*>(out_k) + (dst_unit + u) * 2;
    uint4* vdst = reinterpret_cast<uint4*>(out_v) + (dst_unit + u) * 2;
    kdst[0] = expand8(kc.x, ks);
    kdst[1] = expand8(kc.y, ks);
    vdst[0] = expand8(vc.x, vs);
    vdst[1] = expand8(vc.y, vs);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_kv_nvfp4_dequant(
    const void* k_cache, const void* v_cache, const void* k_scales,
    const void* v_scales, const int32_t* block_table, const int32_t* seq_lens,
    void* out_k, void* out_v, int32_t num_seqs, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t num_kv_heads, int32_t head_dim,
    int32_t grid_blocks, int32_t* out_table, int32_t stage_stride,
    int32_t stage_cap_blocks, OnecatStream stream) {
  if (num_seqs <= 0 || max_blocks_per_seq <= 0 || grid_blocks <= 0) {
    return ONECAT_OK;
  }
  grid_blocks =
      grid_blocks < max_blocks_per_seq ? grid_blocks : max_blocks_per_seq;
  if (k_cache == nullptr || v_cache == nullptr || k_scales == nullptr ||
      v_scales == nullptr || block_table == nullptr || seq_lens == nullptr ||
      out_k == nullptr || out_v == nullptr || head_dim <= 0 ||
      (head_dim & 15) != 0 || block_size <= 0 || num_kv_heads <= 0) {
    onecat::detail::set_last_error("onecat_kv_nvfp4_dequant: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned int>(grid_blocks),
                  static_cast<unsigned int>(num_seqs));
  kv_nvfp4_dequant_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(k_cache),
      static_cast<const uint8_t*>(v_cache),
      static_cast<const uint8_t*>(k_scales),
      static_cast<const uint8_t*>(v_scales), block_table, seq_lens,
      static_cast<__half*>(out_k), static_cast<__half*>(out_v),
      max_blocks_per_seq, block_size, num_kv_heads, head_dim, out_table,
      stage_stride, stage_cap_blocks);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_kv_nvfp4_dequant");
}
