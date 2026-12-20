// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Volta SM70 HMMA884 varlen bidirectional flash SDPA for head_dim = 96
// (Muse-Glimmer vision tower: 16 heads x 96).
//
// The generic vision SDPA kernel is scalar FP32 and its cost is O(N^2) per full-attention layer.
// This kernel reuses the tensor-core structure of the d128 paged prefill kernel
// (paged_attn_prefill_d128_v2.cuh) on contiguous [tokens, heads, 96] FP16 Q/K/V:
//   * each warp owns two 8-row groups so every K/V fragment feeds two MMAs;
//   * KV tiles are prefetched into registers while the previous one is consumed;
//   * the shared-memory rows keep the 128-half swizzled layout, but only 96 columns are ever
//     loaded or read (S uses 24 k-steps, PV skips the fourth 32-column tile);
//   * P stays in FP16 shared memory private to each warp; row max/sum and O are FP32.
// Sequences come from cu_seqlens (one CTA row of z per sequence), attention is bidirectional.

#pragma once

#include "../attention/paged_attn_common.cuh"

namespace {

template <int kWarps, int kNB>
__global__ __launch_bounds__(kWarps * 32, 1) void vision_sdpa_d96_hmma_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ output, int32_t num_heads, float softmax_scale) {
  constexpr int32_t kHD = 128;   // shared-memory row width (halves)
  constexpr int32_t kRD = 96;    // real head dim
  constexpr int32_t kRC8 = kRD / 8;  // 16-byte chunks per row = 12
  constexpr int32_t kBM = kWarps * 16;
  constexpr int32_t kThreads = kWarps * 32;
  constexpr int32_t kBN = 32 * kNB;
  constexpr int32_t kPS = kBN + 8;
  constexpr int32_t kQS = kHD + 8;
  constexpr int32_t kGroupRows = kWarps * 8;
  constexpr int32_t kLdRowStep = kThreads / 16;
  constexpr int32_t kLdRows = kBN / kLdRowStep;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* s_q = reinterpret_cast<__half*>(smem_raw);  // [kBM][kQS]
  __half* s_k = s_q + kBM * kQS;                      // [kBN][kHD] swizzled
  __half* s_v = s_k + kBN * kHD;                      // [kBN][kHD] swizzled
  __half* s_p = s_v + kBN * kHD;                      // [kBM][kPS]

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile_idx = (static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y);
  const int32_t q_tile_base = q_tile_idx * kBM;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t q_start = cu_seqlens[seq];
  const int32_t q_len = cu_seqlens[seq + 1] - q_start;
  if (q_tile_base >= q_len) {
    return;
  }
  const int32_t tile_kv_hi = q_len;  // bidirectional, KV = the same sequence
  const int64_t row_stride = static_cast<int64_t>(num_heads) * kRD;

  // ---- Q -> shared memory (padded), rows >= q_len zero-filled; 12 chunks per row ----
  constexpr int32_t kQTotal8 = kBM * kRC8;
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kRC8;
    const int32_t c8 = g - r * kRC8;
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (q_tile_base + r < q_len) {
      const __half* qp = q + (q_start + q_tile_base + r) * row_stride +
                         static_cast<int64_t>(q_head) * kRD + c8 * 8;
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp));
      u_lo = make_uint2(raw.x, raw.y);
      u_hi = make_uint2(raw.z, raw.w);
    }
    *reinterpret_cast<uint2*>(&s_q[r * kQS + (c8 * 2 + 0) * 4]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r * kQS + (c8 * 2 + 1) * 4]) = u_hi;
  }

  // ---- per-lane MMA coordinates ----
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row0 = warp * 8 + in_quad;
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t r_e0 = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t km = swizzle_c4(k_row, 0);
  int32_t koff[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    koff[i] = (i ^ km) * 4;
  }

  // Row bounds for the four score rows this lane owns: valid rows see all of [0, q_len).
  int32_t row_hi[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t row = r_e0 + (i >> 1) * kGroupRows + (i & 1) * 2;
    row_hi[i] = (q_tile_base + row < q_len) ? q_len : 0;
  }
  int32_t w_hi = min(min(row_hi[0], row_hi[1]), min(row_hi[2], row_hi[3]));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    w_hi = min(w_hi, __shfl_xor_sync(0xFFFFFFFFu, w_hi, off));
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  FlashOAccum<128> o_acc0;
  FlashOAccum<128> o_acc1;
  o_acc0.zero();
  o_acc1.zero();
  float m_run[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // ---- KV tile loader: 16 threads per row, only 12 of them carry data ----
  const int32_t lc8 = tid & 15;
  const bool ld_active = lc8 < kRC8;
  const int32_t lrow0 = tid >> 4;
  int32_t st_off[kLdRows];
  bool st_swap[kLdRows];
#pragma unroll
  for (int32_t j = 0; j < kLdRows; ++j) {
    const int32_t r = lrow0 + kLdRowStep * j;
    const int32_t m = swizzle_c4(r, 0);
    st_off[j] = r * kHD + ((lc8 ^ (m >> 1)) * 8);
    st_swap[j] = (m & 1) != 0;
  }
  uint4 k_reg[kLdRows];
  uint4 v_reg[kLdRows];
  const __half* k_ld = k + static_cast<int64_t>(q_head) * kRD + lc8 * 8;
  const __half* v_ld = v + static_cast<int64_t>(q_head) * kRD + lc8 * 8;

  auto prefetch = [&](int32_t kv_tile) {
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t kv_pos = kv_tile + lrow0 + kLdRowStep * j;
      uint4 kr = make_uint4(0u, 0u, 0u, 0u);
      uint4 vr = make_uint4(0u, 0u, 0u, 0u);
      if (ld_active && kv_pos < tile_kv_hi) {
        const int64_t off = (q_start + kv_pos) * row_stride;
        kr = __ldg(reinterpret_cast<const uint4*>(k_ld + off));
        vr = __ldg(reinterpret_cast<const uint4*>(v_ld + off));
      }
      k_reg[j] = kr;
      v_reg[j] = vr;
    }
  };

  prefetch(0);

  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  const int32_t pv_e = pv_base_c4 ^ (v_k_sub & 1);
  const int32_t pv_f = v_k_sub >> 1;
  const __half* q_ptr0 = s_q + q_row0 * kQS;
  const __half* q_ptr1 = s_q + (q_row0 + kGroupRows) * kQS;
  const __half* k_ptr = s_k + k_row * kHD;
  const __half* v_ptr = s_v + v_k_sub * kHD;
  const __half* p_ptr0 = s_p + q_row0 * kPS;
  const __half* p_ptr1 = s_p + (q_row0 + kGroupRows) * kPS;
  __half* p_row_w0 = s_p + r_e0 * kPS;

  for (int32_t kv_tile = 0; kv_tile < tile_kv_hi; kv_tile += kBN) {
    __syncthreads();
    if (ld_active) {
#pragma unroll
      for (int32_t j = 0; j < kLdRows; ++j) {
        uint4 kv = k_reg[j];
        uint4 vv = v_reg[j];
        if (st_swap[j]) {
          kv = make_uint4(kv.z, kv.w, kv.x, kv.y);
          vv = make_uint4(vv.z, vv.w, vv.x, vv.y);
        }
        *reinterpret_cast<uint4*>(s_k + st_off[j]) = kv;
        *reinterpret_cast<uint4*>(s_v + st_off[j]) = vv;
      }
    }
    __syncthreads();
    if (kv_tile + kBN < tile_kv_hi) {
      prefetch(kv_tile + kBN);
    }

    // ---- S = Q K^T over the 96 real columns (24 k-steps) ----
    MmaTile8x32 s0[kNB];
    MmaTile8x32 s1[kNB];
#pragma unroll
    for (int32_t b = 0; b < kNB; ++b) {
      s0[b].zero();
      s1[b].zero();
    }
#pragma unroll
    for (int32_t p = 0; p < kRD / 4; ++p) {
      const uint2 qa0 = *reinterpret_cast<const uint2*>(q_ptr0 + p * 4);
      const uint2 qa1 = *reinterpret_cast<const uint2*>(q_ptr1 + p * 4);
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        const uint2 kb = *reinterpret_cast<const uint2*>(
            k_ptr + b * 32 * kHD + koff[p & 15] + (p & 16) * 4);
        s0[b].mma_rc(qa0.x, qa0.y, kb.x, kb.y);
        s1[b].mma_rc(qa1.x, qa1.y, kb.x, kb.y);
      }
    }

    // ---- online softmax; P -> this warp's private rows ----
    float alpha[4];
    const bool visible = (kv_tile + kBN <= w_hi);
#pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
#pragma unroll
      for (int32_t eo = 0; eo < 2; ++eo) {
        const int32_t ri = g * 2 + eo;
        float x[kNB][4];
#pragma unroll
        for (int32_t b = 0; b < kNB; ++b) {
          const MmaTile8x32& s = (g == 0) ? s0[b] : s1[b];
          x[b][0] = (eo == 0) ? s.v0 : s.v2;
          x[b][1] = (eo == 0) ? s.v1 : s.v3;
          x[b][2] = (eo == 0) ? s.v4 : s.v6;
          x[b][3] = (eo == 0) ? s.v5 : s.v7;
        }
        __half* p_row = p_row_w0 + g * kGroupRows * kPS + eo * 2 * kPS;
        float p[kNB][4];
        float lsum = 0.0f;
        if (visible) {
          float tmax = fmaxf(fmaxf(x[0][0], x[0][1]), fmaxf(x[0][2], x[0][3]));
#pragma unroll
          for (int32_t b = 1; b < kNB; ++b) {
            tmax = fmaxf(tmax, fmaxf(fmaxf(x[b][0], x[b][1]), fmaxf(x[b][2], x[b][3])));
          }
          tmax = row_reduce_max_8(tmax) * scale_log2;
          const float m_new = fmaxf(m_run[ri], tmax);
          alpha[ri] = fast_exp2(m_run[ri] - m_new);
#pragma unroll
          for (int32_t b = 0; b < kNB; ++b) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              p[b][j] = fast_exp2(fmaf(x[b][j], scale_log2, -m_new));
              lsum += p[b][j];
            }
          }
          m_run[ri] = m_new;
        } else {
          float sc[kNB][4];
          bool ok[kNB][4];
          float tmax = -FLT_MAX;
#pragma unroll
          for (int32_t b = 0; b < kNB; ++b) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              const int32_t kv = kv_tile + b * 32 + c0 + ((j < 2) ? j : j + 2);
              ok[b][j] = kv < row_hi[ri];
              sc[b][j] = ok[b][j] ? x[b][j] * scale_log2 : -FLT_MAX;
              tmax = fmaxf(tmax, sc[b][j]);
            }
          }
          tmax = row_reduce_max_8(tmax);
          const bool has = (tmax > -1e30f);
          const float m_new = has ? fmaxf(m_run[ri], tmax) : m_run[ri];
          alpha[ri] = has ? fast_exp2(m_run[ri] - m_new) : 1.0f;
#pragma unroll
          for (int32_t b = 0; b < kNB; ++b) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              p[b][j] = (has && ok[b][j]) ? fast_exp2(sc[b][j] - m_new) : 0.0f;
              lsum += p[b][j];
            }
          }
          m_run[ri] = m_new;
        }
        l_run[ri] = l_run[ri] * alpha[ri] + lsum;
#pragma unroll
        for (int32_t b = 0; b < kNB; ++b) {
          *reinterpret_cast<half2*>(p_row + b * 32 + c0) = __floats2half2_rn(p[b][0], p[b][1]);
          *reinterpret_cast<half2*>(p_row + b * 32 + c0 + 4) = __floats2half2_rn(p[b][2], p[b][3]);
        }
      }
    }
    const bool moved = (alpha[0] != 1.0f) || (alpha[1] != 1.0f) || (alpha[2] != 1.0f) ||
                       (alpha[3] != 1.0f);
    if (__any_sync(0xFFFFFFFFu, moved)) {
      o_acc0.scale_rows(alpha[0], alpha[1]);
      o_acc1.scale_rows(alpha[2], alpha[3]);
    }
    __syncwarp();

    // ---- O += P V over the first three 32-column tiles (cols 0..95) ----
#pragma unroll
    for (int32_t kt = 0; kt < kBN; kt += 4) {
      const uint2 pa0 = *reinterpret_cast<const uint2*>(p_ptr0 + kt);
      const uint2 pa1 = *reinterpret_cast<const uint2*>(p_ptr1 + kt);
      const int32_t ca = ((kt & 8) >> 2) | ((kt & 16) >> 2);
      const __half* vrow = v_ptr + kt * kHD;
      const int32_t ce = pv_e ^ ca;
      const uint2 vb0 = *reinterpret_cast<const uint2*>(vrow + (ce | ((0 ^ pv_f) << 3) | (0 << 4)) * 4);
      const uint2 vb1 = *reinterpret_cast<const uint2*>(vrow + (ce | ((1 ^ pv_f) << 3) | (0 << 4)) * 4);
      const uint2 vb2 = *reinterpret_cast<const uint2*>(vrow + (ce | ((0 ^ pv_f) << 3) | (1 << 4)) * 4);
      o_acc0.t0.mma_rr(pa0.x, pa0.y, vb0.x, vb0.y);
      o_acc1.t0.mma_rr(pa1.x, pa1.y, vb0.x, vb0.y);
      o_acc0.t1.mma_rr(pa0.x, pa0.y, vb1.x, vb1.y);
      o_acc1.t1.mma_rr(pa1.x, pa1.y, vb1.x, vb1.y);
      o_acc0.t2.mma_rr(pa0.x, pa0.y, vb2.x, vb2.y);
      o_acc1.t2.mma_rr(pa1.x, pa1.y, vb2.x, vb2.y);
    }
    __syncwarp();
  }

  // ---- epilogue ----
  float l_tot[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    l_tot[i] = row_reduce_sum_8(l_run[i]);
  }
  const float inv0e = (l_tot[0] > 0.0f) ? (1.0f / l_tot[0]) : 0.0f;
  const float inv0o = (l_tot[1] > 0.0f) ? (1.0f / l_tot[1]) : 0.0f;
  const float inv1e = (l_tot[2] > 0.0f) ? (1.0f / l_tot[2]) : 0.0f;
  const float inv1o = (l_tot[3] > 0.0f) ? (1.0f / l_tot[3]) : 0.0f;
  __syncwarp();
  o_acc0.t0.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 0 + c0, inv0e, inv0o);
  o_acc0.t1.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 32 + c0, inv0e, inv0o);
  o_acc0.t2.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 64 + c0, inv0e, inv0o);
  o_acc1.t0.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2, 0 + c0, inv1e, inv1o);
  o_acc1.t1.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2, 32 + c0, inv1e, inv1o);
  o_acc1.t2.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2, 64 + c0, inv1e, inv1o);
  __syncwarp();
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t idx = lane + 32 * i;
    const int32_t r = idx >> 4;
    const int32_t row = (r < 8) ? (warp * 8 + r) : (kGroupRows + warp * 8 + (r - 8));
    const int32_t c8 = idx & 15;
    if (c8 < kRC8 && q_tile_base + row < q_len) {
      __half* out_p = output + (q_start + q_tile_base + row) * row_stride +
                      static_cast<int64_t>(q_head) * kRD + c8 * 8;
      *reinterpret_cast<uint4*>(out_p) = *reinterpret_cast<const uint4*>(&s_q[row * kQS + c8 * 8]);
    }
  }
}

template <int kWarps, int kNB>
constexpr size_t vision_sdpa_d96_smem_bytes() {
  constexpr size_t kBN = 32 * kNB;
  return (kWarps * 16 * 136 + 2 * kBN * 128 + kWarps * 16 * (kBN + 8)) * sizeof(__half);
}

// Returns true when the tensor-core kernel handled the launch.
inline cudaError_t launch_vision_sdpa_d96_hmma(const __half* q, const __half* k, const __half* v,
                                              const int32_t* cu_seqlens, __half* out,
                                              int32_t total_tokens, int32_t num_images,
                                              int32_t num_heads, float scale, cudaStream_t st) {
  constexpr int kWarps = 8, kNB = 2;
  constexpr size_t kSmem = vision_sdpa_d96_smem_bytes<kWarps, kNB>();
  static std::atomic<uint32_t> attr_mask{0u};
  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t bit = 1u << (dev & 31);
  if ((attr_mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(vision_sdpa_d96_hmma_kernel<kWarps, kNB>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    cudaFuncSetAttribute(vision_sdpa_d96_hmma_kernel<kWarps, kNB>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_mask.fetch_or(bit, std::memory_order_relaxed);
  }
  const unsigned int q_tiles = static_cast<unsigned int>((total_tokens + kWarps * 16 - 1) / (kWarps * 16));
  const dim3 grid(static_cast<unsigned int>(num_heads), q_tiles, static_cast<unsigned int>(num_images));
  vision_sdpa_d96_hmma_kernel<kWarps, kNB><<<grid, kWarps * 32, kSmem, st>>>(q, k, v, cu_seqlens, out,
                                                                           num_heads, scale);
  return cudaGetLastError();
}

}  // namespace
