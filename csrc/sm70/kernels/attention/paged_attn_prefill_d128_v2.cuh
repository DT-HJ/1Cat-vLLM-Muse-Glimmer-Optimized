// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Volta SM70 HMMA884 paged flash prefill, head_dim = 128, FP16 KV.
//
// The reference kernel (paged_attn_prefill.cu) is bound by instruction issue,
// not by the tensor pipe: only ~28% of its executed SASS is HMMA. This kernel
// keeps the same fragment mappings and cuts the rest:
//   * each warp owns two 8-row groups so every K/V shared-memory fragment feeds
//     two MMAs; Q is stored row-padded instead of swizzled (a Q fragment read
//     touches only 8 distinct rows), so its addresses are compile-time offsets,
//     and the K swizzle offsets are computed once per lane;
//   * the next KV tile is prefetched into registers while the current one is
//     consumed (no cp.async on SM70); two CTA barriers per tile;
//   * tiles that are fully visible and in range take a mask-free softmax path,
//     the row sum is reduced once at the end and the O rescale is skipped when
//     no row max moved;
//   * with block_size == 16 a tile needs only kBN / 16 block-table reads.
// P is private to a warp (its own 16 rows), so P hand-off uses __syncwarp().
// Layout contract (Q/K/V/output/block table) is identical to the reference
// kernel. Block-table entries < 0 are zero-filled and masked, as in the
// reference; the dispatcher picks BM = 128 for long chunks and BM = 64 for short
// ones.

#pragma once

#include "nvfp4_kv_expand.cuh"
#include "paged_attn_common.cuh"

namespace {

// kWarps: warps per CTA (BM = 16 * kWarps query rows). kNB: 32-wide KV column
// blocks per iteration (BN = 32 * kNB).
template <int kWarps, int kNB, bool kNvfp4>
__global__ __launch_bounds__(kWarps * 32, (kWarps == 4) ? 2 : 1) void
flash_v100_paged_prefill_d128_v2_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, float softmax_scale,
    bool is_causal) {
  constexpr int32_t kHD = 128;
  constexpr int32_t kBM = kWarps * 16;
  constexpr int32_t kThreads = kWarps * 32;
  constexpr int32_t kBN = 32 * kNB;
  constexpr int32_t kPS = kBN + 8;  // P row stride in halves
  constexpr int32_t kQS = kHD + 8;  // Q row stride in halves (272 B: no conflicts)
  constexpr int32_t kGroupRows = kWarps * 8;  // row offset between the 2 groups
  constexpr int32_t kLdRowStep = kThreads / 16;  // loader rows per pass
  constexpr int32_t kLdRows = kBN / kLdRowStep;  // loader rows per thread

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* s_q = reinterpret_cast<__half*>(smem_raw);  // [kBM][kQS] padded
  __half* s_k = s_q + kBM * kQS;                      // [kBN][kHD] swizzled
  __half* s_v = s_k + kBN * kHD;                      // [kBN][kHD] swizzled
  __half* s_p = s_v + kBN * kHD;                      // [kBM][kPS]

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile_idx =
      (static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y);
  const int32_t q_tile_base = q_tile_idx * kBM;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  if (q_tile_base >= q_len) {
    return;
  }

  const int32_t kv_len = seq_lens[seq];
  const int32_t q_tile_end = min(q_len, q_tile_base + kBM);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t q_pos_min = prefix_len + q_tile_base;
  const int32_t q_pos_max = prefix_len + (q_tile_end - 1);

  int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  tile_kv_lo = (tile_kv_lo / kBN) * kBN;  // aligned: row masks hide the excess
  int32_t tile_kv_hi = kv_len;
  if (is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  // ---- Q -> shared memory (padded), rows >= q_len zero-filled ----
  constexpr int32_t kQCols8 = kHD / 8;
  constexpr int32_t kQTotal8 = kBM * kQCols8;
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (q_tile_base + r < q_len) {
      const __half* qp =
          q +
          (static_cast<int64_t>(q_start + q_tile_base + r) * num_q_heads +
           q_head) *
              kHD +
          c8 * 8;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp));
        u_lo = make_uint2(raw.x, raw.y);
        u_hi = make_uint2(raw.z, raw.w);
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        u_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                          *reinterpret_cast<const uint32_t*>(&h23));
        u_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                          *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint2*>(&s_q[r * kQS + (c8 * 2 + 0) * 4]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r * kQS + (c8 * 2 + 1) * 4]) = u_hi;
  }

  // ---- per-lane MMA coordinates ----
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row0 = warp * 8 + in_quad;  // A-operand row, group 0
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t r_e0 = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  // Every lane must read the same logical chunk c at a given MMA step; only the
  // K physical position (c ^ mask(row)) differs per lane. Precompute it for
  // c = 0..15 (c + 16 is a constant +64 halves).
  const int32_t km = swizzle_c4(k_row, 0);
  int32_t koff[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    koff[i] = (i ^ km) * 4;
  }

  // Row bounds for the four score rows this lane owns: (group) x (e/o).
  int32_t row_lo[4];
  int32_t row_hi[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t row = r_e0 + (i >> 1) * kGroupRows + (i & 1) * 2;
    const int32_t qi = q_tile_base + row;
    if (qi < q_len) {
      const int32_t qp = prefix_len + qi;
      row_lo[i] = (sliding_window > 0) ? max(0, qp - sliding_window + 1) : 0;
      if (is_causal) {
        row_hi[i] = min(kv_len, qp + 1);
      } else if (sliding_window > 0) {
        row_hi[i] = min(kv_len, qp + sliding_window);
      } else {
        row_hi[i] = kv_len;
      }
    } else {
      row_lo[i] = 0;
      row_hi[i] = 0;
    }
  }
  // Warp-wide visibility window for the mask-free path.
  int32_t w_lo = max(max(row_lo[0], row_lo[1]), max(row_lo[2], row_lo[3]));
  int32_t w_hi = min(min(row_hi[0], row_hi[1]), min(row_hi[2], row_hi[3]));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    w_lo = max(w_lo, __shfl_xor_sync(0xFFFFFFFFu, w_lo, off));
    w_hi = min(w_hi, __shfl_xor_sync(0xFFFFFFFFu, w_hi, off));
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  FlashOAccum<128> o_acc0;
  FlashOAccum<128> o_acc1;
  o_acc0.zero();
  o_acc1.zero();
  float m_run[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // per-lane partial row sums

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const bool bs16 = (block_size == 16);
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = 31 - __clz(block_size);

  // ---- KV tile loader: 16 threads per 128-half row, kLdRows rows each ----
  const int32_t lc8 = tid & 15;
  const int32_t lrow0 = tid >> 4;  // rows lrow0 + kLdRowStep * j
  // Loop-invariant shared-store offsets (halves). A 16 B store holds logical
  // chunks (2*lc8, 2*lc8+1); the swizzle permutes the 16 B pair index and swaps
  // the two halves when the row mask has bit 0 set.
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
  // bs == 16 fast path: per-thread base for this thread's chunk in row 0 of a
  // block; row j sits in block (kLdRowStep * j) / 16 at row (lrow0 + ...) % 16.
  const int64_t blk_stride = static_cast<int64_t>(16) * num_kv_heads * kHD;
  const int64_t thr_off = static_cast<int64_t>(lrow0) * num_kv_heads * kHD +
                          static_cast<int64_t>(kv_head) * kHD + lc8 * 8;
  const __half* k_ld_base = static_cast<const __half*>(k_cache) + thr_off;
  const __half* v_ld_base = static_cast<const __half*>(v_cache) + thr_off;

  // NVFP4 planar: a head row is 64 data bytes + 8 E4M3 scale bytes (one per 16 elements);
  // each thread expands its 8-element chunk straight into the FP16 register tile.
  auto ld_nvfp4 = [&](const void* data, const uint8_t* scales, int64_t sh) -> uint4 {
    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(data) + sh * 64 + lc8 * 4));
    const float sc = nvfp4_e4m3_scale_f32(__ldg(scales + sh * 8 + (lc8 >> 1)));
    return nvfp4_expand8(w, sc);
  };

  auto prefetch = [&](int32_t kv_tile) {
    const bool full = (kv_tile + kBN <= tile_kv_hi);
    if (bs16 && full) {
      const int32_t lb = kv_tile >> 4;
      int32_t pb[kBN / 16];
      int32_t pb_min = 0x7fffffff;
#pragma unroll
      for (int32_t b = 0; b < kBN / 16; ++b) {
        pb[b] = __ldg(seq_blocks + lb + b);
        pb_min = min(pb_min, pb[b]);
      }
      if (pb_min >= 0) {  // every block mapped; else take the zero-fill path
#pragma unroll
        for (int32_t j = 0; j < kLdRows; ++j) {
          const int32_t rj = kLdRowStep * j;  // compile-time row offset in tile
          if constexpr (kNvfp4) {
            const int64_t sh =
                (static_cast<int64_t>(pb[rj >> 4]) * 16 + lrow0 + (rj & 15)) *
                    num_kv_heads + kv_head;
            k_reg[j] = ld_nvfp4(k_cache, k_scales, sh);
            v_reg[j] = ld_nvfp4(v_cache, v_scales, sh);
          } else {
            const int64_t off = static_cast<int64_t>(pb[rj >> 4]) * blk_stride +
                                static_cast<int64_t>(rj & 15) * num_kv_heads * kHD;
            k_reg[j] = __ldg(reinterpret_cast<const uint4*>(k_ld_base + off));
            v_reg[j] = __ldg(reinterpret_cast<const uint4*>(v_ld_base + off));
          }
        }
        return;
      }
    }
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t kv_pos = kv_tile + lrow0 + kLdRowStep * j;
      uint4 kr = make_uint4(0u, 0u, 0u, 0u);
      uint4 vr = make_uint4(0u, 0u, 0u, 0u);
      if (kv_pos < tile_kv_hi) {
        const int32_t lb = bs_pow2 ? (kv_pos >> bs_shift) : (kv_pos / block_size);
        const int32_t off =
            bs_pow2 ? (kv_pos & (block_size - 1)) : (kv_pos - lb * block_size);
        const int32_t phys =
            (lb >= 0 && lb < max_blocks_per_seq) ? __ldg(seq_blocks + lb) : -1;
        if (phys >= 0) {
          const int64_t sh =
              (static_cast<int64_t>(phys) * block_size + off) * num_kv_heads +
              kv_head;
          if constexpr (kNvfp4) {
            kr = ld_nvfp4(k_cache, k_scales, sh);
            vr = ld_nvfp4(v_cache, v_scales, sh);
          } else {
            kr = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __half*>(k_cache) + sh * kHD + lc8 * 8));
            vr = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __half*>(v_cache) + sh * kHD + lc8 * 8));
          }
        }
      }
      k_reg[j] = kr;
      v_reg[j] = vr;
    }
  };

  if (tile_kv_lo < tile_kv_hi) {
    prefetch(tile_kv_lo);
  }

  // PV B-operand column index: (e ^ cA(kt)) | (((t&1)^f) << 3) | ((t>>1) << 4).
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

  for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBN) {
    __syncthreads();  // all warps done with the previous K/V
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
    __syncthreads();
    if (kv_tile + kBN < tile_kv_hi) {
      prefetch(kv_tile + kBN);  // overlaps with the math below
    }

    // ---- S = Q K^T for two row groups x kNB column blocks ----
    MmaTile8x32 s0[kNB];
    MmaTile8x32 s1[kNB];
#pragma unroll
    for (int32_t b = 0; b < kNB; ++b) {
      s0[b].zero();
      s1[b].zero();
    }
#pragma unroll
    for (int32_t p = 0; p < kHD / 4; ++p) {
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
    const bool visible =
        (kv_tile >= w_lo) && (kv_tile + kBN <= w_hi);  // mask-free tile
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
            tmax = fmaxf(tmax, fmaxf(fmaxf(x[b][0], x[b][1]),
                                     fmaxf(x[b][2], x[b][3])));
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
              ok[b][j] = (kv >= row_lo[ri]) && (kv < row_hi[ri]);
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
          *reinterpret_cast<half2*>(p_row + b * 32 + c0) =
              __floats2half2_rn(p[b][0], p[b][1]);
          *reinterpret_cast<half2*>(p_row + b * 32 + c0 + 4) =
              __floats2half2_rn(p[b][2], p[b][3]);
        }
      }
    }
    // Skip the O rescale when no row max moved anywhere in the warp.
    const bool moved = (alpha[0] != 1.0f) || (alpha[1] != 1.0f) ||
                       (alpha[2] != 1.0f) || (alpha[3] != 1.0f);
    if (__any_sync(0xFFFFFFFFu, moved)) {
      o_acc0.scale_rows(alpha[0], alpha[1]);
      o_acc1.scale_rows(alpha[2], alpha[3]);
    }
    __syncwarp();  // P rows are warp-private

    // ---- O += P V ----
#pragma unroll
    for (int32_t kt = 0; kt < kBN; kt += 4) {
      const uint2 pa0 = *reinterpret_cast<const uint2*>(p_ptr0 + kt);
      const uint2 pa1 = *reinterpret_cast<const uint2*>(p_ptr1 + kt);
      const int32_t ca = ((kt & 8) >> 2) | ((kt & 16) >> 2);
      const __half* vrow = v_ptr + kt * kHD;
      const int32_t ce = pv_e ^ ca;
      const uint2 vb0 = *reinterpret_cast<const uint2*>(
          vrow + (ce | ((0 ^ pv_f) << 3) | (0 << 4)) * 4);
      const uint2 vb1 = *reinterpret_cast<const uint2*>(
          vrow + (ce | ((1 ^ pv_f) << 3) | (0 << 4)) * 4);
      const uint2 vb2 = *reinterpret_cast<const uint2*>(
          vrow + (ce | ((0 ^ pv_f) << 3) | (1 << 4)) * 4);
      const uint2 vb3 = *reinterpret_cast<const uint2*>(
          vrow + (ce | ((1 ^ pv_f) << 3) | (1 << 4)) * 4);
      o_acc0.t0.mma_rr(pa0.x, pa0.y, vb0.x, vb0.y);
      o_acc1.t0.mma_rr(pa1.x, pa1.y, vb0.x, vb0.y);
      o_acc0.t1.mma_rr(pa0.x, pa0.y, vb1.x, vb1.y);
      o_acc1.t1.mma_rr(pa1.x, pa1.y, vb1.x, vb1.y);
      o_acc0.t2.mma_rr(pa0.x, pa0.y, vb2.x, vb2.y);
      o_acc1.t2.mma_rr(pa1.x, pa1.y, vb2.x, vb2.y);
      o_acc0.t3.mma_rr(pa0.x, pa0.y, vb3.x, vb3.y);
      o_acc1.t3.mma_rr(pa1.x, pa1.y, vb3.x, vb3.y);
    }
    __syncwarp();  // the next iteration rewrites this warp's P rows
  }

  // ---- epilogue: reduce row sums once, normalize, stage via own Q rows ----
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
  o_acc0.t3.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 96 + c0, inv0e, inv0o);
  o_acc1.t0.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            0 + c0, inv1e, inv1o);
  o_acc1.t1.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            32 + c0, inv1e, inv1o);
  o_acc1.t2.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            64 + c0, inv1e, inv1o);
  o_acc1.t3.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            96 + c0, inv1e, inv1o);
  __syncwarp();
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t idx = lane + 32 * i;  // 0..255: 16 rows x 16 chunks
    const int32_t r = idx >> 4;         // 0..15
    const int32_t row = (r < 8) ? (warp * 8 + r)
                                : (kGroupRows + warp * 8 + (r - 8));
    const int32_t c8 = idx & 15;
    if (q_tile_base + row < q_len) {
      __half* out_p =
          output +
          (static_cast<int64_t>(q_start + q_tile_base + row) * num_q_heads +
           q_head) *
              kHD +
          c8 * 8;
      const uint4 val =
          *reinterpret_cast<const uint4*>(&s_q[row * kQS + c8 * 8]);
      if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(out_p) = val;
      } else {
        const __half* src_h = reinterpret_cast<const __half*>(&val);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          out_p[j] = src_h[j];
        }
      }
    }
  }
}

template <int kWarps, int kNB>
constexpr size_t prefill_d128_v2_smem_bytes() {
  constexpr size_t kBN = 32 * kNB;
  return (kWarps * 16 * 136 + 2 * kBN * 128 + kWarps * 16 * (kBN + 8)) *
         sizeof(__half);
}

template <int kWarps, int kNB, bool kNvfp4 = false>
OnecatStatus launch_paged_prefill_d128_v2(const OnecatPagedAttnDesc* desc,
                                          cudaStream_t cu_stream) {
  static std::atomic<uint32_t> attr_mask{0u};
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  constexpr size_t kSmem = prefill_d128_v2_smem_bytes<kWarps, kNB>();
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((attr_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    cudaFuncSetAttribute(flash_v100_paged_prefill_d128_v2_kernel<kWarps, kNB, kNvfp4>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmem));
    cudaFuncSetAttribute(flash_v100_paged_prefill_d128_v2_kernel<kWarps, kNB, kNvfp4>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }
  const int32_t num_q_tiles = (desc->max_q_len + kWarps * 16 - 1) / (kWarps * 16);
  const dim3 grid(static_cast<unsigned int>(desc->num_q_heads),
                  static_cast<unsigned int>(num_q_tiles),
                  static_cast<unsigned int>(desc->num_seqs));
  flash_v100_paged_prefill_d128_v2_kernel<kWarps, kNB, kNvfp4>
      <<<grid, kWarps * 32, kSmem, cu_stream>>>(
          static_cast<const __half*>(desc->q),
          desc->k_cache, desc->v_cache,
          reinterpret_cast<const uint8_t*>(desc->k_scales),
          reinterpret_cast<const uint8_t*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<__half*>(desc->output), desc->max_blocks_per_seq,
          desc->num_q_heads, desc->num_kv_heads, desc->block_size,
          desc->sliding_window, desc->softmax_scale, desc->is_causal);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_paged_attention(prefill d128 v2)");
}

}  // namespace
