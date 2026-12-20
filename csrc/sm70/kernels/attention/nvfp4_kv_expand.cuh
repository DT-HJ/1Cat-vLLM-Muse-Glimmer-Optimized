// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — NVFP4 planar KV register expansion shared by the decode and prefill kernels.

#pragma once

#include "paged_attn_common.cuh"

namespace {

// NVFP4 planar KV (e2m1 codes + one E4M3 scale per 16 elements, unit global scale) expanded in
// registers while filling the FP16 smem tile, so decode/verify skips the FP16 staging pool.
__device__ __forceinline__ float nvfp4_e2m1_f32(uint32_t code) {
  constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kLut[code & 7u];
  return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float nvfp4_e4m3_scale_f32(uint8_t b) {
  const uint32_t e = (b >> 3) & 0xFu;
  const uint32_t m = b & 0x7u;
  return (e == 0u) ? static_cast<float>(m) * (1.0f / 512.0f)
                   : (1.0f + static_cast<float>(m) * 0.125f) *
                         exp2f(static_cast<float>(static_cast<int>(e) - 7));
}

// Expands 8 e2m1 codes (low nibble = even element) to 8 FP16 and applies the block scale.
// Each e2m1 magnitude is a half whose low byte is zero, so a byte permute against an 8-entry
// table of high bytes builds the halves; the final half2 multiply by the E4M3 scale is exact
// (<= 5 significant bits) and therefore bit-identical to the fp32 reference expansion.
__device__ __forceinline__ uint4 nvfp4_expand8(uint32_t w, float scale) {
  constexpr uint32_t kTabLo = 0x3E3C3800u;  // high bytes of 0, 0.5, 1, 1.5
  constexpr uint32_t kTabHi = 0x46444240u;  // high bytes of 2, 3, 4, 6
  const __half2 s2 = __float2half2_rn(scale);
  uint32_t o[4];
#pragma unroll
  for (int half_w = 0; half_w < 2; ++half_w) {
    const uint32_t x = w >> (16 * half_w);
    const uint32_t hb = __byte_perm(kTabLo, kTabHi, x & 0x7777u);
    const uint32_t m0 = __byte_perm(hb, 0u, 0x1404u);  // halves of elements 0, 1
    const uint32_t m1 = __byte_perm(hb, 0u, 0x3424u);  // halves of elements 2, 3
    const uint32_t sg0 = ((x & 0x8u) << 12) | ((x & 0x80u) << 24);
    const uint32_t sg1 = ((x & 0x800u) << 4) | ((x & 0x8000u) << 16);
    const uint32_t v0 = m0 | sg0;
    const uint32_t v1 = m1 | sg1;
    const __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&v0), s2);
    const __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&v1), s2);
    o[2 * half_w] = *reinterpret_cast<const uint32_t*>(&r0);
    o[2 * half_w + 1] = *reinterpret_cast<const uint32_t*>(&r1);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

}  // namespace
