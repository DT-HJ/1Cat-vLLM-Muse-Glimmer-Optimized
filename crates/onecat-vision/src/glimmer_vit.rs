// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Muse-Glimmer 1.5 perception encoder: host-side planning & preprocessing.
//
// Mirrors the HuggingFace `muse_glimmer` image pipeline exactly:
//   smart_resize (28-px cells, <= max_image_tokens merged tokens) -> normalize (x/127.5 - 1) ->
//   patchify (patch 14, temporal 2 duplicated for stills, layout [t][c][ph][pw]) ->
//   window ordering (32x32-patch windows) -> axial 2D RoPE tables -> bilinear pos-embed taps.
// Zero unsafe.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::preprocess::RgbImage;

pub const GLIMMER_PATCH_SIZE: usize = 14;
pub const GLIMMER_MERGE_SIZE: usize = 2;
pub const GLIMMER_TEMPORAL_PATCH: usize = 2;
pub const GLIMMER_DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;

/// Perception encoder + adapter geometry resolved from the checkpoint `config.json`.
#[derive(Debug, Clone)]
pub struct GlimmerVisionConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub temporal_patch: usize,
    pub merge_size: usize,
    /// Side of the learned square position table (32) == attention window side in patches.
    pub pos_side: usize,
    pub ln_eps: f32,
    pub rope_theta: f32,
    pub text_hidden_size: usize,
    pub adapter_in: usize,
    pub adapter_hidden: usize,
    pub text_rms_eps: f32,
    /// Per layer: `true` = full attention over the whole image, `false` = 32x32 window attention.
    pub full_attention: Vec<bool>,
}

impl GlimmerVisionConfig {
    pub fn from_config_json(root: &Value) -> Option<Self> {
        let vc = root.get("vision_config")?;
        if !vc
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|m| m.contains("muse_glimmer"))
        {
            return None;
        }
        let u = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let text = root.get("text_config")?;
        let hidden_size = u(vc, "hidden_size")?;
        let num_heads = u(vc, "num_attention_heads")?;
        let full_attention = vc
            .get("layer_types")?
            .as_array()?
            .iter()
            .map(|t| t.as_str() == Some("full_attention"))
            .collect::<Vec<_>>();
        Some(Self {
            hidden_size,
            num_layers: u(vc, "num_hidden_layers")?,
            num_heads,
            head_dim: hidden_size / num_heads,
            intermediate_size: u(vc, "intermediate_size")?,
            patch_size: u(vc, "patch_size").unwrap_or(GLIMMER_PATCH_SIZE),
            temporal_patch: u(vc, "patch_temporal").unwrap_or(GLIMMER_TEMPORAL_PATCH),
            merge_size: u(vc, "merge_size").unwrap_or(GLIMMER_MERGE_SIZE),
            pos_side: u(vc, "pos_emb_height")?,
            ln_eps: vc
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .map_or(1e-5, |e| e as f32),
            rope_theta: vc
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(Value::as_f64)
                .map_or(10_000.0, |t| t as f32),
            text_hidden_size: u(text, "hidden_size")?,
            adapter_in: u(root, "out_hidden_size")?,
            adapter_hidden: u(root, "projector_hidden_size")?,
            text_rms_eps: text
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .map_or(1e-5, |e| e as f32),
            full_attention,
        })
    }

    /// Elements of one flattened input patch: temporal * 3 * patch^2.
    pub fn patch_dim(&self) -> usize {
        self.temporal_patch * 3 * self.patch_size * self.patch_size
    }
}

/// Target pixel size and patch grid for one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlimmerGrid {
    pub height: usize,
    pub width: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl GlimmerGrid {
    pub fn merged_tokens(&self) -> usize {
        self.merged_h * self.merged_w
    }
}

/// `smart_resize` from the HF image processor: nearest integer cell grid to the input aspect
/// ratio under the merged-token cap. `cell` = patch_size * merge_size.
pub fn glimmer_smart_resize(
    height: usize,
    width: usize,
    cell: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let mut ih = h / cell as f64;
    let mut iw = w / cell as f64;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    let (fh, ch, fw, cw) = (ih.floor(), ih.ceil(), iw.floor(), iw.ceil());
    let cands = [(fh, fw), (fh, cw), (ch, fw), (ch, cw)];
    let mut best: Option<(f64, f64)> = None;
    let mut best_err = f64::INFINITY;
    for (gh, gw) in cands {
        if gh >= 1.0 && gw >= 1.0 && gh * gw <= max_tokens as f64 {
            let err = (gh / gw - h / w).abs();
            if err < best_err {
                best_err = err;
                best = Some((gh, gw));
            }
        }
    }
    let (gh, gw) = best.unwrap_or((ih.round().max(1.0), iw.round().max(1.0)));
    (gh as usize * cell, gw as usize * cell)
}

pub fn plan_glimmer_grid(
    height: usize,
    width: usize,
    patch: usize,
    merge: usize,
    max_tokens: usize,
) -> Result<GlimmerGrid> {
    if height == 0 || width == 0 {
        bail!("Glimmer vision: empty image {width}x{height}");
    }
    let cell = patch * merge;
    let (th, tw) = glimmer_smart_resize(height, width, cell, max_tokens.max(1));
    Ok(GlimmerGrid {
        height: th,
        width: tw,
        grid_h: th / patch,
        grid_w: tw / patch,
        merged_h: th / cell,
        merged_w: tw / cell,
    })
}

/// FP32 -> FP16 bits (round to nearest even), no external dependency.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = sign | ((e as u16) << 10) | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1;
    }
    half
}

/// Everything the GPU tower needs for one image, already in window order.
#[derive(Debug, Clone)]
pub struct GlimmerPrepared {
    pub grid: GlimmerGrid,
    /// Patches `[n, patch_dim]` FP16, window order.
    pub patches: Vec<u16>,
    /// Window-order position -> raster index.
    pub window_index: Vec<u32>,
    /// Raster index -> window-order position.
    pub inv_window: Vec<u32>,
    /// Window boundaries (zero-length windows removed), `len = windows + 1`.
    pub cu_window: Vec<i32>,
    /// Position-table taps per window-ordered patch: indices into `[pos_side^2]` and weights.
    pub pos_taps: Vec<[u32; 4]>,
    pub pos_weights: Vec<[f32; 4]>,
    /// RoPE tables `[n, head_dim/2]`, window order.
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

fn axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let floor = src.floor();
    let mut taps = [0usize; 2];
    let mut w = [0f32; 2];
    for (k, off) in [0i64, 1].into_iter().enumerate() {
        let raw = floor as i64 + off;
        let dist = (src - floor - off as f32).abs();
        let weight = (1.0 - dist).max(0.0);
        taps[k] = raw.clamp(0, side as i64 - 1) as usize;
        w[k] = if raw >= 0 && raw < side as i64 { weight } else { 0.0 };
    }
    (taps, w)
}

pub fn prepare_glimmer_image(img: &RgbImage, cfg: &GlimmerVisionConfig) -> Result<GlimmerPrepared> {
    let ps = cfg.patch_size;
    let cell = ps * cfg.merge_size;
    if img.width % cell != 0 || img.height % cell != 0 {
        bail!(
            "Glimmer vision image {}x{} is not a multiple of {cell}",
            img.width,
            img.height
        );
    }
    let (gh, gw) = (img.height / ps, img.width / ps);
    let grid = GlimmerGrid {
        height: img.height,
        width: img.width,
        grid_h: gh,
        grid_w: gw,
        merged_h: gh / cfg.merge_size,
        merged_w: gw / cfg.merge_size,
    };
    let n = gh * gw;

    // Window order (HF `get_vision_window_index`, merge 1): ws x ws windows over a padded grid.
    let ws = cfg.pos_side;
    let nwh = (gh + (ws - gh % ws)) / ws;
    let nww = (gw + (ws - gw % ws)) / ws;
    let mut window_index = Vec::with_capacity(n);
    let mut cu_window = vec![0i32];
    for wi in 0..nwh {
        for wj in 0..nww {
            let before = window_index.len();
            for r in wi * ws..((wi + 1) * ws).min(gh) {
                for c in wj * ws..((wj + 1) * ws).min(gw) {
                    window_index.push((r * gw + c) as u32);
                }
            }
            let cnt = window_index.len() - before;
            if cnt > 0 {
                cu_window.push(cu_window[cu_window.len() - 1] + cnt as i32);
            }
        }
    }
    debug_assert_eq!(window_index.len(), n);
    let mut inv_window = vec![0u32; n];
    for (pos, &raster) in window_index.iter().enumerate() {
        inv_window[raster as usize] = pos as u32;
    }

    // Normalized patches: value = x/127.5 - 1, layout [t][c][ph][pw], temporal duplicated.
    let pd = cfg.patch_dim();
    let per_t = 3 * ps * ps;
    let mut patches = vec![0u16; n * pd];
    for (pos, &raster) in window_index.iter().enumerate() {
        let (r, c) = (raster as usize / gw, raster as usize % gw);
        let base = pos * pd;
        for ch in 0..3 {
            for ph in 0..ps {
                for pw in 0..ps {
                    let y = r * ps + ph;
                    let x = c * ps + pw;
                    let v = img.data[(y * img.width + x) * 3 + ch] as f32 / 127.5 - 1.0;
                    let bits = f32_to_f16_bits(v);
                    let off = ch * ps * ps + ph * ps + pw;
                    for t in 0..cfg.temporal_patch {
                        patches[base + t * per_t + off] = bits;
                    }
                }
            }
        }
    }

    // Position-table bilinear taps and axial RoPE (position = coordinate + 1, [col, row] order).
    let half = cfg.head_dim / 2;
    let quarter = half / 2;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / half as f32))
        .collect();
    let mut pos_taps = Vec::with_capacity(n);
    let mut pos_weights = Vec::with_capacity(n);
    let mut cos = vec![0f32; n * half];
    let mut sin = vec![0f32; n * half];
    for (pos, &raster) in window_index.iter().enumerate() {
        let (r, c) = (raster as usize / gw, raster as usize % gw);
        let (ht, hw) = axis_taps(r, gh, cfg.pos_side);
        let (wt, ww) = axis_taps(c, gw, cfg.pos_side);
        let mut taps = [0u32; 4];
        let mut weights = [0f32; 4];
        for a in 0..2 {
            for b in 0..2 {
                taps[a * 2 + b] = (ht[a] * cfg.pos_side + wt[b]) as u32;
                weights[a * 2 + b] = hw[a] * ww[b];
            }
        }
        pos_taps.push(taps);
        pos_weights.push(weights);
        let (p_first, p_second) = ((c + 1) as f32, (r + 1) as f32);
        for (i, f) in inv_freq.iter().enumerate() {
            let (s0, c0) = (p_first * f).sin_cos();
            let (s1, c1) = (p_second * f).sin_cos();
            cos[pos * half + i] = c0;
            sin[pos * half + i] = s0;
            cos[pos * half + quarter + i] = c1;
            sin[pos * half + quarter + i] = s1;
        }
    }

    Ok(GlimmerPrepared {
        grid,
        patches,
        window_index,
        inv_window,
        cu_window,
        pos_taps,
        pos_weights,
        cos,
        sin,
    })
}

/// 2x2 pixel shuffle on host: rows in window order -> `[merged_tokens, dim * 4]` where element
/// `[m, d * 4 + k]` is feature `d` of the k-th patch (raster inside the 2x2 block) of merged token m.
pub fn glimmer_pixel_shuffle(
    hidden_window_order: &[u16],
    prep: &GlimmerPrepared,
    dim: usize,
) -> Vec<u16> {
    let g = prep.grid;
    let mut out = vec![0u16; g.merged_tokens() * dim * 4];
    for mr in 0..g.merged_h {
        for mc in 0..g.merged_w {
            let m = mr * g.merged_w + mc;
            for k in 0..4 {
                let (mh, mw) = (k / 2, k % 2);
                let raster = (2 * mr + mh) * g.grid_w + 2 * mc + mw;
                let src = prep.inv_window[raster] as usize * dim;
                let row = &hidden_window_order[src..src + dim];
                let dst = m * dim * 4;
                for (d, &v) in row.iter().enumerate() {
                    out[dst + d * 4 + k] = v;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_keeps_cell_multiples_and_cap() {
        let (h, w) = glimmer_smart_resize(1080, 1920, 28, 4096);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 4096);
        let (h, w) = glimmer_smart_resize(5000, 5000, 28, 4096);
        assert!((h / 28) * (w / 28) <= 4096);
        assert_eq!(glimmer_smart_resize(224, 224, 28, 4096), (224, 224));
    }

    #[test]
    fn f16_bits_match_known_values() {
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(0.0), 0);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
    }

    #[test]
    fn window_order_is_permutation_and_cu_covers_all() {
        let cfg = GlimmerVisionConfig {
            hidden_size: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
            intermediate_size: 8,
            patch_size: 14,
            temporal_patch: 2,
            merge_size: 2,
            pos_side: 4,
            ln_eps: 1e-5,
            rope_theta: 10000.0,
            text_hidden_size: 8,
            adapter_in: 32,
            adapter_hidden: 8,
            text_rms_eps: 1e-5,
            full_attention: vec![true],
        };
        let img = RgbImage {
            width: 14 * 10,
            height: 14 * 6,
            data: vec![128; 14 * 10 * 14 * 6 * 3],
        };
        let p = prepare_glimmer_image(&img, &cfg).unwrap();
        let mut sorted = p.window_index.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..60u32).collect::<Vec<_>>());
        assert_eq!(*p.cu_window.last().unwrap(), 60);
        assert!(p.cu_window.windows(2).all(|w| w[1] > w[0]));
    }
}
