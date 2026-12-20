// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-SM70 GPU Muse-Glimmer 1.5 perception encoder (50-layer ViT-G/14 with
// window/full attention, axial 2D RoPE, 2x2 pixel shuffle, adapter MLP + projection + RMSNorm).
// Weights are read directly from a HuggingFace safetensors directory (BF16 -> FP16).
// Zero unsafe; reuses `onecat-ops::{linear, mem, norm_hc, tensor, vision}`.

use std::collections::VecDeque;
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatRmsNormDesc,
    OnecatSliceCopyDesc, OnecatStream, OnecatVisionLayerNormDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, Session,
};
use onecat_weights::{
    SafetensorsSource, SourceDtype, WeightSource, bf16_to_fp16_vec, f32_to_fp16_vec,
};
use tracing::info;

use crate::glimmer_vit::{
    GlimmerPrepared, GlimmerVisionConfig, f32_to_f16_bits, glimmer_pixel_shuffle,
    prepare_glimmer_image,
};
use crate::preprocess::RgbImage;

const GLIMMER_VISION_CACHE_CAP: usize = 16;

/// The block residual stream is stored divided by 32: the last blocks reach |h| ~ 2e5 (> FP16 max)
/// on massive-activation tokens. LayerNorm is scale invariant when eps is scaled by 1/32^2, so
/// `ln_pre` gamma/beta and the `proj`/`fc2` weights+biases carry the factor and every LayerNorm that
/// consumes the stream uses `eps / 1024`.
const STREAM_SCALE: f32 = 1.0 / 32.0;

struct GLinear {
    weight: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    out_features: i32,
    in_features: i32,
}

struct GNorm {
    gamma: DeviceBuffer,
    beta: DeviceBuffer,
}

struct GBlock {
    norm1: GNorm,
    qkv: GLinear,
    proj: GLinear,
    norm2: GNorm,
    fc1: GLinear,
    fc2: GLinear,
}

/// One image to encode and scatter into the text embedding rows of the current prefill step.
pub struct GlimmerVisionWork<'a> {
    pub image: &'a RgbImage,
    pub content_hash: u64,
    pub step_token_positions: &'a [i32],
}

/// Persistent scratch sized for the largest image (`max_merged` merged tokens), allocated at load so
/// the KV pool is sized around it and a 4096-token image can never OOM at request time.
struct Workspace {
    max_patches: usize,
    patches: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    pos: DeviceBuffer,
    cu_win: DeviceBuffer,
    h: DeviceBuffer,
    n: DeviceBuffer,
    sub: DeviceBuffer,
    qkv: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn: DeviceBuffer,
    mlp: DeviceBuffer,
    shuffled: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    proj: DeviceBuffer,
    out: DeviceBuffer,
    cu_full: DeviceBuffer,
    positions: DeviceBuffer,
}

impl Workspace {
    fn alloc(sess: &Session, cfg: &GlimmerVisionConfig, max_merged: usize) -> Result<Self> {
        let np = max_merged * cfg.merge_size * cfg.merge_size;
        let (dim, inter, half) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim / 2);
        let (hid, th) = (cfg.adapter_hidden, cfg.text_hidden_size);
        let b = |bytes: usize| sess.alloc_buffer(bytes);
        Ok(Self {
            max_patches: np,
            patches: b(np * cfg.patch_dim() * 2)?,
            cos: b(np * half * 4)?,
            sin: b(np * half * 4)?,
            pos: b(np * dim * 2)?,
            cu_win: b((np / 1 + 2) * 4)?,
            h: b(np * dim * 2)?,
            n: b(np * dim * 2)?,
            sub: b(np * dim * 2)?,
            qkv: b(np * 3 * dim * 2)?,
            q: b(np * dim * 2)?,
            k: b(np * dim * 2)?,
            v: b(np * dim * 2)?,
            attn: b(np * dim * 2)?,
            mlp: b(np * inter * 2)?,
            shuffled: b(max_merged * cfg.adapter_in * 2)?,
            a: b(max_merged * hid * 2)?,
            b: b(max_merged * hid * 2)?,
            proj: b(max_merged * th * 2)?,
            out: b(max_merged * th * 2)?,
            cu_full: b(2 * 4)?,
            positions: b(max_merged * 4)?,
        })
    }
}

pub struct GlimmerVisionTower {
    pub cfg: GlimmerVisionConfig,
    max_merged: usize,
    ws: Workspace,
    patch_embed: GLinear,
    pos_table: Vec<f32>,
    ln_pre: GNorm,
    blocks: Vec<GBlock>,
    ln_post: GNorm,
    adapter1: GLinear,
    adapter2: GLinear,
    projection: GLinear,
    ones_text: DeviceBuffer,
    span_cache: VecDeque<(u64, usize, Vec<u16>)>,
}

fn raw_to_f16_bytes(sf: &SafetensorsSource, name: &str) -> Result<Vec<u8>> {
    let meta = sf
        .meta(name)
        .with_context(|| format!("missing Glimmer vision tensor '{name}'"))?;
    let raw = sf.read_tensor_vec(name)?;
    Ok(match meta.dtype {
        SourceDtype::F16 => raw,
        SourceDtype::Bf16 => bf16_to_fp16_vec(&raw)?,
        SourceDtype::F32 => f32_to_fp16_vec(&raw)?,
        other => bail!("unsupported vision tensor dtype {other:?} for '{name}'"),
    })
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = -1i32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127 - 14) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (man << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn upload_bytes(sess: &Session, bytes: &[u8], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(bytes.len())?;
    buf.copy_from_host_slice(bytes, stream)?;
    Ok(buf)
}

fn scale_f16_bytes(bytes: &[u8], factor: f32) -> Vec<u8> {
    bytes
        .chunks_exact(2)
        .flat_map(|c| f32_to_f16_bits(f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])) * factor).to_le_bytes())
        .collect()
}

fn load_buf_scaled(sess: &Session, sf: &SafetensorsSource, name: &str, factor: f32, s: OnecatStream) -> Result<DeviceBuffer> {
    upload_bytes(sess, &scale_f16_bytes(&raw_to_f16_bytes(sf, name)?, factor), s)
}

fn load_linear(
    sess: &Session,
    sf: &SafetensorsSource,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    has_bias: bool,
    s: OnecatStream,
) -> Result<GLinear> {
    load_linear_scaled(sess, sf, prefix, out_features, in_features, has_bias, 1.0, s)
}

#[allow(clippy::too_many_arguments)]
fn load_linear_scaled(
    sess: &Session,
    sf: &SafetensorsSource,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    has_bias: bool,
    factor: f32,
    s: OnecatStream,
) -> Result<GLinear> {
    Ok(GLinear {
        weight: load_buf_scaled(sess, sf, &format!("{prefix}.weight"), factor, s)?,
        bias: if has_bias {
            Some(load_buf_scaled(sess, sf, &format!("{prefix}.bias"), factor, s)?)
        } else {
            None
        },
        out_features: out_features as i32,
        in_features: in_features as i32,
    })
}

fn load_norm(sess: &Session, sf: &SafetensorsSource, prefix: &str, s: OnecatStream) -> Result<GNorm> {
    load_norm_scaled(sess, sf, prefix, 1.0, s)
}

fn load_norm_scaled(sess: &Session, sf: &SafetensorsSource, prefix: &str, factor: f32, s: OnecatStream) -> Result<GNorm> {
    Ok(GNorm {
        gamma: load_buf_scaled(sess, sf, &format!("{prefix}.weight"), factor, s)?,
        beta: load_buf_scaled(sess, sf, &format!("{prefix}.bias"), factor, s)?,
    })
}

/// q/k/v projections are stored separately; concatenate rows so one GEMM produces `[n, 3*dim]`.
fn load_qkv(sess: &Session, sf: &SafetensorsSource, prefix: &str, dim: usize, s: OnecatStream) -> Result<GLinear> {
    let mut w = Vec::with_capacity(3 * dim * dim * 2);
    let mut b = Vec::with_capacity(3 * dim * 2);
    for part in ["q_proj", "k_proj", "v_proj"] {
        w.extend_from_slice(&raw_to_f16_bytes(sf, &format!("{prefix}.{part}.weight"))?);
        b.extend_from_slice(&raw_to_f16_bytes(sf, &format!("{prefix}.{part}.bias"))?);
    }
    Ok(GLinear {
        weight: upload_bytes(sess, &w, s)?,
        bias: Some(upload_bytes(sess, &b, s)?),
        out_features: (3 * dim) as i32,
        in_features: dim as i32,
    })
}

fn run_linear(
    sess: &Session,
    lin: &GLinear,
    input: DevicePtr,
    output: DeviceMutPtr,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: input.as_ptr(),
            b: lin.weight.as_ptr(),
            bias: lin.bias.as_ref().map_or(ptr::null(), DeviceBuffer::as_ptr),
            c: output.as_mut_ptr(),
            m,
            n: lin.out_features,
            k: lin.in_features,
            alpha: 1.0,
            beta: 0.0,
            out_fp32: false,
            accumulate_fp32: true,
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn layer_norm(
    norm: &GNorm,
    input: &DeviceBuffer,
    residual_in: Option<&DeviceBuffer>,
    output: Option<&DeviceBuffer>,
    residual_out: Option<&DeviceBuffer>,
    tokens: i32,
    dim: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    let scratch_out = output.map_or(ptr::null_mut(), DeviceBuffer::as_mut_ptr);
    ops_vision::layernorm_fp16(
        &OnecatVisionLayerNormDesc {
            input: input.as_ptr(),
            residual_in: residual_in.map_or(ptr::null(), DeviceBuffer::as_ptr),
            gamma: norm.gamma.as_ptr(),
            beta: norm.beta.as_ptr(),
            output: scratch_out,
            residual_out: residual_out.map_or(ptr::null_mut(), DeviceBuffer::as_mut_ptr),
            num_tokens: tokens,
            hidden_size: dim,
            eps,
        },
        stream,
    )
}

impl GlimmerVisionTower {
    /// Loads the tower from `dir` (needs `config.json` + safetensors holding the
    /// `model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*` tensors).
    pub fn try_load_from_dir(
        sess: &Session,
        dir: &Path,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if dir.as_os_str().is_empty() || !dir.is_dir() {
            return Ok(None);
        }
        let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
            return Ok(None);
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return Ok(None);
        };
        let Some(cfg) = GlimmerVisionConfig::from_config_json(&root) else {
            return Ok(None);
        };
        if cfg.text_hidden_size as i32 != expected_text_hidden {
            bail!(
                "Glimmer vision text_hidden_size ({}) != model hidden_size ({expected_text_hidden})",
                cfg.text_hidden_size
            );
        }
        let Ok(sf) = SafetensorsSource::open(dir) else {
            return Ok(None);
        };
        let vt = "model.vision_tower";
        if sf.meta(&format!("{vt}.patch_embedder.patch_embedding.weight")).is_none() {
            return Ok(None);
        }
        let dim = cfg.hidden_size;
        let patch_embed = load_linear(
            sess,
            &sf,
            &format!("{vt}.patch_embedder.patch_embedding"),
            dim,
            cfg.patch_dim(),
            false,
            stream,
        )?;
        let table_bytes = raw_to_f16_bytes(&sf, &format!("{vt}.patch_embedder.position_embedding_table.weight"))?;
        let pos_table: Vec<f32> = table_bytes
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        if pos_table.len() != cfg.pos_side * cfg.pos_side * dim {
            bail!("Glimmer position table has {} values, expected {}", pos_table.len(), cfg.pos_side * cfg.pos_side * dim);
        }
        let ln_pre = load_norm_scaled(sess, &sf, &format!("{vt}.ln_pre"), STREAM_SCALE, stream)?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("{vt}.layers.{i}");
            blocks.push(GBlock {
                norm1: load_norm(sess, &sf, &format!("{bp}.norm1"), stream)?,
                qkv: load_qkv(sess, &sf, &format!("{bp}.attn"), dim, stream)?,
                proj: load_linear_scaled(sess, &sf, &format!("{bp}.attn.proj"), dim, dim, true, STREAM_SCALE, stream)?,
                norm2: load_norm(sess, &sf, &format!("{bp}.norm2"), stream)?,
                fc1: load_linear(sess, &sf, &format!("{bp}.mlp.fc1"), cfg.intermediate_size, dim, true, stream)?,
                fc2: load_linear_scaled(sess, &sf, &format!("{bp}.mlp.fc2"), dim, cfg.intermediate_size, true, STREAM_SCALE, stream)?,
            });
        }
        let ln_post = load_norm(sess, &sf, &format!("{vt}.ln_post"), stream)?;
        let adapter1 = load_linear(sess, &sf, "model.vision_adapter.fc1", cfg.adapter_hidden, cfg.adapter_in, false, stream)?;
        let adapter2 = load_linear(sess, &sf, "model.vision_adapter.fc2", cfg.adapter_hidden, cfg.adapter_hidden, false, stream)?;
        let projection = load_linear(sess, &sf, "model.vision_projection", cfg.text_hidden_size, cfg.adapter_hidden, false, stream)?;
        let max_merged = crate::glimmer_vit::GLIMMER_DEFAULT_MAX_IMAGE_TOKENS;
        let ws = Workspace::alloc(sess, &cfg, max_merged)?;
        let ones: Vec<u8> = (0..cfg.text_hidden_size).flat_map(|_| f32_to_f16_bits(1.0).to_le_bytes()).collect();
        let ones_text = upload_bytes(sess, &ones, stream)?;
        ops_mem::stream_sync(stream)?;
        info!(
            layers = cfg.num_layers,
            dim,
            heads = cfg.num_heads,
            window = cfg.pos_side,
            text_hidden = cfg.text_hidden_size,
            "loaded pure-SM70 Muse-Glimmer perception encoder"
        );
        Ok(Some(Self {
            cfg,
            max_merged,
            ws,
            patch_embed,
            pos_table,
            ln_pre,
            blocks,
            ln_post,
            adapter1,
            adapter2,
            projection,
            ones_text,
            span_cache: VecDeque::with_capacity(GLIMMER_VISION_CACHE_CAP),
        }))
    }

    /// Encodes every staged image (host LRU on `content_hash`) and scatters its merged-token
    /// embeddings into `text_embeds_inout` rows `step_token_positions` (negative = outside chunk).
    pub fn encode_and_scatter(
        &mut self,
        sess: &Session,
        items: &[GlimmerVisionWork<'_>],
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        let text_h = self.cfg.text_hidden_size;
        let mut total = 0i32;
        for item in items {
            if !item
                .step_token_positions
                .iter()
                .any(|&p| p >= 0 && p < num_text_tokens)
            {
                continue;
            }
            let n_span = if let Some(cached) = self.lookup_cache(item.content_hash) {
                let bytes = u16_slice_bytes(cached);
                let n = cached.len() / text_h;
                self.ws.out.copy_from_host_slice(&bytes, stream)?;
                n
            } else {
                let n_tok = self.encode_one_image(sess, item.image, stream)?;
                let mut host = vec![0u16; n_tok * text_h];
                self.ws.out.copy_to_host_slice(&mut host, stream)?;
                ops_mem::stream_sync(stream)?;
                self.insert_cache(item.content_hash, n_tok, host);
                n_tok
            };
            if n_span != item.step_token_positions.len() {
                bail!(
                    "Glimmer vision produced {n_span} tokens != {} step_token_positions",
                    item.step_token_positions.len()
                );
            }
            self.ws.positions.copy_from_host_slice(item.step_token_positions, stream)?;
            ops_vision::scatter_embed_fp16(
                DevicePtr::from_buf(&self.ws.out),
                DevicePtr::from_buf(&self.ws.positions),
                text_embeds_inout,
                n_span as i32,
                num_text_tokens,
                text_h as i32,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            total += n_span as i32;
        }
        Ok(total)
    }

    fn lookup_cache(&self, hash: u64) -> Option<&[u16]> {
        self.span_cache
            .iter()
            .find(|(h, _, _)| *h == hash)
            .map(|(_, _, d)| d.as_slice())
    }

    fn insert_cache(&mut self, hash: u64, n_tok: usize, data: Vec<u16>) {
        if self.span_cache.len() >= GLIMMER_VISION_CACHE_CAP {
            self.span_cache.pop_front();
        }
        self.span_cache.push_back((hash, n_tok, data));
    }

    /// Host-computed position-table interpolation for the window-ordered patches, FP16 `[n, dim]`.
    fn pos_embed(&self, prep: &GlimmerPrepared) -> Vec<u8> {
        let dim = self.cfg.hidden_size;
        let mut out = Vec::with_capacity(prep.pos_taps.len() * dim * 2);
        let mut acc = vec![0f32; dim];
        for (taps, ws) in prep.pos_taps.iter().zip(&prep.pos_weights) {
            acc.fill(0.0);
            for (t, w) in taps.iter().zip(ws) {
                if *w == 0.0 {
                    continue;
                }
                let row = &self.pos_table[*t as usize * dim..(*t as usize + 1) * dim];
                for (a, r) in acc.iter_mut().zip(row) {
                    *a += w * r;
                }
            }
            for a in &acc {
                out.extend_from_slice(&f32_to_f16_bits(*a).to_le_bytes());
            }
        }
        out
    }

    /// Runs the encoder for one image; the `[merged, text_hidden]` FP16 result is left in `ws.out`.
    fn encode_one_image(&self, sess: &Session, img: &RgbImage, stream: OnecatStream) -> Result<usize> {
        let prep = prepare_glimmer_image(img, &self.cfg)?;
        let n = prep.grid.grid_h * prep.grid.grid_w;
        let m = prep.grid.merged_tokens();
        if m > self.max_merged || n > self.ws.max_patches {
            bail!("Glimmer vision image yields {m} merged tokens > supported {}", self.max_merged);
        }
        let n_i32 = n as i32;
        let dim = self.cfg.hidden_size;
        let dim_i32 = dim as i32;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.ln_eps;
        let eps_s = eps * STREAM_SCALE * STREAM_SCALE;
        let ws = &self.ws;

        ws.patches.copy_from_host_slice(&prep.patches, stream)?;
        ws.cos.copy_from_host_slice(&prep.cos, stream)?;
        ws.sin.copy_from_host_slice(&prep.sin, stream)?;
        ws.pos.copy_from_host_slice(&self.pos_embed(&prep), stream)?;
        ws.cu_full.copy_from_host_slice(&[0i32, n_i32], stream)?;
        ws.cu_win.copy_from_host_slice(&prep.cu_window, stream)?;
        let num_windows = (prep.cu_window.len() - 1) as i32;

        // Patch embedding + learned position embedding, then ln_pre (output = residual stream).
        run_linear(sess, &self.patch_embed, DevicePtr::from_buf(&ws.patches), DeviceMutPtr::from_buf(&ws.sub), n_i32, stream)?;
        ops_norm::add_fp16(DevicePtr::from_buf(&ws.sub), DevicePtr::from_buf(&ws.pos), DeviceMutPtr::from_buf(&ws.qkv), (n * dim) as i64, stream)?;
        debug_dump("embed", &ws.qkv, n * dim, stream)?;
        layer_norm(&self.ln_pre, &ws.qkv, None, Some(&ws.h), None, n_i32, dim_i32, eps, stream)?;
        debug_dump("ln_pre", &ws.h, n * dim, stream)?;

        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        // `ws.n` always holds norm1 of the current residual stream at the top of each block: the
        // first block computes it here, later blocks get it from the previous fused residual+norm.
        layer_norm(&self.blocks[0].norm1, &ws.h, None, Some(&ws.n), None, n_i32, dim_i32, eps_s, stream)?;
        for (i, blk) in self.blocks.iter().enumerate() {
            run_linear(sess, &blk.qkv, DevicePtr::from_buf(&ws.n), DeviceMutPtr::from_buf(&ws.qkv), n_i32, stream)?;
            for (src_col, dst) in [(0, &ws.q), (dim_i32, &ws.k), (2 * dim_i32, &ws.v)] {
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: ws.qkv.as_ptr(),
                        dst: dst.as_mut_ptr(),
                        num_rows: n_i32,
                        copy_cols: dim_i32,
                        src_stride: 3 * dim_i32,
                        dst_stride: dim_i32,
                        src_col_off: src_col,
                        dst_col_off: 0,
                    },
                    stream,
                )?;
            }
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: ws.q.as_mut_ptr(),
                    k_inout: ws.k.as_mut_ptr(),
                    rotary_pos_cos: DevicePtr::from_buf(&ws.cos).as_typed_ptr::<f32>(),
                    rotary_pos_sin: DevicePtr::from_buf(&ws.sin).as_typed_ptr::<f32>(),
                    total_tokens: n_i32,
                    num_heads: self.cfg.num_heads as i32,
                    head_dim: self.cfg.head_dim as i32,
                    neox_style: true,
                },
                stream,
            )?;
            let (cu, segments) = if self.cfg.full_attention.get(i).copied().unwrap_or(true) {
                (&ws.cu_full, 1)
            } else {
                (&ws.cu_win, num_windows)
            };
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: ws.q.as_ptr(),
                    k: ws.k.as_ptr(),
                    v: ws.v.as_ptr(),
                    cu_seqlens: DevicePtr::from_buf(cu).as_typed_ptr::<i32>(),
                    output: ws.attn.as_mut_ptr(),
                    total_tokens: n_i32,
                    num_images: segments,
                    num_heads: self.cfg.num_heads as i32,
                    head_dim: self.cfg.head_dim as i32,
                    softmax_scale: scale,
                },
                stream,
            )?;
            run_linear(sess, &blk.proj, DevicePtr::from_buf(&ws.attn), DeviceMutPtr::from_buf(&ws.sub), n_i32, stream)?;
            // h += attn; n = norm2(h)
            layer_norm(&blk.norm2, &ws.sub, Some(&ws.h), Some(&ws.n), Some(&ws.h), n_i32, dim_i32, eps_s, stream)?;
            run_linear(sess, &blk.fc1, DevicePtr::from_buf(&ws.n), DeviceMutPtr::from_buf(&ws.mlp), n_i32, stream)?;
            ops_vision::gelu_fp16(DevicePtr::from_buf(&ws.mlp), DeviceMutPtr::from_buf(&ws.mlp), (n * inter) as i64, stream)?;
            run_linear(sess, &blk.fc2, DevicePtr::from_buf(&ws.mlp), DeviceMutPtr::from_buf(&ws.sub), n_i32, stream)?;
            // h += mlp; the next block's norm1 / the final ln_post consumes the sum.
            if let Some(next) = self.blocks.get(i + 1) {
                layer_norm(&next.norm1, &ws.sub, Some(&ws.h), Some(&ws.n), Some(&ws.h), n_i32, dim_i32, eps_s, stream)?;
                if i < 4 || i % 10 == 9 || i >= 30 {
                    debug_dump(&format!("block{i}"), &ws.h, n * dim, stream)?;
                }
            } else {
                debug_dump("last_h", &ws.h, n * dim, stream)?;
                debug_dump("last_mlp", &ws.sub, n * dim, stream)?;
                layer_norm(&self.ln_post, &ws.sub, Some(&ws.h), Some(&ws.n), None, n_i32, dim_i32, eps_s, stream)?;
            }
        }

        // ln_post output (window order) -> host 2x2 pixel shuffle -> adapter -> projection -> RMSNorm.
        let mut vit_host = vec![0u16; n * dim];
        ws.n.copy_to_host_slice(&mut vit_host, stream)?;
        ops_mem::stream_sync(stream)?;
        debug_dump("lnpost", &ws.n, n * dim, stream)?;
        let shuffled = glimmer_pixel_shuffle(&vit_host, &prep, dim);
        let m_i32 = m as i32;
        ws.shuffled.copy_from_host_slice(&shuffled, stream)?;
        let hid = self.cfg.adapter_hidden;
        let text_h = self.cfg.text_hidden_size;
        debug_dump("shuffled", &ws.shuffled, m * dim * 4, stream)?;
        run_linear(sess, &self.adapter1, DevicePtr::from_buf(&ws.shuffled), DeviceMutPtr::from_buf(&ws.a), m_i32, stream)?;
        ops_vision::gelu_fp16(DevicePtr::from_buf(&ws.a), DeviceMutPtr::from_buf(&ws.a), (m * hid) as i64, stream)?;
        debug_dump("a1", &ws.a, m * hid, stream)?;
        run_linear(sess, &self.adapter2, DevicePtr::from_buf(&ws.a), DeviceMutPtr::from_buf(&ws.b), m_i32, stream)?;
        ops_vision::gelu_fp16(DevicePtr::from_buf(&ws.b), DeviceMutPtr::from_buf(&ws.b), (m * hid) as i64, stream)?;
        debug_dump("a2", &ws.b, m * hid, stream)?;
        run_linear(sess, &self.projection, DevicePtr::from_buf(&ws.b), DeviceMutPtr::from_buf(&ws.proj), m_i32, stream)?;
        debug_dump("proj", &ws.proj, m * text_h, stream)?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: ws.proj.as_ptr(),
                weight: self.ones_text.as_ptr(),
                output: ws.out.as_mut_ptr(),
                num_tokens: m_i32,
                hidden_size: text_h as i32,
                eps: self.cfg.text_rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        Ok(m)
    }
}

fn debug_dump(name: &str, buf: &DeviceBuffer, elems: usize, stream: OnecatStream) -> Result<()> {
    if let Ok(dir) = std::env::var("ONECAT_GLIMMER_DEBUG_DIR") {
        let mut host = vec![0u16; elems];
        buf.copy_to_host_slice(&mut host, stream)?;
        ops_mem::stream_sync(stream)?;
        std::fs::write(format!("{dir}/{name}.f16"), u16_slice_bytes(&host))?;
    }
    Ok(())
}

fn u16_slice_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

