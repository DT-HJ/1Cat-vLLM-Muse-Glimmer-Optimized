// SPDX-License-Identifier: Apache-2.0
// Muse Glimmer hybrid KV geometry shared by the VRAM planner and the runner.

use crate::{EngineConfig, ModelConfig, ModelFamily};

/// Muse Glimmer 1.5 sliding-window size (tokens) of its local-attention layers.
pub const GLIMMER_SWA_WINDOW: usize = 2048;

/// Opt-in hybrid KV for Muse Glimmer: sliding-window layers keep a bounded per-sequence ring
/// and only the global layers draw from the shared paged pool. Read by planner and runner so
/// both derive the same geometry.
pub fn glimmer_hybrid_kv_enabled() -> bool {
    std::env::var("ONECAT_GLIMMER_HYBRID_KV").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// `(global_layers, sliding_layers)` for Glimmer's repeating [SWA, SWA, SWA, global] pattern.
pub fn glimmer_layer_split(num_layers: usize) -> (usize, usize) {
    let global = num_layers / 4;
    (global, num_layers - global)
}

/// `(pool_bytes, fixed_swa_bytes, bytes_per_global_block)` when hybrid KV applies, else `None`.
pub(crate) fn glimmer_hybrid_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    prefill_chunk: usize,
    kv_cache_bytes: u64,
) -> Option<(u64, u64, u64)> {
    if model_cfg.family != ModelFamily::MuseGlimmer
        || !glimmer_hybrid_kv_enabled()
        || config.pp_size > 1
    {
        return None;
    }
    let (global, swa) = glimmer_layer_split(model_cfg.num_hidden_layers);
    let layout = crate::Inkling2CacheLayout::resolve_with_aux(
        global,
        swa,
        0,
        0,
        config.kv_codec,
        crate::KvCodecKind::Fp16,
        config.block_size,
        (model_cfg.num_key_value_heads / config.tp_size).max(1),
        model_cfg.head_dim,
        GLIMMER_SWA_WINDOW,
        prefill_chunk,
        config.max_concurrency.clamp(1, 64),
        if config.enable_prefix_cache { 16 } else { 0 },
    );
    let fixed = layout.total_swa_fixed_bytes as u64;
    // NVFP4 global layers also need an FP16 K+V expansion pool indexed by block id.
    let stage = if config.kv_codec == crate::KvCodecKind::Nvfp4Planar {
        (4 * config.block_size * (model_cfg.num_key_value_heads / config.tp_size).max(1) * model_cfg.head_dim) as u64
    } else {
        0
    };
    Some((
        kv_cache_bytes.saturating_sub(fixed),
        fixed,
        (layout.total_global_bytes_per_block as u64 + stage).max(1),
    ))
}
