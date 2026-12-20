// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer shared KV pool budgeting and per-consumer KV codec selection.

use anyhow::Result;
use onecat_ops::{Session, device_query};
use onecat_plan::{KvCodecKind, SM70ExecutionPlan, VramBudget};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::dflash2::DFlash2Meta;

/// Codec for the FP16-only consumers (SWA ring) when the global layers use NVFP4 KV.
pub(super) fn swa_ring_codec(c: KvCodecKind) -> KvCodecKind {
    if c == KvCodecKind::Nvfp4Planar { KvCodecKind::Fp16 } else { c }
}

/// DFlash-2 drafter KV codec: FP8 when the target uses NVFP4 KV (halves the drafter's per-block
/// cost; verification keeps decoding lossless), otherwise the target's codec.
pub(super) fn drafter_codec(c: KvCodecKind) -> KvCodecKind {
    if c == KvCodecKind::Nvfp4Planar { KvCodecKind::Fp8E4m3 } else { c }
}

/// Small-step capacity used for DFlash-2 tap/ctx sub-chunking and regular SWA rings.
pub(super) const DECOUPLE_CAP_TOKENS: usize = 2048;

#[allow(clippy::too_many_arguments)]
pub(super) fn budget_shared_kv_blocks(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    tp: usize,
    num_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    df_meta: Option<&DFlash2Meta>,
    df_max_batch: usize,
    max_step_tokens: usize,
    fixed_bytes: usize,
) -> Result<usize> {
    let main_data =
        (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let main_scale = block_size * local_kv_heads * plan.kv_codec.scale_bytes_per_token_head(head_dim);
    // Prefill expands NVFP4 global layers into a compact FP16 K+V staging area of fixed size
    // (not scaled with the pool) unless direct prefill is on.
    let stage_fixed = if plan.kv_codec == KvCodecKind::Nvfp4Planar {
        2 * super::layers::nvfp4_stage_tokens() * local_kv_heads * head_dim * 2
    } else {
        0
    };
    let fixed_bytes = fixed_bytes + stage_fixed;
    let main_per_blk = (num_layers * 2 * (main_data + main_scale)).max(1);
    let df_cap = max_step_tokens.min(DECOUPLE_CAP_TOKENS);
    // The drafter KV lives in the SWA ring pool (a fixed cost passed in `fixed_bytes`), so only
    // its scratch scales with nothing here.
    let (df_per_blk, df_scratch) = match df_meta {
        Some(dm) => (
            0,
            dm.estimate_scratch_vram_bytes_with_caps(
                tp,
                df_max_batch,
                max_step_tokens,
                df_cap,
                df_cap,
            ),
        ),
        None => (0, 0),
    };
    let per_blk = main_per_blk + df_per_blk;
    let free_now = device_query(sess.device_id())
        .map_or(plan.vram.kv_cache_bytes, |q| q.free_vram_bytes) as usize;
    // `ONECAT_GLIMMER_KV_HEADROOM_MIB` overrides the CUDA-graph/activation reserve; measured peak
    // use stays within ~130 MiB of the idle footprint, so the default can be trimmed per deployment.
    let headroom_override = std::env::var("ONECAT_GLIMMER_KV_HEADROOM_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mib| mib * 1024 * 1024);
    let graph_headroom = if let Some(h) = headroom_override {
        h
    } else if df_meta.is_some() && plan.enable_cudagraph {
        1024 * 1024 * 1024
    } else if plan.enable_cudagraph {
        512 * 1024 * 1024
    } else {
        256 * 1024 * 1024
    };
    let weight_delta = (arena.manifest.arena_bytes as usize)
        .saturating_sub(plan.vram.estimated_weights_bytes as usize);
    let plan_budget = (plan.vram.kv_cache_bytes as usize)
        .saturating_sub(weight_delta)
        .saturating_sub(df_scratch)
        .saturating_sub(fixed_bytes)
        .saturating_sub(graph_headroom);
    let live_budget = free_now
        .saturating_sub(df_scratch)
        .saturating_sub(fixed_bytes)
        .saturating_sub(graph_headroom);
    let usable_bytes = plan_budget.min(live_budget);
    info!(
        free_now_mib = free_now >> 20,
        plan_kv_mib = (plan.vram.kv_cache_bytes as usize) >> 20,
        weight_delta_mib = weight_delta >> 20,
        df_scratch_mib = df_scratch >> 20,
        fixed_mib = fixed_bytes >> 20,
        graph_headroom_mib = graph_headroom >> 20,
        plan_budget_mib = plan_budget >> 20,
        live_budget_mib = live_budget >> 20,
        per_blk_kib = per_blk >> 10,
        "Glimmer shared KV budget"
    );
    let blocks = (usable_bytes / per_blk).min(plan.vram.num_kv_blocks.max(1));
    VramBudget::require_blocks(blocks, 2)?;
    Ok(blocks)
}

/// Bytes of the drafter's ring KV pool plus its prefix-snapshot pool (K + V + scales, all layers).
pub(super) fn drafter_ring_bytes(
    df_meta: Option<&DFlash2Meta>,
    tp: usize,
    block_size: usize,
    ring_blocks_total: usize,
    prefix_blocks_total: usize,
    codec: KvCodecKind,
) -> usize {
    df_meta.map_or(0, |dm| {
        dm.kv_bytes_per_block(tp, block_size, codec) * (ring_blocks_total + prefix_blocks_total)
    })
}
