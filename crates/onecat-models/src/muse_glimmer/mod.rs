// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Production Muse-Glimmer 1.5 Rank Model Runner (NVFP4 & BF16->FP16 + DFlash-2).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

mod dflash2;
mod kv_budget;
mod layers;
mod layers_overlap;
mod runner;
mod types;
mod vision;

use std::fs;
use std::io::{BufWriter, Write};
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{
    KvCodecKind,
    AccelerationProfile, CommAccelPolicy, ModelConfig, SM70ExecutionPlan,
};
use onecat_weights::{
    MuseGlimmerPackMeta, WeightArena, muse_glimmer_padded_vocab, parse_muse_glimmer_meta,
};
use serde_json::Value;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::dflash2::{
    DFlash2DraftHeadMode, DFlash2HostConfig, DFlash2Meta, SharedDFlash2Engine, detect_dflash2_meta,
};
use crate::blocks::{
    ForwardOutcome, LmHeadConfig, LmHeadWeight, PagedKvArena, StepCancelContext, StepDeviceStaging,
    StepStagingConfig, UnifiedLmHead, resolve_max_batch,
};

use self::kv_budget::{budget_shared_kv_blocks, drafter_codec, drafter_ring_bytes, swa_ring_codec};
use self::layers::forward_backbone;
use self::vision::GlimmerVisionState;
pub use self::types::muse_glimmer_spec_widths_for_bucket;
use self::types::{
    KvLoc, MuseGlimmerLayerWeights, MuseGlimmerScratch, MuseGlimmerShared, StepPtrs,
};
use crate::inkling2::swa_ring::SwaRingManager;

const FP16_ONE_BITS: u16 = 0x3C00;
const DFLASH2_MAX_BATCH_CAP: usize = 32;
const DFLASH2_MAX_STEPS_CAP: usize = 7;

pub struct MuseGlimmerRank {
    shared: Arc<MuseGlimmerShared>,
    scratch: MuseGlimmerScratch,
    accel: AccelerationProfile,
    step_io: StepDeviceStaging,
    lm_head: UnifiedLmHead,
    lm_head_scaled_in_weight: bool,
    max_batch: usize,
    dflash2: Option<SharedDFlash2Engine>,
    capture_spec_k: usize,
    has_rope_pos_delta: bool,
    /// Local KL-gate tool: when `ONECAT_DUMP_LOGITS_FILE` is set, every prefill step appends the
    /// exact full-vocab FP16 logits of all its token rows (rank 0 writes, all ranks gather).
    logit_dump: Option<LogitDump>,
    vision: GlimmerVisionState,
    /// Hybrid KV: per-sequence SWA ring arena for the sliding-window layers (None = all-paged).
    swa_ring: Option<SwaRingManager>,
    num_prefix_state_slots: usize,
}

struct LogitDump {
    writer: Option<BufWriter<fs::File>>,
}

const LOGIT_DUMP_TILE: usize = 64;

impl MuseGlimmerRank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let tp = plan.tp_size.max(1);
        let meta = load_or_fallback_meta(&arena, model_cfg, tp, stream)?;
        // Load the replicated perception encoder before KV sizing so its VRAM is accounted for.
        let vision = GlimmerVisionState::load(
            sess,
            &model_cfg.sources.model_dir,
            meta.hidden_size as i32,
            stream,
        )?;

        let vocab_size = meta.vocab_size as i32;
        let unpadded_vocab_size = meta.unpadded_vocab_size as i32;
        let hidden_size = meta.hidden_size as i32;
        let inter_local = (meta.intermediate_size / tp) as i32;
        let local_q_heads = (meta.num_attention_heads / tp) as i32;
        let local_kv_heads = (meta.num_key_value_heads / tp).max(1) as i32;
        let head_dim = meta.head_dim as i32;
        let block_size = plan.block_size.max(1);

        let (_, embed_raw) = arena.get("embed_tokens.weight")?;
        let (_, norm_raw) = arena.get("norm.weight")?;
        let mut layers = Vec::with_capacity(meta.num_hidden_layers);
        for i in 0..meta.num_hidden_layers {
            let p = format!("layers.{i}");
            let is_sliding = meta.layer_is_sliding.get(i).copied().unwrap_or(false);
            let use_rope = meta.layer_use_rope.get(i).copied().unwrap_or(is_sliding);
            layers.push(MuseGlimmerLayerWeights {
                input_layernorm: DevicePtr::from_raw(
                    arena.get(&format!("{p}.input_layernorm.weight"))?.1,
                ),
                post_attention_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_attention_layernorm.weight"))?
                        .1,
                ),
                pre_feedforward_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.pre_feedforward_layernorm.weight"))?
                        .1,
                ),
                post_feedforward_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_feedforward_layernorm.weight"))?
                        .1,
                ),
                qkvg_proj: LinearWeight::resolve(&arena, &format!("{p}.self_attn.qkvg_proj"))?,
                o_proj: LinearWeight::resolve(&arena, &format!("{p}.self_attn.o_proj"))?,
                mlp_gate_up_proj: LinearWeight::resolve(&arena, &format!("{p}.mlp.gate_up_proj"))?,
                mlp_down_proj: LinearWeight::resolve(&arena, &format!("{p}.mlp.down_proj"))?,
                sliding_window: if is_sliding {
                    meta.sliding_window as i32
                } else {
                    0
                },
                rotary_dim: if use_rope { head_dim } else { 0 },
            });
        }

        let mut lm_w = LinearWeight::resolve(&arena, "lm_head")?;
        let lm_local = lm_w.out_features();
        let lm_sharded = tp > 1 && lm_local * (tp as i32) == vocab_size;
        let lm_offset = if lm_sharded {
            (rank as i32) * lm_local
        } else {
            0
        };
        let mult = meta.output_multiplier;
        let lm_head_scaled_in_weight = if (mult - 1.0).abs() > 1e-6 && mult > 0.0 {
            match lm_w {
                LinearWeight::Nvfp4 {
                    ref mut global_scale,
                    ..
                } => {
                    *global_scale *= mult;
                    true
                }
                // `pack_muse_glimmer` folds `output_multiplier` into dense FP16 `lm_head.weight`
                // so both target logits and DFlash-2 `SpecCandidateSelector` (QPN8 top-K) see
                // identically scaled logits with zero extra runtime scaling launch.
                LinearWeight::Fp16 { .. } => true,
                _ => false,
            }
        } else {
            false
        };

        // Gate DFlash-2 strictly on `plan.mtp_steps > 0`.
        let df_meta: Option<DFlash2Meta> = if plan.mtp_steps > 0 {
            detect_dflash2_meta(&arena, stream)?
        } else {
            None
        };
        let max_batch = resolve_max_batch(plan);
        let df_steps = df_meta.as_ref().map_or(0, |dm| {
            plan.mtp_steps
                .min(DFLASH2_MAX_STEPS_CAP)
                .clamp(1, dm.max_steps())
        });
        let df_max_batch = if df_steps > 0 {
            plan.max_concurrency.clamp(1, DFLASH2_MAX_BATCH_CAP)
        } else {
            0
        };
        let max_spec_toks = df_max_batch * (df_steps + 1);
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(max_spec_toks)
            .max(256);
        let max_logit_rows = max_batch.max(max_spec_toks).max(64);
        let workspace_bytes = 256 * 1024 * 1024;

        let mut lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size: tp,
                vocab_size,
                hidden_size,
                vocab_local: lm_local,
                vocab_offset: lm_offset,
                sharded: lm_sharded,
                max_logit_rows,
                max_full_logit_rows: max_logit_rows,
                max_last_hidden_rows: max_logit_rows,
                alloc_packed_argmax: true,
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(lm_w),
            },
            stream,
        )?
        .with_unpadded_vocab_size(unpadded_vocab_size);
        if lm_head.weight.as_fp16_ptr().is_some() {
            lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }

        let scratch = MuseGlimmerScratch::alloc(
            sess,
            max_step_tokens,
            max_logit_rows,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            workspace_bytes,
            stream,
        )?;

        let d_ones_h = sess.alloc_buffer((hidden_size as usize) * 2)?;
        d_ones_h.copy_from_host_slice(&vec![FP16_ONE_BITS; hidden_size as usize], stream)?;
        let d_ones_d = sess.alloc_buffer((head_dim as usize) * 2)?;
        d_ones_d.copy_from_host_slice(&vec![FP16_ONE_BITS; head_dim as usize], stream)?;

        let max_pos = plan
            .max_context
            .max(4096)
            .min(model_cfg.max_position_embeddings.max(4096));
        let cos_sin_cache = sess.alloc_buffer(max_pos * (head_dim as usize) * 4)?;
        ops_attention::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            head_dim,
            meta.rope_theta,
            1.0,
            stream,
        )?;

        // Hybrid KV: sliding-window layers use a bounded per-sequence ring; only the global
        // layers draw from the shared paged pool.
        let hybrid_kv = onecat_plan::glimmer_hybrid_kv_enabled();
        if plan.kv_codec == KvCodecKind::Nvfp4Planar && !hybrid_kv {
            anyhow::bail!("--kv-codec nvfp4 on Muse Glimmer requires ONECAT_GLIMMER_HYBRID_KV=1");
        }
        let num_layers_total = meta.num_hidden_layers;
        let swa_layer_ids: Vec<usize> = if hybrid_kv {
            (0..num_layers_total)
                .filter(|&i| layers[i].sliding_window > 0)
                .collect()
        } else {
            Vec::new()
        };
        let num_swa = swa_layer_ids.len();
        let num_global = num_layers_total - num_swa;
        let mut kv_loc = Vec::with_capacity(num_layers_total);
        let (mut gi, mut si) = (0usize, 0usize);
        for i in 0..num_layers_total {
            if swa_layer_ids.binary_search(&i).is_ok() {
                kv_loc.push(KvLoc::Swa(si));
                si += 1;
            } else {
                kv_loc.push(KvLoc::Global(gi));
                gi += 1;
            }
        }
        let num_prefix_state_slots = if hybrid_kv && plan.enable_prefix_cache { 16usize } else { 0 };
        let max_swa_window = meta.sliding_window;
        let swa_codec = swa_ring_codec(plan.kv_codec);
        let swa_small_chunk = max_step_tokens.min(kv_budget::DECOUPLE_CAP_TOKENS);
        let swa_use_big_ring = max_step_tokens > swa_small_chunk && num_swa > 0;
        let swa_layout = onecat_plan::Inkling2CacheLayout::resolve_with_aux(
            num_global,
            num_swa,
            0,
            0,
            plan.kv_codec,
            swa_codec,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            if num_swa > 0 { max_swa_window } else { 0 },
            swa_small_chunk,
            max_batch,
            num_prefix_state_slots,
        );
        let swa_big_ring_blocks = if swa_use_big_ring {
            onecat_plan::Inkling2CacheLayout::compute_ring_blocks(
                max_swa_window,
                max_step_tokens,
                block_size,
            )
        } else {
            swa_layout.ring_blocks
        };
        let swa_ring_total_blocks = if swa_use_big_ring {
            swa_big_ring_blocks
                + swa_layout.num_active_rings * swa_layout.ring_blocks
                + 1
                + 1
        } else {
            swa_layout.swa_ring_total_blocks
        };
        let swa_prefix_total_blocks = swa_layout.swa_prefix_total_blocks;
        let swa_aux_bpb = onecat_plan::Inkling2CacheLayout::bytes_per_block_per_visit(
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            swa_codec,
        );
        let swa_fixed_bytes = num_swa * (swa_ring_total_blocks + swa_prefix_total_blocks) * swa_aux_bpb;
        let total_kv_blocks = budget_shared_kv_blocks(
            sess,
            &arena,
            plan,
            tp,
            num_global,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            df_meta.as_ref(),
            df_max_batch,
            max_step_tokens,
            swa_fixed_bytes
                + drafter_ring_bytes(
                    df_meta.as_ref(),
                    tp,
                    block_size,
                    swa_ring_total_blocks,
                    swa_prefix_total_blocks,
                    drafter_codec(plan.kv_codec),
                ),
        )?;
        let kv_arena = PagedKvArena::alloc(
            sess,
            num_global,
            total_kv_blocks,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            plan.kv_codec,
            stream,
        )?;

        let max_kv_tokens = kv_arena.usable_blocks * block_size;
        let graph_max_kv_len = max_kv_tokens.min(max_pos).max(block_size) as i32;
        let max_blocks_per_seq_cap = (graph_max_kv_len as usize).div_ceil(block_size).max(1);

        // Compact FP16 expansion area for NVFP4 global layers (fixed size, sequence-major, addressed
        // through its own block table); absent when direct prefill is selected.
        let kv_stage_blocks = layers::nvfp4_stage_tokens() / block_size;
        let (kv_stage, kv_stage_table) = if plan.kv_codec == KvCodecKind::Nvfp4Planar && kv_stage_blocks > 0 {
            let bytes = kv_stage_blocks * block_size * local_kv_heads as usize * head_dim as usize * 2;
            let table_bytes = max_batch * max_blocks_per_seq_cap * std::mem::size_of::<i32>();
            (
                Some((sess.alloc_zeroed(bytes, stream)?, sess.alloc_zeroed(bytes, stream)?)),
                Some(sess.alloc_zeroed(table_bytes, stream)?),
            )
        } else {
            (None, None)
        };

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch.max(max_spec_toks),
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let swa_ring = if num_swa > 0 {
            let usable_state_slots = df_meta.as_ref().map_or(max_batch, |_| {
                max_batch + 2 + df_max_batch * (df_steps + 1)
            });
            let mgr = if swa_use_big_ring {
                SwaRingManager::alloc_with_big_ring(
                    sess,
                    num_swa,
                    swa_layout.num_active_rings,
                    swa_layout.ring_blocks,
                    swa_big_ring_blocks,
                    swa_small_chunk,
                    swa_layout.tail_blocks,
                    max_swa_window,
                    block_size,
                    local_kv_heads as usize,
                    head_dim as usize,
                    swa_codec,
                    usable_state_slots + 1 + num_prefix_state_slots,
                    usable_state_slots as i32,
                    (usable_state_slots + 1) as i32,
                    num_prefix_state_slots,
                    max_batch,
                    max_step_tokens,
                    max_blocks_per_seq_cap,
                    stream,
                )?
            } else {
                SwaRingManager::alloc(
                    sess,
                    num_swa,
                    swa_layout.num_active_rings,
                    swa_layout.ring_blocks,
                    swa_layout.tail_blocks,
                    max_swa_window,
                    block_size,
                    local_kv_heads as usize,
                    head_dim as usize,
                    swa_codec,
                    usable_state_slots + 1 + num_prefix_state_slots,
                    usable_state_slots as i32,
                    (usable_state_slots + 1) as i32,
                    num_prefix_state_slots,
                    max_batch,
                    max_step_tokens,
                    max_blocks_per_seq_cap,
                    stream,
                )?
            };
            Some(mgr)
        } else {
            None
        };

        // The drafter layers are all sliding-window, so its KV lives in ring coordinates owned by
        // the SWA ring manager (same block ids): the pool only needs the ring blocks.
        let ring_pool_blocks = swa_ring.as_ref().map_or(total_kv_blocks, |m| m.arena.total_blocks);
        let df_cap = max_step_tokens.min(kv_budget::DECOUPLE_CAP_TOKENS);
        let mut dflash2 = if let Some(ref dm) = df_meta {
            Some(SharedDFlash2Engine::init_with_caps(
                sess,
                &arena,
                dm,
                DFlash2HostConfig {
                    hidden_size,
                    vocab_size,
                    rms_eps: meta.rms_norm_eps,
                    gemma_rms_norm: false,
                    rope_theta: meta.rope_theta,
                    tp_size: tp,
                    rank,
                    kv_codec: drafter_codec(plan.kv_codec),
                    block_size: block_size as i32,
                    total_kv_blocks: ring_pool_blocks,
                    max_pos,
                    max_step_tokens,
                    max_batch,
                    max_blocks_per_seq_cap,
                    dummy_kv_block: kv_arena.dummy_block,
                    dummy_gdn_slot: 0,
                    phys_dummy_gdn_slot: 0,
                    df_max_batch,
                    df_steps,
                    target_layer_ids: None,
                    mask_token_id: None,
                    draft_head_mode: DFlash2DraftHeadMode::QpnOrCertify,
                },
                df_cap,
                df_cap,
                stream,
            )?)
        } else {
            None
        };
        if let (Some(df), Some(swa)) = (dflash2.as_mut(), swa_ring.as_ref()) {
            df.set_ring_override(DevicePtr::from_buf(&swa.d_block_table), swa.d_slot_mapping_dev_ptr());
            if num_prefix_state_slots > 0 && swa_layout.tail_blocks > 0 {
                df.alloc_prefix_ring(sess, num_prefix_state_slots * swa_layout.tail_blocks + 1, stream)?;
            }
        }

        ops_mem::stream_sync(stream)?;
        let use_direct_push =
            plan.accel.comm.policy == CommAccelPolicy::DirectPushArRmsNorm && tp > 1;
        let softmax_scale = meta.qk_scale_factor / (head_dim as f32).sqrt();
        if rank == 0 {
            info!(
                tp,
                layers = meta.num_hidden_layers,
                hidden_size,
                vocab_size,
                unpadded_vocab_size,
                local_q_heads,
                local_kv_heads,
                nvfp4 = meta.is_nvfp4,
                direct_push = use_direct_push,
                usable_kv_blocks = kv_arena.usable_blocks,
                graph_max_kv_len,
                dflash2_steps = df_steps,
                dflash2_selector = dflash2
                    .as_ref()
                    .is_some_and(|d| d.candidate_selector.is_some()),
                "initialized MuseGlimmerRank runner"
            );
        }

        let shared = Arc::new(MuseGlimmerShared {
            _arena: arena,
            rank,
            tp_size: tp,
            meta,
            vocab_size,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            softmax_scale,
            embed_tokens: DevicePtr::from_raw(embed_raw),
            final_norm: DevicePtr::from_raw(norm_raw),
            layers,
            cos_sin_cache,
            d_ones_h,
            d_ones_d,
            kv_arena,
            kv_stage,
            kv_stage_table,
            kv_stage_blocks,
            ov_meta: if plan.tp_size > 1 && std::env::var_os("ONECAT_GLIMMER_NO_OVERLAP").is_none() {
                Some(layers_overlap::OverlapMeta::alloc(sess)?)
            } else {
                None
            },
            kv_loc,
            graph_max_kv_len,
            use_direct_push,
        });
        Ok(Self {
            shared,
            scratch,
            accel: plan.accel.clone(),
            step_io,
            lm_head,
            lm_head_scaled_in_weight,
            max_batch,
            dflash2,
            capture_spec_k: df_steps,
            has_rope_pos_delta: false,
            vision,
            swa_ring,
            num_prefix_state_slots,
            logit_dump: match std::env::var("ONECAT_DUMP_LOGITS_FILE") {
                Ok(path) if !path.is_empty() => Some(LogitDump {
                    writer: if rank == 0 {
                        Some(BufWriter::new(fs::File::create(&path)?))
                    } else {
                        None
                    },
                }),
                _ => None,
            },
        })
    }

    /// Appends exact FP16 logits (unpadded vocab columns) for every token row of this prefill step.
    /// All ranks run the same tiles in lockstep because the vocab-sharded gather is collective.
    fn dump_prefill_logits(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let tile = LOGIT_DUMP_TILE.min(self.lm_head.max_logit_rows_cap().max(1));
        let vocab = self.lm_head.vocab_size as usize;
        let keep = match self.lm_head.unpadded_vocab_size {
            0 => vocab,
            n => n as usize,
        };
        let mut start = 0usize;
        while start < num_tokens as usize {
            let n = tile.min(num_tokens as usize - start);
            let idx: Vec<i32> = (start..start + n).map(|t| t as i32).collect();
            let (lm_in, rows) = self.lm_head.select_lm_input(
                &self.scratch.d_hidden,
                n as i32,
                num_tokens,
                Some(&idx),
                true,
                stream,
            )?;
            self.project_exact_logits(sess, lm_in, rows, false, stream)?;
            let ptr = self.lm_head.gather_full_logits(comm, rows, stream)?;
            if let Some(w) = self.logit_dump.as_mut().and_then(|d| d.writer.as_mut()) {
                let mut host = vec![0u16; n * vocab];
                ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_raw(ptr), stream)?;
                ops_mem::stream_sync(stream)?;
                for row in host.chunks_exact(vocab) {
                    for v in &row[..keep] {
                        w.write_all(&v.to_le_bytes())?;
                    }
                }
            } else {
                ops_mem::stream_sync(stream)?;
            }
            start += n;
        }
        if let Some(w) = self.logit_dump.as_mut().and_then(|d| d.writer.as_mut()) {
            w.flush()?;
        }
        Ok(())
    }

    /// Applies `output_multiplier` (for unscaled FP16 `lm_head`), projects logits, and applies
    /// exact `final_logit_softcapping` + unpadded vocabulary tail mask.
    pub(super) fn project_exact_logits(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        run_local_argmax: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 || (!self.lm_head.is_sharded() && self.shared.rank != 0) {
            return Ok(());
        }
        let mult = self.shared.meta.output_multiplier;
        let scaled_in = if !self.lm_head_scaled_in_weight && (mult - 1.0).abs() > 1e-6 && mult > 0.0
        {
            let h = self.shared.hidden_size;
            let bytes = (num_rows as usize) * (h as usize) * 2;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.scratch.d_lm_scaled),
                lm_input,
                bytes,
                stream,
            )?;
            ops_spec::spec_scale_rows_fp16(
                DeviceMutPtr::from_buf(&self.scratch.d_lm_scaled),
                DevicePtr::from_buf(&self.scratch.d_ones_f32),
                num_rows,
                h,
                1.0 / mult,
                stream,
            )?;
            DevicePtr::from_buf(&self.scratch.d_lm_scaled)
        } else {
            lm_input
        };
        self.lm_head.project_logits_only(
            sess,
            scaled_in,
            num_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            8,
            0,
            stream,
        )?;
        self.lm_head.apply_softcap_mask_and_local_argmax(
            num_rows,
            self.shared.meta.final_logit_softcapping,
            run_local_argmax,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let ptrs = StepPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            swa_slot_mapping: self.swa_ring.as_ref().map_or_else(
                || DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                |m| m.d_slot_mapping_dev_ptr(),
            ),
            swa_block_table: self.swa_ring.as_ref().map_or_else(
                || DevicePtr::from_buf(&self.step_io.d_block_table),
                |m| DevicePtr::from_buf(&m.d_block_table),
            ),
        };
        let completed = forward_backbone(
            sess,
            comm,
            &self.shared,
            &self.scratch,
            self.dflash2.as_ref().map(|d| d.shared.as_ref()),
            self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            Some(&mut self.vision),
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            &ptrs,
            self.swa_ring.as_ref().map(|m| &m.arena),
            cancel,
            stream,
        )?;
        if !completed {
            return Ok(ForwardOutcome::Aborted);
        }
        if self.logit_dump.is_some() && logit_token_indices.is_some() && num_seqs == 1 {
            self.dump_prefill_logits(sess, comm, num_tokens, stream)?;
        }
        let (lm_in, lm_rows) = self.lm_head.select_lm_input(
            &self.scratch.d_hidden,
            num_seqs,
            num_tokens,
            logit_token_indices,
            logit_token_indices.is_some(),
            stream,
        )?;
        self.project_exact_logits(sess, lm_in, lm_rows, true, stream)?;
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }
}

fn load_or_fallback_meta(
    arena: &WeightArena,
    cfg: &ModelConfig,
    tp: usize,
    stream: OnecatStream,
) -> Result<MuseGlimmerPackMeta> {
    if let Some((desc, ptr)) = arena.get_opt("muse_glimmer.meta_json") {
        let len = desc.shape.first().copied().unwrap_or(0) as usize;
        if len > 0 {
            let bytes = ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(ptr), len, stream)?;
            return parse_muse_glimmer_meta(&bytes);
        }
    }
    let meta_file = arena.pack_dir().join("muse_glimmer_meta.json");
    if meta_file.is_file() {
        return parse_muse_glimmer_meta(&fs::read(meta_file)?);
    }
    let cfg_path = cfg.sources.model_dir.join("config.json");
    let root: Value = if cfg_path.is_file() {
        serde_json::from_slice(&fs::read(cfg_path)?)?
    } else {
        Value::Null
    };
    let text = root.get("text_config").unwrap_or(&root);
    let opt_f = |k: &str, d: f64| text.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let nl = cfg.num_hidden_layers;
    if nl == 0 {
        bail!("Muse-Glimmer num_hidden_layers must be > 0");
    }
    let unpadded = cfg.unpadded_vocab_size.max(1);
    let layer_is_sliding: Vec<bool> = (0..nl).map(|i| (i + 1) % 4 != 0).collect();
    Ok(MuseGlimmerPackMeta {
        model_arch: cfg.architecture.clone(),
        vocab_size: muse_glimmer_padded_vocab(unpadded),
        unpadded_vocab_size: unpadded,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: nl,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rms_norm_eps: cfg.rms_norm_eps,
        post_norm_eps: opt_f("post_norm_eps", 1e-8),
        qk_scale_factor: opt_f("qk_scale_factor", 1.0),
        output_multiplier: opt_f("output_multiplier", 1.0),
        final_logit_softcapping: opt_f("final_logit_softcapping", 0.0),
        sliding_window: text
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(2048) as usize,
        rope_theta: cfg.rope_theta,
        layer_use_rope: layer_is_sliding.clone(),
        layer_is_sliding,
        lm_head_sharded: tp > 1,
        is_nvfp4: cfg.quant_scheme == onecat_plan::QuantScheme::Nvfp4,
    })
}

#[cfg(test)]
mod tests {
    use super::muse_glimmer_spec_widths_for_bucket;

    #[test]
    fn bucket_widths_scale_7_4_3_across_concurrency() {
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 1), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 2), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 4), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 8), vec![4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 16), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 32), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 1), vec![4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 16), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(2, 16), vec![2, 1]);
        assert!(muse_glimmer_spec_widths_for_bucket(0, 1).is_empty());
    }
}
