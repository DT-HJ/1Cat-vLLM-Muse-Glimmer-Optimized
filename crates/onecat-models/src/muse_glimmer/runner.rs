// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — `ModelRunner` implementation for `MuseGlimmerRank`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ffi::c_void;

use anyhow::Result;
use onecat_ops::{
    Comm, DeviceMutPtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{SharedDFlash2Engine, SpecGpuTiming};
use crate::{
    ForwardOutcome, GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepCancelContext,
    StepInput,
};

use super::MuseGlimmerRank;
use super::types::muse_glimmer_spec_widths_for_bucket;

impl ModelRunner for MuseGlimmerRank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.vision
            .stage_prefill(input.is_pure_decode, &input.vision_inputs)?;
        self.step_io.validate_step(input)?;
        if let Some(ref mut df) = self.dflash2 {
            // `upload_step` overwrites `self.step_io.d_block_table` (possibly with another
            // sequence's blocks and stride), so DFlash-2's diff cache must be invalidated.
            df.invalidate_bt_cache();
        }
        self.step_io.upload_step(input, |s| s, stream)?;
        if let Some(swa) = self.swa_ring.as_mut() {
            self.step_io.unregister_decode_ring();
            swa.reset_slots(&input.reset_state_slots);
            if let Some(df) = self.dflash2.as_ref() {
                let mut f = |dst: usize, src: usize, len: usize| df.copy_ring_to_ring(dst, src, len, stream);
                swa.ensure_big_ring_for_step(input, Some(&mut f), stream)?;
            } else {
                swa.ensure_big_ring_for_step(input, None, stream)?;
            }
            swa.stage_step(input, stream)?;
        }
        Ok(())
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            0,
            self.shared.graph_max_kv_len,
            stream,
        )?;
        if let Some(swa) = self.swa_ring.as_mut() {
            swa.stage_graph_capture(bucket_size, dims.max_blocks_per_seq.max(1) as usize, stream)?;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        debug_assert!(input.is_pure_decode);
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            0,
            |s| s,
            stream,
        )?;
        if let Some(swa) = self.swa_ring.as_mut() {
            // GPU-only decode-ring chaining would leave the SWA slot mapping stale; refresh it
            // from the host every step instead.
            self.step_io.unregister_decode_ring();
            let stride = self.step_io.max_blocks_per_seq_cap;
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_graph_replay(input, bucket_size, stride, stream)?;
        }
        Ok(())
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(self.lm_head.logits_ptr()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        self.forward_prepared_impl(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            logit_token_indices,
            cancel,
            stream,
        )
    }

    #[inline]
    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    #[inline]
    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    #[inline]
    fn has_vision_tower(&self) -> bool {
        self.vision.has_vision()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    #[inline]
    fn graph_max_kv_len(&self) -> i32 {
        self.shared.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.shared.kv_arena.usable_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        match self.dflash2.as_ref() {
            Some(d) => self.max_batch + 2 + d.max_batch() * (d.max_steps() + 1),
            None => self.max_batch,
        }
    }

    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_state_slots
    }

    #[inline]
    fn gdn_prefix_slot_start(&self) -> i32 {
        (self.usable_gdn_slots() + 1) as i32
    }

    #[inline]
    fn multi_seq_prefill_cap(&self) -> Option<usize> {
        self.swa_ring
            .as_ref()
            .and_then(|swa| swa.big_ring.map(|_| swa.small_step_cap))
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(swa) = self.swa_ring.as_mut() {
            swa.validate_prefix_restores(copies)?;
            if let Some(df) = self.dflash2.as_ref().filter(|d| d.prefix_blocks > 0) {
                let mut f = |ring: usize, snap: usize, len: usize| df.copy_ring_blocks(false, ring, snap, len, stream);
                swa.restore_prefix_tails(copies, None, Some(&mut f), stream)?;
            } else {
                swa.restore_prefix_tails(copies, None, None, stream)?;
            }
        }
        Ok(())
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(swa) = self.swa_ring.as_mut() {
            if let Some(df) = self.dflash2.as_ref().filter(|d| d.prefix_blocks > 0) {
                let mut f = |ring: usize, snap: usize, len: usize| df.copy_ring_blocks(true, ring, snap, len, stream);
                swa.save_prefix_tails(copies, false, Some(&mut f), stream)?;
            } else {
                swa.save_prefix_tails(copies, false, None, stream)?;
            }
        }
        Ok(())
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        if let Some(swa) = self.swa_ring.as_mut() {
            swa.release_slots(slots);
        }
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.dflash2.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_steps)
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_batch)
    }

    #[inline]
    fn spec_capture_widths(&self) -> Vec<usize> {
        let k = self.mtp_steps();
        if k == 0 {
            Vec::new()
        } else {
            let mut all = muse_glimmer_spec_widths_for_bucket(k, 1);
            for b in [8usize, 16] {
                for w in muse_glimmer_spec_widths_for_bucket(k, b) {
                    if !all.contains(&w) {
                        all.push(w);
                    }
                }
            }
            all.sort_unstable_by(|a, b| b.cmp(a));
            all
        }
    }

    #[inline]
    fn spec_capture_widths_for_bucket(&self, bucket_size: usize) -> Vec<usize> {
        muse_glimmer_spec_widths_for_bucket(self.mtp_steps(), bucket_size)
    }

    #[inline]
    fn set_mtp_capture_width(&mut self, k: usize) {
        let max_k = self.mtp_steps().max(1);
        self.capture_spec_k = k.clamp(1, max_k);
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_draft_capture(bucket_size, stream)
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_draft_prepared(sess, comm, bucket_size, stream)
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_capture(bucket_size, stream)
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_verify_prepared(sess, comm, bucket_size, stream)
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_sync_capture(bucket_size, stream)
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_sync_prepared(sess, bucket_size, stream)
    }

    fn mtp_prefill_sync(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        _sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.dflash2_prefill_sync(sess, input, stream)
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.execute_dflash2_round(sess, comm, graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.execute_dflash2_sync(sess, graph_cache, sync, stream)
    }

    #[inline]
    fn mtp_sync_launched_in_round(&self) -> bool {
        self.dflash2
            .as_ref()
            .is_some_and(|df| df.sync_launched_in_round)
    }

    fn set_spec_gpu_timing(&mut self, enabled: bool) {
        if let Some(ref mut df) = self.dflash2 {
            df.spec_timer.set_enabled(enabled);
        }
    }

    fn finish_spec_gpu_timing(&mut self) -> Option<SpecGpuTiming> {
        let df = self.dflash2.as_mut()?;
        df.spec_timer.finish_already_synced(false);
        df.spec_timer.take_last()
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.shared.kv_arena.host_bytes_per_block()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.shared.kv_arena.evict_block_to_host_async(
            block_id,
            dst_host_buf,
            dma_stream,
            done_event,
        )
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.shared.kv_arena.prefetch_block_from_host_async(
            src_host_buf,
            block_id,
            dma_stream,
            done_event,
        )
    }
}
