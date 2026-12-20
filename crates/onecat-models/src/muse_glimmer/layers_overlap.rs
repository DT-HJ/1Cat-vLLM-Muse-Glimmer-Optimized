// SPDX-License-Identifier: Apache-2.0
// Two-micro-batch prefill pipeline for TP>1: the all-reduce of one half of the chunk runs on the
// comm stream while the other half's GEMMs run on the compute stream.
//
// Only used for single-sequence steps; rows `[0, nA)` and `[nA, n)` are processed in order
// (A before B), so causal attention and KV writes see the same state as the monolithic pass.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatRmsNormDesc,
    OnecatSplit4WayDesc, OnecatStream, Session,
};

use super::layers::{attention_rows, rms_norm_inplace_or_copy};
use super::types::{MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};
use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::{LayerCancelPacer, PagedKvArena};

/// Smallest chunk worth splitting (each half must still saturate the GEMMs).
pub(super) const MIN_OVERLAP_TOKENS: i32 = 3072;

/// Device-side metadata for the two halves (`seq_lens`, `query_start_loc`).
pub(super) struct OverlapMeta {
    pub(super) d_meta: DeviceBuffer,
}

impl OverlapMeta {
    pub(super) fn alloc(sess: &Session) -> Result<Self> {
        Ok(Self { d_meta: sess.alloc_buffer(64)? })
    }
}

struct Half {
    r0: usize,
    n: i32,
    kv_len: i32,
    ptrs: StepPtrs,
}

fn off(p: DevicePtr, rows: usize) -> DevicePtr {
    p.byte_add(rows * 4)
}

#[allow(clippy::too_many_arguments)]
fn ar_norm_rows(
    comm: &Comm,
    sc: &MuseGlimmerScratch,
    post_w: DevicePtr,
    next_w: DevicePtr,
    post_eps: f32,
    next_eps: f32,
    next_gemma: bool,
    r0: usize,
    n: i32,
    h: i32,
    stream: OnecatStream,
) -> Result<()> {
    let hb = r0 * h as usize * 2;
    let hid = DeviceMutPtr::from_buf_offset(&sc.d_hidden, hb);
    ops_comm::all_reduce_dma(
        comm,
        DevicePtr::from_buf_offset(&sc.d_hidden, hb),
        hid,
        (n as usize) * (h as usize),
        OnecatDtype::ONECAT_DTYPE_FP16,
        stream,
    )?;
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf_offset(&sc.d_hidden, hb),
        post_w.as_ptr(),
        hid,
        n,
        h,
        post_eps,
        true,
        stream,
    )?;
    ops_norm::fused_add_rms_norm_fp16(
        &OnecatRmsNormDesc {
            hidden_inout: hid.as_mut_ptr(),
            residual_inout: DeviceMutPtr::from_buf_offset(&sc.d_residual, hb).as_mut_ptr(),
            weight: next_w.as_ptr(),
            num_tokens: n,
            hidden_size: h,
            eps: next_eps,
            gemma_style: next_gemma,
            ..Default::default()
        },
        stream,
    )
}

/// Runs all transformer layers for a single-sequence chunk with comm/compute overlap.
/// Returns `Ok(false)` if cancelled. The caller has already produced layer 0's normed input.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_layers_overlap(
    sess: &Session,
    comm: &Comm,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    meta: &OverlapMeta,
    ptrs: &StepPtrs,
    swa_arena: Option<&PagedKvArena>,
    taps: Option<(&DFlash2Shared, &[DeviceBuffer])>,
    num_tokens: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    pacer: &mut LayerCancelPacer<'_>,
    stream: OnecatStream,
) -> Result<bool> {
    let h = sh.hidden_size;
    let q_dim = sh.local_q_heads * sh.head_dim;
    let kv_dim = sh.local_kv_heads * sh.head_dim;
    let pre_eps = sh.meta.rms_norm_eps;
    let post_eps = sh.meta.post_norm_eps;
    let comm_stream = sess.comm_stream();

    let n_a = (num_tokens / 2) & !15;
    let n_b = num_tokens - n_a;
    let kv_a = max_kv_len - n_b;
    // [seq_len_A, seq_len_B, qsl_A0, qsl_A1, qsl_B0, qsl_B1]
    let host: [i32; 6] = [kv_a, max_kv_len, 0, n_a, 0, n_b];
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_ne_bytes()).collect();
    ops_mem::memcpy_h2d_raw_bytes(DeviceMutPtr::from_buf(&meta.d_meta), &bytes, stream)?;
    ops_mem::stream_sync(stream)?;
    let m = DevicePtr::from_buf(&meta.d_meta);
    let mk = |r0: usize, n: i32, kv_len: i32, sl: usize, q0: usize| Half {
        r0,
        n,
        kv_len,
        ptrs: StepPtrs {
            token_ids: ptrs.token_ids,
            positions: off(ptrs.positions, r0),
            slot_mapping: off(ptrs.slot_mapping, r0),
            block_table: ptrs.block_table,
            seq_lens: m.byte_add(sl * 4),
            query_start_loc: m.byte_add(q0 * 4),
            swa_slot_mapping: off(ptrs.swa_slot_mapping, r0),
            swa_block_table: ptrs.swa_block_table,
        },
    };
    let halves = [mk(0, n_a, kv_a, 0, 2), mk(n_a as usize, n_b, max_kv_len, 1, 4)];

    let ev = |_: usize| Event::new(sess, false);
    let ev_o = [ev(0)?, ev(1)?];
    let ev_a1 = [ev(0)?, ev(1)?];
    let ev_m = [ev(0)?, ev(1)?];
    let ev_a2 = [ev(0)?, ev(1)?];
    // Compute stream starts after the embedding/norm work already queued on it.
    let ev_start = ev(0)?;
    ev_start.record(stream)?;
    ops_mem::stream_wait_event(comm_stream, &ev_start)?;
    let join = |ev_j: &Event| -> Result<()> {
        ev_j.record(comm_stream)?;
        ops_mem::stream_wait_event(stream, ev_j)
    };

    let num_layers = sh.layers.len();
    // DFlash-2 target-hidden taps: layer rows are final once that half's second all-reduce is done.
    // When `num_tokens > df.tap_cap`, keep only the tail `[num_tokens - tap_cap, num_tokens)` rows.
    let tap = |layer: usize, hf: &Half, st: OnecatStream| -> Result<()> {
        if let Some((df, bufs)) = taps {
            let total = num_tokens as usize;
            let keep_start = total.saturating_sub(df.tap_cap);
            let h_start = hf.r0;
            let h_end = hf.r0 + hf.n as usize;
            let copy_start = h_start.max(keep_start);
            if copy_start < h_end {
                df.capture_target_hidden_rows_at(
                    layer,
                    &sc.d_residual,
                    bufs,
                    copy_start,
                    copy_start - keep_start,
                    h_end - copy_start,
                    st,
                )?;
            }
        }
        Ok(())
    };
    for (i, l) in sh.layers.iter().enumerate() {
        if i > 0 && pacer.before_layer(i)? {
            join(&ev(0)?)?;
            return Ok(false);
        }
        for (hi, hf) in halves.iter().enumerate() {
            if i > 0 {
                ops_mem::stream_wait_event(stream, &ev_a2[hi])?;
                tap(i - 1, hf, stream)?;
            }
            let hb = hf.r0 * h as usize * 2;
            let a = DevicePtr::from_buf_offset(&sc.d_hidden, hb);
            let gu = DeviceMutPtr::from_buf(&sc.d_gate_up).byte_add(hf.r0 * (2 * (q_dim + kv_dim)) as usize * 2);
            l.qkvg_proj.forward(
                sess,
                a.as_ptr(),
                gu.as_mut_ptr(),
                hf.n,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            let qb = hf.r0 * q_dim as usize * 2;
            let kb = hf.r0 * kv_dim as usize * 2;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: gu.as_mut_ptr() as *const _,
                    out0: DeviceMutPtr::from_buf_offset(&sc.d_q, qb).as_mut_ptr(),
                    out1: DeviceMutPtr::from_buf_offset(&sc.d_gate, qb).as_mut_ptr(),
                    out2: DeviceMutPtr::from_buf_offset(&sc.d_k, kb).as_mut_ptr(),
                    out3: DeviceMutPtr::from_buf_offset(&sc.d_v, kb).as_mut_ptr(),
                    num_tokens: hf.n,
                    d0: q_dim,
                    d1: q_dim,
                    d2: kv_dim,
                    d3: kv_dim,
                },
                stream,
            )?;
            attention_rows(
                sh,
                sc,
                l,
                i,
                &hf.ptrs,
                swa_arena,
                hf.r0,
                1,
                hf.n,
                hf.n,
                hf.kv_len,
                max_blocks_per_seq,
                ws_ptr,
                ws_bytes,
                stream,
                sess,
            )?;
            l.o_proj.forward(
                sess,
                DevicePtr::from_buf_offset(&sc.d_attn_out, qb).as_ptr(),
                DeviceMutPtr::from_buf_offset(&sc.d_hidden, hb).as_mut_ptr(),
                hf.n,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            ev_o[hi].record(stream)?;
            ops_mem::stream_wait_event(comm_stream, &ev_o[hi])?;
            ar_norm_rows(
                comm,
                sc,
                l.post_attention_layernorm,
                l.pre_feedforward_layernorm,
                post_eps,
                pre_eps,
                true,
                hf.r0,
                hf.n,
                h,
                comm_stream,
            )?;
            ev_a1[hi].record(comm_stream)?;
        }
        let (next_norm, next_gemma) = if i + 1 < num_layers {
            (sh.layers[i + 1].input_layernorm, true)
        } else {
            (sh.final_norm, false)
        };
        for (hi, hf) in halves.iter().enumerate() {
            ops_mem::stream_wait_event(stream, &ev_a1[hi])?;
            let hb = hf.r0 * h as usize * 2;
            let il = sh.inter_local as usize;
            let gu = DeviceMutPtr::from_buf(&sc.d_gate_up).byte_add(hf.r0 * (2 * sh.inter_local as usize) * 2);
            l.mlp_gate_up_proj.forward(
                sess,
                DevicePtr::from_buf_offset(&sc.d_hidden, hb).as_ptr(),
                gu.as_mut_ptr(),
                hf.n,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            let mid = DeviceMutPtr::from_buf_offset(&sc.d_mlp_mid, hf.r0 * il * 2);
            ops_norm::silu_and_mul_fp16(
                DevicePtr::from_raw(gu.as_mut_ptr() as *const _),
                mid,
                hf.n,
                sh.inter_local,
                0.0,
                stream,
            )?;
            l.mlp_down_proj.forward(
                sess,
                mid.as_mut_ptr() as *const _,
                DeviceMutPtr::from_buf_offset(&sc.d_hidden, hb).as_mut_ptr(),
                hf.n,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            ev_m[hi].record(stream)?;
            ops_mem::stream_wait_event(comm_stream, &ev_m[hi])?;
            ar_norm_rows(
                comm,
                sc,
                l.post_feedforward_layernorm,
                next_norm,
                post_eps,
                pre_eps,
                next_gemma,
                hf.r0,
                hf.n,
                h,
                comm_stream,
            )?;
            ev_a2[hi].record(comm_stream)?;
        }
        pacer.after_layer(i, stream)?;
    }
    for (hi, hf) in halves.iter().enumerate() {
        ops_mem::stream_wait_event(stream, &ev_a2[hi])?;
        tap(num_layers - 1, hf, stream)?;
    }
    join(&ev(0)?)?;
    Ok(true)
}
