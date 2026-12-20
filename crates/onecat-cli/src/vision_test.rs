// SPDX-License-Identifier: Apache-2.0
// Local test tool: runs the Muse-Glimmer perception encoder on one PPM image and writes the
// `[merged_tokens, text_hidden]` FP16 embeddings (raw little-endian) for comparison with the HF model.

use std::path::Path;

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, Session};
use onecat_vision::{GlimmerVisionTower, GlimmerVisionWork, decode_ppm};

pub(crate) fn run(dir: &Path, image: &Path, out: &Path, device: i32) -> Result<()> {
    let sess = Session::new(device)?;
    let stream = sess.compute_stream();
    let tower = GlimmerVisionTower::try_load_from_dir(&sess, dir, 6656, stream)?
        .context("no Glimmer vision weights in --dir")?;
    let img = decode_ppm(&std::fs::read(image)?)?;
    let mut tower = tower;
    let merged = (img.height / 28) * (img.width / 28);
    let text_h = tower.cfg.text_hidden_size;
    let d_dst = sess.alloc_buffer(merged * text_h * 2)?;
    let positions: Vec<i32> = (0..merged as i32).collect();
    let work = [GlimmerVisionWork {
        image: &img,
        content_hash: 1,
        step_token_positions: &positions,
    }];
    let t0 = std::time::Instant::now();
    tower.encode_and_scatter(&sess, &work, DeviceMutPtr::from_buf(&d_dst), merged as i32, stream)?;
    ops_mem::stream_sync(stream)?;
    println!("encoded {merged} merged tokens in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let mut host = vec![0u16; merged * text_h];
    d_dst.copy_to_host_slice(&mut host, stream)?;
    ops_mem::stream_sync(stream)?;
    std::fs::write(out, host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    println!("wrote {}", out.display());
    Ok(())
}
