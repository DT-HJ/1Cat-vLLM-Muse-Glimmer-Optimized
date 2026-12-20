// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Muse-Glimmer rank-local vision state: stages multimodal inputs for a prefill
// step and scatters perception-encoder embeddings into the post-`embed_norm` residual rows.
// Every TP rank encodes redundantly (the encoder is replicated, no collective needed).

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::{DeviceMutPtr, OnecatStream, Session};
use onecat_vision::{GlimmerVisionTower, GlimmerVisionWork};

use crate::VisionStepInput;

/// Directory override for the (BF16) vision tensors; defaults to a sibling `Muse-Glimmer-1.5-vision`.
pub(super) const VISION_DIR_ENV: &str = "ONECAT_GLIMMER_VISION_DIR";

pub(super) struct GlimmerVisionState {
    tower: Option<GlimmerVisionTower>,
    pending: Vec<VisionStepInput>,
}

impl GlimmerVisionState {
    pub(super) fn load(
        sess: &Session,
        model_dir: &Path,
        text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let dir = std::env::var_os(VISION_DIR_ENV)
            .map(PathBuf::from)
            .or_else(|| {
                model_dir
                    .parent()
                    .map(|p| p.join("Muse-Glimmer-1.5-vision"))
                    .filter(|p| p.is_dir())
            });
        let tower = match dir {
            Some(d) => GlimmerVisionTower::try_load_from_dir(sess, &d, text_hidden, stream)?,
            None => None,
        };
        Ok(Self {
            tower,
            pending: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn has_vision(&self) -> bool {
        self.tower.is_some()
    }

    pub(super) fn stage_prefill(
        &mut self,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
    ) -> Result<()> {
        self.pending.clear();
        if is_pure_decode || vision_inputs.is_empty() {
            return Ok(());
        }
        if self.tower.is_none() {
            bail!(
                "Muse-Glimmer received {} vision input(s) but no perception encoder is loaded",
                vision_inputs.len()
            );
        }
        self.pending.extend(vision_inputs.iter().cloned());
        Ok(())
    }

    /// Encodes pending images and overwrites their embedding rows in `d_residual`.
    pub(super) fn encode_and_scatter_if_pending(
        &mut self,
        sess: &Session,
        d_residual: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending.is_empty() || num_tokens <= 0 {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let Some(tower) = self.tower.as_mut() else {
            bail!("Muse-Glimmer vision tower missing while scattering pending inputs");
        };
        let mut works = Vec::with_capacity(pending.len());
        for vi in &pending {
            if !vi.video_frames.is_empty() {
                bail!("Muse-Glimmer video input is not supported yet");
            }
            works.push(GlimmerVisionWork {
                image: vi.image.as_ref(),
                content_hash: vi.content_hash,
                step_token_positions: &vi.step_token_positions,
            });
        }
        tower.encode_and_scatter(sess, &works, d_residual, num_tokens, stream)?;
        Ok(())
    }
}
