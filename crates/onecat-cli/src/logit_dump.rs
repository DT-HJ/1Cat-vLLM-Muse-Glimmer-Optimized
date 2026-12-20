// SPDX-License-Identifier: Apache-2.0
// Local KL-gate tool: prefills token sequences one by one while the Muse-Glimmer runner dumps
// full-vocab logits (`ONECAT_DUMP_LOGITS_FILE`). Not part of the product CLI surface.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_engine::{OnecatEngine, SamplingParams};

pub(crate) async fn run_logit_dump(engine: &OnecatEngine, path: &str) -> Result<()> {
    let seqs: Vec<Vec<i32>> = serde_json::from_slice(&std::fs::read(path)?)
        .with_context(|| format!("parse token sequences from {path}"))?;
    for (i, toks) in seqs.into_iter().enumerate() {
        let n = toks.len();
        let t0 = Instant::now();
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            ..SamplingParams::default()
        };
        let mut handle = engine.submit(toks, params);
        loop {
            let tok = handle
                .next_token()
                .await
                .context("dump stream ended without a finish reason")?;
            ensure!(
                tok.cached_tokens == 0,
                "sequence {i}: {} prompt tokens were served from the prefix cache; dumped rows would be incomplete",
                tok.cached_tokens
            );
            if tok.finish_reason.is_some() {
                break;
            }
        }
        println!("DUMPED seq={i} tokens={n} elapsed_s={:.1}", t0.elapsed().as_secs_f64());
    }
    println!("DUMP_DONE");
    Ok(())
}
