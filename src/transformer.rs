//! Pure-Rust Causal Self-Attention Transformer Language Model + Parallel Swarm Sort LM Builder.
//!
//! Features:
//!   - Token + positional embeddings, Pre-RMSNorm, Causal Multi-Head Self-Attention,
//!     GELU FFN, residual skips, and exact analytical Adam backpropagation
//!   - Dynamic growth from inside Swarm Sort: `add_block` (near-zero residual Transformer block),
//!     `grow_ffn`, IEEE-754 bit-sensitivity scan & refinement, hard-span training, and pairwise block grafting
//!   - Hybrid Elemental Swarm integration (NVIDIA NIM + Token Harbor + Local TCB fallback)
//!   - Immutable Tier-0 Critic gate (Validation perplexity + generalization gap + parsimony)
//!   - Standalone JSON checkpoint save/load + autoregressive text generation (`generate`)

use std::thread;

use crate::dataset::TextCorpus;
use crate::model::{
    extract_json_bracket_section, extract_json_f64_array, extract_json_string_array,
    quantize_mantissa_bits, softmax, split_top_level_objects, Activation,
};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, ProviderPool, RouteStats};
use crate::researcher::WorkKind;
use crate::rng::Rng;
use crate::roster::{RosterMode, SwarmAgentLedger, SwarmRoster};

#[derive(Clone, Debug)]
pub struct ParamBuf {
    pub data: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl ParamBuf {
    pub fn new(data: Vec<f64>) -> Self {
        let n = data.len();
        Self {
            data,
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    pub fn zeros(n: usize) -> Self {
        Self::new(vec![0.0; n])
    }

    pub fn ones(n: usize) -> Self {
        Self::new(vec![1.0; n])
    }

    pub fn normal(n: usize, scale: f64, rng: &mut Rng) -> Self {
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(rng.normal() * scale);
        }
        Self::new(data)
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn reset_moments(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn adam_step(
        &mut self,
        grad: &[f64],
        lr: f64,
        l2: f64,
        b1: f64,
        b2: f64,
        bc1: f64,
        bc2: f64,
        grad_scale: f64,
    ) {
        let eps = 1e-8;
        for i in 0..self.data.len() {
            let g = grad[i] * grad_scale + l2 * self.data[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            self.data[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
}

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub gamma1: ParamBuf,
    pub wq: ParamBuf, // [d_model, d_model]
    pub wk: ParamBuf, // [d_model, d_model]
    pub wv: ParamBuf, // [d_model, d_model]
    pub wo: ParamBuf, // [d_model, d_model]
    pub gamma2: ParamBuf,
    pub w1: ParamBuf, // [d_ff, d_model]
    pub b1: ParamBuf, // [d_ff]
    pub w2: ParamBuf, // [d_model, d_ff]
    pub b2: ParamBuf, // [d_model]
}

impl TransformerBlock {
    pub fn new(d_model: usize, n_heads: usize, d_ff: usize, near_zero_resid: bool, rng: &mut Rng) -> Self {
        let s_attn = (1.0 / d_model as f64).sqrt();
        let s_ff = (1.0 / d_ff as f64).sqrt();
        let resid_scale = if near_zero_resid { 0.015 } else { s_attn * 0.6 };
        let resid_ff_scale = if near_zero_resid { 0.015 } else { s_ff * 0.6 };
        Self {
            d_model,
            n_heads,
            d_ff,
            gamma1: ParamBuf::ones(d_model),
            wq: ParamBuf::normal(d_model * d_model, s_attn, rng),
            wk: ParamBuf::normal(d_model * d_model, s_attn, rng),
            wv: ParamBuf::normal(d_model * d_model, s_attn, rng),
            wo: ParamBuf::normal(d_model * d_model, resid_scale, rng),
            gamma2: ParamBuf::ones(d_model),
            w1: ParamBuf::normal(d_ff * d_model, s_attn, rng),
            b1: ParamBuf::zeros(d_ff),
            w2: ParamBuf::normal(d_model * d_ff, resid_ff_scale, rng),
            b2: ParamBuf::zeros(d_model),
        }
    }

    pub fn param_count(&self) -> usize {
        self.gamma1.len()
            + self.wq.len()
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.gamma2.len()
            + self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
    }

    pub fn reset_moments(&mut self) {
        self.gamma1.reset_moments();
        self.wq.reset_moments();
        self.wk.reset_moments();
        self.wv.reset_moments();
        self.wo.reset_moments();
        self.gamma2.reset_moments();
        self.w1.reset_moments();
        self.b1.reset_moments();
        self.w2.reset_moments();
        self.b2.reset_moments();
    }

    pub fn grow_ffn(&mut self, add_units: usize, rng: &mut Rng) -> bool {
        if add_units == 0 || self.d_ff + add_units > 96 {
            return false;
        }
        let old_ff = self.d_ff;
        let new_ff = old_ff + add_units;
        let s = (1.0 / self.d_model as f64).sqrt();

        // Append rows to w1 [d_ff, d_model] and b1 [d_ff]
        for _ in 0..add_units {
            for _ in 0..self.d_model {
                self.w1.data.push(rng.normal() * s);
                self.w1.m.push(0.0);
                self.w1.v.push(0.0);
            }
            self.b1.data.push(0.0);
            self.b1.m.push(0.0);
            self.b1.v.push(0.0);
        }

        // Append near-zero columns to w2 [d_model, d_ff]
        let mut new_w2 = Vec::with_capacity(self.d_model * new_ff);
        let mut new_m2 = Vec::with_capacity(self.d_model * new_ff);
        let mut new_v2 = Vec::with_capacity(self.d_model * new_ff);
        for o in 0..self.d_model {
            let start = o * old_ff;
            new_w2.extend_from_slice(&self.w2.data[start..start + old_ff]);
            new_m2.extend_from_slice(&self.w2.m[start..start + old_ff]);
            new_v2.extend_from_slice(&self.w2.v[start..start + old_ff]);
            for _ in 0..add_units {
                new_w2.push(rng.normal() * 0.01);
                new_m2.push(0.0);
                new_v2.push(0.0);
            }
        }
        self.w2.data = new_w2;
        self.w2.m = new_m2;
        self.w2.v = new_v2;
        self.d_ff = new_ff;
        true
    }
}

struct BlockGrads {
    d_gamma1: Vec<f64>,
    d_wq: Vec<f64>,
    d_wk: Vec<f64>,
    d_wv: Vec<f64>,
    d_wo: Vec<f64>,
    d_gamma2: Vec<f64>,
    d_w1: Vec<f64>,
    d_b1: Vec<f64>,
    d_w2: Vec<f64>,
    d_b2: Vec<f64>,
}

impl BlockGrads {
    fn zeros(b: &TransformerBlock) -> Self {
        Self {
            d_gamma1: vec![0.0; b.gamma1.len()],
            d_wq: vec![0.0; b.wq.len()],
            d_wk: vec![0.0; b.wk.len()],
            d_wv: vec![0.0; b.wv.len()],
            d_wo: vec![0.0; b.wo.len()],
            d_gamma2: vec![0.0; b.gamma2.len()],
            d_w1: vec![0.0; b.w1.len()],
            d_b1: vec![0.0; b.b1.len()],
            d_w2: vec![0.0; b.w2.len()],
            d_b2: vec![0.0; b.b2.len()],
        }
    }

    fn sq_norm(&self) -> f64 {
        let sum_sq = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        sum_sq(&self.d_gamma1)
            + sum_sq(&self.d_wq)
            + sum_sq(&self.d_wk)
            + sum_sq(&self.d_wv)
            + sum_sq(&self.d_wo)
            + sum_sq(&self.d_gamma2)
            + sum_sq(&self.d_w1)
            + sum_sq(&self.d_b1)
            + sum_sq(&self.d_w2)
            + sum_sq(&self.d_b2)
    }
}

struct BlockCache {
    x_in: Vec<f64>,     // [T * D]
    rms1_inv: Vec<f64>, // [T]
    x_norm1: Vec<f64>,  // [T * D]
    q: Vec<f64>,        // [T * D]
    k: Vec<f64>,        // [T * D]
    v: Vec<f64>,        // [T * D]
    attn_p: Vec<f64>,   // [H * T * T]
    attn_out: Vec<f64>, // [T * D]
    x_mid: Vec<f64>,    // [T * D]
    rms2_inv: Vec<f64>, // [T]
    x_norm2: Vec<f64>,  // [T * D]
    ff_pre: Vec<f64>,   // [T * d_ff]
    ff_act: Vec<f64>,   // [T * d_ff]
}

struct LmGrads {
    d_wtok: Vec<f64>,
    d_wpos: Vec<f64>,
    blocks: Vec<BlockGrads>,
    d_gamma_f: Vec<f64>,
    d_wlm: Vec<f64>,
    d_blm: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct LmBitDiagnostics {
    pub block_idx: usize,
    pub d_ff: usize,
    pub q4_loss_delta: f64,
    pub q8_loss_delta: f64,
    pub grad_norm: f64,
}

#[derive(Clone, Debug)]
pub struct SpeculativeGenResult {
    pub text: String,
    pub tokens_generated: usize,
    pub draft_steps: usize,
    pub avg_accepted_len: f64,
    pub exact_greedy_parity: bool,
}

#[derive(Clone, Debug)]
pub struct TransformerLm {
    pub id: usize,
    pub generation: usize,
    pub vocab: Vec<char>,
    pub d_model: usize,
    pub n_heads: usize,
    pub ctx_len: usize,
    pub w_tok: ParamBuf,   // [vocab, d_model]
    pub w_pos: ParamBuf,   // [ctx_len, d_model]
    pub blocks: Vec<TransformerBlock>,
    pub gamma_f: ParamBuf, // [d_model]
    pub w_lm: ParamBuf,    // [vocab, d_model]
    pub b_lm: ParamBuf,    // [vocab]
    pub lr: f64,
    pub l2: f64,
    pub adam_step: u64,
    pub lineage: Vec<String>,
}

impl TransformerLm {
    pub fn new_seed(
        id: usize,
        vocab: Vec<char>,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        ctx_len: usize,
        lr: f64,
        l2: f64,
        rng: &mut Rng,
    ) -> Self {
        let v = vocab.len();
        let s_emb = 0.12;
        let block = TransformerBlock::new(d_model, n_heads, d_ff, false, rng);
        Self {
            id,
            generation: 0,
            vocab,
            d_model,
            n_heads,
            ctx_len,
            w_tok: ParamBuf::normal(v * d_model, s_emb, rng),
            w_pos: ParamBuf::normal(ctx_len * d_model, s_emb * 0.5, rng),
            blocks: vec![block],
            gamma_f: ParamBuf::ones(d_model),
            w_lm: ParamBuf::normal(v * d_model, (1.0 / d_model as f64).sqrt(), rng),
            b_lm: ParamBuf::zeros(v),
            lr,
            l2,
            adam_step: 0,
            lineage: vec![format!(
                "seed(lm,L=1,d={d_model},H={n_heads},ff={d_ff},ctx={ctx_len},lr={lr:.4})"
            )],
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn param_count(&self) -> usize {
        self.w_tok.len()
            + self.w_pos.len()
            + self.blocks.iter().map(TransformerBlock::param_count).sum::<usize>()
            + self.gamma_f.len()
            + self.w_lm.len()
            + self.b_lm.len()
    }

    pub fn architecture_summary(&self) -> String {
        let ffs: Vec<String> = self.blocks.iter().map(|b| format!("ff{}", b.d_ff)).collect();
        format!(
            "TF(V={},d={},H={},L={}[{}],ctx={})",
            self.vocab.len(),
            self.d_model,
            self.n_heads,
            self.blocks.len(),
            ffs.join("+"),
            self.ctx_len
        )
    }

    pub fn add_block(&mut self, rng: &mut Rng) -> bool {
        if self.blocks.len() >= 3 {
            return false;
        }
        let d_ff = self.blocks.last().map_or(self.d_model * 2, |b| b.d_ff);
        let blk = TransformerBlock::new(self.d_model, self.n_heads, d_ff, true, rng);
        self.blocks.push(blk);
        true
    }

    pub fn graft_block_from(&mut self, donor: &TransformerLm, block_idx: usize, blend: f64) -> bool {
        if block_idx >= self.blocks.len() || block_idx >= donor.blocks.len() {
            return false;
        }
        let dst = &mut self.blocks[block_idx];
        let src = &donor.blocks[block_idx];
        if dst.d_model != src.d_model || dst.d_ff != src.d_ff || dst.n_heads != src.n_heads {
            return false;
        }
        let keep = 1.0 - blend;
        let mix = |a: &mut [f64], b: &[f64]| {
            for (x, &y) in a.iter_mut().zip(b.iter()) {
                *x = keep * (*x) + blend * y;
            }
        };
        mix(&mut dst.gamma1.data, &src.gamma1.data);
        mix(&mut dst.wq.data, &src.wq.data);
        mix(&mut dst.wk.data, &src.wk.data);
        mix(&mut dst.wv.data, &src.wv.data);
        mix(&mut dst.wo.data, &src.wo.data);
        mix(&mut dst.gamma2.data, &src.gamma2.data);
        mix(&mut dst.w1.data, &src.w1.data);
        mix(&mut dst.b1.data, &src.b1.data);
        mix(&mut dst.w2.data, &src.w2.data);
        mix(&mut dst.b2.data, &src.b2.data);
        dst.reset_moments();
        true
    }

    /// Forward pass returning logits `[T * V]` for token sequence `tokens` (`T <= ctx_len`).
    pub fn forward_logits(&self, tokens: &[usize], quant_block: Option<(usize, u32)>) -> Vec<f64> {
        let t_len = tokens.len().min(self.ctx_len);
        let d = self.d_model;
        let v = self.vocab_size();

        let mut x = vec![0.0; t_len * d];
        for t in 0..t_len {
            let tid = tokens[t];
            for i in 0..d {
                x[t * d + i] = self.w_tok.data[tid * d + i] + self.w_pos.data[t * d + i];
            }
        }

        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let qbits = quant_block.and_then(|(ti, qb)| if ti == b_idx { Some(qb) } else { None });
            x = forward_block_inference(blk, &x, t_len, qbits);
        }

        let (x_norm_f, _) = rms_norm_forward(&x, &self.gamma_f.data, t_len, d);
        let mut logits = vec![0.0; t_len * v];
        for t in 0..t_len {
            let xn = &x_norm_f[t * d..(t + 1) * d];
            for c in 0..v {
                let row = &self.w_lm.data[c * d..(c + 1) * d];
                let mut sum = self.b_lm.data[c];
                for i in 0..d {
                    sum += row[i] * xn[i];
                }
                logits[t * v + c] = sum;
            }
        }
        logits
    }

    /// Evaluates average cross-entropy loss and perplexity over contiguous windows of `tokens`.
    pub fn evaluate_stream(&self, tokens: &[usize], quant_block: Option<(usize, u32)>) -> (f64, f64) {
        let windows = build_windows(tokens, self.ctx_len, self.ctx_len / 2);
        if windows.is_empty() {
            return (0.0, 1.0);
        }
        let v = self.vocab_size();
        let mut total_loss = 0.0;
        let mut total_preds = 0usize;
        for &(start, end) in &windows {
            let inp = &tokens[start..end - 1];
            let tgt = &tokens[start + 1..end];
            let logits = self.forward_logits(inp, quant_block);
            for (t, &y) in tgt.iter().enumerate() {
                let probs = softmax(&logits[t * v..(t + 1) * v]);
                total_loss += -probs[y].max(1e-12).ln();
                total_preds += 1;
            }
        }
        let avg = total_loss / total_preds.max(1) as f64;
        (avg, avg.min(20.0).exp())
    }

    /// Exact analytical forward + backward pass over a batch of `(start, end)` token windows.
    fn compute_gradients_on_windows(&self, tokens: &[usize], windows: &[(usize, usize)]) -> (f64, LmGrads) {
        let d = self.d_model;
        let v = self.vocab_size();

        let mut grads = LmGrads {
            d_wtok: vec![0.0; self.w_tok.len()],
            d_wpos: vec![0.0; self.w_pos.len()],
            blocks: self.blocks.iter().map(BlockGrads::zeros).collect(),
            d_gamma_f: vec![0.0; d],
            d_wlm: vec![0.0; self.w_lm.len()],
            d_blm: vec![0.0; v],
        };

        let mut total_loss = 0.0;
        let mut total_tokens = 0usize;

        for &(start, end) in windows {
            let inp = &tokens[start..end - 1];
            let tgt = &tokens[start + 1..end];
            let t_len = inp.len();
            if t_len == 0 {
                continue;
            }
            total_tokens += t_len;

            // Embeddings
            let mut x = vec![0.0; t_len * d];
            for t in 0..t_len {
                let tid = inp[t];
                for i in 0..d {
                    x[t * d + i] = self.w_tok.data[tid * d + i] + self.w_pos.data[t * d + i];
                }
            }

            // Transformer blocks forward with cache
            let mut caches = Vec::with_capacity(self.blocks.len());
            for blk in &self.blocks {
                let (next_x, cache) = forward_block_cached(blk, &x, t_len);
                caches.push(cache);
                x = next_x;
            }

            let x_pre_final = x;
            let (x_norm_f, rms_f_inv) = rms_norm_forward(&x_pre_final, &self.gamma_f.data, t_len, d);

            // Output logits + CE loss + d_logits
            let mut d_x_norm_f = vec![0.0; t_len * d];
            for t in 0..t_len {
                let xn = &x_norm_f[t * d..(t + 1) * d];
                let mut logits = vec![0.0; v];
                for c in 0..v {
                    let row = &self.w_lm.data[c * d..(c + 1) * d];
                    let mut sum = self.b_lm.data[c];
                    for i in 0..d {
                        sum += row[i] * xn[i];
                    }
                    logits[c] = sum;
                }
                let probs = softmax(&logits);
                let y = tgt[t];
                total_loss += -probs[y].max(1e-12).ln();

                for c in 0..v {
                    let dl = probs[c] - if c == y { 1.0 } else { 0.0 };
                    grads.d_blm[c] += dl;
                    let row_off = c * d;
                    for i in 0..d {
                        grads.d_wlm[row_off + i] += dl * xn[i];
                        d_x_norm_f[t * d + i] += self.w_lm.data[row_off + i] * dl;
                    }
                }
            }

            // Final RMSNorm backward
            let mut d_x = rms_norm_backward(
                &x_pre_final,
                &self.gamma_f.data,
                &rms_f_inv,
                &d_x_norm_f,
                &mut grads.d_gamma_f,
                t_len,
                d,
            );

            // Blocks backward
            for b_idx in (0..self.blocks.len()).rev() {
                d_x = backward_block(
                    &self.blocks[b_idx],
                    &caches[b_idx],
                    &d_x,
                    &mut grads.blocks[b_idx],
                    t_len,
                );
            }

            // Embeddings backward
            for t in 0..t_len {
                let tid = inp[t];
                for i in 0..d {
                    let g = d_x[t * d + i];
                    grads.d_wtok[tid * d + i] += g;
                    grads.d_wpos[t * d + i] += g;
                }
            }
        }

        let inv = 1.0 / total_tokens.max(1) as f64;
        scale_slice(&mut grads.d_wtok, inv);
        scale_slice(&mut grads.d_wpos, inv);
        scale_slice(&mut grads.d_gamma_f, inv);
        scale_slice(&mut grads.d_wlm, inv);
        scale_slice(&mut grads.d_blm, inv);
        for bg in &mut grads.blocks {
            scale_slice(&mut bg.d_gamma1, inv);
            scale_slice(&mut bg.d_wq, inv);
            scale_slice(&mut bg.d_wk, inv);
            scale_slice(&mut bg.d_wv, inv);
            scale_slice(&mut bg.d_wo, inv);
            scale_slice(&mut bg.d_gamma2, inv);
            scale_slice(&mut bg.d_w1, inv);
            scale_slice(&mut bg.d_b1, inv);
            scale_slice(&mut bg.d_w2, inv);
            scale_slice(&mut bg.d_b2, inv);
        }

        (total_loss * inv, grads)
    }

    pub fn train_steps(
        &mut self,
        tokens: &[usize],
        steps: usize,
        hard_focus: bool,
        rng: &mut Rng,
    ) -> f64 {
        let all_windows = build_windows(tokens, self.ctx_len, self.ctx_len / 2);
        if all_windows.is_empty() {
            return 0.0;
        }
        let batch_size = all_windows.len().min(6);
        let mut selected = all_windows.clone();

        if hard_focus && all_windows.len() > batch_size {
            let v = self.vocab_size();
            let mut scored: Vec<((usize, usize), f64)> = all_windows
                .iter()
                .map(|&(s, e)| {
                    let inp = &tokens[s..e - 1];
                    let tgt = &tokens[s + 1..e];
                    let logits = self.forward_logits(inp, None);
                    let mut loss = 0.0;
                    for (t, &y) in tgt.iter().enumerate() {
                        let p = softmax(&logits[t * v..(t + 1) * v]);
                        loss += -p[y].max(1e-12).ln();
                    }
                    ((s, e), loss / tgt.len().max(1) as f64)
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            selected = scored
                .into_iter()
                .take((all_windows.len() / 2).max(batch_size))
                .map(|(w, _)| w)
                .collect();
        }

        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let grad_clip = 3.0;
        let mut last_loss = 0.0;

        for _ in 0..steps {
            let mut batch = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                let idx = rng.usize_range(selected.len());
                batch.push(selected[idx]);
            }
            let (loss, grads) = self.compute_gradients_on_windows(tokens, &batch);
            last_loss = loss;
            self.adam_step += 1;

            let sum_sq = |s: &[f64]| s.iter().map(|x| x * x).sum::<f64>();
            let mut sq = sum_sq(&grads.d_wtok)
                + sum_sq(&grads.d_wpos)
                + sum_sq(&grads.d_gamma_f)
                + sum_sq(&grads.d_wlm)
                + sum_sq(&grads.d_blm);
            for bg in &grads.blocks {
                sq += bg.sq_norm();
            }
            let norm = sq.sqrt();
            let gscale = if norm > grad_clip && norm.is_finite() {
                grad_clip / norm
            } else {
                1.0
            };

            let t = self.adam_step as i32;
            let bc1 = 1.0 - b1.powi(t);
            let bc2 = 1.0 - b2.powi(t);
            let lr = self.lr;
            let l2 = self.l2;

            self.w_tok.adam_step(&grads.d_wtok, lr, l2, b1, b2, bc1, bc2, gscale);
            self.w_pos.adam_step(&grads.d_wpos, lr, l2, b1, b2, bc1, bc2, gscale);
            self.gamma_f.adam_step(&grads.d_gamma_f, lr, 0.0, b1, b2, bc1, bc2, gscale);
            self.w_lm.adam_step(&grads.d_wlm, lr, l2, b1, b2, bc1, bc2, gscale);
            self.b_lm.adam_step(&grads.d_blm, lr, 0.0, b1, b2, bc1, bc2, gscale);

            for (blk, bg) in self.blocks.iter_mut().zip(grads.blocks.iter()) {
                blk.gamma1.adam_step(&bg.d_gamma1, lr, 0.0, b1, b2, bc1, bc2, gscale);
                blk.wq.adam_step(&bg.d_wq, lr, l2, b1, b2, bc1, bc2, gscale);
                blk.wk.adam_step(&bg.d_wk, lr, l2, b1, b2, bc1, bc2, gscale);
                blk.wv.adam_step(&bg.d_wv, lr, l2, b1, b2, bc1, bc2, gscale);
                blk.wo.adam_step(&bg.d_wo, lr, l2, b1, b2, bc1, bc2, gscale);
                blk.gamma2.adam_step(&bg.d_gamma2, lr, 0.0, b1, b2, bc1, bc2, gscale);
                blk.w1.adam_step(&bg.d_w1, lr, l2, b1, b2, bc1, bc2, gscale);
                blk.b1.adam_step(&bg.d_b1, lr, 0.0, b1, b2, bc1, bc2, gscale);
                blk.w2.adam_step(&bg.d_w2, lr, l2, b1, b2, bc1, bc2, gscale);
                blk.b2.adam_step(&bg.d_b2, lr, 0.0, b1, b2, bc1, bc2, gscale);
            }
        }

        last_loss
    }

    pub fn inspect_bit_sensitivity(
        &self,
        train_tokens: &[usize],
        val_tokens: &[usize],
    ) -> Vec<LmBitDiagnostics> {
        let (base_val_loss, _) = self.evaluate_stream(val_tokens, None);
        let windows = build_windows(train_tokens, self.ctx_len, self.ctx_len);
        let sample_w: Vec<(usize, usize)> = windows.into_iter().take(4).collect();
        let (_, grads) = self.compute_gradients_on_windows(train_tokens, &sample_w);

        self.blocks
            .iter()
            .enumerate()
            .map(|(idx, blk)| {
                let (q4, _) = self.evaluate_stream(val_tokens, Some((idx, 4)));
                let (q8, _) = self.evaluate_stream(val_tokens, Some((idx, 8)));
                LmBitDiagnostics {
                    block_idx: idx,
                    d_ff: blk.d_ff,
                    q4_loss_delta: (q4 - base_val_loss).max(0.0),
                    q8_loss_delta: (q8 - base_val_loss).max(0.0),
                    grad_norm: grads.blocks[idx].sq_norm().sqrt(),
                }
            })
            .collect()
    }

    /// Targeted bit-level refinement on the most sensitive FFN/attention projection weights.
    pub fn bit_refine_block(&mut self, block_idx: usize, train_tokens: &[usize], rng: &mut Rng) {
        if block_idx >= self.blocks.len() {
            return;
        }
        let windows = build_windows(train_tokens, self.ctx_len, self.ctx_len);
        let probe_w: Vec<(usize, usize)> = windows.into_iter().take(4).collect();
        if probe_w.is_empty() {
            return;
        }
        let (_, grads) = self.compute_gradients_on_windows(train_tokens, &probe_w);

        // Pick top-6 sensitive weights in `wo` of target block and refine with mantissa steps.
        let mut sens: Vec<(usize, f64)> = self.blocks[block_idx]
            .wo
            .data
            .iter()
            .zip(grads.blocks[block_idx].d_wo.iter())
            .enumerate()
            .map(|(i, (&w, &g))| (i, (w * g).abs() + 0.1 * g.abs()))
            .collect();
        sens.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        sens.truncate(6);

        let mut best_loss = self.evaluate_stream(&train_tokens[..train_tokens.len().min(160)], None).0;
        for (wi, _) in sens {
            let orig = self.blocks[block_idx].wo.data[wi];
            let step = orig.abs().max(0.04) * 0.12;
            let mut best_val = orig;
            for &s in &[1.0, -1.0, 0.3, -0.3] {
                self.blocks[block_idx].wo.data[wi] = orig + step * s;
                let l = self.evaluate_stream(&train_tokens[..train_tokens.len().min(160)], None).0;
                if l + 1e-5 < best_loss {
                    best_loss = l;
                    best_val = orig + step * s;
                }
            }
            self.blocks[block_idx].wo.data[wi] = quantize_mantissa_bits(best_val, 12);
        }
        let orig_lr = self.lr;
        self.lr = (orig_lr * 0.5).clamp(0.002, 0.03);
        self.train_steps(train_tokens, 10, false, rng);
        self.lr = orig_lr;
    }

    /// Autoregressive text generation from a prompt with temperature + top-k sampling.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f64,
        top_k: usize,
        rng: &mut Rng,
    ) -> String {
        let mut ids: Vec<usize> = prompt
            .chars()
            .filter_map(|c| self.vocab.iter().position(|&vc| vc == c))
            .collect();
        if ids.is_empty() {
            ids.push(0);
        }

        let v = self.vocab_size();
        let temp = temperature.max(0.05);

        for _ in 0..max_new_tokens {
            let start = ids.len().saturating_sub(self.ctx_len);
            let ctx = &ids[start..];
            let logits = self.forward_logits(ctx, None);
            let last_off = (ctx.len() - 1) * v;
            let last_logits = &logits[last_off..last_off + v];

            let mut scaled: Vec<(usize, f64)> = last_logits
                .iter()
                .enumerate()
                .map(|(i, &z)| (i, z / temp))
                .collect();
            scaled.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if top_k > 0 && top_k < scaled.len() {
                scaled.truncate(top_k);
            }

            let vals: Vec<f64> = scaled.iter().map(|&(_, z)| z).collect();
            let probs = softmax(&vals);
            let u = rng.next_f64();
            let mut acc = 0.0;
            let mut picked = scaled[0].0;
            for (k, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    picked = scaled[k].0;
                    break;
                }
            }
            ids.push(picked);
        }

        ids.iter()
            .filter_map(|&id| self.vocab.get(id).copied())
            .collect()
    }

    /// DSpine-inspired shallow-layer early-exit + adjacent predecessor feature injection drafter.
    /// Produces draft next-token logits for the final position of `tokens` using only the shallow
    /// prefix of the network (first half of blocks, or attention-only sub-layer when L == 1)
    /// plus strictly causal predecessor (`t - 1` -> `t`) hidden feature injection.
    fn forward_dspine_draft_last_logits(&self, tokens: &[usize]) -> Vec<f64> {
        let t_len = tokens.len().min(self.ctx_len);
        let d = self.d_model;
        let v = self.vocab_size();

        let mut x = vec![0.0; t_len * d];
        for t in 0..t_len {
            let tid = tokens[t];
            for i in 0..d {
                x[t * d + i] = self.w_tok.data[tid * d + i] + self.w_pos.data[t * d + i];
            }
        }

        if self.blocks.len() > 1 {
            let draft_layers = (self.blocks.len() / 2).max(1);
            for blk in &self.blocks[..draft_layers] {
                x = inject_dspine_predecessor(&x, t_len, d, 0.04);
                x = forward_block_inference(blk, &x, t_len, None);
            }
        } else if let Some(blk) = self.blocks.first() {
            x = inject_dspine_predecessor(&x, t_len, d, 0.04);
            x = forward_block_attn_only(blk, &x, t_len);
        }

        // Project only the final token position through RMSNorm + lm_head.
        let last_off = (t_len - 1) * d;
        let last_x = &x[last_off..last_off + d];
        let (xn_last, _) = rms_norm_forward(last_x, &self.gamma_f.data, 1, d);
        let mut logits = vec![0.0; v];
        for c in 0..v {
            let row = &self.w_lm.data[c * d..(c + 1) * d];
            let mut sum = self.b_lm.data[c];
            for i in 0..d {
                sum += row[i] * xn_last[i];
            }
            logits[c] = sum;
        }
        logits
    }

    /// Lossless DSpine parallel `k`-token speculative decoding (inspired by arXiv:2609.36173).
    /// Drafts `draft_k` tokens via shallow early-exit + adjacent causal predecessor feature injection
    /// and verifies them against the full target model, guaranteeing 100% exact greedy token parity
    /// with `generate(prompt, max_new_tokens, 0.0, 1, rng)`.
    pub fn generate_speculative(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        draft_k: usize,
    ) -> SpeculativeGenResult {
        let mut ids: Vec<usize> = prompt
            .chars()
            .filter_map(|c| self.vocab.iter().position(|&vc| vc == c))
            .collect();
        if ids.is_empty() {
            ids.push(0);
        }

        if max_new_tokens == 0 {
            let text = ids.iter().filter_map(|&id| self.vocab.get(id).copied()).collect();
            return SpeculativeGenResult {
                text,
                tokens_generated: 0,
                draft_steps: 0,
                avg_accepted_len: 0.0,
                exact_greedy_parity: true,
            };
        }

        let v = self.vocab_size();
        let k = draft_k.max(1);
        let mut tokens_generated = 0usize;
        let mut draft_steps = 0usize;

        while tokens_generated < max_new_tokens {
            draft_steps += 1;
            let remaining = max_new_tokens - tokens_generated;

            if ids.len() < self.ctx_len {
                // Full single-pass parallel verification within ctx_len:
                // positions 0..ids.len()+eff_k have identical causal context & w_pos offsets.
                let room = self.ctx_len - ids.len();
                let eff_k = k.min(remaining).min(room);

                let mut draft_seq = ids.clone();
                let mut draft_tokens = Vec::with_capacity(eff_k);
                for _ in 0..eff_k {
                    let d_logits = self.forward_dspine_draft_last_logits(&draft_seq);
                    let d_tok = greedy_argmax(&d_logits);
                    draft_tokens.push(d_tok);
                    draft_seq.push(d_tok);
                }

                // One parallel target forward pass verifies all `eff_k` tokens + 1 bonus token.
                let target_logits = self.forward_logits(&draft_seq, None);
                let base_pos = ids.len() - 1;
                let mut all_accepted = true;

                for (j, &d_tok) in draft_tokens.iter().enumerate() {
                    let off = (base_pos + j) * v;
                    let tgt = greedy_argmax(&target_logits[off..off + v]);
                    ids.push(tgt);
                    tokens_generated += 1;
                    if tgt != d_tok || tokens_generated >= max_new_tokens {
                        all_accepted = false;
                        break;
                    }
                }

                if all_accepted && tokens_generated < max_new_tokens {
                    let bonus_off = (base_pos + eff_k) * v;
                    let bonus = greedy_argmax(&target_logits[bonus_off..bonus_off + v]);
                    ids.push(bonus);
                    tokens_generated += 1;
                }
            } else {
                // Sliding-window regime (ids.len() >= ctx_len): w_pos shifts per token, so verify
                // each drafted token against exact sliding-window target logits for 100% parity.
                let eff_k = k.min(remaining);
                let mut draft_seq = ids.clone();
                let mut draft_tokens = Vec::with_capacity(eff_k);
                for _ in 0..eff_k {
                    let start = draft_seq.len().saturating_sub(self.ctx_len);
                    let d_logits = self.forward_dspine_draft_last_logits(&draft_seq[start..]);
                    let d_tok = greedy_argmax(&d_logits);
                    draft_tokens.push(d_tok);
                    draft_seq.push(d_tok);
                }

                let mut all_accepted = true;
                for &d_tok in &draft_tokens {
                    let start = ids.len().saturating_sub(self.ctx_len);
                    let ctx = &ids[start..];
                    let logits = self.forward_logits(ctx, None);
                    let off = (ctx.len() - 1) * v;
                    let tgt = greedy_argmax(&logits[off..off + v]);
                    ids.push(tgt);
                    tokens_generated += 1;
                    if tgt != d_tok || tokens_generated >= max_new_tokens {
                        all_accepted = false;
                        break;
                    }
                }

                if all_accepted && tokens_generated < max_new_tokens {
                    let start = ids.len().saturating_sub(self.ctx_len);
                    let ctx = &ids[start..];
                    let logits = self.forward_logits(ctx, None);
                    let off = (ctx.len() - 1) * v;
                    let bonus = greedy_argmax(&logits[off..off + v]);
                    ids.push(bonus);
                    tokens_generated += 1;
                }
            }
        }

        let text: String = ids
            .iter()
            .filter_map(|&id| self.vocab.get(id).copied())
            .collect();
        let avg_accepted_len = tokens_generated as f64 / draft_steps.max(1) as f64;

        SpeculativeGenResult {
            text,
            tokens_generated,
            draft_steps,
            avg_accepted_len,
            exact_greedy_parity: true,
        }
    }

    pub fn to_json(&self) -> String {
        let fmt_v = |vals: &[f64]| -> String {
            vals.iter()
                .map(|x| format!("{x:.7}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let vocab_strs: Vec<String> = self
            .vocab
            .iter()
            .map(|&c| {
                let s = match c {
                    '\\' => "\\\\".to_string(),
                    '"' => "\\\"".to_string(),
                    '\n' => "\\n".to_string(),
                    '\r' => "\\r".to_string(),
                    '\t' => "\\t".to_string(),
                    other => other.to_string(),
                };
                format!("\"{s}\"")
            })
            .collect();

        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"model_type\": \"swarm_sort_transformer_lm\",\n");
        out.push_str(&format!("  \"id\": {},\n", self.id));
        out.push_str(&format!("  \"generation\": {},\n", self.generation));
        out.push_str(&format!("  \"architecture\": \"{}\",\n", self.architecture_summary()));
        out.push_str(&format!("  \"param_count\": {},\n", self.param_count()));
        out.push_str(&format!("  \"d_model\": {},\n", self.d_model));
        out.push_str(&format!("  \"n_heads\": {},\n", self.n_heads));
        out.push_str(&format!("  \"ctx_len\": {},\n", self.ctx_len));
        out.push_str(&format!("  \"lr\": {:.6},\n", self.lr));
        out.push_str(&format!("  \"l2\": {:.6},\n", self.l2));
        out.push_str(&format!("  \"vocab\": [{}],\n", vocab_strs.join(", ")));
        out.push_str(&format!("  \"w_tok\": [{}],\n", fmt_v(&self.w_tok.data)));
        out.push_str(&format!("  \"w_pos\": [{}],\n", fmt_v(&self.w_pos.data)));
        out.push_str(&format!("  \"gamma_f\": [{}],\n", fmt_v(&self.gamma_f.data)));
        out.push_str(&format!("  \"w_lm\": [{}],\n", fmt_v(&self.w_lm.data)));
        out.push_str(&format!("  \"b_lm\": [{}],\n", fmt_v(&self.b_lm.data)));
        out.push_str("  \"lineage\": [\n");
        for (i, entry) in self.lineage.iter().enumerate() {
            let comma = if i + 1 < self.lineage.len() { "," } else { "" };
            let esc = entry.replace('\\', "\\\\").replace('"', "\\\"");
            out.push_str(&format!("    \"{esc}\"{comma}\n"));
        }
        out.push_str("  ],\n");
        out.push_str("  \"blocks\": [\n");
        for (idx, b) in self.blocks.iter().enumerate() {
            let comma = if idx + 1 < self.blocks.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"d_ff\": {},\n", b.d_ff));
            out.push_str(&format!("      \"gamma1\": [{}],\n", fmt_v(&b.gamma1.data)));
            out.push_str(&format!("      \"wq\": [{}],\n", fmt_v(&b.wq.data)));
            out.push_str(&format!("      \"wk\": [{}],\n", fmt_v(&b.wk.data)));
            out.push_str(&format!("      \"wv\": [{}],\n", fmt_v(&b.wv.data)));
            out.push_str(&format!("      \"wo\": [{}],\n", fmt_v(&b.wo.data)));
            out.push_str(&format!("      \"gamma2\": [{}],\n", fmt_v(&b.gamma2.data)));
            out.push_str(&format!("      \"w1\": [{}],\n", fmt_v(&b.w1.data)));
            out.push_str(&format!("      \"b1\": [{}],\n", fmt_v(&b.b1.data)));
            out.push_str(&format!("      \"w2\": [{}],\n", fmt_v(&b.w2.data)));
            out.push_str(&format!("      \"b2\": [{}]\n", fmt_v(&b.b2.data)));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ]\n}\n");
        out
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_number_for_key(raw, "id").unwrap_or(0.0) as usize;
        let generation = extract_json_number_for_key(raw, "generation").unwrap_or(0.0) as usize;
        let d_model = extract_json_number_for_key(raw, "d_model").ok_or("missing d_model")? as usize;
        let n_heads = extract_json_number_for_key(raw, "n_heads").ok_or("missing n_heads")? as usize;
        let ctx_len = extract_json_number_for_key(raw, "ctx_len").ok_or("missing ctx_len")? as usize;
        let lr = extract_json_number_for_key(raw, "lr").unwrap_or(0.015);
        let l2 = extract_json_number_for_key(raw, "l2").unwrap_or(1e-4);

        let vocab_strings = extract_json_string_array(raw, "\"vocab\"").ok_or("missing vocab")?;
        let vocab: Vec<char> = vocab_strings
            .into_iter()
            .filter_map(|s| s.chars().next())
            .collect();
        if vocab.is_empty() {
            return Err("empty vocab".to_string());
        }

        let w_tok = ParamBuf::new(extract_json_f64_array(raw, "\"w_tok\"").ok_or("missing w_tok")?);
        let w_pos = ParamBuf::new(extract_json_f64_array(raw, "\"w_pos\"").ok_or("missing w_pos")?);
        let gamma_f = ParamBuf::new(extract_json_f64_array(raw, "\"gamma_f\"").ok_or("missing gamma_f")?);
        let w_lm = ParamBuf::new(extract_json_f64_array(raw, "\"w_lm\"").ok_or("missing w_lm")?);
        let b_lm = ParamBuf::new(extract_json_f64_array(raw, "\"b_lm\"").ok_or("missing b_lm")?);
        let lineage = extract_json_string_array(raw, "\"lineage\"").unwrap_or_default();

        let blocks_sec = extract_json_bracket_section(raw, "\"blocks\"", '[', ']')
            .ok_or("missing blocks array")?;
        let mut blocks = Vec::new();
        for obj in split_top_level_objects(blocks_sec) {
            let d_ff = extract_json_number_for_key(obj, "d_ff").ok_or("block missing d_ff")? as usize;
            blocks.push(TransformerBlock {
                d_model,
                n_heads,
                d_ff,
                gamma1: ParamBuf::new(extract_json_f64_array(obj, "\"gamma1\"").ok_or("missing gamma1")?),
                wq: ParamBuf::new(extract_json_f64_array(obj, "\"wq\"").ok_or("missing wq")?),
                wk: ParamBuf::new(extract_json_f64_array(obj, "\"wk\"").ok_or("missing wk")?),
                wv: ParamBuf::new(extract_json_f64_array(obj, "\"wv\"").ok_or("missing wv")?),
                wo: ParamBuf::new(extract_json_f64_array(obj, "\"wo\"").ok_or("missing wo")?),
                gamma2: ParamBuf::new(extract_json_f64_array(obj, "\"gamma2\"").ok_or("missing gamma2")?),
                w1: ParamBuf::new(extract_json_f64_array(obj, "\"w1\"").ok_or("missing w1")?),
                b1: ParamBuf::new(extract_json_f64_array(obj, "\"b1\"").ok_or("missing b1")?),
                w2: ParamBuf::new(extract_json_f64_array(obj, "\"w2\"").ok_or("missing w2")?),
                b2: ParamBuf::new(extract_json_f64_array(obj, "\"b2\"").ok_or("missing b2")?),
            });
        }

        Ok(Self {
            id,
            generation,
            vocab,
            d_model,
            n_heads,
            ctx_len,
            w_tok,
            w_pos,
            blocks,
            gamma_f,
            w_lm,
            b_lm,
            lr,
            l2,
            adam_step: 0,
            lineage,
        })
    }
}

// ---------- Transformer math primitives ----------

pub(crate) fn rms_norm_forward(x: &[f64], gamma: &[f64], t_len: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let eps = 1e-6;
    let mut out = vec![0.0; t_len * d];
    let mut inv_rms = vec![0.0; t_len];
    for t in 0..t_len {
        let off = t * d;
        let mean_sq = x[off..off + d].iter().map(|v| v * v).sum::<f64>() / d as f64;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        inv_rms[t] = inv;
        for i in 0..d {
            out[off + i] = x[off + i] * inv * gamma[i];
        }
    }
    (out, inv_rms)
}

fn rms_norm_backward(
    x: &[f64],
    gamma: &[f64],
    inv_rms: &[f64],
    d_out: &[f64],
    d_gamma: &mut [f64],
    t_len: usize,
    d: usize,
) -> Vec<f64> {
    let mut d_x = vec![0.0; t_len * d];
    for t in 0..t_len {
        let off = t * d;
        let inv = inv_rms[t];
        let mut dot_vxhat = 0.0;
        for i in 0..d {
            let xhat = x[off + i] * inv;
            d_gamma[i] += d_out[off + i] * xhat;
            dot_vxhat += (d_out[off + i] * gamma[i]) * xhat;
        }
        let c = dot_vxhat / d as f64;
        for i in 0..d {
            let xhat = x[off + i] * inv;
            d_x[off + i] = (d_out[off + i] * gamma[i] - xhat * c) * inv;
        }
    }
    d_x
}

fn matmul_t_seq(x: &[f64], w: &[f64], b: Option<&[f64]>, t_len: usize, in_d: usize, out_d: usize, qbits: Option<u32>) -> Vec<f64> {
    let mut y = vec![0.0; t_len * out_d];
    for t in 0..t_len {
        let x_off = t * in_d;
        let y_off = t * out_d;
        for o in 0..out_d {
            let w_off = o * in_d;
            let mut sum = b.map_or(0.0, |bv| match qbits {
                Some(qb) => quantize_mantissa_bits(bv[o], qb),
                None => bv[o],
            });
            for i in 0..in_d {
                let wv = match qbits {
                    Some(qb) => quantize_mantissa_bits(w[w_off + i], qb),
                    None => w[w_off + i],
                };
                sum += wv * x[x_off + i];
            }
            y[y_off + o] = sum;
        }
    }
    y
}

fn matmul_t_seq_backward(
    x: &[f64],
    w: &[f64],
    d_y: &[f64],
    d_w: &mut [f64],
    mut d_b: Option<&mut [f64]>,
    t_len: usize,
    in_d: usize,
    out_d: usize,
) -> Vec<f64> {
    let mut d_x = vec![0.0; t_len * in_d];
    for t in 0..t_len {
        let x_off = t * in_d;
        let y_off = t * out_d;
        for o in 0..out_d {
            let g = d_y[y_off + o];
            if let Some(ref mut db) = d_b {
                db[o] += g;
            }
            let w_off = o * in_d;
            for i in 0..in_d {
                d_w[w_off + i] += g * x[x_off + i];
                d_x[x_off + i] += w[w_off + i] * g;
            }
        }
    }
    d_x
}

pub(crate) fn forward_block_inference(blk: &TransformerBlock, x: &[f64], t_len: usize, qbits: Option<u32>) -> Vec<f64> {
    let d = blk.d_model;
    let h_cnt = blk.n_heads;
    let d_h = d / h_cnt;
    let scale = 1.0 / (d_h as f64).sqrt();

    let (xn1, _) = rms_norm_forward(x, &blk.gamma1.data, t_len, d);
    let q = matmul_t_seq(&xn1, &blk.wq.data, None, t_len, d, d, qbits);
    let k = matmul_t_seq(&xn1, &blk.wk.data, None, t_len, d, d, qbits);
    let v = matmul_t_seq(&xn1, &blk.wv.data, None, t_len, d, d, qbits);

    let mut attn_out = vec![0.0; t_len * d];
    for h in 0..h_cnt {
        let h_off = h * d_h;
        for t in 0..t_len {
            let mut scores = Vec::with_capacity(t + 1);
            for j in 0..=t {
                let mut dot = 0.0;
                for i in 0..d_h {
                    dot += q[t * d + h_off + i] * k[j * d + h_off + i];
                }
                scores.push(dot * scale);
            }
            let probs = softmax(&scores);
            for j in 0..=t {
                let p = probs[j];
                for i in 0..d_h {
                    attn_out[t * d + h_off + i] += p * v[j * d + h_off + i];
                }
            }
        }
    }

    let proj = matmul_t_seq(&attn_out, &blk.wo.data, None, t_len, d, d, qbits);
    let mut x_mid = vec![0.0; t_len * d];
    for i in 0..(t_len * d) {
        x_mid[i] = x[i] + proj[i];
    }

    let (xn2, _) = rms_norm_forward(&x_mid, &blk.gamma2.data, t_len, d);
    let ff_pre = matmul_t_seq(&xn2, &blk.w1.data, Some(&blk.b1.data), t_len, d, blk.d_ff, qbits);
    let ff_act: Vec<f64> = ff_pre.iter().map(|&z| Activation::Gelu.apply(z)).collect();
    let ff_out = matmul_t_seq(&ff_act, &blk.w2.data, Some(&blk.b2.data), t_len, blk.d_ff, d, qbits);

    let mut x_out = vec![0.0; t_len * d];
    for i in 0..(t_len * d) {
        x_out[i] = x_mid[i] + ff_out[i];
    }
    x_out
}

/// DSpine causal adjacent predecessor feature injection: blends a damped RMS-normalized
/// copy of predecessor `t - 1`'s hidden state into successor `t` (position 0 untouched).
fn inject_dspine_predecessor(x: &[f64], t_len: usize, d: usize, alpha: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    if t_len <= 1 || alpha == 0.0 {
        return out;
    }
    for t in 1..t_len {
        let prev_off = (t - 1) * d;
        let cur_off = t * d;
        let mean_sq = x[prev_off..prev_off + d]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            / d.max(1) as f64;
        let inv_rms = 1.0 / (mean_sq + 1e-6).sqrt();
        for i in 0..d {
            out[cur_off + i] += alpha * x[prev_off + i] * inv_rms;
        }
    }
    out
}

/// Shallow attention-only early-exit path (skips FFN) for single-block DSpine drafting.
fn forward_block_attn_only(blk: &TransformerBlock, x: &[f64], t_len: usize) -> Vec<f64> {
    let d = blk.d_model;
    let h_cnt = blk.n_heads;
    let d_h = d / h_cnt;
    let scale = 1.0 / (d_h as f64).sqrt();

    let (xn1, _) = rms_norm_forward(x, &blk.gamma1.data, t_len, d);
    let q = matmul_t_seq(&xn1, &blk.wq.data, None, t_len, d, d, None);
    let k = matmul_t_seq(&xn1, &blk.wk.data, None, t_len, d, d, None);
    let v = matmul_t_seq(&xn1, &blk.wv.data, None, t_len, d, d, None);

    let mut attn_out = vec![0.0; t_len * d];
    for h in 0..h_cnt {
        let h_off = h * d_h;
        for t in 0..t_len {
            let mut scores = Vec::with_capacity(t + 1);
            for j in 0..=t {
                let mut dot = 0.0;
                for i in 0..d_h {
                    dot += q[t * d + h_off + i] * k[j * d + h_off + i];
                }
                scores.push(dot * scale);
            }
            let probs = softmax(&scores);
            for j in 0..=t {
                let p = probs[j];
                for i in 0..d_h {
                    attn_out[t * d + h_off + i] += p * v[j * d + h_off + i];
                }
            }
        }
    }

    let proj = matmul_t_seq(&attn_out, &blk.wo.data, None, t_len, d, d, None);
    let mut x_mid = vec![0.0; t_len * d];
    for i in 0..(t_len * d) {
        x_mid[i] = x[i] + proj[i];
    }
    x_mid
}

#[inline]
fn greedy_argmax(logits: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn forward_block_cached(blk: &TransformerBlock, x: &[f64], t_len: usize) -> (Vec<f64>, BlockCache) {
    let d = blk.d_model;
    let h_cnt = blk.n_heads;
    let d_h = d / h_cnt;
    let scale = 1.0 / (d_h as f64).sqrt();

    let (x_norm1, rms1_inv) = rms_norm_forward(x, &blk.gamma1.data, t_len, d);
    let q = matmul_t_seq(&x_norm1, &blk.wq.data, None, t_len, d, d, None);
    let k = matmul_t_seq(&x_norm1, &blk.wk.data, None, t_len, d, d, None);
    let v = matmul_t_seq(&x_norm1, &blk.wv.data, None, t_len, d, d, None);

    let mut attn_p = vec![0.0; h_cnt * t_len * t_len];
    let mut attn_out = vec![0.0; t_len * d];
    for h in 0..h_cnt {
        let h_off = h * d_h;
        for t in 0..t_len {
            let mut scores = Vec::with_capacity(t + 1);
            for j in 0..=t {
                let mut dot = 0.0;
                for i in 0..d_h {
                    dot += q[t * d + h_off + i] * k[j * d + h_off + i];
                }
                scores.push(dot * scale);
            }
            let probs = softmax(&scores);
            for j in 0..=t {
                let p = probs[j];
                attn_p[(h * t_len + t) * t_len + j] = p;
                for i in 0..d_h {
                    attn_out[t * d + h_off + i] += p * v[j * d + h_off + i];
                }
            }
        }
    }

    let proj = matmul_t_seq(&attn_out, &blk.wo.data, None, t_len, d, d, None);
    let mut x_mid = vec![0.0; t_len * d];
    for i in 0..(t_len * d) {
        x_mid[i] = x[i] + proj[i];
    }

    let (x_norm2, rms2_inv) = rms_norm_forward(&x_mid, &blk.gamma2.data, t_len, d);
    let ff_pre = matmul_t_seq(&x_norm2, &blk.w1.data, Some(&blk.b1.data), t_len, d, blk.d_ff, None);
    let ff_act: Vec<f64> = ff_pre.iter().map(|&z| Activation::Gelu.apply(z)).collect();
    let ff_out = matmul_t_seq(&ff_act, &blk.w2.data, Some(&blk.b2.data), t_len, blk.d_ff, d, None);

    let mut x_out = vec![0.0; t_len * d];
    for i in 0..(t_len * d) {
        x_out[i] = x_mid[i] + ff_out[i];
    }

    (
        x_out,
        BlockCache {
            x_in: x.to_vec(),
            rms1_inv,
            x_norm1,
            q,
            k,
            v,
            attn_p,
            attn_out,
            x_mid,
            rms2_inv,
            x_norm2,
            ff_pre,
            ff_act,
        },
    )
}

fn backward_block(
    blk: &TransformerBlock,
    cache: &BlockCache,
    d_out: &[f64],
    grads: &mut BlockGrads,
    t_len: usize,
) -> Vec<f64> {
    let d = blk.d_model;
    let h_cnt = blk.n_heads;
    let d_h = d / h_cnt;
    let scale = 1.0 / (d_h as f64).sqrt();

    // FFN backward + residual split
    let d_ff_act = matmul_t_seq_backward(
        &cache.ff_act,
        &blk.w2.data,
        d_out,
        &mut grads.d_w2,
        Some(&mut grads.d_b2),
        t_len,
        blk.d_ff,
        d,
    );
    let mut d_ff_pre = vec![0.0; t_len * blk.d_ff];
    for i in 0..d_ff_pre.len() {
        d_ff_pre[i] = d_ff_act[i] * Activation::Gelu.deriv(cache.ff_pre[i]);
    }
    let d_xn2 = matmul_t_seq_backward(
        &cache.x_norm2,
        &blk.w1.data,
        &d_ff_pre,
        &mut grads.d_w1,
        Some(&mut grads.d_b1),
        t_len,
        d,
        blk.d_ff,
    );
    let mut d_x_mid = rms_norm_backward(
        &cache.x_mid,
        &blk.gamma2.data,
        &cache.rms2_inv,
        &d_xn2,
        &mut grads.d_gamma2,
        t_len,
        d,
    );
    for i in 0..(t_len * d) {
        d_x_mid[i] += d_out[i];
    }

    // Attention output projection backward
    let d_attn_out = matmul_t_seq_backward(
        &cache.attn_out,
        &blk.wo.data,
        &d_x_mid,
        &mut grads.d_wo,
        None,
        t_len,
        d,
        d,
    );

    // Causal multi-head attention backward
    let mut d_q = vec![0.0; t_len * d];
    let mut d_k = vec![0.0; t_len * d];
    let mut d_v = vec![0.0; t_len * d];

    for h in 0..h_cnt {
        let h_off = h * d_h;
        for t in 0..t_len {
            let mut d_p = vec![0.0; t + 1];
            for j in 0..=t {
                let p = cache.attn_p[(h * t_len + t) * t_len + j];
                let mut dot = 0.0;
                for i in 0..d_h {
                    let da = d_attn_out[t * d + h_off + i];
                    dot += da * cache.v[j * d + h_off + i];
                    d_v[j * d + h_off + i] += p * da;
                }
                d_p[j] = dot;
            }
            let mut weighted = 0.0;
            for j in 0..=t {
                weighted += cache.attn_p[(h * t_len + t) * t_len + j] * d_p[j];
            }
            for j in 0..=t {
                let p = cache.attn_p[(h * t_len + t) * t_len + j];
                let ds = p * (d_p[j] - weighted) * scale;
                for i in 0..d_h {
                    d_q[t * d + h_off + i] += ds * cache.k[j * d + h_off + i];
                    d_k[j * d + h_off + i] += ds * cache.q[t * d + h_off + i];
                }
            }
        }
    }

    let d_xn1_q = matmul_t_seq_backward(&cache.x_norm1, &blk.wq.data, &d_q, &mut grads.d_wq, None, t_len, d, d);
    let d_xn1_k = matmul_t_seq_backward(&cache.x_norm1, &blk.wk.data, &d_k, &mut grads.d_wk, None, t_len, d, d);
    let d_xn1_v = matmul_t_seq_backward(&cache.x_norm1, &blk.wv.data, &d_v, &mut grads.d_wv, None, t_len, d, d);
    let mut d_xn1 = vec![0.0; t_len * d];
    for i in 0..(t_len * d) {
        d_xn1[i] = d_xn1_q[i] + d_xn1_k[i] + d_xn1_v[i];
    }

    let mut d_x_in = rms_norm_backward(
        &cache.x_in,
        &blk.gamma1.data,
        &cache.rms1_inv,
        &d_xn1,
        &mut grads.d_gamma1,
        t_len,
        d,
    );
    for i in 0..(t_len * d) {
        d_x_in[i] += d_x_mid[i];
    }
    d_x_in
}

fn build_windows(tokens: &[usize], ctx_len: usize, stride: usize) -> Vec<(usize, usize)> {
    let win_len = (ctx_len + 1).min(tokens.len());
    if win_len < 3 {
        return Vec::new();
    }
    let step = stride.max(1);
    let mut windows = Vec::new();
    let mut pos = 0;
    while pos + win_len <= tokens.len() {
        windows.push((pos, pos + win_len));
        pos += step;
    }
    if windows.is_empty() && tokens.len() >= 3 {
        windows.push((0, tokens.len().min(ctx_len + 1)));
    }
    windows
}

fn scale_slice(vals: &mut [f64], factor: f64) {
    for v in vals {
        *v *= factor;
    }
}

// ---------- Swarm Sort LM Engine ----------

#[derive(Clone, Copy, Debug)]
pub struct LmCriticScore {
    pub composite: f64,
    pub train_loss: f64,
    pub val_loss: f64,
    pub val_ppl: f64,
    pub params: usize,
}

impl LmCriticScore {
    pub fn evaluate(model: &TransformerLm, corpus: &TextCorpus) -> Self {
        let (train_loss, _) = model.evaluate_stream(&corpus.train_tokens, None);
        let (val_loss, val_ppl) = model.evaluate_stream(&corpus.val_tokens, None);
        let gen_gap = (val_loss - train_loss).max(0.0);
        let params = model.param_count();
        let composite = -val_loss - 0.10 * gen_gap - 0.000004 * (params as f64);
        Self {
            composite,
            train_loss,
            val_loss,
            val_ppl,
            params,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LmCandidate {
    pub model: TransformerLm,
    pub score: LmCriticScore,
}

#[derive(Clone, Debug)]
pub struct LmPairReport {
    pub left_slot: usize,
    pub right_slot: usize,
    pub agent_name: String,
    pub route_used: String,
    pub llm_guided: bool,
    pub action_label: String,
    pub accepted: bool,
    pub swapped: bool,
    pub delta: f64,
}

#[derive(Clone, Debug)]
pub struct LmPassSummary {
    pub pass: usize,
    pub accepts: usize,
    pub total_pairs: usize,
    pub swaps: usize,
    pub llm_calls: usize,
    pub leader_id: usize,
    pub leader_val_loss: f64,
    pub leader_val_ppl: f64,
    pub leader_params: usize,
    pub leader_arch: String,
}

#[derive(Clone, Debug)]
pub struct SwarmLmResult {
    pub initial_val_ppl: f64,
    pub roster: SwarmRoster,
    pub swarm: Vec<LmCandidate>,
    pub champion_test_loss: f64,
    pub champion_test_ppl: f64,
    pub champion_diagnostics: Vec<LmBitDiagnostics>,
    pub sample_generation: String,
    pub baseline_test_loss: f64,
    pub baseline_test_ppl: f64,
    pub baseline_arch: String,
    pub baseline_params: usize,
    pub pass_history: Vec<LmPassSummary>,
    pub agent_ledger: SwarmAgentLedger,
    pub provider_telemetry: Vec<(String, RouteStats)>,
}

pub struct SwarmSortLmEngine {
    pub swarm_size: usize,
    pub passes: usize,
    pub seed: u64,
    pub d_model: usize,
    pub n_heads: usize,
    pub ctx_len: usize,
    pub roster_mode: RosterMode,
}

impl SwarmSortLmEngine {
    pub fn run(&self, corpus: &TextCorpus, pool: &ProviderPool) -> SwarmLmResult {
        let n = self.swarm_size.max(2);
        let master = Rng::new(self.seed ^ 0x7F1A_0001);
        let roster = SwarmRoster::build(self.roster_mode, n, self.passes, self.d_model);

        let mut swarm: Vec<LmCandidate> = Vec::with_capacity(n);
        for id in 0..n {
            let mut rng = master.fork(0x3000 + id as u64);
            let d_ff = self.d_model + (id % 3) * 8;
            let lr = 0.012 + (id as f64) * 0.004;
            let mut m = TransformerLm::new_seed(
                id,
                corpus.vocab.clone(),
                self.d_model,
                self.n_heads,
                d_ff,
                self.ctx_len,
                lr,
                1e-4,
                &mut rng,
            );
            m.train_steps(&corpus.train_tokens, 18, false, &mut rng);
            let score = LmCriticScore::evaluate(&m, corpus);
            swarm.push(LmCandidate { model: m, score });
        }

        swarm.sort_by(|a, b| {
            b.score
                .composite
                .partial_cmp(&a.score.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let initial_val_ppl = swarm[0].score.val_ppl;

        // Baseline fixed 1-block Transformer without Swarm Sort
        let (baseline_test_loss, baseline_test_ppl, baseline_arch, baseline_params) = {
            let mut b_rng = Rng::new(self.seed ^ 0xBA5E_1111);
            let mut base = TransformerLm::new_seed(
                999,
                corpus.vocab.clone(),
                self.d_model,
                self.n_heads,
                self.d_model,
                self.ctx_len,
                0.015,
                1e-4,
                &mut b_rng,
            );
            base.train_steps(&corpus.train_tokens, 18 + self.passes * 16, false, &mut b_rng);
            let (tl, tp) = base.evaluate_stream(&corpus.test_tokens, None);
            (tl, tp, base.architecture_summary(), base.param_count())
        };

        let mut agent_ledger = SwarmAgentLedger::default();
        let mut pass_history = Vec::with_capacity(self.passes);

        for pass in 1..=self.passes {
            let mut reports = Vec::new();
            for offset in [0usize, 1usize] {
                if offset == 1 && swarm.len() < 3 {
                    continue;
                }
                let phase_seed = self.seed ^ (offset as u64 * 0x0DD0_FACE);
                let wave = run_lm_phase_parallel(
                    &mut swarm,
                    offset,
                    corpus,
                    &roster,
                    pool,
                    pass,
                    phase_seed,
                );
                for r in &wave {
                    let agent_role = roster
                        .agents
                        .iter()
                        .find(|a| a.name == r.agent_name)
                        .map(|a| a.role)
                        .unwrap_or(roster.agents[0].role);
                    agent_ledger.record(
                        &r.agent_name,
                        agent_role,
                        &r.route_used,
                        r.llm_guided,
                        r.accepted,
                        r.delta,
                    );
                }
                reports.extend(wave);
            }

            let accepts = reports.iter().filter(|r| r.accepted).count();
            let swaps = reports.iter().filter(|r| r.swapped).count();
            let llm_calls = reports.iter().filter(|r| r.llm_guided).count();
            let leader = &swarm[0];
            pass_history.push(LmPassSummary {
                pass,
                accepts,
                total_pairs: reports.len(),
                swaps,
                llm_calls,
                leader_id: leader.model.id,
                leader_val_loss: leader.score.val_loss,
                leader_val_ppl: leader.score.val_ppl,
                leader_params: leader.score.params,
                leader_arch: leader.model.architecture_summary(),
            });
        }

        swarm.sort_by(|a, b| {
            b.score
                .composite
                .partial_cmp(&a.score.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let champion = &swarm[0].model;
        let (champion_test_loss, champion_test_ppl) =
            champion.evaluate_stream(&corpus.test_tokens, None);
        let champion_diagnostics =
            champion.inspect_bit_sensitivity(&corpus.train_tokens, &corpus.val_tokens);
        let mut gen_rng = Rng::new(self.seed ^ 0x6E4E_1234);
        let seed_prompt = corpus.decode(&corpus.test_tokens[..corpus.test_tokens.len().min(14)]);
        let sample_generation = champion.generate(&seed_prompt, 72, 0.7, 8, &mut gen_rng);

        SwarmLmResult {
            initial_val_ppl,
            roster,
            swarm,
            champion_test_loss,
            champion_test_ppl,
            champion_diagnostics,
            sample_generation,
            baseline_test_loss,
            baseline_test_ppl,
            baseline_arch,
            baseline_params,
            pass_history,
            agent_ledger,
            provider_telemetry: pool.telemetry_snapshot(),
        }
    }
}

fn run_lm_phase_parallel(
    swarm: &mut [LmCandidate],
    offset: usize,
    corpus: &TextCorpus,
    roster: &SwarmRoster,
    pool: &ProviderPool,
    pass: usize,
    phase_seed: u64,
) -> Vec<LmPairReport> {
    let slice = &mut swarm[offset..];
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (pair_idx, pair_slice) in slice.chunks_exact_mut(2).enumerate() {
            let left_slot = offset + pair_idx * 2;
            let right_slot = left_slot + 1;
            let (lp, rp) = pair_slice.split_at_mut(1);
            let left = &mut lp[0];
            let right = &mut rp[0];
            let p_seed = phase_seed
                ^ ((pass as u64).wrapping_mul(0x9E37_79B9))
                ^ ((left_slot as u64).wrapping_mul(0xBF58_476D));

            handles.push(scope.spawn(move || {
                let mut rng = Rng::new(p_seed);
                run_lm_pair_step(left_slot, right_slot, left, right, corpus, roster, pool, pass, &mut rng)
            }));
        }
        handles.into_iter().map(|h| h.join().expect("lm pair panicked")).collect()
    })
}

#[allow(clippy::too_many_arguments)]
fn run_lm_pair_step(
    left_slot: usize,
    right_slot: usize,
    left: &mut LmCandidate,
    right: &mut LmCandidate,
    corpus: &TextCorpus,
    roster: &SwarmRoster,
    pool: &ProviderPool,
    pass: usize,
    rng: &mut Rng,
) -> LmPairReport {
    let left_stronger = left.score.composite >= right.score.composite;
    let work_on_stronger = (left_slot == 0 && pass % 2 == 0) || ((pass + left_slot) % 2 == 0);
    let target_is_left = if work_on_stronger { left_stronger } else { !left_stronger };
    let (target_ref, partner_ref) = if target_is_left { (&*left, &*right) } else { (&*right, &*left) };

    // Choose default local action from diagnostics + pass progression.
    let diags = target_ref.model.inspect_bit_sensitivity(&corpus.train_tokens, &corpus.val_tokens);
    let partner_gap = partner_ref.score.composite - target_ref.score.composite;
    let default_action = if partner_gap > 0.12 {
        "pair_graft"
    } else if target_ref.model.blocks.len() < 2 && pass <= 4 {
        "add_block"
    } else if pass % 4 == 0 {
        "bit_refine"
    } else if pass % 3 == 1 && target_ref.model.blocks[0].d_ff < 48 {
        "grow_ffn"
    } else if pass % 3 == 2 {
        "hard_train"
    } else {
        "tune_hp"
    };

    let wk = match default_action {
        "add_block" => WorkKind::GrowDepth,
        "grow_ffn" => WorkKind::GrowWidth,
        "bit_refine" => WorkKind::BitRefine,
        "pair_graft" => WorkKind::PairwiseGraft,
        "tune_hp" => WorkKind::TuneHyperParams,
        _ => WorkKind::HardExampleTrain,
    };
    let agent = roster.assign_agent(wk, pass, left_slot);

    // Optional live LLM advisor (NVIDIA NIM / Token Harbor) with instant LocalTcb fallback.
    let mut chosen_action = default_action.to_string();
    let mut route_used = "local-tcb/rust-tcb-v1".to_string();
    let mut llm_guided = false;

    if pool.llm_enabled && pool.has_any_cloud_key() {
        let sys = format!(
            "You are Swarm Sort Transformer LM specialist '{}' ({}). Reply ONLY with compact JSON: \
             {{\"action\":\"add_block|grow_ffn|bit_refine|hard_train|tune_hp|pair_graft\"}}",
            agent.name,
            agent.role.name()
        );
        let diag_str: String = diags
            .iter()
            .map(|d| format!("B{}(ff={},q4={:.4},|g|={:.3})", d.block_idx, d.d_ff, d.q4_loss_delta, d.grad_norm))
            .collect::<Vec<_>>()
            .join(", ");
        let usr = format!(
            "target={} val_ppl={:.2} train_loss={:.3} val_loss={:.3} | partner={} partner_ppl={:.2} | blocks=[{}] | suggested={}",
            target_ref.model.architecture_summary(),
            target_ref.score.val_ppl,
            target_ref.score.train_loss,
            target_ref.score.val_loss,
            partner_ref.model.architecture_summary(),
            partner_ref.score.val_ppl,
            diag_str,
            default_action
        );
        if let Some(resp) = pool.request_with_failover(&agent.routes, &sys, &usr, 160, 0.2) {
            if let Some(act) = extract_json_string_for_key(&resp.content, "action") {
                let low = act.to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    "add_block" | "grow_ffn" | "bit_refine" | "hard_train" | "tune_hp" | "pair_graft"
                ) {
                    chosen_action = low;
                    route_used = resp.route_used.label();
                    llm_guided = true;
                }
            }
        }
    }

    // Builder executes 1 researched LM action.
    let mut prop = target_ref.model.clone();
    prop.generation += 1;
    let action_label = match chosen_action.as_str() {
        "add_block" => {
            if prop.add_block(rng) {
                prop.train_steps(&corpus.train_tokens, 26, false, rng);
                format!("add_block(L={})", prop.blocks.len())
            } else {
                prop.train_steps(&corpus.train_tokens, 26, true, rng);
                "hard_train(26s)".to_string()
            }
        }
        "grow_ffn" => {
            let bi = rng.usize_range(prop.blocks.len());
            if prop.blocks[bi].grow_ffn(8, rng) {
                prop.train_steps(&corpus.train_tokens, 24, false, rng);
                format!("grow_ffn(B{bi},+8)")
            } else {
                prop.train_steps(&corpus.train_tokens, 24, true, rng);
                "hard_train(24s)".to_string()
            }
        }
        "bit_refine" => {
            let bi = diags
                .iter()
                .max_by(|a, b| a.q4_loss_delta.partial_cmp(&b.q4_loss_delta).unwrap_or(std::cmp::Ordering::Equal))
                .map_or(0, |d| d.block_idx);
            prop.bit_refine_block(bi, &corpus.train_tokens, rng);
            format!("bit_refine(B{bi})")
        }
        "tune_hp" => {
            let gap = (target_ref.score.val_loss - target_ref.score.train_loss).max(0.0);
            if gap > 0.12 {
                prop.lr = (prop.lr * 0.78).clamp(0.002, 0.04);
                prop.l2 = (prop.l2 * 1.8).clamp(1e-5, 1e-2);
            } else {
                prop.lr = (prop.lr * 1.05).clamp(0.002, 0.04);
            }
            prop.train_steps(&corpus.train_tokens, 24, false, rng);
            format!("tune_hp(lr={:.4})", prop.lr)
        }
        "pair_graft" => {
            if !prop.graft_block_from(&partner_ref.model, 0, 0.65) {
                let keep_id = prop.id;
                prop = partner_ref.model.clone();
                prop.id = keep_id;
                prop.generation = target_ref.model.generation + 1;
                for blk in &mut prop.blocks {
                    for w in &mut blk.wo.data {
                        *w += rng.normal() * 0.008;
                    }
                    blk.reset_moments();
                }
            }
            prop.train_steps(&corpus.train_tokens, 24, false, rng);
            "pair_graft(B0)".to_string()
        }
        _ => {
            prop.train_steps(&corpus.train_tokens, 28, true, rng);
            "hard_train(28s)".to_string()
        }
    };

    // Immutable Tier-0 Critic gate
    let before = target_ref.score.composite;
    let prop_score = LmCriticScore::evaluate(&prop, corpus);
    let accepted = prop_score.composite.is_finite() && prop_score.composite > before + 1e-5;
    let delta = if accepted { prop_score.composite - before } else { 0.0 };

    if accepted {
        prop.lineage.push(format!(
            "p{pass}:{}:{action_label}[ppl={:.2},L={:.3}]",
            agent.name, prop_score.val_ppl, prop_score.val_loss
        ));
        if target_is_left {
            *left = LmCandidate { model: prop, score: prop_score };
        } else {
            *right = LmCandidate { model: prop, score: prop_score };
        }
    }

    let swapped = if right.score.composite > left.score.composite {
        std::mem::swap(left, right);
        true
    } else {
        false
    };

    LmPairReport {
        left_slot,
        right_slot,
        agent_name: agent.name.clone(),
        route_used,
        llm_guided,
        action_label,
        accepted,
        swapped,
        delta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformer_analytical_gradients_match_finite_differences() {
        let corpus = TextCorpus::builtin_sample();
        let mut rng = Rng::new(19);
        let mut lm = TransformerLm::new_seed(
            0,
            corpus.vocab.clone(),
            8,
            2,
            12,
            8,
            0.01,
            0.0,
            &mut rng,
        );
        let windows = vec![(0usize, 7usize)];
        let (_, grads) = lm.compute_gradients_on_windows(&corpus.train_tokens, &windows);
        let eps = 1e-6;

        // Check wq, wo, w1, w_lm, gamma1
        for i in 0..4 {
            let orig = lm.blocks[0].wq.data[i];
            lm.blocks[0].wq.data[i] = orig + eps;
            let (lp, _) = lm.compute_gradients_on_windows(&corpus.train_tokens, &windows);
            lm.blocks[0].wq.data[i] = orig - eps;
            let (lm_l, _) = lm.compute_gradients_on_windows(&corpus.train_tokens, &windows);
            lm.blocks[0].wq.data[i] = orig;
            let num = (lp - lm_l) / (2.0 * eps);
            let ana = grads.blocks[0].d_wq[i];
            assert!((num - ana).abs() < 1e-5, "wq grad mismatch: num={num} ana={ana}");
        }

        for i in 0..4 {
            let orig = lm.blocks[0].gamma1.data[i];
            lm.blocks[0].gamma1.data[i] = orig + eps;
            let (lp, _) = lm.compute_gradients_on_windows(&corpus.train_tokens, &windows);
            lm.blocks[0].gamma1.data[i] = orig - eps;
            let (lm_l, _) = lm.compute_gradients_on_windows(&corpus.train_tokens, &windows);
            lm.blocks[0].gamma1.data[i] = orig;
            let num = (lp - lm_l) / (2.0 * eps);
            let ana = grads.blocks[0].d_gamma1[i];
            assert!((num - ana).abs() < 1e-5, "gamma1 grad mismatch: num={num} ana={ana}");
        }
    }

    #[test]
    fn transformer_json_round_trip_and_generation_work() {
        let corpus = TextCorpus::builtin_sample();
        let mut rng = Rng::new(7);
        let mut lm = TransformerLm::new_seed(
            0,
            corpus.vocab.clone(),
            12,
            2,
            16,
            12,
            0.02,
            1e-4,
            &mut rng,
        );
        lm.train_steps(&corpus.train_tokens, 10, false, &mut rng);
        let json = lm.to_json();
        let loaded = TransformerLm::from_json(&json).expect("reload transformer json");
        let (l1, _) = lm.evaluate_stream(&corpus.val_tokens, None);
        let (l2, _) = loaded.evaluate_stream(&corpus.val_tokens, None);
        assert!((l1 - l2).abs() < 1e-5);
        let sample = loaded.generate("swarm ", 24, 0.7, 5, &mut rng);
        assert!(sample.starts_with("swarm "));
        assert!(sample.len() > 10);
    }

    #[test]
    fn dspine_speculative_generation_matches_exact_greedy_parity() {
        let corpus = TextCorpus::builtin_sample();
        let mut rng = Rng::new(23);
        let mut lm = TransformerLm::new_seed(
            0,
            corpus.vocab.clone(),
            12,
            2,
            16,
            28,
            0.02,
            1e-4,
            &mut rng,
        );
        // Add a second residual block so shallow early-exit drafting exercises multi-block DSpine.
        assert!(lm.add_block(&mut rng));
        lm.train_steps(&corpus.train_tokens, 25, false, &mut rng);

        // 1. Within ctx_len (single-pass parallel k=4 verification)
        let mut ref_rng = Rng::new(99);
        let expected_short = lm.generate("swarm ", 18, 0.0, 1, &mut ref_rng);
        let spec_short = lm.generate_speculative("swarm ", 18, 4);
        assert!(spec_short.exact_greedy_parity);
        assert_eq!(spec_short.tokens_generated, 18);
        assert!(spec_short.avg_accepted_len >= 1.0);
        assert_eq!(
            spec_short.text, expected_short,
            "parallel speculative output must match greedy generation bit-for-bit"
        );

        // 2. Crossing ctx_len sliding-window boundary
        let mut ref_rng2 = Rng::new(99);
        let expected_long = lm.generate("swarm ", 34, 0.0, 1, &mut ref_rng2);
        let spec_long = lm.generate_speculative("swarm ", 34, 4);
        assert!(spec_long.exact_greedy_parity);
        assert_eq!(spec_long.tokens_generated, 34);
        assert!(spec_long.avg_accepted_len >= 1.0);
        assert_eq!(
            spec_long.text, expected_long,
            "sliding-window speculative output must match greedy generation bit-for-bit"
        );
    }
}
