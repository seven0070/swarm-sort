//! Pure-Rust trainable multi-architecture AI model supporting:
//!   - `Mlp`    : Dynamic multi-layer perceptron with residual skips (`+R`)
//!   - `Moe`    : Learned-router Mixture-of-Experts frontend + dynamic MLP head
//!   - `Conv1d` : Sliding 1D convolutional filter bank (mean+max pooling) + dynamic head
//!
//! Includes exact analytical Adam backpropagation, dynamic growth (width, depth,
//! experts, conv filters), IEEE-754 mantissa bit-sensitivity scan & refinement,
//! pairwise layer grafting, and full JSON save/load for live `predict` inference.

use crate::dataset::{Dataset, Sample};
use crate::providers::{
    extract_json_bool_for_key, extract_json_number_for_key, extract_json_string_for_key,
};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFamily {
    Mlp,
    Moe,
    Conv1d,
}

impl ModelFamily {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "mlp" | "dense" | "tabular" => Ok(Self::Mlp),
            "moe" | "mixture" | "experts" => Ok(Self::Moe),
            "conv" | "conv1d" | "cnn" => Ok(Self::Conv1d),
            other => Err(format!(
                "unknown model family '{other}' (expected mlp, moe, or conv1d)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mlp => "mlp",
            Self::Moe => "moe",
            Self::Conv1d => "conv1d",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Linear,
    Relu,
    Tanh,
    Gelu,
    Silu,
}

impl Activation {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "relu" => Some(Self::Relu),
            "tanh" => Some(Self::Tanh),
            "gelu" => Some(Self::Gelu),
            "silu" => Some(Self::Silu),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Relu => "relu",
            Self::Tanh => "tanh",
            Self::Gelu => "gelu",
            Self::Silu => "silu",
        }
    }

    pub fn hidden_variants() -> [Self; 4] {
        [Self::Tanh, Self::Relu, Self::Gelu, Self::Silu]
    }

    #[inline]
    pub fn apply(&self, x: f64) -> f64 {
        match self {
            Self::Linear => x,
            Self::Relu => x.max(0.0),
            Self::Tanh => x.tanh(),
            Self::Gelu => {
                const K: f64 = 0.797_884_560_802_865_4;
                const C: f64 = 0.044_715;
                let u = K * (x + C * x * x * x);
                0.5 * x * (1.0 + u.tanh())
            }
            Self::Silu => {
                let s = sigmoid(x);
                x * s
            }
        }
    }

    #[inline]
    pub fn deriv(&self, x: f64) -> f64 {
        match self {
            Self::Linear => 1.0,
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Tanh => {
                let t = x.tanh();
                1.0 - t * t
            }
            Self::Gelu => {
                const K: f64 = 0.797_884_560_802_865_4;
                const C: f64 = 0.044_715;
                let u = K * (x + C * x * x * x);
                let t = u.tanh();
                let du = K * (1.0 + 3.0 * C * x * x);
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
            }
            Self::Silu => {
                let s = sigmoid(x);
                s * (1.0 + x * (1.0 - s))
            }
        }
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Truncate an IEEE-754 f64 to keep only `keep_mantissa_bits` (0..=52) of mantissa.
#[inline]
pub fn quantize_mantissa_bits(value: f64, keep_mantissa_bits: u32) -> f64 {
    if !value.is_finite() || value == 0.0 || keep_mantissa_bits >= 52 {
        return value;
    }
    let shift = 52 - keep_mantissa_bits;
    let bits = value.to_bits();
    let round_add = 1u64 << (shift - 1);
    let mask = !((1u64 << shift) - 1);
    let rounded = bits.wrapping_add(round_add) & mask;
    f64::from_bits(rounded)
}

/// Selective precision quantization modes inspired by Kimi-K3.1-Pro (`kda-all`),
/// Bonsai 1.58-bit ternary, EXL3 2-bit block-32, and `llm.asm` Q8_0 block-32 INT8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    None,
    Ternary158,
    Int2Exl3,
    Int8Block32,
}

impl QuantMode {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "fp" | "bf16" | "fp16" | "fp64" => Ok(Self::None),
            "ternary" | "ternary158" | "1.58" | "1.58bit" | "bonsai" => Ok(Self::Ternary158),
            "int2" | "int2exl3" | "int2_exl3" | "exl3" | "2bit" | "2" => Ok(Self::Int2Exl3),
            "int8" | "int8block32" | "int8_block32" | "q8" | "q8_0" | "8bit" | "8" => {
                Ok(Self::Int8Block32)
            }
            other => Err(format!(
                "unknown --quant '{other}' (expected none, ternary, int2, or int8)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ternary158 => "ternary158",
            Self::Int2Exl3 => "int2_exl3",
            Self::Int8Block32 => "int8_block32",
        }
    }

    /// Effective bits per compressed weight (including block-32 FP16 scale overhead where applicable).
    pub fn bits_per_weight(self) -> f64 {
        match self {
            Self::None => 16.0,
            Self::Ternary158 => 1.585,
            Self::Int2Exl3 => 2.5,
            Self::Int8Block32 => 8.5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct QuantReport {
    pub mode: QuantMode,
    pub total_params: usize,
    pub compressed_params: usize,
    pub protected_params: usize,
    pub eff_bpw: f64,
    pub compression_x: f64,
    pub pre_acc: f64,
    pub post_acc: f64,
    pub pre_loss: f64,
    pub post_loss: f64,
    pub logit_cosine: f64,
}

fn quantize_matrix_ternary158(weights: &mut [f64], rows: usize, cols: usize) {
    if cols == 0 || rows == 0 {
        return;
    }
    for r in 0..rows {
        let start = r * cols;
        let end = (start + cols).min(weights.len());
        if start >= end {
            break;
        }
        let row = &mut weights[start..end];
        let gamma = row.iter().map(|w| w.abs()).sum::<f64>() / row.len() as f64;
        if gamma < 1e-12 {
            row.fill(0.0);
            continue;
        }
        for w in row.iter_mut() {
            let q = (*w / gamma).round().clamp(-1.0, 1.0);
            *w = q * gamma;
        }
    }
}

fn quantize_slice_int2_exl3(weights: &mut [f64]) {
    for chunk in weights.chunks_mut(32) {
        let max_abs = chunk.iter().map(|w| w.abs()).fold(0.0_f64, f64::max);
        if max_abs < 1e-12 {
            chunk.fill(0.0);
            continue;
        }
        // Symmetric 4-level codebook {-1.5, -0.5, +0.5, +1.5} * scale with 2-step Lloyd-Max scale fit.
        let rms = (chunk.iter().map(|w| w * w).sum::<f64>() / chunk.len() as f64).sqrt();
        let mut scale = rms.max(max_abs / 2.0);
        let mut codes = [0.0_f64; 32];
        for _ in 0..3 {
            let mut num = 0.0;
            let mut den = 0.0;
            for (idx, &w) in chunk.iter().enumerate() {
                let norm = w / scale.max(1e-12);
                let q = if norm <= -1.0 {
                    -1.5
                } else if norm < 0.0 {
                    -0.5
                } else if norm < 1.0 {
                    0.5
                } else {
                    1.5
                };
                codes[idx] = q;
                num += w * q;
                den += q * q;
            }
            if den > 1e-12 {
                scale = (num / den).abs().max(1e-12);
            }
        }
        for (idx, w) in chunk.iter_mut().enumerate() {
            *w = codes[idx] * scale;
        }
    }
}

fn quantize_slice_int8_block32(weights: &mut [f64]) {
    for chunk in weights.chunks_mut(32) {
        let max_abs = chunk.iter().map(|w| w.abs()).fold(0.0_f64, f64::max);
        if max_abs < 1e-12 {
            chunk.fill(0.0);
            continue;
        }
        let scale = max_abs / 127.0;
        for w in chunk.iter_mut() {
            let q = (*w / scale).round().clamp(-127.0, 127.0);
            *w = q * scale;
        }
    }
}

fn quantize_weights_matrix(weights: &mut [f64], rows: usize, cols: usize, mode: QuantMode) {
    match mode {
        QuantMode::None => {}
        QuantMode::Ternary158 => quantize_matrix_ternary158(weights, rows, cols),
        QuantMode::Int2Exl3 => quantize_slice_int2_exl3(weights),
        QuantMode::Int8Block32 => quantize_slice_int8_block32(weights),
    }
}

fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-12 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if na < 1e-12 && nb < 1e-12 {
        1.0
    } else {
        0.0
    }
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f64>,
    pub biases: Vec<f64>,
    pub activation: Activation,
    pub residual: bool,
    m_w: Vec<f64>,
    v_w: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
}

impl Layer {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        activation: Activation,
        residual: bool,
        rng: &mut Rng,
    ) -> Self {
        let scale = match activation {
            Activation::Relu => (2.0 / in_dim.max(1) as f64).sqrt(),
            _ => (1.0 / in_dim.max(1) as f64).sqrt(),
        };
        let n_w = out_dim * in_dim;
        let mut weights = Vec::with_capacity(n_w);
        for _ in 0..n_w {
            weights.push(rng.normal() * scale);
        }
        Self::from_parts(in_dim, out_dim, weights, vec![0.0; out_dim], activation, residual)
    }

    pub fn from_parts(
        in_dim: usize,
        out_dim: usize,
        weights: Vec<f64>,
        biases: Vec<f64>,
        activation: Activation,
        residual: bool,
    ) -> Self {
        let n_w = weights.len();
        let n_b = biases.len();
        Self {
            in_dim,
            out_dim,
            weights,
            biases,
            activation,
            residual: residual && in_dim == out_dim,
            m_w: vec![0.0; n_w],
            v_w: vec![0.0; n_w],
            m_b: vec![0.0; n_b],
            v_b: vec![0.0; n_b],
        }
    }

    pub fn new_near_identity_residual(dim: usize, activation: Activation, rng: &mut Rng) -> Self {
        let n_w = dim * dim;
        let mut weights = Vec::with_capacity(n_w);
        for _ in 0..n_w {
            weights.push(rng.normal() * 0.03);
        }
        Self::from_parts(dim, dim, weights, vec![0.0; dim], activation, true)
    }

    pub fn param_count(&self) -> usize {
        self.weights.len() + self.biases.len()
    }

    pub fn reset_moments(&mut self) {
        self.m_w.fill(0.0);
        self.v_w.fill(0.0);
        self.m_b.fill(0.0);
        self.v_b.fill(0.0);
    }

    fn forward(&self, input: &[f64]) -> (Vec<f64>, Vec<f64>) {
        debug_assert_eq!(input.len(), self.in_dim);
        let mut pre = vec![0.0; self.out_dim];
        let mut out = vec![0.0; self.out_dim];
        for o in 0..self.out_dim {
            let row = &self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.biases[o];
            for i in 0..self.in_dim {
                sum += row[i] * input[i];
            }
            pre[o] = sum;
            let act = self.activation.apply(sum);
            out[o] = if self.residual && self.in_dim == self.out_dim {
                act + input[o]
            } else {
                act
            };
        }
        (pre, out)
    }

    fn forward_quantized(&self, input: &[f64], keep_mantissa_bits: u32) -> Vec<f64> {
        let mut out = vec![0.0; self.out_dim];
        for o in 0..self.out_dim {
            let row = &self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = quantize_mantissa_bits(self.biases[o], keep_mantissa_bits);
            for i in 0..self.in_dim {
                let qw = quantize_mantissa_bits(row[i], keep_mantissa_bits);
                sum += qw * input[i];
            }
            let act = self.activation.apply(sum);
            out[o] = if self.residual && self.in_dim == self.out_dim {
                act + input[o]
            } else {
                act
            };
        }
        out
    }
}

/// Learned-router Mixture-of-Experts frontend: computes softmax gate probabilities over
/// `num_experts` parallel expert projections and returns the gated mixture representation.
#[derive(Clone, Debug)]
pub struct MoeFrontend {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_experts: usize,
    pub activation: Activation,
    /// Router matrix [num_experts, in_dim]
    pub gate_w: Vec<f64>,
    pub gate_b: Vec<f64>,
    /// Expert matrices: each [out_dim, in_dim]
    pub expert_w: Vec<Vec<f64>>,
    pub expert_b: Vec<Vec<f64>>,
    // Adam moments
    m_gw: Vec<f64>,
    v_gw: Vec<f64>,
    m_gb: Vec<f64>,
    v_gb: Vec<f64>,
    m_ew: Vec<Vec<f64>>,
    v_ew: Vec<Vec<f64>>,
    m_eb: Vec<Vec<f64>>,
    v_eb: Vec<Vec<f64>>,
}

struct MoeCache {
    gate_probs: Vec<f64>,
    expert_pre: Vec<Vec<f64>>,
    expert_act: Vec<Vec<f64>>,
}

struct MoeGrads {
    d_gw: Vec<f64>,
    d_gb: Vec<f64>,
    d_ew: Vec<Vec<f64>>,
    d_eb: Vec<Vec<f64>>,
}

impl MoeFrontend {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        num_experts: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> Self {
        let g_scale = (0.5 / in_dim.max(1) as f64).sqrt();
        let e_scale = (1.2 / in_dim.max(1) as f64).sqrt();
        let mut gate_w = Vec::with_capacity(num_experts * in_dim);
        for _ in 0..(num_experts * in_dim) {
            gate_w.push(rng.normal() * g_scale);
        }
        let gate_b = vec![0.0; num_experts];

        let mut expert_w = Vec::with_capacity(num_experts);
        let mut expert_b = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            let mut ew = Vec::with_capacity(out_dim * in_dim);
            for _ in 0..(out_dim * in_dim) {
                ew.push(rng.normal() * e_scale);
            }
            expert_w.push(ew);
            expert_b.push(vec![0.0; out_dim]);
        }
        Self::from_parts(in_dim, out_dim, activation, gate_w, gate_b, expert_w, expert_b)
    }

    pub fn from_parts(
        in_dim: usize,
        out_dim: usize,
        activation: Activation,
        gate_w: Vec<f64>,
        gate_b: Vec<f64>,
        expert_w: Vec<Vec<f64>>,
        expert_b: Vec<Vec<f64>>,
    ) -> Self {
        let num_experts = expert_w.len();
        let m_ew = expert_w.iter().map(|v| vec![0.0; v.len()]).collect();
        let v_ew = expert_w.iter().map(|v| vec![0.0; v.len()]).collect();
        let m_eb = expert_b.iter().map(|v| vec![0.0; v.len()]).collect();
        let v_eb = expert_b.iter().map(|v| vec![0.0; v.len()]).collect();
        Self {
            in_dim,
            out_dim,
            num_experts,
            activation,
            m_gw: vec![0.0; gate_w.len()],
            v_gw: vec![0.0; gate_w.len()],
            m_gb: vec![0.0; gate_b.len()],
            v_gb: vec![0.0; gate_b.len()],
            gate_w,
            gate_b,
            expert_w,
            expert_b,
            m_ew,
            v_ew,
            m_eb,
            v_eb,
        }
    }

    pub fn param_count(&self) -> usize {
        self.gate_w.len()
            + self.gate_b.len()
            + self.expert_w.iter().map(Vec::len).sum::<usize>()
            + self.expert_b.iter().map(Vec::len).sum::<usize>()
    }

    pub fn add_expert(&mut self, rng: &mut Rng) -> bool {
        if self.num_experts >= 8 {
            return false;
        }
        let e_scale = (1.0 / self.in_dim.max(1) as f64).sqrt();
        for _ in 0..self.in_dim {
            self.gate_w.push(rng.normal() * 0.05);
            self.m_gw.push(0.0);
            self.v_gw.push(0.0);
        }
        // Negative bias so newly added expert enters gently without disrupting routing.
        self.gate_b.push(-1.2);
        self.m_gb.push(0.0);
        self.v_gb.push(0.0);

        let mut ew = Vec::with_capacity(self.out_dim * self.in_dim);
        for _ in 0..(self.out_dim * self.in_dim) {
            ew.push(rng.normal() * e_scale);
        }
        self.expert_w.push(ew);
        self.expert_b.push(vec![0.0; self.out_dim]);
        self.m_ew.push(vec![0.0; self.out_dim * self.in_dim]);
        self.v_ew.push(vec![0.0; self.out_dim * self.in_dim]);
        self.m_eb.push(vec![0.0; self.out_dim]);
        self.v_eb.push(vec![0.0; self.out_dim]);
        self.num_experts += 1;
        true
    }

    fn forward(&self, input: &[f64]) -> (Vec<f64>, MoeCache) {
        let mut gate_logits = vec![0.0; self.num_experts];
        for e in 0..self.num_experts {
            let row = &self.gate_w[e * self.in_dim..(e + 1) * self.in_dim];
            let mut sum = self.gate_b[e];
            for i in 0..self.in_dim {
                sum += row[i] * input[i];
            }
            gate_logits[e] = sum;
        }
        let gate_probs = softmax(&gate_logits);

        let mut expert_pre = Vec::with_capacity(self.num_experts);
        let mut expert_act = Vec::with_capacity(self.num_experts);
        let mut out = vec![0.0; self.out_dim];

        for e in 0..self.num_experts {
            let ew = &self.expert_w[e];
            let eb = &self.expert_b[e];
            let mut pre = vec![0.0; self.out_dim];
            let mut act = vec![0.0; self.out_dim];
            let g = gate_probs[e];
            for o in 0..self.out_dim {
                let row = &ew[o * self.in_dim..(o + 1) * self.in_dim];
                let mut sum = eb[o];
                for i in 0..self.in_dim {
                    sum += row[i] * input[i];
                }
                pre[o] = sum;
                let a = self.activation.apply(sum);
                act[o] = a;
                out[o] += g * a;
            }
            expert_pre.push(pre);
            expert_act.push(act);
        }

        (
            out,
            MoeCache {
                gate_probs,
                expert_pre,
                expert_act,
            },
        )
    }

    fn backward_accumulate(
        &self,
        input: &[f64],
        cache: &MoeCache,
        grad_out: &[f64],
        grads: &mut MoeGrads,
    ) {
        let mut d_gate_prob = vec![0.0; self.num_experts];
        for e in 0..self.num_experts {
            let mut dot = 0.0;
            for o in 0..self.out_dim {
                dot += grad_out[o] * cache.expert_act[e][o];
            }
            d_gate_prob[e] = dot;
        }
        let weighted_sum: f64 = cache
            .gate_probs
            .iter()
            .zip(d_gate_prob.iter())
            .map(|(g, d)| g * d)
            .sum();

        for e in 0..self.num_experts {
            let d_logit = cache.gate_probs[e] * (d_gate_prob[e] - weighted_sum);
            grads.d_gb[e] += d_logit;
            let row_off = e * self.in_dim;
            for i in 0..self.in_dim {
                grads.d_gw[row_off + i] += d_logit * input[i];
            }

            let g = cache.gate_probs[e];
            for o in 0..self.out_dim {
                let delta = grad_out[o] * g * self.activation.deriv(cache.expert_pre[e][o]);
                grads.d_eb[e][o] += delta;
                let ew_off = o * self.in_dim;
                for i in 0..self.in_dim {
                    grads.d_ew[e][ew_off + i] += delta * input[i];
                }
            }
        }
    }
}

/// 1D Convolutional frontend with `num_filters` learned sliding kernels (`kernel_size`)
/// and SiLU nonlinearity + global mean & max pooling (`out_dim = 2 * num_filters`).
#[derive(Clone, Debug)]
pub struct Conv1dFrontend {
    pub seq_len: usize,
    pub num_filters: usize,
    pub kernel_size: usize,
    /// Row-major [num_filters, kernel_size]
    pub weights: Vec<f64>,
    pub biases: Vec<f64>,
    m_w: Vec<f64>,
    v_w: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
}

struct Conv1dCache {
    pos_count: usize,
    pre: Vec<f64>, // [num_filters * pos_count]
    argmax: Vec<usize>,
}

struct Conv1dGrads {
    d_w: Vec<f64>,
    d_b: Vec<f64>,
}

impl Conv1dFrontend {
    pub fn new(seq_len: usize, num_filters: usize, kernel_size: usize, rng: &mut Rng) -> Self {
        let k = kernel_size.min(seq_len.max(1)).max(1);
        let scale = (1.5 / k as f64).sqrt();
        let mut weights = Vec::with_capacity(num_filters * k);
        for _ in 0..(num_filters * k) {
            weights.push(rng.normal() * scale);
        }
        Self::from_parts(seq_len, num_filters, k, weights, vec![0.0; num_filters])
    }

    pub fn from_parts(
        seq_len: usize,
        num_filters: usize,
        kernel_size: usize,
        weights: Vec<f64>,
        biases: Vec<f64>,
    ) -> Self {
        let n_w = weights.len();
        let n_b = biases.len();
        Self {
            seq_len,
            num_filters,
            kernel_size,
            weights,
            biases,
            m_w: vec![0.0; n_w],
            v_w: vec![0.0; n_w],
            m_b: vec![0.0; n_b],
            v_b: vec![0.0; n_b],
        }
    }

    pub fn out_dim(&self) -> usize {
        self.num_filters * 2
    }

    pub fn param_count(&self) -> usize {
        self.weights.len() + self.biases.len()
    }

    fn forward(&self, input: &[f64]) -> (Vec<f64>, Conv1dCache) {
        let pos_count = self.seq_len.saturating_sub(self.kernel_size) + 1;
        let mut pre = vec![0.0; self.num_filters * pos_count];
        let mut argmax = vec![0usize; self.num_filters];
        let mut out = vec![0.0; self.num_filters * 2];

        for f in 0..self.num_filters {
            let w_off = f * self.kernel_size;
            let mut sum_act = 0.0;
            let mut max_act = f64::NEG_INFINITY;
            let mut max_p = 0usize;
            for p in 0..pos_count {
                let mut z = self.biases[f];
                for k in 0..self.kernel_size {
                    z += self.weights[w_off + k] * input[p + k];
                }
                pre[f * pos_count + p] = z;
                let a = Activation::Silu.apply(z);
                sum_act += a;
                if a > max_act {
                    max_act = a;
                    max_p = p;
                }
            }
            out[2 * f] = sum_act / pos_count.max(1) as f64;
            out[2 * f + 1] = max_act;
            argmax[f] = max_p;
        }

        (
            out,
            Conv1dCache {
                pos_count,
                pre,
                argmax,
            },
        )
    }

    fn backward_accumulate(
        &self,
        input: &[f64],
        cache: &Conv1dCache,
        grad_out: &[f64],
        grads: &mut Conv1dGrads,
    ) {
        let inv_pos = 1.0 / cache.pos_count.max(1) as f64;
        for f in 0..self.num_filters {
            let g_mean = grad_out[2 * f] * inv_pos;
            let g_max = grad_out[2 * f + 1];
            let max_p = cache.argmax[f];
            let w_off = f * self.kernel_size;
            for p in 0..cache.pos_count {
                let g_a = g_mean + if p == max_p { g_max } else { 0.0 };
                let z = cache.pre[f * cache.pos_count + p];
                let delta = g_a * Activation::Silu.deriv(z);
                grads.d_b[f] += delta;
                for k in 0..self.kernel_size {
                    grads.d_w[w_off + k] += delta * input[p + k];
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct HyperParams {
    pub lr: f64,
    pub l2: f64,
    pub grad_clip: f64,
    pub beta1: f64,
    pub beta2: f64,
}

impl Default for HyperParams {
    fn default() -> Self {
        Self {
            lr: 0.025,
            l2: 1e-4,
            grad_clip: 5.0,
            beta1: 0.9,
            beta2: 0.999,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EvalMetrics {
    pub loss: f64,
    pub accuracy: f64,
    pub correct: usize,
    pub total: usize,
    pub per_sample_loss: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct LayerGrads {
    pub d_w: Vec<f64>,
    pub d_b: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct LayerDiagnostics {
    pub layer_idx: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub activation: Activation,
    pub residual: bool,
    pub grad_norm: f64,
    pub weight_rms: f64,
    pub dead_neuron_ratio: f64,
    pub q4_loss_delta: f64,
    pub q8_loss_delta: f64,
    pub top_sensitive_weights: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct Prediction {
    pub class_index: usize,
    pub class_name: String,
    pub confidence: f64,
    pub probabilities: Vec<(String, f64)>,
}

#[derive(Clone, Debug)]
pub struct NeuralModel {
    pub id: usize,
    pub generation: usize,
    pub family: ModelFamily,
    pub input_dim: usize,
    pub num_classes: usize,
    pub class_names: Vec<String>,
    pub norm_mean: Vec<f64>,
    pub norm_std: Vec<f64>,
    pub moe: Option<MoeFrontend>,
    pub conv1d: Option<Conv1dFrontend>,
    pub layers: Vec<Layer>,
    pub hparams: HyperParams,
    pub adam_step: u64,
    pub lineage: Vec<String>,
}

impl NeuralModel {
    /// Creates a minimal 1-hidden-layer MLP seed model (v0.1/v0.2 compatible).
    pub fn new_seed(
        id: usize,
        input_dim: usize,
        hidden_width: usize,
        num_classes: usize,
        activation: Activation,
        hparams: HyperParams,
        rng: &mut Rng,
    ) -> Self {
        Self::new_seed_for_family(
            id,
            ModelFamily::Mlp,
            input_dim,
            hidden_width,
            num_classes,
            (0..num_classes).map(|i| format!("class_{i}")).collect(),
            vec![0.0; input_dim],
            vec![1.0; input_dim],
            activation,
            hparams,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_seed_for_family(
        id: usize,
        family: ModelFamily,
        input_dim: usize,
        hidden_width: usize,
        num_classes: usize,
        class_names: Vec<String>,
        norm_mean: Vec<f64>,
        norm_std: Vec<f64>,
        activation: Activation,
        hparams: HyperParams,
        rng: &mut Rng,
    ) -> Self {
        let init_lr = hparams.lr;
        let (moe, conv1d, layers, seed_tag) = match family {
            ModelFamily::Mlp => {
                let hidden = Layer::new(input_dim, hidden_width, activation, false, rng);
                let head = Layer::new(hidden_width, num_classes, Activation::Linear, false, rng);
                (
                    None,
                    None,
                    vec![hidden, head],
                    format!("seed(mlp,h={hidden_width},act={},lr={init_lr:.4})", activation.name()),
                )
            }
            ModelFamily::Moe => {
                let experts = 3usize;
                let moe_fe = MoeFrontend::new(input_dim, hidden_width, experts, activation, rng);
                let hidden = Layer::new(hidden_width, hidden_width, activation, true, rng);
                let head = Layer::new(hidden_width, num_classes, Activation::Linear, false, rng);
                (
                    Some(moe_fe),
                    None,
                    vec![hidden, head],
                    format!(
                        "seed(moe,E={experts},h={hidden_width},act={},lr={init_lr:.4})",
                        activation.name()
                    ),
                )
            }
            ModelFamily::Conv1d => {
                let filters = (hidden_width / 2).clamp(3, 8);
                let k = if input_dim >= 3 { 3 } else { 1 };
                let conv = Conv1dFrontend::new(input_dim, filters, k, rng);
                let conv_out = conv.out_dim();
                let hidden = Layer::new(conv_out, hidden_width, activation, false, rng);
                let head = Layer::new(hidden_width, num_classes, Activation::Linear, false, rng);
                (
                    None,
                    Some(conv),
                    vec![hidden, head],
                    format!(
                        "seed(conv1d,F={filters},k={k},h={hidden_width},act={},lr={init_lr:.4})",
                        activation.name()
                    ),
                )
            }
        };

        Self {
            id,
            generation: 0,
            family,
            input_dim,
            num_classes,
            class_names,
            norm_mean,
            norm_std,
            moe,
            conv1d,
            layers,
            hparams,
            adam_step: 0,
            lineage: vec![seed_tag],
        }
    }

    pub fn attach_dataset_metadata(&mut self, ds: &Dataset) {
        self.class_names = ds.class_names.clone();
        self.norm_mean = ds.norm_mean.clone();
        self.norm_std = ds.norm_std.clone();
    }

    pub fn num_hidden_layers(&self) -> usize {
        self.layers.len().saturating_sub(1)
    }

    pub fn param_count(&self) -> usize {
        let fe_params = self.moe.as_ref().map_or(0, MoeFrontend::param_count)
            + self.conv1d.as_ref().map_or(0, Conv1dFrontend::param_count);
        fe_params + self.layers.iter().map(Layer::param_count).sum::<usize>()
    }

    pub fn architecture_summary(&self) -> String {
        let mut parts = Vec::new();
        parts.push(self.input_dim.to_string());
        if let Some(m) = &self.moe {
            parts.push(format!("MoE({}x{} {})", m.num_experts, m.out_dim, m.activation.name()));
        }
        if let Some(c) = &self.conv1d {
            parts.push(format!("Conv1d({}x{}k->pool{})", c.num_filters, c.kernel_size, c.out_dim()));
        }
        for (idx, l) in self.layers.iter().enumerate() {
            let is_last = idx + 1 == self.layers.len();
            if is_last {
                parts.push(l.out_dim.to_string());
            } else {
                let res_tag = if l.residual { "+R" } else { "" };
                parts.push(format!("{}({}{})", l.out_dim, l.activation.name(), res_tag));
            }
        }
        parts.join("->")
    }

    fn forward_frontend(&self, input: &[f64]) -> Vec<f64> {
        if let Some(m) = &self.moe {
            return m.forward(input).0;
        }
        if let Some(c) = &self.conv1d {
            return c.forward(input).0;
        }
        input.to_vec()
    }

    pub fn predict_logits(&self, input: &[f64]) -> Vec<f64> {
        let mut h = self.forward_frontend(input);
        for layer in &self.layers {
            let (_, out) = layer.forward(&h);
            h = out;
        }
        h
    }

    /// Returns the penultimate hidden feature vector for a single sample
    /// (output of the last hidden layer before the final classification head,
    /// or the frontend output when the model has <= 1 dense layer).
    pub fn hidden_representation_single(&self, input: &[f64]) -> Vec<f64> {
        let mut h = self.forward_frontend(input);
        if self.layers.len() > 1 {
            for layer in &self.layers[..self.layers.len() - 1] {
                let (_, out) = layer.forward(&h);
                h = out;
            }
        }
        h
    }

    /// Returns penultimate hidden feature vectors for all `samples`.
    pub fn hidden_representations(&self, samples: &[Sample]) -> Vec<Vec<f64>> {
        samples
            .iter()
            .map(|s| self.hidden_representation_single(&s.features))
            .collect()
    }

    pub fn predict_probs(&self, input: &[f64]) -> Vec<f64> {
        softmax(&self.predict_logits(input))
    }

    /// Runs live inference on raw (un-normalized) user features using the saved
    /// normalization statistics and class labels.
    pub fn predict_raw(&self, raw_features: &[f64]) -> Result<Prediction, String> {
        if raw_features.len() != self.input_dim {
            return Err(format!(
                "expected {} input features, received {}",
                self.input_dim,
                raw_features.len()
            ));
        }
        let mut norm = Vec::with_capacity(self.input_dim);
        for i in 0..self.input_dim {
            let mean = self.norm_mean.get(i).copied().unwrap_or(0.0);
            let std = self.norm_std.get(i).copied().unwrap_or(1.0);
            norm.push((raw_features[i] - mean) / if std.abs() < 1e-9 { 1.0 } else { std });
        }
        let probs = self.predict_probs(&norm);
        let class_index = argmax(&probs);
        let class_name = self
            .class_names
            .get(class_index)
            .cloned()
            .unwrap_or_else(|| format!("class_{class_index}"));
        let confidence = probs[class_index];
        let probabilities = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let lbl = self
                    .class_names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("class_{i}"));
                (lbl, p)
            })
            .collect();
        Ok(Prediction {
            class_index,
            class_name,
            confidence,
            probabilities,
        })
    }

    pub fn evaluate(&self, samples: &[Sample]) -> EvalMetrics {
        if samples.is_empty() {
            return EvalMetrics {
                loss: 0.0,
                accuracy: 0.0,
                correct: 0,
                total: 0,
                per_sample_loss: Vec::new(),
            };
        }
        let mut total_loss = 0.0;
        let mut correct = 0usize;
        let mut per_sample_loss = Vec::with_capacity(samples.len());
        for s in samples {
            let probs = self.predict_probs(&s.features);
            let p_true = probs[s.label].max(1e-12);
            let sample_loss = -p_true.ln();
            total_loss += sample_loss;
            per_sample_loss.push(sample_loss);
            if argmax(&probs) == s.label {
                correct += 1;
            }
        }
        EvalMetrics {
            loss: total_loss / samples.len() as f64,
            accuracy: correct as f64 / samples.len() as f64,
            correct,
            total: samples.len(),
            per_sample_loss,
        }
    }

    pub fn evaluate_layer_quantized_loss(
        &self,
        samples: &[Sample],
        target_layer: usize,
        keep_mantissa_bits: u32,
    ) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut total_loss = 0.0;
        for s in samples {
            let mut h = self.forward_frontend(&s.features);
            for (idx, layer) in self.layers.iter().enumerate() {
                if idx == target_layer {
                    h = layer.forward_quantized(&h, keep_mantissa_bits);
                } else {
                    let (_, out) = layer.forward(&h);
                    h = out;
                }
            }
            let probs = softmax(&h);
            total_loss += -probs[s.label].max(1e-12).ln();
        }
        total_loss / samples.len() as f64
    }

    /// Exact analytical backpropagation for all dense/residual layers (public API).
    pub fn compute_gradients(
        &self,
        samples: &[Sample],
        sample_weights: Option<&[f64]>,
    ) -> (f64, Vec<LayerGrads>) {
        let (loss, layer_grads, _, _) = self.compute_all_gradients(samples, sample_weights);
        (loss, layer_grads)
    }

    fn compute_all_gradients(
        &self,
        samples: &[Sample],
        sample_weights: Option<&[f64]>,
    ) -> (f64, Vec<LayerGrads>, Option<MoeGrads>, Option<Conv1dGrads>) {
        let num_layers = self.layers.len();
        let mut grads: Vec<LayerGrads> = self
            .layers
            .iter()
            .map(|l| LayerGrads {
                d_w: vec![0.0; l.weights.len()],
                d_b: vec![0.0; l.biases.len()],
            })
            .collect();

        let mut moe_grads = self.moe.as_ref().map(|m| MoeGrads {
            d_gw: vec![0.0; m.gate_w.len()],
            d_gb: vec![0.0; m.gate_b.len()],
            d_ew: m.expert_w.iter().map(|v| vec![0.0; v.len()]).collect(),
            d_eb: m.expert_b.iter().map(|v| vec![0.0; v.len()]).collect(),
        });

        let mut conv_grads = self.conv1d.as_ref().map(|c| Conv1dGrads {
            d_w: vec![0.0; c.weights.len()],
            d_b: vec![0.0; c.biases.len()],
        });

        if samples.is_empty() {
            return (0.0, grads, moe_grads, conv_grads);
        }

        let mut weight_sum = 0.0;
        let mut loss_sum = 0.0;

        for (s_idx, sample) in samples.iter().enumerate() {
            let sw = sample_weights.map_or(1.0, |w| w[s_idx]);
            weight_sum += sw;

            let mut moe_cache = None;
            let mut conv_cache = None;
            let mut current = if let Some(m) = &self.moe {
                let (out, c) = m.forward(&sample.features);
                moe_cache = Some(c);
                out
            } else if let Some(conv) = &self.conv1d {
                let (out, c) = conv.forward(&sample.features);
                conv_cache = Some(c);
                out
            } else {
                sample.features.clone()
            };

            let mut inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            for layer in &self.layers {
                inputs.push(current.clone());
                let (pre, out) = layer.forward(&current);
                pre_acts.push(pre);
                current = out;
            }

            let probs = softmax(&current);
            loss_sum += sw * (-probs[sample.label].max(1e-12).ln());

            let mut grad_out = probs;
            grad_out[sample.label] -= 1.0;
            for g in &mut grad_out {
                *g *= sw;
            }

            for l_idx in (0..num_layers).rev() {
                let layer = &self.layers[l_idx];
                let x = &inputs[l_idx];
                let pre = &pre_acts[l_idx];

                let mut delta = vec![0.0; layer.out_dim];
                for o in 0..layer.out_dim {
                    delta[o] = grad_out[o] * layer.activation.deriv(pre[o]);
                }

                let lg = &mut grads[l_idx];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    lg.d_b[o] += d;
                    let row_offset = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        lg.d_w[row_offset + i] += d * x[i];
                    }
                }

                let need_grad_in = l_idx > 0 || self.moe.is_some() || self.conv1d.is_some();
                if need_grad_in {
                    let mut grad_in = vec![0.0; layer.in_dim];
                    for o in 0..layer.out_dim {
                        let d = delta[o];
                        let row_offset = o * layer.in_dim;
                        for i in 0..layer.in_dim {
                            grad_in[i] += layer.weights[row_offset + i] * d;
                        }
                    }
                    if layer.residual && layer.in_dim == layer.out_dim {
                        for i in 0..layer.in_dim {
                            grad_in[i] += grad_out[i];
                        }
                    }
                    grad_out = grad_in;
                }
            }

            if let (Some(m), Some(mc), Some(mg)) = (&self.moe, &moe_cache, &mut moe_grads) {
                m.backward_accumulate(&sample.features, mc, &grad_out, mg);
            }
            if let (Some(conv), Some(cc), Some(cg)) = (&self.conv1d, &conv_cache, &mut conv_grads) {
                conv.backward_accumulate(&sample.features, cc, &grad_out, cg);
            }
        }

        let inv_w = 1.0 / weight_sum.max(1e-12);
        let mut l2_penalty = 0.0;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let lg = &mut grads[l_idx];
            for (gw, &w) in lg.d_w.iter_mut().zip(layer.weights.iter()) {
                *gw = (*gw) * inv_w + self.hparams.l2 * w;
                l2_penalty += 0.5 * self.hparams.l2 * w * w;
            }
            for gb in &mut lg.d_b {
                *gb *= inv_w;
            }
        }

        if let (Some(m), Some(mg)) = (&self.moe, &mut moe_grads) {
            for (g, &w) in mg.d_gw.iter_mut().zip(m.gate_w.iter()) {
                *g = (*g) * inv_w + self.hparams.l2 * w;
                l2_penalty += 0.5 * self.hparams.l2 * w * w;
            }
            for g in &mut mg.d_gb {
                *g *= inv_w;
            }
            for e in 0..m.num_experts {
                for (g, &w) in mg.d_ew[e].iter_mut().zip(m.expert_w[e].iter()) {
                    *g = (*g) * inv_w + self.hparams.l2 * w;
                    l2_penalty += 0.5 * self.hparams.l2 * w * w;
                }
                for g in &mut mg.d_eb[e] {
                    *g *= inv_w;
                }
            }
        }

        if let (Some(conv), Some(cg)) = (&self.conv1d, &mut conv_grads) {
            for (g, &w) in cg.d_w.iter_mut().zip(conv.weights.iter()) {
                *g = (*g) * inv_w + self.hparams.l2 * w;
                l2_penalty += 0.5 * self.hparams.l2 * w * w;
            }
            for g in &mut cg.d_b {
                *g *= inv_w;
            }
        }

        (loss_sum * inv_w + l2_penalty, grads, moe_grads, conv_grads)
    }

    pub fn train_adam(
        &mut self,
        samples: &[Sample],
        steps: usize,
        sample_weights: Option<&[f64]>,
    ) -> f64 {
        let mut last_loss = 0.0;
        let eps = 1e-8;
        for _ in 0..steps {
            let (loss, mut grads, mut moe_grads, mut conv_grads) =
                self.compute_all_gradients(samples, sample_weights);
            last_loss = loss;
            self.adam_step += 1;

            // Global gradient norm clipping across all modules.
            let mut sq_norm = 0.0;
            for lg in &grads {
                sq_norm += lg.d_w.iter().map(|g| g * g).sum::<f64>();
                sq_norm += lg.d_b.iter().map(|g| g * g).sum::<f64>();
            }
            if let Some(mg) = &moe_grads {
                sq_norm += mg.d_gw.iter().map(|g| g * g).sum::<f64>();
                sq_norm += mg.d_gb.iter().map(|g| g * g).sum::<f64>();
                for e in &mg.d_ew {
                    sq_norm += e.iter().map(|g| g * g).sum::<f64>();
                }
                for e in &mg.d_eb {
                    sq_norm += e.iter().map(|g| g * g).sum::<f64>();
                }
            }
            if let Some(cg) = &conv_grads {
                sq_norm += cg.d_w.iter().map(|g| g * g).sum::<f64>();
                sq_norm += cg.d_b.iter().map(|g| g * g).sum::<f64>();
            }
            let norm = sq_norm.sqrt();
            if norm > self.hparams.grad_clip && norm.is_finite() {
                let scale = self.hparams.grad_clip / norm;
                for lg in &mut grads {
                    for g in &mut lg.d_w {
                        *g *= scale;
                    }
                    for g in &mut lg.d_b {
                        *g *= scale;
                    }
                }
                if let Some(mg) = &mut moe_grads {
                    for g in &mut mg.d_gw {
                        *g *= scale;
                    }
                    for g in &mut mg.d_gb {
                        *g *= scale;
                    }
                    for e in &mut mg.d_ew {
                        for g in e {
                            *g *= scale;
                        }
                    }
                    for e in &mut mg.d_eb {
                        for g in e {
                            *g *= scale;
                        }
                    }
                }
                if let Some(cg) = &mut conv_grads {
                    for g in &mut cg.d_w {
                        *g *= scale;
                    }
                    for g in &mut cg.d_b {
                        *g *= scale;
                    }
                }
            }

            let t = self.adam_step as i32;
            let b1 = self.hparams.beta1;
            let b2 = self.hparams.beta2;
            let bc1 = 1.0 - b1.powi(t);
            let bc2 = 1.0 - b2.powi(t);
            let lr = self.hparams.lr;

            for (layer, lg) in self.layers.iter_mut().zip(grads.iter()) {
                adam_apply(&mut layer.weights, &mut layer.m_w, &mut layer.v_w, &lg.d_w, lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut layer.biases, &mut layer.m_b, &mut layer.v_b, &lg.d_b, lr, b1, b2, bc1, bc2, eps);
            }
            if let (Some(m), Some(mg)) = (&mut self.moe, &moe_grads) {
                adam_apply(&mut m.gate_w, &mut m.m_gw, &mut m.v_gw, &mg.d_gw, lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut m.gate_b, &mut m.m_gb, &mut m.v_gb, &mg.d_gb, lr, b1, b2, bc1, bc2, eps);
                for e in 0..m.num_experts {
                    adam_apply(&mut m.expert_w[e], &mut m.m_ew[e], &mut m.v_ew[e], &mg.d_ew[e], lr, b1, b2, bc1, bc2, eps);
                    adam_apply(&mut m.expert_b[e], &mut m.m_eb[e], &mut m.v_eb[e], &mg.d_eb[e], lr, b1, b2, bc1, bc2, eps);
                }
            }
            if let (Some(conv), Some(cg)) = (&mut self.conv1d, &conv_grads) {
                adam_apply(&mut conv.weights, &mut conv.m_w, &mut conv.v_w, &cg.d_w, lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut conv.biases, &mut conv.m_b, &mut conv.v_b, &cg.d_b, lr, b1, b2, bc1, bc2, eps);
            }
        }
        last_loss
    }

    /// Computes exact analytical gradients for Platonic Distillation:
    ///   L = (1 - kd_weight) * CE(z_S, y)
    ///     + kd_weight * T^2 * KL(softmax(z_T / T) || softmax(z_S / T))
    ///     + gram_weight * (1 - LinearCKA(H_S, H_T))
    ///     + L2
    /// where `H_S` and `H_T` are the penultimate hidden representations (can have `d_S != d_T`).
    #[allow(clippy::too_many_arguments)]
    fn compute_platonic_distill_gradients(
        &self,
        samples: &[Sample],
        teacher_soft_targets: &[Vec<f64>],
        teacher_centered: &[Vec<f64>],
        teacher_norm_yy: f64,
        kd_weight: f64,
        gram_weight: f64,
        temp: f64,
    ) -> (f64, Vec<LayerGrads>, Option<MoeGrads>, Option<Conv1dGrads>) {
        let num_layers = self.layers.len();
        let mut grads: Vec<LayerGrads> = self
            .layers
            .iter()
            .map(|l| LayerGrads {
                d_w: vec![0.0; l.weights.len()],
                d_b: vec![0.0; l.biases.len()],
            })
            .collect();

        let mut moe_grads = self.moe.as_ref().map(|m| MoeGrads {
            d_gw: vec![0.0; m.gate_w.len()],
            d_gb: vec![0.0; m.gate_b.len()],
            d_ew: m.expert_w.iter().map(|v| vec![0.0; v.len()]).collect(),
            d_eb: m.expert_b.iter().map(|v| vec![0.0; v.len()]).collect(),
        });

        let mut conv_grads = self.conv1d.as_ref().map(|c| Conv1dGrads {
            d_w: vec![0.0; c.weights.len()],
            d_b: vec![0.0; c.biases.len()],
        });

        let n = samples.len();
        if n == 0 || num_layers == 0 {
            return (0.0, grads, moe_grads, conv_grads);
        }

        // Forward pass for all samples to collect penultimate representations for exact Gram/CKA alignment.
        let mut moe_caches: Vec<Option<MoeCache>> = Vec::with_capacity(n);
        let mut conv_caches: Vec<Option<Conv1dCache>> = Vec::with_capacity(n);
        let mut all_inputs: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n);
        let mut all_pre_acts: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n);
        let mut all_logits: Vec<Vec<f64>> = Vec::with_capacity(n);

        for sample in samples {
            let mut moe_cache = None;
            let mut conv_cache = None;
            let mut current = if let Some(m) = &self.moe {
                let (out, c) = m.forward(&sample.features);
                moe_cache = Some(c);
                out
            } else if let Some(conv) = &self.conv1d {
                let (out, c) = conv.forward(&sample.features);
                conv_cache = Some(c);
                out
            } else {
                sample.features.clone()
            };

            let mut inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            for layer in &self.layers {
                inputs.push(current.clone());
                let (pre, out) = layer.forward(&current);
                pre_acts.push(pre);
                current = out;
            }
            moe_caches.push(moe_cache);
            conv_caches.push(conv_cache);
            all_inputs.push(inputs);
            all_pre_acts.push(pre_acts);
            all_logits.push(current);
        }

        // Batch-level exact analytical gradient of L_cka = 1 - LinearCKA(H_S, H_T) wrt H_S.
        let d_s = all_inputs[0][num_layers - 1].len();
        let mut d_cka_h: Vec<Vec<f64>> = vec![vec![0.0; d_s]; n];
        let mut cka_loss = 0.0;

        if gram_weight > 0.0
            && n >= 2
            && d_s > 0
            && teacher_centered.len() == n
            && teacher_norm_yy.is_finite()
            && teacher_norm_yy > 1e-12
        {
            let d_t = teacher_centered[0].len();
            if d_t > 0 {
                // Column-center student penultimate features X [n, d_s].
                let mut mean_s = vec![0.0; d_s];
                for inp in &all_inputs {
                    let h = &inp[num_layers - 1];
                    for c in 0..d_s {
                        mean_s[c] += h[c];
                    }
                }
                for m in &mut mean_s {
                    *m /= n as f64;
                }
                let mut x_c = vec![vec![0.0; d_s]; n];
                for i in 0..n {
                    let h = &all_inputs[i][num_layers - 1];
                    for c in 0..d_s {
                        x_c[i][c] = h[c] - mean_s[c];
                    }
                }

                // Compute X^T X [d_s, d_s] and Y^T X [d_t, d_s].
                let mut xtx = vec![0.0; d_s * d_s];
                let mut ytx = vec![0.0; d_t * d_s];
                for i in 0..n {
                    let xi = &x_c[i];
                    let yi = &teacher_centered[i];
                    for a in 0..d_s {
                        let xa = xi[a];
                        let off = a * d_s;
                        for b in 0..d_s {
                            xtx[off + b] += xa * xi[b];
                        }
                    }
                    for m in 0..d_t {
                        let ym = yi[m];
                        let off = m * d_s;
                        for b in 0..d_s {
                            ytx[off + b] += ym * xi[b];
                        }
                    }
                }

                let norm_xx = xtx.iter().map(|v| v * v).sum::<f64>().sqrt();
                let hsic_xy: f64 = ytx.iter().map(|v| v * v).sum();
                let denom = norm_xx * teacher_norm_yy;
                if norm_xx.is_finite()
                    && hsic_xy.is_finite()
                    && denom.is_finite()
                    && norm_xx > 1e-10
                    && denom > 1e-12
                {
                    let cka = (hsic_xy / denom).clamp(0.0, 1.0);
                    cka_loss = 1.0 - cka;
                    let coeff_x = cka / norm_xx;
                    let coeff_y = 1.0 / teacher_norm_yy;
                    let scale_all = 2.0 / norm_xx;

                    for i in 0..n {
                        let xi = &x_c[i];
                        let yi = &teacher_centered[i];
                        for c in 0..d_s {
                            let mut x_xtx_ic = 0.0;
                            for a in 0..d_s {
                                x_xtx_ic += xi[a] * xtx[a * d_s + c];
                            }
                            let mut y_ytx_ic = 0.0;
                            for m in 0..d_t {
                                y_ytx_ic += yi[m] * ytx[m * d_s + c];
                            }
                            let g = scale_all * (coeff_x * x_xtx_ic - coeff_y * y_ytx_ic);
                            d_cka_h[i][c] = if g.is_finite() { g } else { 0.0 };
                        }
                    }
                }
            }
        }

        // Backward pass combining task CE + KL logit distillation + Platonic CKA Gram gradient.
        let ce_weight = (1.0 - kd_weight).clamp(0.0, 1.0);
        let eff_temp = temp.max(0.25);
        let gram_scale = gram_weight * (n as f64);
        let mut loss_sum = 0.0;

        for (s_idx, sample) in samples.iter().enumerate() {
            let logits = &all_logits[s_idx];
            let probs = softmax(logits);
            let ce_loss = -probs[sample.label].max(1e-12).ln();

            let mut grad_out = vec![0.0; logits.len()];
            for c in 0..logits.len() {
                let target = if c == sample.label { 1.0 } else { 0.0 };
                grad_out[c] += ce_weight * (probs[c] - target);
            }

            let mut kd_loss = 0.0;
            if kd_weight > 0.0 && s_idx < teacher_soft_targets.len() {
                let t_probs = &teacher_soft_targets[s_idx];
                if t_probs.len() == logits.len() {
                    let scaled: Vec<f64> = logits.iter().map(|&z| z / eff_temp).collect();
                    let s_soft = softmax(&scaled);
                    for c in 0..logits.len() {
                        let pt = t_probs[c].max(1e-12);
                        let ps = s_soft[c].max(1e-12);
                        kd_loss += pt * (pt.ln() - ps.ln());
                        grad_out[c] += kd_weight * eff_temp * (s_soft[c] - t_probs[c]);
                    }
                    kd_loss *= eff_temp * eff_temp;
                }
            }
            loss_sum += ce_weight * ce_loss + kd_weight * kd_loss;

            let inputs = &all_inputs[s_idx];
            let pre_acts = &all_pre_acts[s_idx];

            for l_idx in (0..num_layers).rev() {
                let layer = &self.layers[l_idx];
                let x = &inputs[l_idx];
                let pre = &pre_acts[l_idx];

                let mut delta = vec![0.0; layer.out_dim];
                for o in 0..layer.out_dim {
                    delta[o] = grad_out[o] * layer.activation.deriv(pre[o]);
                }

                let lg = &mut grads[l_idx];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    lg.d_b[o] += d;
                    let row_offset = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        lg.d_w[row_offset + i] += d * x[i];
                    }
                }

                let need_grad_in = l_idx > 0 || self.moe.is_some() || self.conv1d.is_some();
                if need_grad_in {
                    let mut grad_in = vec![0.0; layer.in_dim];
                    for o in 0..layer.out_dim {
                        let d = delta[o];
                        let row_offset = o * layer.in_dim;
                        for i in 0..layer.in_dim {
                            grad_in[i] += layer.weights[row_offset + i] * d;
                        }
                    }
                    if layer.residual && layer.in_dim == layer.out_dim {
                        for i in 0..layer.in_dim {
                            grad_in[i] += grad_out[i];
                        }
                    }
                    // Inject exact Platonic Gram/CKA gradient at penultimate hidden representation.
                    if l_idx + 1 == num_layers && gram_scale > 0.0 && grad_in.len() == d_s {
                        for i in 0..d_s {
                            grad_in[i] += gram_scale * d_cka_h[s_idx][i];
                        }
                    }
                    grad_out = grad_in;
                }
            }

            if let (Some(m), Some(mc), Some(mg)) = (&self.moe, &moe_caches[s_idx], &mut moe_grads) {
                m.backward_accumulate(&sample.features, mc, &grad_out, mg);
            }
            if let (Some(conv), Some(cc), Some(cg)) =
                (&self.conv1d, &conv_caches[s_idx], &mut conv_grads)
            {
                conv.backward_accumulate(&sample.features, cc, &grad_out, cg);
            }
        }

        let inv_n = 1.0 / (n as f64).max(1.0);
        let mut l2_penalty = 0.0;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let lg = &mut grads[l_idx];
            for (gw, &w) in lg.d_w.iter_mut().zip(layer.weights.iter()) {
                *gw = (*gw) * inv_n + self.hparams.l2 * w;
                l2_penalty += 0.5 * self.hparams.l2 * w * w;
            }
            for gb in &mut lg.d_b {
                *gb *= inv_n;
            }
        }

        if let (Some(m), Some(mg)) = (&self.moe, &mut moe_grads) {
            for (g, &w) in mg.d_gw.iter_mut().zip(m.gate_w.iter()) {
                *g = (*g) * inv_n + self.hparams.l2 * w;
                l2_penalty += 0.5 * self.hparams.l2 * w * w;
            }
            for g in &mut mg.d_gb {
                *g *= inv_n;
            }
            for e in 0..m.num_experts {
                for (g, &w) in mg.d_ew[e].iter_mut().zip(m.expert_w[e].iter()) {
                    *g = (*g) * inv_n + self.hparams.l2 * w;
                    l2_penalty += 0.5 * self.hparams.l2 * w * w;
                }
                for g in &mut mg.d_eb[e] {
                    *g *= inv_n;
                }
            }
        }

        if let (Some(conv), Some(cg)) = (&self.conv1d, &mut conv_grads) {
            for (g, &w) in cg.d_w.iter_mut().zip(conv.weights.iter()) {
                *g = (*g) * inv_n + self.hparams.l2 * w;
                l2_penalty += 0.5 * self.hparams.l2 * w * w;
            }
            for g in &mut cg.d_b {
                *g *= inv_n;
            }
        }

        (
            loss_sum * inv_n + gram_weight * cka_loss + l2_penalty,
            grads,
            moe_grads,
            conv_grads,
        )
    }

    /// Trains this student model via **Platonic Distillation** (task CE + KL logit
    /// distillation + exact analytical Linear CKA / Gram-matrix geometry alignment
    /// against `teacher_logits` and `teacher_feats`).
    #[allow(clippy::too_many_arguments)]
    pub fn train_platonic_distill_adam(
        &mut self,
        samples: &[Sample],
        teacher_logits: &[Vec<f64>],
        teacher_feats: &[Vec<f64>],
        steps: usize,
        kd_weight: f64,
        gram_weight: f64,
        temp: f64,
    ) -> f64 {
        let eff_temp = temp.max(0.25);
        let teacher_soft_targets: Vec<Vec<f64>> = teacher_logits
            .iter()
            .map(|zl| {
                let scaled: Vec<f64> = zl.iter().map(|&z| z / eff_temp).collect();
                softmax(&scaled)
            })
            .collect();

        // Pre-center teacher penultimate representations and compute ||Y^T Y||_F once.
        let n = samples.len();
        let (teacher_centered, teacher_norm_yy) = if n >= 2 && teacher_feats.len() == n {
            let d_t = teacher_feats[0].len();
            if d_t > 0
                && teacher_feats
                    .iter()
                    .all(|v| v.len() == d_t && v.iter().all(|x| x.is_finite()))
            {
                let mut mean_t = vec![0.0; d_t];
                for row in teacher_feats {
                    for c in 0..d_t {
                        mean_t[c] += row[c];
                    }
                }
                for m in &mut mean_t {
                    *m /= n as f64;
                }
                let mut y_c = vec![vec![0.0; d_t]; n];
                for i in 0..n {
                    for c in 0..d_t {
                        y_c[i][c] = teacher_feats[i][c] - mean_t[c];
                    }
                }
                let mut yty = vec![0.0; d_t * d_t];
                for yi in &y_c {
                    for a in 0..d_t {
                        let ya = yi[a];
                        let off = a * d_t;
                        for b in 0..d_t {
                            yty[off + b] += ya * yi[b];
                        }
                    }
                }
                let norm_yy = yty.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm_yy.is_finite() && norm_yy > 1e-12 {
                    (y_c, norm_yy)
                } else {
                    (Vec::new(), 0.0)
                }
            } else {
                (Vec::new(), 0.0)
            }
        } else {
            (Vec::new(), 0.0)
        };

        let mut last_loss = 0.0;
        let eps = 1e-8;
        for _ in 0..steps {
            let (loss, mut grads, mut moe_grads, mut conv_grads) = self
                .compute_platonic_distill_gradients(
                    samples,
                    &teacher_soft_targets,
                    &teacher_centered,
                    teacher_norm_yy,
                    kd_weight,
                    gram_weight,
                    eff_temp,
                );
            if loss.is_finite() {
                last_loss = loss;
            }

            let mut sq_norm = 0.0;
            for lg in &grads {
                sq_norm += lg.d_w.iter().map(|g| g * g).sum::<f64>();
                sq_norm += lg.d_b.iter().map(|g| g * g).sum::<f64>();
            }
            if let Some(mg) = &moe_grads {
                sq_norm += mg.d_gw.iter().map(|g| g * g).sum::<f64>();
                sq_norm += mg.d_gb.iter().map(|g| g * g).sum::<f64>();
                for e in &mg.d_ew {
                    sq_norm += e.iter().map(|g| g * g).sum::<f64>();
                }
                for e in &mg.d_eb {
                    sq_norm += e.iter().map(|g| g * g).sum::<f64>();
                }
            }
            if let Some(cg) = &conv_grads {
                sq_norm += cg.d_w.iter().map(|g| g * g).sum::<f64>();
                sq_norm += cg.d_b.iter().map(|g| g * g).sum::<f64>();
            }
            let norm = sq_norm.sqrt();
            if !norm.is_finite() {
                continue;
            }
            self.adam_step += 1;
            if norm > self.hparams.grad_clip {
                let scale = self.hparams.grad_clip / norm;
                for lg in &mut grads {
                    for g in &mut lg.d_w {
                        *g *= scale;
                    }
                    for g in &mut lg.d_b {
                        *g *= scale;
                    }
                }
                if let Some(mg) = &mut moe_grads {
                    for g in &mut mg.d_gw {
                        *g *= scale;
                    }
                    for g in &mut mg.d_gb {
                        *g *= scale;
                    }
                    for e in &mut mg.d_ew {
                        for g in e {
                            *g *= scale;
                        }
                    }
                    for e in &mut mg.d_eb {
                        for g in e {
                            *g *= scale;
                        }
                    }
                }
                if let Some(cg) = &mut conv_grads {
                    for g in &mut cg.d_w {
                        *g *= scale;
                    }
                    for g in &mut cg.d_b {
                        *g *= scale;
                    }
                }
            }

            let t = self.adam_step as i32;
            let b1 = self.hparams.beta1;
            let b2 = self.hparams.beta2;
            let bc1 = 1.0 - b1.powi(t);
            let bc2 = 1.0 - b2.powi(t);
            let lr = self.hparams.lr;

            for (layer, lg) in self.layers.iter_mut().zip(grads.iter()) {
                adam_apply(&mut layer.weights, &mut layer.m_w, &mut layer.v_w, &lg.d_w, lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut layer.biases, &mut layer.m_b, &mut layer.v_b, &lg.d_b, lr, b1, b2, bc1, bc2, eps);
            }
            if let (Some(m), Some(mg)) = (&mut self.moe, &moe_grads) {
                adam_apply(&mut m.gate_w, &mut m.m_gw, &mut m.v_gw, &mg.d_gw, lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut m.gate_b, &mut m.m_gb, &mut m.v_gb, &mg.d_gb, lr, b1, b2, bc1, bc2, eps);
                for e in 0..m.num_experts {
                    adam_apply(&mut m.expert_w[e], &mut m.m_ew[e], &mut m.v_ew[e], &mg.d_ew[e], lr, b1, b2, bc1, bc2, eps);
                    adam_apply(&mut m.expert_b[e], &mut m.m_eb[e], &mut m.v_eb[e], &mg.d_eb[e], lr, b1, b2, bc1, bc2, eps);
                }
            }
            if let (Some(conv), Some(cg)) = (&mut self.conv1d, &conv_grads) {
                adam_apply(&mut conv.weights, &mut conv.m_w, &mut conv.v_w, &cg.d_w, lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut conv.biases, &mut conv.m_b, &mut conv.v_b, &cg.d_b, lr, b1, b2, bc1, bc2, eps);
            }
        }
        last_loss
    }

    pub fn inspect_layer_bits(
        &self,
        train_samples: &[Sample],
        val_samples: &[Sample],
    ) -> Vec<LayerDiagnostics> {
        let base_val = self.evaluate(val_samples);
        let (_, grads) = self.compute_gradients(train_samples, None);

        let mut act_max_abs: Vec<Vec<f64>> = self
            .layers
            .iter()
            .map(|l| vec![0.0; l.out_dim])
            .collect();

        for s in val_samples {
            let mut h = self.forward_frontend(&s.features);
            for (idx, layer) in self.layers.iter().enumerate() {
                let (_, out) = layer.forward(&h);
                for (o, &v) in out.iter().enumerate() {
                    if v.abs() > act_max_abs[idx][o] {
                        act_max_abs[idx][o] = v.abs();
                    }
                }
                h = out;
            }
        }

        let mut report = Vec::with_capacity(self.layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            let lg = &grads[idx];
            let grad_sq: f64 = lg.d_w.iter().map(|g| g * g).sum::<f64>()
                + lg.d_b.iter().map(|g| g * g).sum::<f64>();
            let grad_norm = grad_sq.sqrt();

            let w_rms = if layer.weights.is_empty() {
                0.0
            } else {
                (layer.weights.iter().map(|w| w * w).sum::<f64>() / layer.weights.len() as f64)
                    .sqrt()
            };

            let dead_count = act_max_abs[idx].iter().filter(|&&v| v < 1e-3).count();
            let dead_neuron_ratio = dead_count as f64 / layer.out_dim.max(1) as f64;

            let q4_loss = self.evaluate_layer_quantized_loss(val_samples, idx, 4);
            let q8_loss = self.evaluate_layer_quantized_loss(val_samples, idx, 8);
            let q4_loss_delta = (q4_loss - base_val.loss).max(0.0);
            let q8_loss_delta = (q8_loss - base_val.loss).max(0.0);

            let mut sensitivities: Vec<(usize, f64)> = layer
                .weights
                .iter()
                .zip(lg.d_w.iter())
                .enumerate()
                .map(|(w_idx, (&w, &g))| (w_idx, (g * w).abs() + 0.15 * g.abs()))
                .collect();
            sensitivities
                .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            sensitivities.truncate(8);

            report.push(LayerDiagnostics {
                layer_idx: idx,
                in_dim: layer.in_dim,
                out_dim: layer.out_dim,
                activation: layer.activation,
                residual: layer.residual,
                grad_norm,
                weight_rms: w_rms,
                dead_neuron_ratio,
                q4_loss_delta,
                q8_loss_delta,
                top_sensitive_weights: sensitivities,
            });
        }

        report
    }

    /// Grows hidden layer `layer_idx` (or adds a new MoE expert / Conv1d filter when
    /// expanding the frontend) while preserving existing behavior.
    pub fn grow_hidden_layer(&mut self, layer_idx: usize, add_units: usize, rng: &mut Rng) -> bool {
        // For MoE models on layer 0, periodically expand expert count first!
        if layer_idx == 0 {
            if let Some(m) = &mut self.moe {
                if m.num_experts < 6 && add_units >= 4 {
                    return m.add_expert(rng);
                }
            }
            if let Some(conv) = &mut self.conv1d {
                if conv.num_filters < 10 && add_units >= 4 {
                    return self.add_conv_filter(rng);
                }
            }
        }

        if add_units == 0 || layer_idx + 1 >= self.layers.len() {
            return false;
        }
        let max_width = 32usize;
        if self.layers[layer_idx].out_dim + add_units > max_width {
            return false;
        }

        let old_out = self.layers[layer_idx].out_dim;
        let new_out = old_out + add_units;
        let in_dim = self.layers[layer_idx].in_dim;

        let scale = (1.5 / in_dim.max(1) as f64).sqrt();
        {
            let layer = &mut self.layers[layer_idx];
            layer.out_dim = new_out;
            layer.residual = layer.residual && layer.in_dim == layer.out_dim;
            for _ in 0..add_units {
                for _ in 0..in_dim {
                    layer.weights.push(rng.normal() * scale);
                    layer.m_w.push(0.0);
                    layer.v_w.push(0.0);
                }
                layer.biases.push(0.0);
                layer.m_b.push(0.0);
                layer.v_b.push(0.0);
            }
        }

        {
            let next = &mut self.layers[layer_idx + 1];
            let next_out = next.out_dim;
            let mut new_w = Vec::with_capacity(next_out * new_out);
            let mut new_mw = Vec::with_capacity(next_out * new_out);
            let mut new_vw = Vec::with_capacity(next_out * new_out);
            for o in 0..next_out {
                let row_start = o * old_out;
                new_w.extend_from_slice(&next.weights[row_start..row_start + old_out]);
                new_mw.extend_from_slice(&next.m_w[row_start..row_start + old_out]);
                new_vw.extend_from_slice(&next.v_w[row_start..row_start + old_out]);
                for _ in 0..add_units {
                    new_w.push(rng.normal() * 0.02);
                    new_mw.push(0.0);
                    new_vw.push(0.0);
                }
            }
            next.in_dim = new_out;
            next.residual = next.residual && next.in_dim == next.out_dim;
            next.weights = new_w;
            next.m_w = new_mw;
            next.v_w = new_vw;
        }

        true
    }

    /// Collects incoming activations `X` (`N x d_in`) to `layers[layer_idx]` and exact
    /// pre-activation loss gradients `G` (`N x d_out`) at `layers[layer_idx + 1]` across
    /// `samples` for GroMo expressivity bottleneck analysis (`M = (1/N) G^T X`).
    pub fn collect_layer_io_and_next_pre_grads(
        &self,
        layer_idx: usize,
        samples: &[Sample],
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, usize, usize), String> {
        let num_layers = self.layers.len();
        if layer_idx + 1 >= num_layers {
            return Err(format!(
                "layer_idx {} is not a hidden layer (total layers={})",
                layer_idx, num_layers
            ));
        }
        if samples.is_empty() {
            return Err("cannot compute bottleneck matrix on empty sample slice".to_string());
        }

        let d_in = self.layers[layer_idx].in_dim;
        let d_out = self.layers[layer_idx + 1].out_dim;
        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(samples.len());
        let mut gs: Vec<Vec<f64>> = Vec::with_capacity(samples.len());

        for sample in samples {
            let mut current = self.forward_frontend(&sample.features);
            let mut inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            for layer in &self.layers {
                inputs.push(current.clone());
                let (pre, out) = layer.forward(&current);
                pre_acts.push(pre);
                current = out;
            }

            let probs = softmax(&current);
            let mut grad_out = probs;
            if sample.label < grad_out.len() {
                grad_out[sample.label] -= 1.0;
            }

            let mut target_delta: Option<Vec<f64>> = None;
            for l_idx in (layer_idx + 1..num_layers).rev() {
                let layer = &self.layers[l_idx];
                let pre = &pre_acts[l_idx];
                let mut delta = vec![0.0; layer.out_dim];
                for o in 0..layer.out_dim {
                    let v = grad_out[o] * layer.activation.deriv(pre[o]);
                    delta[o] = if v.is_finite() { v } else { 0.0 };
                }

                if l_idx == layer_idx + 1 {
                    target_delta = Some(delta);
                    break;
                }

                let mut grad_in = vec![0.0; layer.in_dim];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    let row_offset = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        grad_in[i] += layer.weights[row_offset + i] * d;
                    }
                }
                if layer.residual && layer.in_dim == layer.out_dim {
                    for i in 0..layer.in_dim {
                        grad_in[i] += grad_out[i];
                    }
                }
                grad_out = grad_in;
            }

            xs.push(inputs[layer_idx].clone());
            gs.push(target_delta.unwrap_or_else(|| vec![0.0; d_out]));
        }

        Ok((xs, gs, d_in, d_out))
    }

    /// Expands hidden layer `layer_idx` by appending new neurons with explicit incoming
    /// weight rows (`new_in_rows`, each len `layers[layer_idx].in_dim`) and outgoing
    /// weight columns (`new_out_cols`, each len `layers[layer_idx + 1].out_dim`) while
    /// preserving all existing weights and biases bit-for-bit.
    pub fn expand_hidden_layer_with_weights(
        &mut self,
        layer_idx: usize,
        new_in_rows: &[Vec<f64>],
        new_out_cols: &[Vec<f64>],
    ) -> Result<(), String> {
        let add_units = new_in_rows.len();
        if add_units == 0 || add_units != new_out_cols.len() {
            return Err("new_in_rows and new_out_cols must be non-empty and equal length".to_string());
        }
        if layer_idx + 1 >= self.layers.len() {
            return Err(format!("layer_idx {} is not a hidden layer", layer_idx));
        }

        let in_dim = self.layers[layer_idx].in_dim;
        let old_out = self.layers[layer_idx].out_dim;
        let next_out = self.layers[layer_idx + 1].out_dim;
        let new_out = old_out + add_units;
        const MAX_GROMO_WIDTH: usize = 64;
        if new_out > MAX_GROMO_WIDTH {
            return Err(format!(
                "layer {} width {} exceeds GroMo cap {}",
                layer_idx, new_out, MAX_GROMO_WIDTH
            ));
        }

        for row in new_in_rows {
            if row.len() != in_dim || !row.iter().all(|v| v.is_finite()) {
                return Err("invalid incoming row dimension or non-finite weight".to_string());
            }
        }
        for col in new_out_cols {
            if col.len() != next_out || !col.iter().all(|v| v.is_finite()) {
                return Err("invalid outgoing column dimension or non-finite weight".to_string());
            }
        }

        {
            let layer = &mut self.layers[layer_idx];
            layer.out_dim = new_out;
            layer.residual = layer.residual && layer.in_dim == layer.out_dim;
            for row in new_in_rows {
                layer.weights.extend_from_slice(row);
                layer.m_w.resize(layer.m_w.len() + in_dim, 0.0);
                layer.v_w.resize(layer.v_w.len() + in_dim, 0.0);
                layer.biases.push(0.0);
                layer.m_b.push(0.0);
                layer.v_b.push(0.0);
            }
        }

        {
            let next = &mut self.layers[layer_idx + 1];
            let mut new_w = Vec::with_capacity(next_out * new_out);
            let mut new_mw = Vec::with_capacity(next_out * new_out);
            let mut new_vw = Vec::with_capacity(next_out * new_out);
            for o in 0..next_out {
                let row_start = o * old_out;
                new_w.extend_from_slice(&next.weights[row_start..row_start + old_out]);
                new_mw.extend_from_slice(&next.m_w[row_start..row_start + old_out]);
                new_vw.extend_from_slice(&next.v_w[row_start..row_start + old_out]);
                for col in new_out_cols {
                    new_w.push(col[o]);
                    new_mw.push(0.0);
                    new_vw.push(0.0);
                }
            }
            next.in_dim = new_out;
            next.residual = next.residual && next.in_dim == next.out_dim;
            next.weights = new_w;
            next.m_w = new_mw;
            next.v_w = new_vw;
        }

        Ok(())
    }

    /// Flattens all trainable parameters (`layers`, optional `moe`, optional `conv1d`)
    /// into a deterministic vector of length `self.param_count()`.
    pub fn flatten_params(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.param_count());
        for layer in &self.layers {
            flat.extend_from_slice(&layer.weights);
            flat.extend_from_slice(&layer.biases);
        }
        if let Some(m) = &self.moe {
            flat.extend_from_slice(&m.gate_w);
            flat.extend_from_slice(&m.gate_b);
            for e in 0..m.num_experts {
                flat.extend_from_slice(&m.expert_w[e]);
                flat.extend_from_slice(&m.expert_b[e]);
            }
        }
        if let Some(c) = &self.conv1d {
            flat.extend_from_slice(&c.weights);
            flat.extend_from_slice(&c.biases);
        }
        flat
    }

    /// Loads a flat parameter vector produced by [`flatten_params`] back into the model.
    pub fn load_flat_params(&mut self, flat: &[f64]) -> Result<(), String> {
        let expected = self.param_count();
        if flat.len() != expected {
            return Err(format!(
                "flat parameter length mismatch: expected {}, got {}",
                expected,
                flat.len()
            ));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("cannot load non-finite parameters".to_string());
        }
        let mut off = 0usize;
        for layer in &mut self.layers {
            let nw = layer.weights.len();
            layer.weights.copy_from_slice(&flat[off..off + nw]);
            off += nw;
            let nb = layer.biases.len();
            layer.biases.copy_from_slice(&flat[off..off + nb]);
            off += nb;
        }
        if let Some(m) = &mut self.moe {
            let ngw = m.gate_w.len();
            m.gate_w.copy_from_slice(&flat[off..off + ngw]);
            off += ngw;
            let ngb = m.gate_b.len();
            m.gate_b.copy_from_slice(&flat[off..off + ngb]);
            off += ngb;
            for e in 0..m.num_experts {
                let new = m.expert_w[e].len();
                m.expert_w[e].copy_from_slice(&flat[off..off + new]);
                off += new;
                let neb = m.expert_b[e].len();
                m.expert_b[e].copy_from_slice(&flat[off..off + neb]);
                off += neb;
            }
        }
        if let Some(c) = &mut self.conv1d {
            let nw = c.weights.len();
            c.weights.copy_from_slice(&flat[off..off + nw]);
            off += nw;
            let nb = c.biases.len();
            c.biases.copy_from_slice(&flat[off..off + nb]);
        }
        Ok(())
    }

    /// Computes pure data-loss analytical gradients flattened in exact [`flatten_params`] order,
    /// supporting optional per-sample curriculum weights and label smoothing `eps in [0.0, 0.25]`.
    /// Returns `(avg_data_loss, flat_grads, is_weight_mask)` where `is_weight_mask[i]` is `true`
    /// for weight matrices and `false` for biases (allowing decoupled AdamW / L2 decay on weights only).
    pub fn compute_flat_loss_and_grads_smoothed(
        &self,
        samples: &[Sample],
        sample_weights: Option<&[f64]>,
        label_smoothing: f64,
    ) -> (f64, Vec<f64>, Vec<bool>) {
        let total_params = self.param_count();
        let mut is_weight = Vec::with_capacity(total_params);
        for layer in &self.layers {
            is_weight.extend(std::iter::repeat_n(true, layer.weights.len()));
            is_weight.extend(std::iter::repeat_n(false, layer.biases.len()));
        }
        if let Some(m) = &self.moe {
            is_weight.extend(std::iter::repeat_n(true, m.gate_w.len()));
            is_weight.extend(std::iter::repeat_n(false, m.gate_b.len()));
            for e in 0..m.num_experts {
                is_weight.extend(std::iter::repeat_n(true, m.expert_w[e].len()));
                is_weight.extend(std::iter::repeat_n(false, m.expert_b[e].len()));
            }
        }
        if let Some(c) = &self.conv1d {
            is_weight.extend(std::iter::repeat_n(true, c.weights.len()));
            is_weight.extend(std::iter::repeat_n(false, c.biases.len()));
        }

        let mut flat_grads = vec![0.0; total_params];
        if samples.is_empty() || total_params == 0 || self.num_classes == 0 {
            return (0.0, flat_grads, is_weight);
        }

        let num_layers = self.layers.len();
        let mut grads: Vec<LayerGrads> = self
            .layers
            .iter()
            .map(|l| LayerGrads {
                d_w: vec![0.0; l.weights.len()],
                d_b: vec![0.0; l.biases.len()],
            })
            .collect();
        let mut moe_grads = self.moe.as_ref().map(|m| MoeGrads {
            d_gw: vec![0.0; m.gate_w.len()],
            d_gb: vec![0.0; m.gate_b.len()],
            d_ew: m.expert_w.iter().map(|v| vec![0.0; v.len()]).collect(),
            d_eb: m.expert_b.iter().map(|v| vec![0.0; v.len()]).collect(),
        });
        let mut conv_grads = self.conv1d.as_ref().map(|c| Conv1dGrads {
            d_w: vec![0.0; c.weights.len()],
            d_b: vec![0.0; c.biases.len()],
        });

        let eps = if label_smoothing.is_finite() {
            label_smoothing.clamp(0.0, 0.25)
        } else {
            0.0
        };
        let k_f = self.num_classes as f64;
        let smooth_other = eps / k_f;
        let smooth_true = (1.0 - eps) + smooth_other;

        let mut weight_sum = 0.0;
        let mut loss_sum = 0.0;

        for (s_idx, sample) in samples.iter().enumerate() {
            if sample.label >= self.num_classes || sample.features.len() < self.input_dim {
                continue;
            }
            let raw_sw = sample_weights.and_then(|w| w.get(s_idx).copied()).unwrap_or(1.0);
            let sw = if raw_sw.is_finite() && raw_sw > 0.0 {
                raw_sw
            } else {
                0.0
            };
            if sw == 0.0 {
                continue;
            }
            weight_sum += sw;

            let mut moe_cache = None;
            let mut conv_cache = None;
            let mut current = if let Some(m) = &self.moe {
                let (out, c) = m.forward(&sample.features);
                moe_cache = Some(c);
                out
            } else if let Some(conv) = &self.conv1d {
                let (out, c) = conv.forward(&sample.features);
                conv_cache = Some(c);
                out
            } else {
                sample.features.clone()
            };

            let mut inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            for layer in &self.layers {
                inputs.push(current.clone());
                let (pre, out) = layer.forward(&current);
                pre_acts.push(pre);
                current = out;
            }

            let probs = softmax(&current);
            let mut sample_loss = 0.0;
            let mut grad_out = vec![0.0; probs.len()];
            for (c_idx, &p) in probs.iter().enumerate() {
                let target = if c_idx == sample.label {
                    smooth_true
                } else {
                    smooth_other
                };
                sample_loss += -target * p.max(1e-12).ln();
                grad_out[c_idx] = (p - target) * sw;
            }
            loss_sum += sw * sample_loss;

            for l_idx in (0..num_layers).rev() {
                let layer = &self.layers[l_idx];
                let x = &inputs[l_idx];
                let pre = &pre_acts[l_idx];

                let mut delta = vec![0.0; layer.out_dim];
                for o in 0..layer.out_dim {
                    delta[o] = grad_out[o] * layer.activation.deriv(pre[o]);
                }

                let lg = &mut grads[l_idx];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    lg.d_b[o] += d;
                    let row_offset = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        lg.d_w[row_offset + i] += d * x[i];
                    }
                }

                let need_grad_in = l_idx > 0 || self.moe.is_some() || self.conv1d.is_some();
                if need_grad_in {
                    let mut grad_in = vec![0.0; layer.in_dim];
                    for o in 0..layer.out_dim {
                        let d = delta[o];
                        let row_offset = o * layer.in_dim;
                        for i in 0..layer.in_dim {
                            grad_in[i] += layer.weights[row_offset + i] * d;
                        }
                    }
                    if layer.residual && layer.in_dim == layer.out_dim {
                        for i in 0..layer.in_dim {
                            grad_in[i] += grad_out[i];
                        }
                    }
                    grad_out = grad_in;
                }
            }

            if let (Some(m), Some(mc), Some(mg)) = (&self.moe, &moe_cache, &mut moe_grads) {
                m.backward_accumulate(&sample.features, mc, &grad_out, mg);
            }
            if let (Some(conv), Some(cc), Some(cg)) = (&self.conv1d, &conv_cache, &mut conv_grads) {
                conv.backward_accumulate(&sample.features, cc, &grad_out, cg);
            }
        }

        let inv_w = 1.0 / weight_sum.max(1e-12);
        let mut off = 0usize;
        for lg in &grads {
            for &g in &lg.d_w {
                flat_grads[off] = g * inv_w;
                off += 1;
            }
            for &g in &lg.d_b {
                flat_grads[off] = g * inv_w;
                off += 1;
            }
        }
        if let Some(mg) = &moe_grads {
            for &g in &mg.d_gw {
                flat_grads[off] = g * inv_w;
                off += 1;
            }
            for &g in &mg.d_gb {
                flat_grads[off] = g * inv_w;
                off += 1;
            }
            for e in 0..mg.d_ew.len() {
                for &g in &mg.d_ew[e] {
                    flat_grads[off] = g * inv_w;
                    off += 1;
                }
                for &g in &mg.d_eb[e] {
                    flat_grads[off] = g * inv_w;
                    off += 1;
                }
            }
        }
        if let Some(cg) = &conv_grads {
            for &g in &cg.d_w {
                flat_grads[off] = g * inv_w;
                off += 1;
            }
            for &g in &cg.d_b {
                flat_grads[off] = g * inv_w;
                off += 1;
            }
        }
        (loss_sum * inv_w, flat_grads, is_weight)
    }

    /// Estimates forward-pass floating-point operations (MACs * 2 + activations) per input sample.
    pub fn estimate_flops_per_sample(&self) -> u64 {
        let mut flops: u64 = 0;
        if let Some(m) = &self.moe {
            // Router projection + softmax + K expert dense projections + weighted blend.
            let e = m.num_experts as u64;
            let in_d = m.in_dim as u64;
            let out_d = m.out_dim as u64;
            flops = flops.saturating_add(2u64.saturating_mul(e).saturating_mul(in_d));
            flops = flops.saturating_add(
                2u64.saturating_mul(e)
                    .saturating_mul(out_d)
                    .saturating_mul(in_d),
            );
            flops = flops.saturating_add(2u64.saturating_mul(e).saturating_mul(out_d));
        }
        if let Some(c) = &self.conv1d {
            let positions = c.seq_len.saturating_sub(c.kernel_size).saturating_add(1) as u64;
            let nf = c.num_filters as u64;
            let ks = c.kernel_size as u64;
            flops = flops.saturating_add(
                2u64.saturating_mul(nf)
                    .saturating_mul(positions)
                    .saturating_mul(ks),
            );
            flops = flops.saturating_add(2u64.saturating_mul(nf).saturating_mul(positions));
        }
        for l in &self.layers {
            let in_d = l.in_dim as u64;
            let out_d = l.out_dim as u64;
            flops = flops.saturating_add(2u64.saturating_mul(in_d).saturating_mul(out_d));
            flops = flops.saturating_add(4u64.saturating_mul(out_d));
        }
        flops.max(1)
    }

    /// Appends a lineage audit entry while capping total stored lineage to the most recent 64 entries
    /// so multi-thousand-generation runs never bloat serialized model JSON.
    pub fn push_lineage(&mut self, entry: String) {
        const MAX_LINEAGE_ENTRIES: usize = 64;
        if self.lineage.len() >= MAX_LINEAGE_ENTRIES {
            let drop_n = self.lineage.len() - MAX_LINEAGE_ENTRIES + 1;
            self.lineage.drain(0..drop_n);
        }
        self.lineage.push(entry);
    }

    /// Returns approximate in-memory footprint in bytes for all trainable `f64` parameters.
    pub fn memory_bytes(&self) -> usize {
        self.param_count().saturating_mul(std::mem::size_of::<f64>())
    }

    /// Dynamically adds a new routed expert if `self.moe` is present (capped at 8 experts).
    pub fn add_moe_expert(&mut self, rng: &mut Rng) -> bool {
        if let Some(m) = &mut self.moe {
            if m.add_expert(rng) {
                let n = m.num_experts;
                self.push_lineage(format!("add_moe_expert(E={n})"));
                return true;
            }
        }
        false
    }

    /// Magnitude-prunes the smallest `ratio` fraction of weights across layers/frontends to `0.0`.
    /// Returns the number of weights zeroed (never prunes biases or more than 50% of weights).
    pub fn prune_small_weights(&mut self, ratio: f64) -> usize {
        let frac = if ratio.is_finite() {
            ratio.clamp(0.0, 0.50)
        } else {
            0.0
        };
        if frac <= 0.0 {
            return 0;
        }
        let mut mags: Vec<f64> = Vec::new();
        for l in &self.layers {
            mags.extend(l.weights.iter().map(|w| w.abs()).filter(|&a| a > 0.0));
        }
        if let Some(m) = &self.moe {
            for e in &m.expert_w {
                mags.extend(e.iter().map(|w| w.abs()).filter(|&a| a > 0.0));
            }
        }
        if let Some(c) = &self.conv1d {
            mags.extend(c.weights.iter().map(|w| w.abs()).filter(|&a| a > 0.0));
        }
        if mags.len() < 4 {
            return 0;
        }
        mags.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let cut_idx = ((mags.len() as f64) * frac).floor() as usize;
        let thresh = mags[cut_idx.min(mags.len() - 1)];
        let mut pruned = 0usize;
        for l in &mut self.layers {
            for w in &mut l.weights {
                if *w != 0.0 && w.abs() <= thresh {
                    *w = 0.0;
                    pruned += 1;
                }
            }
        }
        if let Some(m) = &mut self.moe {
            for e in &mut m.expert_w {
                for w in e.iter_mut() {
                    if *w != 0.0 && w.abs() <= thresh {
                        *w = 0.0;
                        pruned += 1;
                    }
                }
            }
        }
        if let Some(c) = &mut self.conv1d {
            for w in &mut c.weights {
                if *w != 0.0 && w.abs() <= thresh {
                    *w = 0.0;
                    pruned += 1;
                }
            }
        }
        if pruned > 0 {
            self.push_lineage(format!("prune_weights(n={pruned},r={frac:.2})"));
        }
        pruned
    }

    /// Applies bounded zero-mean Gaussian weight perturbation for saddle-point escape.
    pub fn perturb_weights(&mut self, sigma: f64, rng: &mut Rng) {
        let s = if sigma.is_finite() {
            sigma.clamp(0.0, 0.25)
        } else {
            0.0
        };
        if s <= 0.0 {
            return;
        }
        for l in &mut self.layers {
            for w in &mut l.weights {
                *w += rng.normal() * s;
            }
        }
        if let Some(m) = &mut self.moe {
            for e in &mut m.expert_w {
                for w in e.iter_mut() {
                    *w += rng.normal() * s;
                }
            }
        }
        if let Some(c) = &mut self.conv1d {
            for w in &mut c.weights {
                *w += rng.normal() * s;
            }
        }
        self.push_lineage(format!("perturb(sigma={s:.3})"));
    }

    /// Computes the exact **Empirical Fisher Information Diagonal** aligned with
    /// [`flatten_params`]:
    /// `F_i = (1/N) * sum_n (d log p(y_n | x_n) / d theta_i)^2`
    /// with strict non-negative and finiteness guards.
    pub fn compute_empirical_fisher_diag(&self, samples: &[Sample]) -> Vec<f64> {
        let total_params = self.param_count();
        let mut fisher = vec![0.0; total_params];
        if samples.is_empty() || total_params == 0 {
            return fisher;
        }

        let num_layers = self.layers.len();
        for sample in samples {
            let mut moe_cache = None;
            let mut conv_cache = None;
            let mut current = if let Some(m) = &self.moe {
                let (out, c) = m.forward(&sample.features);
                moe_cache = Some(c);
                out
            } else if let Some(conv) = &self.conv1d {
                let (out, c) = conv.forward(&sample.features);
                conv_cache = Some(c);
                out
            } else {
                sample.features.clone()
            };

            let mut inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            for layer in &self.layers {
                inputs.push(current.clone());
                let (pre, out) = layer.forward(&current);
                pre_acts.push(pre);
                current = out;
            }

            let probs = softmax(&current);
            let mut grad_out = probs;
            if sample.label < grad_out.len() {
                grad_out[sample.label] -= 1.0;
            }

            let mut layer_grads: Vec<LayerGrads> = self
                .layers
                .iter()
                .map(|l| LayerGrads {
                    d_w: vec![0.0; l.weights.len()],
                    d_b: vec![0.0; l.biases.len()],
                })
                .collect();

            for l_idx in (0..num_layers).rev() {
                let layer = &self.layers[l_idx];
                let x = &inputs[l_idx];
                let pre = &pre_acts[l_idx];
                let mut delta = vec![0.0; layer.out_dim];
                for o in 0..layer.out_dim {
                    delta[o] = grad_out[o] * layer.activation.deriv(pre[o]);
                }
                let lg = &mut layer_grads[l_idx];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    lg.d_b[o] = d;
                    let row_offset = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        lg.d_w[row_offset + i] = d * x[i];
                    }
                }
                if l_idx > 0 || self.moe.is_some() || self.conv1d.is_some() {
                    let mut grad_in = vec![0.0; layer.in_dim];
                    for o in 0..layer.out_dim {
                        let d = delta[o];
                        let row_offset = o * layer.in_dim;
                        for i in 0..layer.in_dim {
                            grad_in[i] += layer.weights[row_offset + i] * d;
                        }
                    }
                    if layer.residual && layer.in_dim == layer.out_dim {
                        for i in 0..layer.in_dim {
                            grad_in[i] += grad_out[i];
                        }
                    }
                    grad_out = grad_in;
                }
            }

            let mut moe_grads = self.moe.as_ref().map(|m| MoeGrads {
                d_gw: vec![0.0; m.gate_w.len()],
                d_gb: vec![0.0; m.gate_b.len()],
                d_ew: m.expert_w.iter().map(|v| vec![0.0; v.len()]).collect(),
                d_eb: m.expert_b.iter().map(|v| vec![0.0; v.len()]).collect(),
            });
            if let (Some(m), Some(mc), Some(mg)) = (&self.moe, &moe_cache, &mut moe_grads) {
                m.backward_accumulate(&sample.features, mc, &grad_out, mg);
            }

            let mut conv_grads = self.conv1d.as_ref().map(|c| Conv1dGrads {
                d_w: vec![0.0; c.weights.len()],
                d_b: vec![0.0; c.biases.len()],
            });
            if let (Some(conv), Some(cc), Some(cg)) = (&self.conv1d, &conv_cache, &mut conv_grads) {
                conv.backward_accumulate(&sample.features, cc, &grad_out, cg);
            }

            // Accumulate squared per-sample NLL gradients in exact `flatten_params` order.
            let mut off = 0usize;
            for lg in &layer_grads {
                for &g in &lg.d_w {
                    if g.is_finite() {
                        fisher[off] += g * g;
                    }
                    off += 1;
                }
                for &g in &lg.d_b {
                    if g.is_finite() {
                        fisher[off] += g * g;
                    }
                    off += 1;
                }
            }
            if let Some(mg) = &moe_grads {
                for &g in &mg.d_gw {
                    if g.is_finite() {
                        fisher[off] += g * g;
                    }
                    off += 1;
                }
                for &g in &mg.d_gb {
                    if g.is_finite() {
                        fisher[off] += g * g;
                    }
                    off += 1;
                }
                for e in 0..mg.d_ew.len() {
                    for &g in &mg.d_ew[e] {
                        if g.is_finite() {
                            fisher[off] += g * g;
                        }
                        off += 1;
                    }
                    for &g in &mg.d_eb[e] {
                        if g.is_finite() {
                            fisher[off] += g * g;
                        }
                        off += 1;
                    }
                }
            }
            if let Some(cg) = &conv_grads {
                for &g in &cg.d_w {
                    if g.is_finite() {
                        fisher[off] += g * g;
                    }
                    off += 1;
                }
                for &g in &cg.d_b {
                    if g.is_finite() {
                        fisher[off] += g * g;
                    }
                    off += 1;
                }
            }
        }

        let inv_n = 1.0 / samples.len() as f64;
        for f in &mut fisher {
            *f *= inv_n;
            if !f.is_finite() || *f < 0.0 {
                *f = 0.0;
            }
        }
        fisher
    }

    /// Performs one Adam optimization step on `samples` with exact Elastic Weight
    /// Consolidation (EWC) gradient regularization across all previous task anchors:
    /// `grad_i += ewc_lambda * sum_k F_i^(k) * (theta_i - theta_i*^(k))`.
    /// Enforces a strict `!norm.is_finite()` skip guard before mutating parameters.
    pub fn train_adam_ewc_step(
        &mut self,
        samples: &[Sample],
        anchors: &[(&[f64], &[f64])],
        ewc_lambda: f64,
    ) -> f64 {
        let (task_loss, mut grads, mut moe_grads, mut conv_grads) =
            self.compute_all_gradients(samples, None);
        let total_params = self.param_count();
        let mut ewc_loss = 0.0;

        if ewc_lambda > 0.0 && !anchors.is_empty() {
            let flat_theta = self.flatten_params();
            let mut ewc_grad = vec![0.0; total_params];

            for &(theta_star, fisher_diag) in anchors {
                if theta_star.len() != total_params || fisher_diag.len() != total_params {
                    continue;
                }
                for i in 0..total_params {
                    let f = fisher_diag[i];
                    let diff = flat_theta[i] - theta_star[i];
                    if f.is_finite() && diff.is_finite() && f > 0.0 {
                        ewc_grad[i] += ewc_lambda * f * diff;
                        ewc_loss += 0.5 * ewc_lambda * f * diff * diff;
                    }
                }
            }

            let mut off = 0usize;
            for lg in &mut grads {
                for g in &mut lg.d_w {
                    *g += ewc_grad[off];
                    off += 1;
                }
                for g in &mut lg.d_b {
                    *g += ewc_grad[off];
                    off += 1;
                }
            }
            if let Some(mg) = &mut moe_grads {
                for g in &mut mg.d_gw {
                    *g += ewc_grad[off];
                    off += 1;
                }
                for g in &mut mg.d_gb {
                    *g += ewc_grad[off];
                    off += 1;
                }
                for e in 0..mg.d_ew.len() {
                    for g in &mut mg.d_ew[e] {
                        *g += ewc_grad[off];
                        off += 1;
                    }
                    for g in &mut mg.d_eb[e] {
                        *g += ewc_grad[off];
                        off += 1;
                    }
                }
            }
            if let Some(cg) = &mut conv_grads {
                for g in &mut cg.d_w {
                    *g += ewc_grad[off];
                    off += 1;
                }
                for g in &mut cg.d_b {
                    *g += ewc_grad[off];
                    off += 1;
                }
            }
        }

        let mut sq_norm = 0.0;
        for lg in &grads {
            sq_norm += lg.d_w.iter().map(|g| g * g).sum::<f64>();
            sq_norm += lg.d_b.iter().map(|g| g * g).sum::<f64>();
        }
        if let Some(mg) = &moe_grads {
            sq_norm += mg.d_gw.iter().map(|g| g * g).sum::<f64>();
            sq_norm += mg.d_gb.iter().map(|g| g * g).sum::<f64>();
            for e in &mg.d_ew {
                sq_norm += e.iter().map(|g| g * g).sum::<f64>();
            }
            for e in &mg.d_eb {
                sq_norm += e.iter().map(|g| g * g).sum::<f64>();
            }
        }
        if let Some(cg) = &conv_grads {
            sq_norm += cg.d_w.iter().map(|g| g * g).sum::<f64>();
            sq_norm += cg.d_b.iter().map(|g| g * g).sum::<f64>();
        }
        let norm = sq_norm.sqrt();
        // Strict Tier-0 finiteness guard: skip step cleanly if gradient norm is non-finite.
        if !norm.is_finite() {
            return if task_loss.is_finite() { task_loss } else { 0.0 };
        }

        if norm > self.hparams.grad_clip {
            let scale = self.hparams.grad_clip / norm;
            for lg in &mut grads {
                for g in &mut lg.d_w {
                    *g *= scale;
                }
                for g in &mut lg.d_b {
                    *g *= scale;
                }
            }
            if let Some(mg) = &mut moe_grads {
                for g in &mut mg.d_gw {
                    *g *= scale;
                }
                for g in &mut mg.d_gb {
                    *g *= scale;
                }
                for e in &mut mg.d_ew {
                    for g in e {
                        *g *= scale;
                    }
                }
                for e in &mut mg.d_eb {
                    for g in e {
                        *g *= scale;
                    }
                }
            }
            if let Some(cg) = &mut conv_grads {
                for g in &mut cg.d_w {
                    *g *= scale;
                }
                for g in &mut cg.d_b {
                    *g *= scale;
                }
            }
        }

        self.adam_step += 1;
        let t = self.adam_step as i32;
        let b1 = self.hparams.beta1;
        let b2 = self.hparams.beta2;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        let lr = self.hparams.lr;
        let eps = 1e-8;

        for (layer, lg) in self.layers.iter_mut().zip(grads.iter()) {
            adam_apply(&mut layer.weights, &mut layer.m_w, &mut layer.v_w, &lg.d_w, lr, b1, b2, bc1, bc2, eps);
            adam_apply(&mut layer.biases, &mut layer.m_b, &mut layer.v_b, &lg.d_b, lr, b1, b2, bc1, bc2, eps);
        }
        if let (Some(m), Some(mg)) = (&mut self.moe, &moe_grads) {
            adam_apply(&mut m.gate_w, &mut m.m_gw, &mut m.v_gw, &mg.d_gw, lr, b1, b2, bc1, bc2, eps);
            adam_apply(&mut m.gate_b, &mut m.m_gb, &mut m.v_gb, &mg.d_gb, lr, b1, b2, bc1, bc2, eps);
            for e in 0..m.num_experts {
                adam_apply(&mut m.expert_w[e], &mut m.m_ew[e], &mut m.v_ew[e], &mg.d_ew[e], lr, b1, b2, bc1, bc2, eps);
                adam_apply(&mut m.expert_b[e], &mut m.m_eb[e], &mut m.v_eb[e], &mg.d_eb[e], lr, b1, b2, bc1, bc2, eps);
            }
        }
        if let (Some(conv), Some(cg)) = (&mut self.conv1d, &conv_grads) {
            adam_apply(&mut conv.weights, &mut conv.m_w, &mut conv.v_w, &cg.d_w, lr, b1, b2, bc1, bc2, eps);
            adam_apply(&mut conv.biases, &mut conv.m_b, &mut conv.v_b, &cg.d_b, lr, b1, b2, bc1, bc2, eps);
        }

        let total = task_loss + ewc_loss;
        if total.is_finite() { total } else { task_loss }
    }

    pub fn add_conv_filter(&mut self, rng: &mut Rng) -> bool {
        let Some(conv) = &mut self.conv1d else {
            return false;
        };
        if conv.num_filters >= 12 || self.layers.is_empty() {
            return false;
        }
        let old_out = conv.out_dim();
        let k = conv.kernel_size;
        let scale = (1.5 / k as f64).sqrt();
        for _ in 0..k {
            conv.weights.push(rng.normal() * scale);
            conv.m_w.push(0.0);
            conv.v_w.push(0.0);
        }
        conv.biases.push(0.0);
        conv.m_b.push(0.0);
        conv.v_b.push(0.0);
        conv.num_filters += 1;
        let new_out = conv.out_dim();

        // Append 2 near-zero columns to layer 0.
        let first = &mut self.layers[0];
        let mut new_w = Vec::with_capacity(first.out_dim * new_out);
        let mut new_mw = Vec::with_capacity(first.out_dim * new_out);
        let mut new_vw = Vec::with_capacity(first.out_dim * new_out);
        for o in 0..first.out_dim {
            let start = o * old_out;
            new_w.extend_from_slice(&first.weights[start..start + old_out]);
            new_mw.extend_from_slice(&first.m_w[start..start + old_out]);
            new_vw.extend_from_slice(&first.v_w[start..start + old_out]);
            for _ in 0..2 {
                new_w.push(rng.normal() * 0.02);
                new_mw.push(0.0);
                new_vw.push(0.0);
            }
        }
        first.in_dim = new_out;
        first.residual = first.residual && first.in_dim == first.out_dim;
        first.weights = new_w;
        first.m_w = new_mw;
        first.v_w = new_vw;
        true
    }

    pub fn insert_residual_layer(
        &mut self,
        after_layer: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> bool {
        let max_hidden_layers = 4usize;
        if self.num_hidden_layers() >= max_hidden_layers {
            return false;
        }
        if after_layer + 1 >= self.layers.len() {
            return false;
        }
        let dim = self.layers[after_layer].out_dim;
        let new_layer = Layer::new_near_identity_residual(dim, activation, rng);
        self.layers.insert(after_layer + 1, new_layer);
        true
    }

    pub fn set_layer_activation(&mut self, layer_idx: usize, activation: Activation) -> bool {
        if layer_idx + 1 >= self.layers.len() || activation == Activation::Linear {
            return false;
        }
        if self.layers[layer_idx].activation == activation {
            return false;
        }
        self.layers[layer_idx].activation = activation;
        self.layers[layer_idx].reset_moments();
        true
    }

    pub fn graft_layer_from(&mut self, donor: &NeuralModel, layer_idx: usize, blend: f64) -> bool {
        if layer_idx >= self.layers.len() || layer_idx >= donor.layers.len() {
            return false;
        }
        let target = &mut self.layers[layer_idx];
        let src = &donor.layers[layer_idx];
        if target.in_dim != src.in_dim || target.out_dim != src.out_dim {
            return false;
        }
        let keep = 1.0 - blend;
        for (w, &dw) in target.weights.iter_mut().zip(src.weights.iter()) {
            *w = keep * (*w) + blend * dw;
        }
        for (b, &db) in target.biases.iter_mut().zip(src.biases.iter()) {
            *b = keep * (*b) + blend * db;
        }
        target.activation = src.activation;
        target.reset_moments();
        true
    }

    pub fn bit_level_refine(
        &mut self,
        layer_idx: usize,
        train_samples: &[Sample],
        top_weights: &[(usize, f64)],
    ) -> usize {
        if layer_idx >= self.layers.len() || top_weights.is_empty() {
            return 0;
        }
        let mut improved_count = 0usize;
        let mut best_loss = self.evaluate(train_samples).loss;

        for &(w_idx, _) in top_weights {
            if w_idx >= self.layers[layer_idx].weights.len() {
                continue;
            }
            let orig = self.layers[layer_idx].weights[w_idx];
            let base_step = orig.abs().max(0.05) * 0.12;
            let mut best_val = orig;

            for &scale in &[1.0, -1.0, 0.25, -0.25] {
                let candidate = orig + base_step * scale;
                self.layers[layer_idx].weights[w_idx] = candidate;
                let loss = self.evaluate(train_samples).loss;
                if loss + 1e-6 < best_loss {
                    best_loss = loss;
                    best_val = candidate;
                }
            }

            let snapped = quantize_mantissa_bits(best_val, 12);
            self.layers[layer_idx].weights[w_idx] = snapped;
            let snap_loss = self.evaluate(train_samples).loss;
            if snap_loss <= best_loss + 1e-7 {
                best_loss = snap_loss;
                best_val = snapped;
            }

            self.layers[layer_idx].weights[w_idx] = best_val;
            if (best_val - orig).abs() > 1e-12 {
                improved_count += 1;
            }
        }
        improved_count
    }

    /// Kimi-K3.1-Pro (`kda-all`) selective precision quantization:
    /// - For `ModelFamily::Moe`: quantizes ONLY routed expert weight matrices (`moe.expert_w`),
    ///   keeping routers (`gate_w`/`gate_b`), expert biases, hidden/output layers at 100% full precision.
    /// - For `ModelFamily::Mlp`: quantizes hidden dense weights while keeping input stem (when depth >= 3),
    ///   output head, and all biases at 100% full precision.
    /// - For `ModelFamily::Conv1d`: quantizes hidden dense weights while keeping `conv1d` input stem,
    ///   output head, and all biases at 100% full precision.
    ///
    /// Returns `(quantized_model, compressed_params, protected_params)`.
    pub fn quantize_selective(&self, mode: QuantMode) -> (NeuralModel, usize, usize) {
        let mut q = self.clone();
        let total = q.param_count();
        if mode == QuantMode::None {
            return (q, 0, total);
        }

        let mut compressed = 0usize;
        match q.family {
            ModelFamily::Moe => {
                if let Some(ref mut m) = q.moe {
                    let rows = m.out_dim;
                    let cols = m.in_dim;
                    for ew in &mut m.expert_w {
                        quantize_weights_matrix(ew, rows, cols, mode);
                        compressed += ew.len();
                    }
                }
            }
            ModelFamily::Mlp => {
                let n_layers = q.layers.len();
                if n_layers >= 3 {
                    for layer in &mut q.layers[1..n_layers - 1] {
                        quantize_weights_matrix(&mut layer.weights, layer.out_dim, layer.in_dim, mode);
                        compressed += layer.weights.len();
                    }
                } else if n_layers == 2 {
                    let layer = &mut q.layers[0];
                    quantize_weights_matrix(&mut layer.weights, layer.out_dim, layer.in_dim, mode);
                    compressed += layer.weights.len();
                }
            }
            ModelFamily::Conv1d => {
                let n_layers = q.layers.len();
                if n_layers >= 2 {
                    for layer in &mut q.layers[0..n_layers - 1] {
                        quantize_weights_matrix(&mut layer.weights, layer.out_dim, layer.in_dim, mode);
                        compressed += layer.weights.len();
                    }
                }
            }
        }

        let protected = total.saturating_sub(compressed);
        (q, compressed, protected)
    }

    /// Benchmarks selective precision quantization against a 16-bit BF16 baseline on `data`,
    /// reporting effective bits-per-weight, compression ratio, accuracy/loss parity, and mean logit cosine.
    pub fn benchmark_selective_quantization(&self, mode: QuantMode, data: &Dataset) -> QuantReport {
        let eval_samples = if !data.test.is_empty() {
            &data.test
        } else if !data.val.is_empty() {
            &data.val
        } else {
            &data.train
        };

        let pre = self.evaluate(eval_samples);
        let (quantized, compressed_params, protected_params) = self.quantize_selective(mode);
        let total_params = compressed_params + protected_params;
        let eff_bpw = if total_params == 0 {
            16.0
        } else {
            (compressed_params as f64 * mode.bits_per_weight() + protected_params as f64 * 16.0)
                / total_params as f64
        };
        let compression_x = if eff_bpw > 0.0 { 16.0 / eff_bpw } else { 1.0 };
        let post = quantized.evaluate(eval_samples);

        let logit_cosine = if eval_samples.is_empty() {
            1.0
        } else {
            let sum_cos: f64 = eval_samples
                .iter()
                .map(|s| {
                    let a = self.predict_logits(&s.features);
                    let b = quantized.predict_logits(&s.features);
                    cosine_similarity(&a, &b)
                })
                .sum();
            sum_cos / eval_samples.len() as f64
        };

        QuantReport {
            mode,
            total_params,
            compressed_params,
            protected_params,
            eff_bpw,
            compression_x,
            pre_acc: pre.accuracy,
            post_acc: post.accuracy,
            pre_loss: pre.loss,
            post_loss: post.loss,
            logit_cosine,
        }
    }

    /// Exports the full trained model (including normalization stats, class names,
    /// MoE/Conv1d frontend, and all layer weights) to standalone JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"model_type\": \"swarm_sort_vector\",\n");
        out.push_str(&format!("  \"family\": \"{}\",\n", self.family.name()));
        out.push_str(&format!("  \"id\": {},\n", self.id));
        out.push_str(&format!("  \"generation\": {},\n", self.generation));
        out.push_str(&format!("  \"input_dim\": {},\n", self.input_dim));
        out.push_str(&format!("  \"num_classes\": {},\n", self.num_classes));
        out.push_str(&format!(
            "  \"architecture\": \"{}\",\n",
            self.architecture_summary()
        ));
        out.push_str(&format!("  \"param_count\": {},\n", self.param_count()));
        out.push_str(&format!(
            "  \"class_names\": [{}],\n",
            self.class_names
                .iter()
                .map(|c| format!("\"{}\"", escape_str(c)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        out.push_str(&format!("  \"norm_mean\": [{}],\n", fmt_f64_vec(&self.norm_mean)));
        out.push_str(&format!("  \"norm_std\": [{}],\n", fmt_f64_vec(&self.norm_std)));
        out.push_str(&format!(
            "  \"hparams\": {{ \"lr\": {:.6}, \"l2\": {:.6}, \"grad_clip\": {:.4} }},\n",
            self.hparams.lr, self.hparams.l2, self.hparams.grad_clip
        ));

        if let Some(m) = &self.moe {
            out.push_str("  \"moe\": {\n");
            out.push_str(&format!("    \"in_dim\": {},\n", m.in_dim));
            out.push_str(&format!("    \"out_dim\": {},\n", m.out_dim));
            out.push_str(&format!("    \"num_experts\": {},\n", m.num_experts));
            out.push_str(&format!("    \"activation\": \"{}\",\n", m.activation.name()));
            out.push_str(&format!("    \"gate_w\": [{}],\n", fmt_f64_vec(&m.gate_w)));
            out.push_str(&format!("    \"gate_b\": [{}],\n", fmt_f64_vec(&m.gate_b)));
            out.push_str("    \"experts\": [\n");
            for e in 0..m.num_experts {
                let comma = if e + 1 < m.num_experts { "," } else { "" };
                out.push_str(&format!(
                    "      {{\"weights\": [{}], \"biases\": [{}]}}{comma}\n",
                    fmt_f64_vec(&m.expert_w[e]),
                    fmt_f64_vec(&m.expert_b[e])
                ));
            }
            out.push_str("    ]\n");
            out.push_str("  },\n");
        }

        if let Some(c) = &self.conv1d {
            out.push_str("  \"conv1d\": {\n");
            out.push_str(&format!("    \"seq_len\": {},\n", c.seq_len));
            out.push_str(&format!("    \"num_filters\": {},\n", c.num_filters));
            out.push_str(&format!("    \"kernel_size\": {},\n", c.kernel_size));
            out.push_str(&format!("    \"weights\": [{}],\n", fmt_f64_vec(&c.weights)));
            out.push_str(&format!("    \"biases\": [{}]\n", fmt_f64_vec(&c.biases)));
            out.push_str("  },\n");
        }

        let lineage_start = self.lineage.len().saturating_sub(64);
        let lineage_slice = &self.lineage[lineage_start..];
        out.push_str("  \"lineage\": [\n");
        for (i, entry) in lineage_slice.iter().enumerate() {
            let comma = if i + 1 < lineage_slice.len() { "," } else { "" };
            out.push_str(&format!("    \"{}\"{comma}\n", escape_str(entry)));
        }
        out.push_str("  ],\n");

        out.push_str("  \"layers\": [\n");
        for (idx, layer) in self.layers.iter().enumerate() {
            let comma = if idx + 1 < self.layers.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"in_dim\": {},\n", layer.in_dim));
            out.push_str(&format!("      \"out_dim\": {},\n", layer.out_dim));
            out.push_str(&format!(
                "      \"activation\": \"{}\",\n",
                layer.activation.name()
            ));
            out.push_str(&format!("      \"residual\": {},\n", layer.residual));
            out.push_str(&format!("      \"biases\": [{}],\n", fmt_f64_vec(&layer.biases)));
            out.push_str(&format!("      \"weights\": [{}]\n", fmt_f64_vec(&layer.weights)));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }

    /// Loads a previously exported `NeuralModel` from JSON for live `predict` inference,
    /// strictly rejecting non-finite weights/biases/stats, out-of-range dimensions,
    /// truncated tensor arrays, and family/frontend dimension mismatches.
    pub fn from_json(raw: &str) -> Result<Self, String> {
        let parse_dim = |val: Option<f64>, field: &str, min_v: usize, max_v: usize| -> Result<usize, String> {
            let f = val.ok_or_else(|| format!("model JSON missing '{field}'"))?;
            if !f.is_finite() || f < (min_v as f64) || f > (max_v as f64) {
                return Err(format!("model JSON has invalid '{field}': {f}"));
            }
            Ok(f.round() as usize)
        };

        let family_str =
            extract_json_string_for_key(raw, "family").unwrap_or_else(|| "mlp".to_string());
        let family = ModelFamily::from_str(&family_str)?;
        let id = match extract_json_number_for_key(raw, "id") {
            Some(f) if f.is_finite() && (0.0..=1_000_000_000.0).contains(&f) => f.round() as usize,
            Some(f) => return Err(format!("model JSON has invalid 'id': {f}")),
            None => 0,
        };
        let generation = match extract_json_number_for_key(raw, "generation") {
            Some(f) if f.is_finite() && (0.0..=1_000_000_000.0).contains(&f) => f.round() as usize,
            Some(f) => return Err(format!("model JSON has invalid 'generation': {f}")),
            None => 0,
        };

        let layers_sec = extract_json_bracket_section(raw, "\"layers\"", '[', ']')
            .ok_or("missing \"layers\" array in model JSON")?;
        let layer_objs = split_top_level_objects(layers_sec);
        if layer_objs.is_empty() {
            return Err("empty \"layers\" array in model JSON".to_string());
        }

        let mut layers = Vec::with_capacity(layer_objs.len());
        for (l_idx, obj) in layer_objs.into_iter().enumerate() {
            let in_dim = parse_dim(extract_json_number_for_key(obj, "in_dim"), "in_dim", 1, 4096)?;
            let out_dim =
                parse_dim(extract_json_number_for_key(obj, "out_dim"), "out_dim", 1, 4096)?;
            let act_str = extract_json_string_for_key(obj, "activation")
                .ok_or_else(|| format!("layer {l_idx} missing activation"))?;
            let act = Activation::from_str(&act_str)
                .ok_or_else(|| format!("unknown activation '{act_str}'"))?;
            let residual = extract_json_bool_for_key(obj, "residual").unwrap_or(false);
            if residual && in_dim != out_dim {
                return Err(format!(
                    "layer {l_idx} has residual=true with mismatched dims ({in_dim} != {out_dim})"
                ));
            }
            let biases = extract_json_f64_array(obj, "\"biases\"")
                .ok_or_else(|| format!("layer {l_idx} missing or non-finite biases"))?;
            let weights = extract_json_f64_array(obj, "\"weights\"")
                .ok_or_else(|| format!("layer {l_idx} missing or non-finite weights"))?;
            let expected_w = out_dim
                .checked_mul(in_dim)
                .ok_or_else(|| format!("layer {l_idx} weight size overflow"))?;
            if weights.len() != expected_w {
                return Err(format!(
                    "layer {l_idx} weight length mismatch: got {}, expected {} ({out_dim}x{in_dim})",
                    weights.len(),
                    expected_w
                ));
            }
            if biases.len() != out_dim {
                return Err(format!(
                    "layer {l_idx} bias length mismatch: got {}, expected {out_dim}",
                    biases.len()
                ));
            }
            layers.push(Layer::from_parts(in_dim, out_dim, weights, biases, act, residual));
        }

        // Verify chained layer dimensions match across all consecutive dense layers.
        for (idx, pair) in layers.windows(2).enumerate() {
            if pair[0].out_dim != pair[1].in_dim {
                return Err(format!(
                    "layer dimension chain mismatch between layer {idx} (out={}) and layer {} (in={})",
                    pair[0].out_dim,
                    idx + 1,
                    pair[1].in_dim
                ));
            }
        }

        let moe = if let Some(moe_sec) = extract_json_bracket_section(raw, "\"moe\"", '{', '}') {
            let in_dim = parse_dim(extract_json_number_for_key(moe_sec, "in_dim"), "moe.in_dim", 1, 4096)?;
            let out_dim = parse_dim(extract_json_number_for_key(moe_sec, "out_dim"), "moe.out_dim", 1, 4096)?;
            let act_str = extract_json_string_for_key(moe_sec, "activation")
                .unwrap_or_else(|| "gelu".to_string());
            let act = Activation::from_str(&act_str)
                .ok_or_else(|| format!("unknown moe activation '{act_str}'"))?;
            let gate_w = extract_json_f64_array(moe_sec, "\"gate_w\"")
                .ok_or("moe missing or non-finite gate_w")?;
            let gate_b = extract_json_f64_array(moe_sec, "\"gate_b\"")
                .ok_or("moe missing or non-finite gate_b")?;
            let exp_sec = extract_json_bracket_section(moe_sec, "\"experts\"", '[', ']')
                .ok_or("moe missing experts")?;
            let mut expert_w = Vec::new();
            let mut expert_b = Vec::new();
            for (e_idx, e_obj) in split_top_level_objects(exp_sec).into_iter().enumerate() {
                let ew = extract_json_f64_array(e_obj, "\"weights\"")
                    .ok_or_else(|| format!("moe expert {e_idx} missing or non-finite weights"))?;
                let eb = extract_json_f64_array(e_obj, "\"biases\"")
                    .ok_or_else(|| format!("moe expert {e_idx} missing or non-finite biases"))?;
                let expected_ew = out_dim
                    .checked_mul(in_dim)
                    .ok_or("moe expert weight size overflow")?;
                if ew.len() != expected_ew {
                    return Err(format!(
                        "moe expert {e_idx} weights length {} != expected {}",
                        ew.len(),
                        expected_ew
                    ));
                }
                if eb.len() != out_dim {
                    return Err(format!(
                        "moe expert {e_idx} biases length {} != expected {out_dim}",
                        eb.len()
                    ));
                }
                expert_w.push(ew);
                expert_b.push(eb);
            }
            let num_experts = expert_w.len();
            if num_experts == 0 {
                return Err("moe has zero experts".to_string());
            }
            if let Some(decl_n) = extract_json_number_for_key(moe_sec, "num_experts") {
                if !decl_n.is_finite() || decl_n.round() as usize != num_experts {
                    return Err("moe num_experts does not match experts array length".to_string());
                }
            }
            let expected_gw = num_experts
                .checked_mul(in_dim)
                .ok_or("moe gate_w size overflow")?;
            if gate_w.len() != expected_gw || gate_b.len() != num_experts {
                return Err(format!(
                    "moe router shape mismatch: gate_w={}, gate_b={}, expected {expected_gw}/{num_experts}",
                    gate_w.len(),
                    gate_b.len()
                ));
            }
            Some(MoeFrontend::from_parts(
                in_dim, out_dim, act, gate_w, gate_b, expert_w, expert_b,
            ))
        } else {
            None
        };

        let conv1d = if let Some(c_sec) = extract_json_bracket_section(raw, "\"conv1d\"", '{', '}') {
            let seq_len = parse_dim(extract_json_number_for_key(c_sec, "seq_len"), "conv1d.seq_len", 1, 4096)?;
            let num_filters = parse_dim(extract_json_number_for_key(c_sec, "num_filters"), "conv1d.num_filters", 1, 512)?;
            let kernel_size = parse_dim(extract_json_number_for_key(c_sec, "kernel_size"), "conv1d.kernel_size", 1, 256)?;
            if seq_len < kernel_size {
                return Err(format!(
                    "conv1d seq_len ({seq_len}) < kernel_size ({kernel_size})"
                ));
            }
            let weights = extract_json_f64_array(c_sec, "\"weights\"")
                .ok_or("conv1d missing or non-finite weights")?;
            let biases = extract_json_f64_array(c_sec, "\"biases\"")
                .ok_or("conv1d missing or non-finite biases")?;
            let expected_w = num_filters
                .checked_mul(kernel_size)
                .ok_or("conv1d weight size overflow")?;
            if weights.len() != expected_w || biases.len() != num_filters {
                return Err(format!(
                    "conv1d shape mismatch: weights={}, biases={}, expected {expected_w}/{num_filters}",
                    weights.len(),
                    biases.len()
                ));
            }
            Some(Conv1dFrontend::from_parts(
                seq_len,
                num_filters,
                kernel_size,
                weights,
                biases,
            ))
        } else {
            None
        };

        let input_dim = if raw.contains("\"input_dim\"") {
            parse_dim(extract_json_number_for_key(raw, "input_dim"), "input_dim", 1, 4096)?
        } else if let Some(m) = &moe {
            m.in_dim
        } else if let Some(c) = &conv1d {
            c.seq_len
        } else {
            layers[0].in_dim
        };

        let num_classes = if raw.contains("\"num_classes\"") {
            parse_dim(extract_json_number_for_key(raw, "num_classes"), "num_classes", 1, 1024)?
        } else {
            layers.last().map_or(0, |l| l.out_dim)
        };
        if layers.last().map_or(0, |l| l.out_dim) != num_classes {
            return Err(format!(
                "output layer out_dim ({}) != num_classes ({num_classes})",
                layers.last().map_or(0, |l| l.out_dim)
            ));
        }

        // Strict family <-> frontend <-> first-layer consistency verification.
        match family {
            ModelFamily::Moe => {
                if conv1d.is_some() {
                    return Err(
                        "model family is 'moe' but JSON contains unexpected \"conv1d\" frontend"
                            .to_string(),
                    );
                }
                let m = moe
                    .as_ref()
                    .ok_or("model family is 'moe' but JSON is missing \"moe\" frontend")?;
                if m.in_dim != input_dim {
                    return Err(format!(
                        "moe.in_dim ({}) != input_dim ({input_dim})",
                        m.in_dim
                    ));
                }
                if layers[0].in_dim != m.out_dim {
                    return Err(format!(
                        "moe.out_dim ({}) != layers[0].in_dim ({})",
                        m.out_dim, layers[0].in_dim
                    ));
                }
            }
            ModelFamily::Conv1d => {
                if moe.is_some() {
                    return Err(
                        "model family is 'conv1d' but JSON contains unexpected \"moe\" frontend"
                            .to_string(),
                    );
                }
                let c = conv1d
                    .as_ref()
                    .ok_or("model family is 'conv1d' but JSON is missing \"conv1d\" frontend")?;
                if c.seq_len != input_dim {
                    return Err(format!(
                        "conv1d.seq_len ({}) != input_dim ({input_dim})",
                        c.seq_len
                    ));
                }
                if layers[0].in_dim != c.num_filters * 2 {
                    return Err(format!(
                        "conv1d pooled out_dim ({}) != layers[0].in_dim ({})",
                        c.num_filters * 2,
                        layers[0].in_dim
                    ));
                }
            }
            ModelFamily::Mlp => {
                if moe.is_some() || conv1d.is_some() {
                    return Err(
                        "model family is 'mlp' but JSON contains unexpected moe/conv1d frontend"
                            .to_string(),
                    );
                }
                if layers[0].in_dim != input_dim {
                    return Err(format!(
                        "mlp layers[0].in_dim ({}) != input_dim ({input_dim})",
                        layers[0].in_dim
                    ));
                }
            }
        }

        let class_names = extract_json_string_array(raw, "\"class_names\"")
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| (0..num_classes).map(|i| format!("class_{i}")).collect());
        let norm_mean = if raw.contains("\"norm_mean\"") {
            let v = extract_json_f64_array(raw, "\"norm_mean\"")
                .ok_or("model JSON has invalid or non-finite norm_mean")?;
            if v.len() != input_dim {
                return Err(format!(
                    "norm_mean length ({}) != input_dim ({input_dim})",
                    v.len()
                ));
            }
            v
        } else {
            vec![0.0; input_dim]
        };
        let norm_std = if raw.contains("\"norm_std\"") {
            let v = extract_json_f64_array(raw, "\"norm_std\"")
                .ok_or("model JSON has invalid or non-finite norm_std")?;
            if v.len() != input_dim || v.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                return Err("norm_std must match input_dim and contain strictly positive finite values".to_string());
            }
            v
        } else {
            vec![1.0; input_dim]
        };
        let mut lineage = extract_json_string_array(raw, "\"lineage\"").unwrap_or_default();
        if lineage.len() > 64 {
            let drop_n = lineage.len() - 64;
            lineage.drain(0..drop_n);
        }

        let hparams = HyperParams {
            lr: extract_json_number_for_key(raw, "lr").unwrap_or(0.025),
            l2: extract_json_number_for_key(raw, "l2").unwrap_or(1e-4),
            grad_clip: extract_json_number_for_key(raw, "grad_clip").unwrap_or(5.0),
            ..HyperParams::default()
        };
        if !hparams.lr.is_finite()
            || hparams.lr < 0.0
            || !hparams.l2.is_finite()
            || hparams.l2 < 0.0
            || !hparams.grad_clip.is_finite()
            || hparams.grad_clip <= 0.0
        {
            return Err("model JSON contains invalid or non-finite hparams".to_string());
        }

        Ok(Self {
            id,
            generation,
            family,
            input_dim,
            num_classes,
            class_names,
            norm_mean,
            norm_std,
            moe,
            conv1d,
            layers,
            hparams,
            adam_step: 0,
            lineage,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_apply(
    params: &mut [f64],
    m: &mut [f64],
    v: &mut [f64],
    grads: &[f64],
    lr: f64,
    b1: f64,
    b2: f64,
    bc1: f64,
    bc2: f64,
    eps: f64,
) {
    for i in 0..params.len() {
        let g = grads[i];
        m[i] = b1 * m[i] + (1.0 - b1) * g;
        v[i] = b2 * v[i] + (1.0 - b2) * g * g;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

fn escape_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn fmt_f64_vec(vals: &[f64]) -> String {
    vals.iter()
        .map(|v| format!("{v:.8}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Finds the inner slice between matching `open` and `close` delimiters for JSON key `key_token`.
pub fn extract_json_bracket_section<'a>(
    json: &'a str,
    key_token: &str,
    open: char,
    close: char,
) -> Option<&'a str> {
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(key_token) {
        let key_end = search_from + rel + key_token.len();
        let after = &json[key_end..];
        let trimmed = after.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val_trimmed = after_colon.trim_start();
            if val_trimmed.starts_with(open) {
                let start_abs = val_trimmed.as_ptr() as usize - json.as_ptr() as usize;
                let slice = &json[start_abs..];
                let bytes = slice.as_bytes();
                let mut depth = 0usize;
                let mut in_str = false;
                let mut escape = false;
                for (idx, &b) in bytes.iter().enumerate() {
                    let ch = b as char;
                    if in_str {
                        if escape {
                            escape = false;
                        } else if ch == '\\' {
                            escape = true;
                        } else if ch == '"' {
                            in_str = false;
                        }
                        continue;
                    }
                    if ch == '"' {
                        in_str = true;
                    } else if ch == open {
                        depth += 1;
                    } else if ch == close {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return Some(&slice[1..idx]);
                        }
                    }
                }
                return None;
            }
        }
        search_from = key_end;
    }
    None
}

pub fn split_top_level_objects(section: &str) -> Vec<&str> {
    let mut objs = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    let mut in_str = false;
    let mut escape = false;
    for (idx, ch) in section.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    if let Some(s) = start.take() {
                        objs.push(&section[s..=idx]);
                    }
                }
            }
            _ => {}
        }
    }
    objs
}

pub fn extract_json_f64_array(json: &str, key_token: &str) -> Option<Vec<f64>> {
    let inner = extract_json_bracket_section(json, key_token, '[', ']')?;
    let mut vals = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v = t.parse::<f64>().ok()?;
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
    }
    Some(vals)
}

pub fn extract_json_string_array(json: &str, key_token: &str) -> Option<Vec<String>> {
    let inner = extract_json_bracket_section(json, key_token, '[', ']')?;
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                match ch {
                    '"' => break,
                    '\\' => {
                        if let Some(esc) = chars.next() {
                            match esc {
                                'n' => s.push('\n'),
                                'r' => s.push('\r'),
                                't' => s.push('\t'),
                                'b' => s.push('\u{0008}'),
                                'f' => s.push('\u{000C}'),
                                'u' => {
                                    let mut hex = String::with_capacity(4);
                                    for _ in 0..4 {
                                        if let Some(h) = chars.next() {
                                            hex.push(h);
                                        }
                                    }
                                    if hex.len() == 4 {
                                        if let Ok(code) = u32::from_str_radix(&hex, 16) {
                                            if let Some(decoded) = char::from_u32(code) {
                                                s.push(decoded);
                                            }
                                        }
                                    }
                                }
                                other => s.push(other),
                            }
                        }
                    }
                    other => s.push(other),
                }
            }
            out.push(s);
        }
    }
    Some(out)
}

pub fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0;
    for &z in logits {
        let e = (z - max_val).exp();
        exps.push(e);
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

pub fn argmax(vals: &[f64]) -> usize {
    let mut best_i = 0;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Dataset, TaskKind};

    #[test]
    fn analytical_gradients_match_finite_differences_across_activations_and_residual() {
        let ds = Dataset::generate(TaskKind::BitLogic, 7);
        let batch = &ds.train[..8];

        for act in Activation::hidden_variants() {
            let mut rng = Rng::new(101);
            let mut model = NeuralModel::new_seed(
                0,
                ds.input_dim,
                5,
                ds.num_classes,
                act,
                HyperParams {
                    l2: 1e-3,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            assert!(model.insert_residual_layer(0, act, &mut rng));

            let (_, grads) = model.compute_gradients(batch, None);
            let eps = 1e-6;

            for l_idx in 0..model.layers.len() {
                for w_idx in 0..model.layers[l_idx].weights.len().min(6) {
                    let orig = model.layers[l_idx].weights[w_idx];
                    model.layers[l_idx].weights[w_idx] = orig + eps;
                    let (loss_plus, _) = model.compute_gradients(batch, None);
                    model.layers[l_idx].weights[w_idx] = orig - eps;
                    let (loss_minus, _) = model.compute_gradients(batch, None);
                    model.layers[l_idx].weights[w_idx] = orig;

                    let num_grad = (loss_plus - loss_minus) / (2.0 * eps);
                    let ana_grad = grads[l_idx].d_w[w_idx];
                    assert!(
                        (num_grad - ana_grad).abs() < 1e-5,
                        "weight grad mismatch act={:?} layer={} idx={}: num={} ana={}",
                        act, l_idx, w_idx, num_grad, ana_grad
                    );
                }
            }
        }
    }

    #[test]
    fn moe_and_conv1d_analytical_gradients_match_finite_differences() {
        let eps = 1e-6;

        // 1. MoE gradient check
        let ds_moe = Dataset::generate(TaskKind::BitLogic, 11);
        let batch_moe = &ds_moe.train[..6];
        let mut rng = Rng::new(55);
        let mut moe_model = NeuralModel::new_seed_for_family(
            0,
            ModelFamily::Moe,
            ds_moe.input_dim,
            5,
            ds_moe.num_classes,
            ds_moe.class_names.clone(),
            ds_moe.norm_mean.clone(),
            ds_moe.norm_std.clone(),
            Activation::Gelu,
            HyperParams { l2: 1e-3, ..HyperParams::default() },
            &mut rng,
        );
        let (_, _, moe_g, _) = moe_model.compute_all_gradients(batch_moe, None);
        let mg = moe_g.expect("moe grads");
        for i in 0..mg.d_gw.len().min(6) {
            let orig = moe_model.moe.as_ref().unwrap().gate_w[i];
            moe_model.moe.as_mut().unwrap().gate_w[i] = orig + eps;
            let (lp, _, _, _) = moe_model.compute_all_gradients(batch_moe, None);
            moe_model.moe.as_mut().unwrap().gate_w[i] = orig - eps;
            let (lm, _, _, _) = moe_model.compute_all_gradients(batch_moe, None);
            moe_model.moe.as_mut().unwrap().gate_w[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - mg.d_gw[i]).abs() < 1e-5, "moe gate_w mismatch: num={num} ana={}", mg.d_gw[i]);
        }
        for i in 0..mg.d_ew[0].len().min(6) {
            let orig = moe_model.moe.as_ref().unwrap().expert_w[0][i];
            moe_model.moe.as_mut().unwrap().expert_w[0][i] = orig + eps;
            let (lp, _, _, _) = moe_model.compute_all_gradients(batch_moe, None);
            moe_model.moe.as_mut().unwrap().expert_w[0][i] = orig - eps;
            let (lm, _, _, _) = moe_model.compute_all_gradients(batch_moe, None);
            moe_model.moe.as_mut().unwrap().expert_w[0][i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - mg.d_ew[0][i]).abs() < 1e-5, "moe expert_w mismatch: num={num} ana={}", mg.d_ew[0][i]);
        }

        // 2. Conv1d gradient check
        let ds_c = Dataset::generate(TaskKind::Waveforms, 17);
        let batch_c = &ds_c.train[..6];
        let mut conv_model = NeuralModel::new_seed_for_family(
            1,
            ModelFamily::Conv1d,
            ds_c.input_dim,
            6,
            ds_c.num_classes,
            ds_c.class_names.clone(),
            ds_c.norm_mean.clone(),
            ds_c.norm_std.clone(),
            Activation::Tanh,
            HyperParams { l2: 1e-3, ..HyperParams::default() },
            &mut rng,
        );
        let (_, _, _, conv_g) = conv_model.compute_all_gradients(batch_c, None);
        let cg = conv_g.expect("conv grads");
        for i in 0..cg.d_w.len() {
            let orig = conv_model.conv1d.as_ref().unwrap().weights[i];
            conv_model.conv1d.as_mut().unwrap().weights[i] = orig + eps;
            let (lp, _, _, _) = conv_model.compute_all_gradients(batch_c, None);
            conv_model.conv1d.as_mut().unwrap().weights[i] = orig - eps;
            let (lm, _, _, _) = conv_model.compute_all_gradients(batch_c, None);
            conv_model.conv1d.as_mut().unwrap().weights[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - cg.d_w[i]).abs() < 1e-5, "conv1d weight mismatch: num={num} ana={}", cg.d_w[i]);
        }
    }

    #[test]
    fn json_round_trip_preserves_exact_predictions_across_all_families() {
        let mut rng = Rng::new(77);
        for (family, task) in [
            (ModelFamily::Mlp, TaskKind::Spirals),
            (ModelFamily::Moe, TaskKind::BitLogic),
            (ModelFamily::Conv1d, TaskKind::Waveforms),
        ] {
            let ds = Dataset::generate(task, 77);
            let mut m = NeuralModel::new_seed_for_family(
                0,
                family,
                ds.input_dim,
                6,
                ds.num_classes,
                ds.class_names.clone(),
                ds.norm_mean.clone(),
                ds.norm_std.clone(),
                Activation::Gelu,
                HyperParams::default(),
                &mut rng,
            );
            m.train_adam(&ds.train, 10, None);
            let json = m.to_json();
            let loaded = NeuralModel::from_json(&json).expect("reload json");
            let p1 = m.predict_raw(&ds.test[0].features).unwrap();
            let p2 = loaded.predict_raw(&ds.test[0].features).unwrap();
            assert_eq!(p1.class_index, p2.class_index);
            assert!((p1.confidence - p2.confidence).abs() < 1e-6);
        }
    }

    #[test]
    fn grow_and_insert_preserve_shapes_and_trainable() {
        let ds = Dataset::generate(TaskKind::Spirals, 13);
        let mut rng = Rng::new(42);
        let mut model = NeuralModel::new_seed(
            1,
            ds.input_dim,
            4,
            ds.num_classes,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let loss_before = model.train_adam(&ds.train, 25, None);
        assert!(model.grow_hidden_layer(0, 3, &mut rng));
        assert!(model.insert_residual_layer(0, Activation::Gelu, &mut rng));
        let loss_after = model.train_adam(&ds.train, 35, None);
        assert!(loss_after.is_finite());
        assert!(loss_after < loss_before + 0.1);
    }

    #[test]
    fn mantissa_quantization_behaves_monotonically() {
        let x = std::f64::consts::PI;
        let q4 = quantize_mantissa_bits(x, 4);
        let q8 = quantize_mantissa_bits(x, 8);
        let q16 = quantize_mantissa_bits(x, 16);
        assert!((q16 - x).abs() <= (q8 - x).abs());
        assert!((q8 - x).abs() <= (q4 - x).abs());
    }

    #[test]
    fn selective_moe_quantization_preserves_router_and_high_logit_cosine() {
        let ds = Dataset::generate(TaskKind::BitLogic, 42);
        let mut rng = Rng::new(42);
        let mut moe = NeuralModel::new_seed_for_family(
            0,
            ModelFamily::Moe,
            ds.input_dim,
            8,
            ds.num_classes,
            ds.class_names.clone(),
            ds.norm_mean.clone(),
            ds.norm_std.clone(),
            Activation::Gelu,
            HyperParams::default(),
            &mut rng,
        );
        moe.train_adam(&ds.train, 45, None);

        let orig_moe = moe.moe.as_ref().expect("moe frontend");
        let orig_head = moe.layers.last().expect("output head");

        for mode in [
            QuantMode::Ternary158,
            QuantMode::Int2Exl3,
            QuantMode::Int8Block32,
        ] {
            let (q_model, compressed, protected) = moe.quantize_selective(mode);
            assert!(compressed > 0, "expected routed expert weights to be compressed");
            assert_eq!(compressed + protected, moe.param_count());

            // Router weights, router biases, expert biases, and final output layer MUST be bit-for-bit identical.
            let q_moe = q_model.moe.as_ref().expect("quantized moe frontend");
            for (&a, &b) in orig_moe.gate_w.iter().zip(q_moe.gate_w.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "router gate_w altered in {:?}", mode);
            }
            for (&a, &b) in orig_moe.gate_b.iter().zip(q_moe.gate_b.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "router gate_b altered in {:?}", mode);
            }
            for (orig_eb, q_eb) in orig_moe.expert_b.iter().zip(q_moe.expert_b.iter()) {
                for (&a, &b) in orig_eb.iter().zip(q_eb.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "expert bias altered in {:?}", mode);
                }
            }
            let q_head = q_model.layers.last().expect("quantized head");
            for (&a, &b) in orig_head.weights.iter().zip(q_head.weights.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "output head altered in {:?}", mode);
            }

            let rep = moe.benchmark_selective_quantization(mode, &ds);
            assert!(rep.eff_bpw > 0.0 && rep.eff_bpw < 16.0, "eff_bpw={}", rep.eff_bpw);
            assert!(rep.compression_x > 1.0, "compression_x={}", rep.compression_x);
            assert!(
                (16.0 / rep.eff_bpw - rep.compression_x).abs() < 1e-9,
                "compression_x formula mismatch"
            );
            assert!(
                rep.logit_cosine > 0.90,
                "mode={:?} expected logit_cosine > 0.90, got {}",
                mode,
                rep.logit_cosine
            );
        }
    }

    #[test]
    fn from_json_rejects_nan_inf_weights_and_mismatched_tensor_shapes() {
        // 1. Rejects NaN / Inf / 1e400 weights on a Relu model cleanly without panicking.
        let mut rng = Rng::new(17);
        let mut m = NeuralModel::new_seed(0, 2, 4, 3, Activation::Relu, HyperParams::default(), &mut rng);
        m.layers[0].weights[0] = f64::NAN;
        let nan_json = m.to_json();
        assert!(NeuralModel::from_json(&nan_json).is_err(), "NaN weight must fail from_json");

        let inf_json = nan_json.replace("NaN", "1e400");
        assert!(NeuralModel::from_json(&inf_json).is_err(), "overflow 1e400 weight must fail from_json");

        // 2. Rejects truncated weight vector cleanly (no OOB panic on inference).
        let truncated = r#"{
            "family": "mlp", "input_dim": 2, "num_classes": 2,
            "norm_mean": [0.0, 0.0], "norm_std": [1.0, 1.0],
            "layers": [
                {"in_dim": 2, "out_dim": 3, "activation": "relu", "residual": false, "biases": [0.0, 0.0, 0.0], "weights": [0.1, 0.2]},
                {"in_dim": 3, "out_dim": 2, "activation": "linear", "residual": false, "biases": [0.0, 0.0], "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
            ]
        }"#;
        assert!(NeuralModel::from_json(truncated).is_err(), "truncated weights must fail from_json");

        // 3. Rejects mismatched chained layer dimensions and missing MoE frontend.
        let bad_chain = r#"{
            "family": "mlp", "input_dim": 2, "num_classes": 2,
            "norm_mean": [0.0, 0.0], "norm_std": [1.0, 1.0],
            "layers": [
                {"in_dim": 2, "out_dim": 3, "activation": "relu", "residual": false, "biases": [0.0, 0.0, 0.0], "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]},
                {"in_dim": 4, "out_dim": 2, "activation": "linear", "residual": false, "biases": [0.0, 0.0], "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}
            ]
        }"#;
        assert!(NeuralModel::from_json(bad_chain).is_err(), "mismatched layer chain must fail");

        let missing_moe = r#"{
            "family": "moe", "input_dim": 2, "num_classes": 2,
            "norm_mean": [0.0, 0.0], "norm_std": [1.0, 1.0],
            "layers": [
                {"in_dim": 2, "out_dim": 2, "activation": "linear", "residual": false, "biases": [0.0, 0.0], "weights": [0.1, 0.2, 0.3, 0.4]}
            ]
        }"#;
        assert!(NeuralModel::from_json(missing_moe).is_err(), "missing moe frontend must fail");

        // 4. Rejects extraneous moe frontend attached to an mlp family (prevents OOB dispatch panic).
        let extra_moe_on_mlp = r#"{
            "family": "mlp", "input_dim": 2, "num_classes": 2,
            "norm_mean": [0.0, 0.0], "norm_std": [1.0, 1.0],
            "moe": {
                "in_dim": 4, "out_dim": 1, "num_experts": 1, "activation": "relu",
                "gate_w": [0.1, 0.2, 0.3, 0.4], "gate_b": [0.0],
                "experts": [{"w": [0.1, 0.2, 0.3, 0.4], "b": [0.0]}]
            },
            "layers": [
                {"in_dim": 2, "out_dim": 2, "activation": "linear", "residual": false, "biases": [0.0, 0.0], "weights": [0.1, 0.2, 0.3, 0.4]}
            ]
        }"#;
        assert!(
            NeuralModel::from_json(extra_moe_on_mlp).is_err(),
            "mlp with extraneous moe frontend must fail from_json"
        );
    }
}
