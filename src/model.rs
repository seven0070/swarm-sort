//! Pure-Rust trainable neural AI model with dynamic architecture growth,
//! analytical backpropagation (Adam), IEEE-754 bit-sensitivity inspection,
//! pairwise layer grafting, and JSON export.

use crate::dataset::Sample;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Linear,
    Relu,
    Tanh,
    Gelu,
    Silu,
}

impl Activation {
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
                const K: f64 = 0.797_884_560_802_865_4; // sqrt(2 / pi)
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

/// Truncate an IEEE-754 f64 to keep only `keep_mantissa_bits` (0..=52) of mantissa
/// with round-to-nearest-even style half-bit rounding.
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

#[derive(Clone, Debug)]
pub struct Layer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major matrix of shape [out_dim, in_dim].
    pub weights: Vec<f64>,
    pub biases: Vec<f64>,
    pub activation: Activation,
    /// If true and in_dim == out_dim, computes `activation(Wx + b) + x`.
    pub residual: bool,
    // Adam optimizer moment buffers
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
        Self {
            in_dim,
            out_dim,
            weights,
            biases: vec![0.0; out_dim],
            activation,
            residual: residual && in_dim == out_dim,
            m_w: vec![0.0; n_w],
            v_w: vec![0.0; n_w],
            m_b: vec![0.0; out_dim],
            v_b: vec![0.0; out_dim],
        }
    }

    /// Near-zero residual layer (ReZero-style) so inserting depth preserves existing function.
    pub fn new_near_identity_residual(dim: usize, activation: Activation, rng: &mut Rng) -> Self {
        let n_w = dim * dim;
        let mut weights = Vec::with_capacity(n_w);
        for _ in 0..n_w {
            weights.push(rng.normal() * 0.03);
        }
        Self {
            in_dim: dim,
            out_dim: dim,
            weights,
            biases: vec![0.0; dim],
            activation,
            residual: true,
            m_w: vec![0.0; n_w],
            v_w: vec![0.0; n_w],
            m_b: vec![0.0; dim],
            v_b: vec![0.0; dim],
        }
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
    /// Validation loss increase when quantizing this layer's weights to 4 mantissa bits.
    pub q4_loss_delta: f64,
    /// Validation loss increase when quantizing this layer's weights to 8 mantissa bits.
    pub q8_loss_delta: f64,
    /// Top sensitive weights `(weight_index, |grad * weight|)` in this layer.
    pub top_sensitive_weights: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct NeuralModel {
    pub id: usize,
    pub generation: usize,
    pub layers: Vec<Layer>,
    pub hparams: HyperParams,
    pub adam_step: u64,
    pub lineage: Vec<String>,
}

impl NeuralModel {
    /// Creates a minimal 1-hidden-layer seed model so Swarm Sort grows and builds it up.
    pub fn new_seed(
        id: usize,
        input_dim: usize,
        hidden_width: usize,
        num_classes: usize,
        activation: Activation,
        hparams: HyperParams,
        rng: &mut Rng,
    ) -> Self {
        let hidden = Layer::new(input_dim, hidden_width, activation, false, rng);
        let head = Layer::new(hidden_width, num_classes, Activation::Linear, false, rng);
        let init_lr = hparams.lr;
        Self {
            id,
            generation: 0,
            layers: vec![hidden, head],
            hparams,
            adam_step: 0,
            lineage: vec![format!(
                "seed(h={},act={},lr={:.4})",
                hidden_width,
                activation.name(),
                init_lr
            )],
        }
    }

    pub fn num_hidden_layers(&self) -> usize {
        self.layers.len().saturating_sub(1)
    }

    pub fn param_count(&self) -> usize {
        self.layers.iter().map(Layer::param_count).sum()
    }

    pub fn architecture_summary(&self) -> String {
        let mut parts = Vec::with_capacity(self.layers.len() + 1);
        if let Some(first) = self.layers.first() {
            parts.push(first.in_dim.to_string());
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

    pub fn predict_logits(&self, input: &[f64]) -> Vec<f64> {
        let mut h = input.to_vec();
        for layer in &self.layers {
            let (_, out) = layer.forward(&h);
            h = out;
        }
        h
    }

    pub fn predict_probs(&self, input: &[f64]) -> Vec<f64> {
        softmax(&self.predict_logits(input))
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

            let pred = argmax(&probs);
            if pred == s.label {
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

    /// Evaluate validation loss when a single layer's parameters are quantized to
    /// `keep_mantissa_bits` IEEE-754 mantissa bits.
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
            let mut h = s.features.clone();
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

    /// Exact analytical backpropagation over the given samples (optionally weighted per sample).
    pub fn compute_gradients(
        &self,
        samples: &[Sample],
        sample_weights: Option<&[f64]>,
    ) -> (f64, Vec<LayerGrads>) {
        let num_layers = self.layers.len();
        let mut grads: Vec<LayerGrads> = self
            .layers
            .iter()
            .map(|l| LayerGrads {
                d_w: vec![0.0; l.weights.len()],
                d_b: vec![0.0; l.biases.len()],
            })
            .collect();

        if samples.is_empty() {
            return (0.0, grads);
        }

        let mut weight_sum = 0.0;
        let mut loss_sum = 0.0;

        for (s_idx, sample) in samples.iter().enumerate() {
            let sw = sample_weights.map_or(1.0, |w| w[s_idx]);
            weight_sum += sw;

            // Forward pass with cached inputs and pre-activations.
            let mut inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
            let mut current = sample.features.clone();
            for layer in &self.layers {
                inputs.push(current.clone());
                let (pre, out) = layer.forward(&current);
                pre_acts.push(pre);
                current = out;
            }

            let probs = softmax(&current);
            loss_sum += sw * (-probs[sample.label].max(1e-12).ln());

            // Output layer gradient dL/dz = p - one_hot(y)
            let mut grad_out = probs;
            grad_out[sample.label] -= 1.0;
            for g in &mut grad_out {
                *g *= sw;
            }

            // Backward pass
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

                if l_idx > 0 {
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

        (loss_sum * inv_w + l2_penalty, grads)
    }

    /// Runs `steps` full-batch Adam updates with gradient norm clipping.
    pub fn train_adam(
        &mut self,
        samples: &[Sample],
        steps: usize,
        sample_weights: Option<&[f64]>,
    ) -> f64 {
        let mut last_loss = 0.0;
        let eps = 1e-8;
        for _ in 0..steps {
            let (loss, mut grads) = self.compute_gradients(samples, sample_weights);
            last_loss = loss;
            self.adam_step += 1;

            // Global gradient norm clipping for stability.
            let mut sq_norm = 0.0;
            for lg in &grads {
                for &g in &lg.d_w {
                    sq_norm += g * g;
                }
                for &g in &lg.d_b {
                    sq_norm += g * g;
                }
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
            }

            let t = self.adam_step as i32;
            let b1 = self.hparams.beta1;
            let b2 = self.hparams.beta2;
            let bias_corr1 = 1.0 - b1.powi(t);
            let bias_corr2 = 1.0 - b2.powi(t);
            let lr = self.hparams.lr;

            for (layer, lg) in self.layers.iter_mut().zip(grads.iter()) {
                for i in 0..layer.weights.len() {
                    let g = lg.d_w[i];
                    layer.m_w[i] = b1 * layer.m_w[i] + (1.0 - b1) * g;
                    layer.v_w[i] = b2 * layer.v_w[i] + (1.0 - b2) * g * g;
                    let m_hat = layer.m_w[i] / bias_corr1;
                    let v_hat = layer.v_w[i] / bias_corr2;
                    layer.weights[i] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
                for i in 0..layer.biases.len() {
                    let g = lg.d_b[i];
                    layer.m_b[i] = b1 * layer.m_b[i] + (1.0 - b1) * g;
                    layer.v_b[i] = b2 * layer.v_b[i] + (1.0 - b2) * g * g;
                    let m_hat = layer.m_b[i] / bias_corr1;
                    let v_hat = layer.v_b[i] / bias_corr2;
                    layer.biases[i] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
        }
        last_loss
    }

    /// Deep per-layer & per-bit research scan ("researches every bit").
    pub fn inspect_layer_bits(
        &self,
        train_samples: &[Sample],
        val_samples: &[Sample],
    ) -> Vec<LayerDiagnostics> {
        let base_val = self.evaluate(val_samples);
        let (_, grads) = self.compute_gradients(train_samples, None);

        // Track per-layer neuron activation ranges on val set to detect dead neurons.
        let mut act_max_abs: Vec<Vec<f64>> = self
            .layers
            .iter()
            .map(|l| vec![0.0; l.out_dim])
            .collect();

        for s in val_samples {
            let mut h = s.features.clone();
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

            // Rank individual weights by first-order bit-flip sensitivity |g_i * w_i|.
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

    /// Grows hidden layer `layer_idx` by `add_units` neurons while preserving existing output.
    pub fn grow_hidden_layer(&mut self, layer_idx: usize, add_units: usize, rng: &mut Rng) -> bool {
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

        // Extend rows of layer_idx.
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

        // Extend columns of layer_idx + 1 with small near-zero weights so output is preserved.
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

    /// Inserts a near-identity residual hidden layer after hidden layer `after_layer`.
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

    /// Swaps a hidden layer's activation function.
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

    /// Pairwise knowledge grafting: blends a matching-shape layer from `donor` into `self`.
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

    /// Targeted bit-level coordinate refinement on the top sensitive weights of `layer_idx`:
    /// probes fine IEEE-754 mantissa-scale steps and keeps every improvement on training loss.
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
            // Probe multi-scale bit-level steps relative to weight magnitude.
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

            // Also test clean 12-bit mantissa snap (bit-denoising) if it does not hurt loss.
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

    /// Exports the trained model (architecture, hyperparameters, lineage, and exact weights)
    /// as clean standalone JSON with zero external dependencies.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"id\": {},\n", self.id));
        out.push_str(&format!("  \"generation\": {},\n", self.generation));
        out.push_str(&format!(
            "  \"architecture\": \"{}\",\n",
            self.architecture_summary()
        ));
        out.push_str(&format!("  \"param_count\": {},\n", self.param_count()));
        out.push_str(&format!(
            "  \"hparams\": {{ \"lr\": {:.6}, \"l2\": {:.6}, \"grad_clip\": {:.4} }},\n",
            self.hparams.lr, self.hparams.l2, self.hparams.grad_clip
        ));
        out.push_str("  \"lineage\": [\n");
        for (i, entry) in self.lineage.iter().enumerate() {
            let comma = if i + 1 < self.lineage.len() { "," } else { "" };
            let escaped = entry.replace('\\', "\\\\").replace('"', "\\\"");
            out.push_str(&format!("    \"{escaped}\"{comma}\n"));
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
            out.push_str("      \"biases\": [");
            for (bi, b) in layer.biases.iter().enumerate() {
                if bi > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("{b:.6}"));
            }
            out.push_str("],\n");
            out.push_str("      \"weights\": [");
            for (wi, w) in layer.weights.iter().enumerate() {
                if wi > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("{w:.6}"));
            }
            out.push_str("]\n");
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }
}

pub fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_val = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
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
                // Check weights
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
                        act,
                        l_idx,
                        w_idx,
                        num_grad,
                        ana_grad
                    );
                }
                // Check biases
                for b_idx in 0..model.layers[l_idx].biases.len() {
                    let orig = model.layers[l_idx].biases[b_idx];
                    model.layers[l_idx].biases[b_idx] = orig + eps;
                    let (loss_plus, _) = model.compute_gradients(batch, None);
                    model.layers[l_idx].biases[b_idx] = orig - eps;
                    let (loss_minus, _) = model.compute_gradients(batch, None);
                    model.layers[l_idx].biases[b_idx] = orig;

                    let num_grad = (loss_plus - loss_minus) / (2.0 * eps);
                    let ana_grad = grads[l_idx].d_b[b_idx];
                    assert!(
                        (num_grad - ana_grad).abs() < 1e-5,
                        "bias grad mismatch act={:?} layer={} idx={}: num={} ana={}",
                        act,
                        l_idx,
                        b_idx,
                        num_grad,
                        ana_grad
                    );
                }
            }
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
}
