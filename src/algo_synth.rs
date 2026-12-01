//! Symbolic Learning Algorithm Discovery & Evolution Engine (`v2.0.0`).
//!
//! Represents complete neural learning algorithms as evolvable symbolic programs combining:
//! - 6 analytical gradient update rules (`AdamNormalized`, `LionSignMomentum`, `NesterovAdaptive`,
//!   `TanhClippedAdam`, `RmsPropMomentum`, `SignTrustRatio`)
//! - 3 weight-decay modes (`DecoupledAdamW`, `CoupledL2`, `SpectralScaled`, weight-only mask)
//! - 5 learning-rate schedules (`Constant`, `CosineAnneal`, `WarmupCosine`, `CyclicCosine`, `PlateauDecay`)
//! - 3 batch curriculum strategies (`Uniform`, `HardExampleMining`, `SelfPacedEasyToHard`)
//! - Lookahead slow-weight synchronization, annealed SGLD exploration noise, label smoothing,
//!   and optional Elastic Weight Consolidation (EWC) quadratic regularization.

use std::f64::consts::PI;

use crate::dataset::Sample;
use crate::model::{extract_json_bracket_section, split_top_level_objects, NeuralModel};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, json_escape};
use crate::rng::Rng;

const MAX_LIBRARY_JSON_ITEMS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GradTransform {
    AdamNormalized,
    LionSignMomentum,
    NesterovAdaptive,
    TanhClippedAdam,
    RmsPropMomentum,
    SignTrustRatio,
}

impl GradTransform {
    pub fn name(self) -> &'static str {
        match self {
            Self::AdamNormalized => "adam_normalized",
            Self::LionSignMomentum => "lion_sign_momentum",
            Self::NesterovAdaptive => "nesterov_adaptive",
            Self::TanhClippedAdam => "tanh_clipped_adam",
            Self::RmsPropMomentum => "rmsprop_momentum",
            Self::SignTrustRatio => "sign_trust_ratio",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "adam_normalized" | "adam" => Ok(Self::AdamNormalized),
            "lion_sign_momentum" | "lion" => Ok(Self::LionSignMomentum),
            "nesterov_adaptive" | "nadam" | "nesterov" => Ok(Self::NesterovAdaptive),
            "tanh_clipped_adam" | "tanh_adam" => Ok(Self::TanhClippedAdam),
            "rmsprop_momentum" | "rmsprop" => Ok(Self::RmsPropMomentum),
            "sign_trust_ratio" | "lamb" | "trust_sign" => Ok(Self::SignTrustRatio),
            other => Err(format!("unknown grad_transform '{other}'")),
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::AdamNormalized,
            Self::LionSignMomentum,
            Self::NesterovAdaptive,
            Self::TanhClippedAdam,
            Self::RmsPropMomentum,
            Self::SignTrustRatio,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightDecayMode {
    DecoupledAdamW,
    CoupledL2,
    SpectralScaled,
}

impl WeightDecayMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::DecoupledAdamW => "decoupled_adamw",
            Self::CoupledL2 => "coupled_l2",
            Self::SpectralScaled => "spectral_scaled",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "decoupled_adamw" | "adamw" | "decoupled" => Ok(Self::DecoupledAdamW),
            "coupled_l2" | "l2" => Ok(Self::CoupledL2),
            "spectral_scaled" | "spectral" => Ok(Self::SpectralScaled),
            other => Err(format!("unknown weight_decay_mode '{other}'")),
        }
    }

    pub fn all() -> &'static [Self] {
        &[Self::DecoupledAdamW, Self::CoupledL2, Self::SpectralScaled]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LrSchedule {
    Constant,
    CosineAnneal,
    WarmupCosine,
    CyclicCosine,
    PlateauDecay,
}

impl LrSchedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::CosineAnneal => "cosine_anneal",
            Self::WarmupCosine => "warmup_cosine",
            Self::CyclicCosine => "cyclic_cosine",
            Self::PlateauDecay => "plateau_decay",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "constant" | "const" => Ok(Self::Constant),
            "cosine_anneal" | "cosine" => Ok(Self::CosineAnneal),
            "warmup_cosine" | "warmup" => Ok(Self::WarmupCosine),
            "cyclic_cosine" | "cyclic" => Ok(Self::CyclicCosine),
            "plateau_decay" | "plateau" => Ok(Self::PlateauDecay),
            other => Err(format!("unknown lr_schedule '{other}'")),
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::Constant,
            Self::CosineAnneal,
            Self::WarmupCosine,
            Self::CyclicCosine,
            Self::PlateauDecay,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BatchCurriculum {
    Uniform,
    HardExampleMining,
    SelfPacedEasyToHard,
}

impl BatchCurriculum {
    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::HardExampleMining => "hard_example_mining",
            Self::SelfPacedEasyToHard => "self_paced_easy_to_hard",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "uniform" => Ok(Self::Uniform),
            "hard_example_mining" | "hem" | "hard" => Ok(Self::HardExampleMining),
            "self_paced_easy_to_hard" | "self_paced" | "curriculum" => {
                Ok(Self::SelfPacedEasyToHard)
            }
            other => Err(format!("unknown batch_curriculum '{other}'")),
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::Uniform,
            Self::HardExampleMining,
            Self::SelfPacedEasyToHard,
        ]
    }
}

/// Complete symbolic description and empirical telemetry of an evolvable learning algorithm.
#[derive(Clone, Debug)]
pub struct LearningAlgorithmProgram {
    pub id: usize,
    pub name: String,
    pub generation_discovered: usize,
    pub parent_id: Option<usize>,
    pub grad_transform: GradTransform,
    pub decay_mode: WeightDecayMode,
    pub lr_schedule: LrSchedule,
    pub curriculum: BatchCurriculum,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub weight_decay: f64,
    pub grad_clip: f64,
    pub lookahead_alpha: f64,
    pub lookahead_k: usize,
    pub sgld_noise: f64,
    pub label_smoothing: f64,
    pub trials: usize,
    pub wins_vs_adam: usize,
    pub cumulative_val_gain: f64,
    pub mean_eval_ms: f64,
}

impl LearningAlgorithmProgram {
    pub fn baseline_adam() -> Self {
        Self {
            id: 0,
            name: "baseline_adam".to_string(),
            generation_discovered: 0,
            parent_id: None,
            grad_transform: GradTransform::AdamNormalized,
            decay_mode: WeightDecayMode::CoupledL2,
            lr_schedule: LrSchedule::Constant,
            curriculum: BatchCurriculum::Uniform,
            lr: 0.025,
            beta1: 0.9,
            beta2: 0.999,
            weight_decay: 1e-4,
            grad_clip: 5.0,
            lookahead_alpha: 0.0,
            lookahead_k: 0,
            sgld_noise: 0.0,
            label_smoothing: 0.0,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
            mean_eval_ms: 0.0,
        }
    }

    pub fn baseline_adamw_cosine() -> Self {
        Self {
            id: 1,
            name: "baseline_adamw_cosine".to_string(),
            generation_discovered: 0,
            parent_id: Some(0),
            grad_transform: GradTransform::AdamNormalized,
            decay_mode: WeightDecayMode::DecoupledAdamW,
            lr_schedule: LrSchedule::WarmupCosine,
            curriculum: BatchCurriculum::HardExampleMining,
            lr: 0.032,
            beta1: 0.9,
            beta2: 0.995,
            weight_decay: 1e-3,
            grad_clip: 4.0,
            lookahead_alpha: 0.5,
            lookahead_k: 5,
            sgld_noise: 0.0,
            label_smoothing: 0.03,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
            mean_eval_ms: 0.0,
        }
    }

    pub fn baseline_lion_lookahead() -> Self {
        Self {
            id: 2,
            name: "baseline_lion_lookahead".to_string(),
            generation_discovered: 0,
            parent_id: Some(0),
            grad_transform: GradTransform::LionSignMomentum,
            decay_mode: WeightDecayMode::DecoupledAdamW,
            lr_schedule: LrSchedule::CosineAnneal,
            curriculum: BatchCurriculum::SelfPacedEasyToHard,
            lr: 0.024,
            beta1: 0.9,
            beta2: 0.98,
            weight_decay: 2e-3,
            grad_clip: 3.0,
            lookahead_alpha: 0.5,
            lookahead_k: 5,
            sgld_noise: 0.0005,
            label_smoothing: 0.02,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
            mean_eval_ms: 0.0,
        }
    }

    /// Clamps every hyperparameter into safe, strictly finite Tier-0 operational bounds.
    pub fn clamp_bounds(&mut self) {
        self.lr = finite_clamp(self.lr, 1e-4, 0.15, 0.025);
        self.beta1 = finite_clamp(self.beta1, 0.50, 0.98, 0.90);
        self.beta2 = finite_clamp(self.beta2, 0.85, 0.9999, 0.999);
        self.weight_decay = finite_clamp(self.weight_decay, 0.0, 0.05, 1e-4);
        self.grad_clip = finite_clamp(self.grad_clip, 0.5, 20.0, 5.0);
        self.lookahead_alpha = finite_clamp(self.lookahead_alpha, 0.0, 1.0, 0.0);
        self.lookahead_k = self.lookahead_k.min(20);
        if self.lookahead_k < 2 || self.lookahead_alpha <= 1e-6 {
            self.lookahead_k = 0;
            self.lookahead_alpha = 0.0;
        }
        self.sgld_noise = finite_clamp(self.sgld_noise, 0.0, 0.02, 0.0);
        self.label_smoothing = finite_clamp(self.label_smoothing, 0.0, 0.20, 0.0);
        if !self.cumulative_val_gain.is_finite() {
            self.cumulative_val_gain = 0.0;
        }
        self.mean_eval_ms = finite_clamp(self.mean_eval_ms, 0.0, 1e8, 0.0);
        if self.wins_vs_adam > self.trials {
            self.wins_vs_adam = self.trials;
        }
    }

    /// Returns a compact, human-readable symbolic formula specification.
    pub fn formula_spec(&self) -> String {
        format!(
            "{}+{}+{}+{}(lr={:.4},b1={:.3},b2={:.4},wd={:.4},clip={:.2},la={:.2}/{},sgld={:.4},ls={:.3})",
            self.grad_transform.name(),
            self.decay_mode.name(),
            self.lr_schedule.name(),
            self.curriculum.name(),
            self.lr,
            self.beta1,
            self.beta2,
            self.weight_decay,
            self.grad_clip,
            self.lookahead_alpha,
            self.lookahead_k,
            self.sgld_noise,
            self.label_smoothing,
        )
    }

    /// Empirical UCB1 exploration-exploitation score combining win rate, mean validation gain,
    /// exploration bonus, and mild runtime efficiency regularization.
    pub fn ucb1_score(&self, total_trials: usize) -> f64 {
        if self.trials == 0 {
            return 3.0;
        }
        let n = self.trials as f64;
        let win_rate = self.wins_vs_adam as f64 / n;
        let mean_gain = (self.cumulative_val_gain / n).clamp(-1.0, 1.0);
        let explore = 1.15 * (((total_trials.max(1) as f64).ln().max(0.0)) / n).sqrt();
        let time_pen = 0.02 * (self.mean_eval_ms / 100.0).clamp(0.0, 2.0);
        0.55 * win_rate + 0.45 * (mean_gain * 5.0).clamp(-1.0, 1.5) + explore - time_pen
    }

    fn empirical_roi(&self) -> f64 {
        if self.trials == 0 {
            return 0.0;
        }
        let n = self.trials as f64;
        let win_rate = self.wins_vs_adam as f64 / n;
        let mean_gain = (self.cumulative_val_gain / n).clamp(-1.0, 1.0);
        let time_pen = 0.02 * (self.mean_eval_ms / 100.0).clamp(0.0, 2.0);
        0.55 * win_rate + 0.45 * (mean_gain * 5.0).clamp(-1.0, 1.5) - time_pen
    }

    pub fn to_json(&self) -> String {
        let parent_str = match self.parent_id {
            Some(pid) => pid.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation_discovered\":{},\"parent_id\":{},\"grad_transform\":\"{}\",\"decay_mode\":\"{}\",\"lr_schedule\":\"{}\",\"curriculum\":\"{}\",\"lr\":{:.8},\"beta1\":{:.8},\"beta2\":{:.8},\"weight_decay\":{:.8},\"grad_clip\":{:.6},\"lookahead_alpha\":{:.6},\"lookahead_k\":{},\"sgld_noise\":{:.8},\"label_smoothing\":{:.6},\"trials\":{},\"wins_vs_adam\":{},\"cumulative_val_gain\":{:.8},\"mean_eval_ms\":{:.6}}}",
            self.id,
            json_escape(&self.name),
            self.generation_discovered,
            parent_str,
            self.grad_transform.name(),
            self.decay_mode.name(),
            self.lr_schedule.name(),
            self.curriculum.name(),
            self.lr,
            self.beta1,
            self.beta2,
            self.weight_decay,
            self.grad_clip,
            self.lookahead_alpha,
            self.lookahead_k,
            self.sgld_noise,
            self.label_smoothing,
            self.trials,
            self.wins_vs_adam,
            self.cumulative_val_gain,
            self.mean_eval_ms,
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_usize_bounded(raw, "id", 1_000_000_000)?;
        let name = extract_json_string_for_key(raw, "name")
            .ok_or_else(|| "missing algorithm 'name'".to_string())?;
        let generation_discovered =
            extract_json_usize_bounded(raw, "generation_discovered", 10_000_000)?;
        let parent_id = extract_json_optional_usize_bounded(raw, "parent_id", 1_000_000_000)?;

        let grad_transform = GradTransform::from_str(
            &extract_json_string_for_key(raw, "grad_transform")
                .ok_or_else(|| "missing 'grad_transform'".to_string())?,
        )?;
        let decay_mode = WeightDecayMode::from_str(
            &extract_json_string_for_key(raw, "decay_mode")
                .ok_or_else(|| "missing 'decay_mode'".to_string())?,
        )?;
        let lr_schedule = LrSchedule::from_str(
            &extract_json_string_for_key(raw, "lr_schedule")
                .ok_or_else(|| "missing 'lr_schedule'".to_string())?,
        )?;
        let curriculum = BatchCurriculum::from_str(
            &extract_json_string_for_key(raw, "curriculum")
                .ok_or_else(|| "missing 'curriculum'".to_string())?,
        )?;

        let lr = extract_finite_f64(raw, "lr")?;
        let beta1 = extract_finite_f64(raw, "beta1")?;
        let beta2 = extract_finite_f64(raw, "beta2")?;
        let weight_decay = extract_finite_f64(raw, "weight_decay")?;
        let grad_clip = extract_finite_f64(raw, "grad_clip")?;
        let lookahead_alpha = extract_finite_f64(raw, "lookahead_alpha")?;
        let lookahead_k = extract_json_usize_bounded(raw, "lookahead_k", 100)?;
        let sgld_noise = extract_finite_f64(raw, "sgld_noise")?;
        let label_smoothing = extract_finite_f64(raw, "label_smoothing")?;
        let trials = extract_json_usize_bounded(raw, "trials", 100_000_000)?;
        let wins_vs_adam = extract_json_usize_bounded(raw, "wins_vs_adam", 100_000_000)?;
        let cumulative_val_gain = extract_finite_f64(raw, "cumulative_val_gain")?;
        let mean_eval_ms = extract_finite_f64(raw, "mean_eval_ms")?;

        let mut prog = Self {
            id,
            name,
            generation_discovered,
            parent_id,
            grad_transform,
            decay_mode,
            lr_schedule,
            curriculum,
            lr,
            beta1,
            beta2,
            weight_decay,
            grad_clip,
            lookahead_alpha,
            lookahead_k,
            sgld_noise,
            label_smoothing,
            trials,
            wins_vs_adam,
            cumulative_val_gain,
            mean_eval_ms,
        };
        prog.clamp_bounds();
        Ok(prog)
    }
}

/// Real in-process symbolic optimizer VM executing any [`LearningAlgorithmProgram`] directly
/// on `model` with guaranteed finite rollback protection, weight-only decay masking,
/// curriculum weighting, Lookahead synchronization, SGLD noise, and optional EWC penalties.
pub fn train_model_with_algorithm(
    model: &mut NeuralModel,
    samples: &[Sample],
    steps: usize,
    algo: &LearningAlgorithmProgram,
    ewc: Option<&[(&[f64], &[f64], f64)]>,
    seed: u64,
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let initial_theta = model.flatten_params();
    let n_params = initial_theta.len();
    if n_params == 0 || steps == 0 {
        return model.evaluate(samples).loss;
    }
    if !initial_theta.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }

    let mut prog = algo.clone();
    prog.clamp_bounds();

    let mut best_theta = initial_theta.clone();
    let init_loss = model.evaluate(samples).loss;
    let mut best_loss = if init_loss.is_finite() {
        init_loss
    } else {
        f64::INFINITY
    };

    let mut theta = initial_theta;
    let mut slow_theta = theta.clone();
    let mut m = vec![0.0; n_params];
    let mut v = vec![0.0; n_params];
    let mut delta = vec![0.0; n_params];
    let mut rng = Rng::new(seed ^ 0xA160_5174_9901);

    let mut plateau_best = best_loss;
    let mut plateau_stale = 0usize;
    let mut plateau_mult = 1.0f64;
    let mut sample_weights: Option<Vec<f64>> = None;

    for step_idx in 0..steps {
        let progress = (step_idx as f64) / (steps.max(1) as f64);

        // Refresh curriculum sample weights periodically when non-uniform.
        if prog.curriculum != BatchCurriculum::Uniform && (step_idx == 0 || step_idx % 4 == 0) {
            let eval = model.evaluate(samples);
            sample_weights = Some(compute_curriculum_weights(
                &eval.per_sample_loss,
                prog.curriculum,
                progress,
            ));
        }

        let eff_lr = compute_scheduled_lr(prog.lr, prog.lr_schedule, progress, plateau_mult);

        let (data_loss, mut flat_grads, is_weight) = model.compute_flat_loss_and_grads_smoothed(
            samples,
            sample_weights.as_deref(),
            prog.label_smoothing,
        );
        if !data_loss.is_finite() || !flat_grads.iter().all(|g| g.is_finite()) {
            let _ = model.load_flat_params(&best_theta);
            return if best_loss.is_finite() { best_loss } else { init_loss };
        }

        // Optional EWC quadratic gradient regularization.
        let mut ewc_loss = 0.0;
        if let Some(anchors) = ewc {
            for &(anchor, fisher, lambda) in anchors {
                if anchor.len() == n_params
                    && fisher.len() == n_params
                    && lambda.is_finite()
                    && lambda > 0.0
                {
                    for i in 0..n_params {
                        let f_i = if fisher[i].is_finite() && fisher[i] > 0.0 {
                            fisher[i]
                        } else {
                            0.0
                        };
                        let diff = theta[i] - anchor[i];
                        flat_grads[i] += lambda * f_i * diff;
                        ewc_loss += 0.5 * lambda * f_i * diff * diff;
                    }
                }
            }
        }

        let tracked_loss = data_loss + ewc_loss;
        if tracked_loss.is_finite() && tracked_loss + 1e-4 < plateau_best {
            plateau_best = tracked_loss;
            plateau_stale = 0;
        } else {
            plateau_stale = plateau_stale.saturating_add(1);
            if plateau_stale >= 4 {
                plateau_mult = (plateau_mult * 0.65).max(0.10);
                plateau_stale = 0;
            }
        }

        if data_loss < best_loss && theta.iter().all(|x| x.is_finite()) {
            best_loss = data_loss;
            best_theta.copy_from_slice(&theta);
        }

        // Coupled L2 adds decay directly into weight gradients (never biases).
        if prog.decay_mode == WeightDecayMode::CoupledL2 && prog.weight_decay > 0.0 {
            for i in 0..n_params {
                if is_weight[i] {
                    flat_grads[i] += prog.weight_decay * theta[i];
                }
            }
        }

        // Global L2 gradient norm clipping.
        let grad_sq_sum: f64 = flat_grads.iter().map(|g| g * g).sum();
        let grad_norm = grad_sq_sum.sqrt();
        if grad_norm.is_finite() && grad_norm > prog.grad_clip {
            let scale = prog.grad_clip / grad_norm;
            for g in &mut flat_grads {
                *g *= scale;
            }
        }

        let t = (step_idx + 1) as f64;
        let b1 = prog.beta1;
        let b2 = prog.beta2;
        let bc1 = (1.0 - b1.powf(t)).max(1e-8);
        let bc2 = (1.0 - b2.powf(t)).max(1e-8);
        let eps = 1e-8;

        match prog.grad_transform {
            GradTransform::AdamNormalized => {
                for i in 0..n_params {
                    let g = flat_grads[i];
                    m[i] = b1 * m[i] + (1.0 - b1) * g;
                    v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                    let m_hat = m[i] / bc1;
                    let v_hat = v[i] / bc2;
                    delta[i] = m_hat / (v_hat.sqrt() + eps);
                }
            }
            GradTransform::LionSignMomentum => {
                // Lion uses sign(b1*m + (1-b1)*g) then updates momentum with b2.
                // Scale by 0.25 so Lion shares the same lr search range cleanly with Adam.
                for i in 0..n_params {
                    let g = flat_grads[i];
                    let c = b1 * m[i] + (1.0 - b1) * g;
                    delta[i] = if c > 0.0 {
                        0.25
                    } else if c < 0.0 {
                        -0.25
                    } else {
                        0.0
                    };
                    m[i] = b2 * m[i] + (1.0 - b2) * g;
                }
            }
            GradTransform::NesterovAdaptive => {
                for i in 0..n_params {
                    let g = flat_grads[i];
                    m[i] = b1 * m[i] + (1.0 - b1) * g;
                    v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                    let m_hat = m[i] / bc1;
                    let m_nesterov = b1 * m_hat + ((1.0 - b1) * g) / bc1;
                    let v_hat = v[i] / bc2;
                    delta[i] = m_nesterov / (v_hat.sqrt() + eps);
                }
            }
            GradTransform::TanhClippedAdam => {
                for i in 0..n_params {
                    let g = flat_grads[i];
                    m[i] = b1 * m[i] + (1.0 - b1) * g;
                    v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                    let raw = (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                    delta[i] = 2.0 * (raw * 0.5).tanh();
                }
            }
            GradTransform::RmsPropMomentum => {
                for i in 0..n_params {
                    let g = flat_grads[i];
                    v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                    let rms_g = g / ((v[i] / bc2).sqrt() + eps);
                    m[i] = b1 * m[i] + (1.0 - b1) * rms_g;
                    delta[i] = m[i] / bc1;
                }
            }
            GradTransform::SignTrustRatio => {
                let mut w_sq = 0.0;
                let mut u_sq = 0.0;
                for i in 0..n_params {
                    let g = flat_grads[i];
                    m[i] = b1 * m[i] + (1.0 - b1) * g;
                    v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                    let m_hat = m[i] / bc1;
                    let v_hat = v[i] / bc2;
                    let adam_u = m_hat / (v_hat.sqrt() + eps);
                    let sign_u = if m_hat > 0.0 {
                        0.35
                    } else if m_hat < 0.0 {
                        -0.35
                    } else {
                        0.0
                    };
                    delta[i] = 0.65 * adam_u + 0.35 * sign_u;
                    if is_weight[i] {
                        w_sq += theta[i] * theta[i];
                        u_sq += delta[i] * delta[i];
                    }
                }
                let trust = (w_sq.sqrt().max(0.25) / u_sq.sqrt().max(1e-6)).clamp(0.15, 2.5);
                for d in &mut delta {
                    *d *= trust;
                }
            }
        }

        // Decoupled / Spectral weight decay strictly on weights (never biases).
        if prog.weight_decay > 0.0 {
            match prog.decay_mode {
                WeightDecayMode::DecoupledAdamW => {
                    let keep = (1.0 - eff_lr * prog.weight_decay).clamp(0.5, 1.0);
                    for i in 0..n_params {
                        if is_weight[i] {
                            theta[i] *= keep;
                        }
                    }
                }
                WeightDecayMode::SpectralScaled => {
                    let mut w_sq = 0.0;
                    let mut w_cnt = 0usize;
                    for i in 0..n_params {
                        if is_weight[i] {
                            w_sq += theta[i] * theta[i];
                            w_cnt += 1;
                        }
                    }
                    let rms = if w_cnt > 0 {
                        (w_sq / w_cnt as f64).sqrt().clamp(0.25, 4.0)
                    } else {
                        1.0
                    };
                    let keep = (1.0 - eff_lr * prog.weight_decay * rms).clamp(0.5, 1.0);
                    for i in 0..n_params {
                        if is_weight[i] {
                            theta[i] *= keep;
                        }
                    }
                }
                WeightDecayMode::CoupledL2 => {}
            }
        }

        // Apply parameter update + optional annealed SGLD exploration noise.
        let sgld_sigma = if prog.sgld_noise > 0.0 {
            let anneal = (1.0 - 0.75 * progress).max(0.1);
            prog.sgld_noise * (eff_lr / prog.lr.max(1e-6)).sqrt() * anneal
        } else {
            0.0
        };

        let mut all_finite = true;
        for i in 0..n_params {
            let mut next_val = theta[i] - eff_lr * delta[i];
            if sgld_sigma > 0.0 && is_weight[i] {
                next_val += rng.normal() * sgld_sigma;
            }
            if !next_val.is_finite() || next_val.abs() > 1e4 {
                all_finite = false;
                break;
            }
            theta[i] = next_val;
        }

        if !all_finite {
            let _ = model.load_flat_params(&best_theta);
            return if best_loss.is_finite() { best_loss } else { init_loss };
        }

        // Lookahead slow-weight synchronization every lookahead_k steps.
        if prog.lookahead_k >= 2
            && prog.lookahead_alpha > 0.0
            && ((step_idx + 1) % prog.lookahead_k == 0 || step_idx + 1 == steps)
        {
            for i in 0..n_params {
                slow_theta[i] += prog.lookahead_alpha * (theta[i] - slow_theta[i]);
                theta[i] = slow_theta[i];
            }
        }

        if model.load_flat_params(&theta).is_err() {
            let _ = model.load_flat_params(&best_theta);
            return if best_loss.is_finite() { best_loss } else { init_loss };
        }
        model.adam_step = model.adam_step.saturating_add(1);
    }

    let final_loss = model.evaluate(samples).loss;
    if final_loss.is_finite() && final_loss <= best_loss {
        final_loss
    } else {
        let _ = model.load_flat_params(&best_theta);
        if best_loss.is_finite() {
            best_loss
        } else {
            model.evaluate(samples).loss
        }
    }
}

fn compute_scheduled_lr(base_lr: f64, schedule: LrSchedule, progress: f64, plateau_mult: f64) -> f64 {
    let p = progress.clamp(0.0, 1.0);
    let mult = match schedule {
        LrSchedule::Constant => 1.0,
        LrSchedule::CosineAnneal => 0.1 + 0.9 * 0.5 * (1.0 + (PI * p).cos()),
        LrSchedule::WarmupCosine => {
            if p < 0.15 {
                0.2 + 0.8 * (p / 0.15)
            } else {
                let q = (p - 0.15) / 0.85;
                0.1 + 0.9 * 0.5 * (1.0 + (PI * q).cos())
            }
        }
        LrSchedule::CyclicCosine => {
            let phase = (p * 2.0).fract();
            0.15 + 0.85 * 0.5 * (1.0 + (PI * phase).cos())
        }
        LrSchedule::PlateauDecay => plateau_mult.clamp(0.1, 1.0),
    };
    (base_lr * mult).max(1e-5)
}

fn compute_curriculum_weights(
    per_sample_loss: &[f64],
    curriculum: BatchCurriculum,
    progress: f64,
) -> Vec<f64> {
    if per_sample_loss.is_empty() {
        return Vec::new();
    }
    let mean_loss = (per_sample_loss
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .sum::<f64>()
        / per_sample_loss.len() as f64)
        .max(1e-6);

    match curriculum {
        BatchCurriculum::Uniform => vec![1.0; per_sample_loss.len()],
        BatchCurriculum::HardExampleMining => per_sample_loss
            .iter()
            .map(|&l| {
                let ratio = if l.is_finite() {
                    (l / mean_loss).clamp(0.1, 3.0)
                } else {
                    1.0
                };
                0.5 + 1.25 * ratio
            })
            .collect(),
        BatchCurriculum::SelfPacedEasyToHard => {
            let p = progress.clamp(0.0, 1.0);
            per_sample_loss
                .iter()
                .map(|&l| {
                    let ratio = if l.is_finite() {
                        (l / mean_loss).clamp(0.05, 4.0)
                    } else {
                        1.0
                    };
                    if p < 0.5 {
                        let easy_strength = 1.2 * (1.0 - 2.0 * p);
                        (-easy_strength * ratio).exp().clamp(0.15, 2.0)
                    } else {
                        let hard_strength = (p - 0.5) * 2.0;
                        0.6 + 1.1 * hard_strength * ratio.min(3.0)
                    }
                })
                .collect()
        }
    }
}

/// Persistent evolutionary library of discovered learning algorithms with UCB1 selection,
/// symbolic mutation/crossover invention, empirical admission, and elite-protected pruning.
#[derive(Clone, Debug)]
pub struct AlgorithmLibrary {
    pub algorithms: Vec<LearningAlgorithmProgram>,
    pub max_capacity: usize,
    pub next_id: usize,
    pub total_discovered: usize,
    pub total_pruned: usize,
}

impl AlgorithmLibrary {
    pub fn new_seeded() -> Self {
        Self {
            algorithms: vec![
                LearningAlgorithmProgram::baseline_adam(),
                LearningAlgorithmProgram::baseline_adamw_cosine(),
                LearningAlgorithmProgram::baseline_lion_lookahead(),
            ],
            max_capacity: 16,
            next_id: 3,
            total_discovered: 0,
            total_pruned: 0,
        }
    }

    pub fn get_by_id(&self, id: usize) -> Option<&LearningAlgorithmProgram> {
        self.algorithms.iter().find(|a| a.id == id)
    }

    pub fn total_trials(&self) -> usize {
        self.algorithms
            .iter()
            .fold(0usize, |acc, a| acc.saturating_add(a.trials))
    }

    pub fn select_ucb1(&self, rng: &mut Rng) -> LearningAlgorithmProgram {
        if self.algorithms.is_empty() {
            return LearningAlgorithmProgram::baseline_adam();
        }
        let tot = self.total_trials();
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (i, a) in self.algorithms.iter().enumerate() {
            let score = a.ucb1_score(tot) + rng.uniform(0.0, 1e-4);
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        self.algorithms[best_idx].clone()
    }

    /// Bayesian-shrunk empirical confidence score for deployment exploitation (prevents lucky
    /// `trials == 1` outliers from overriding battle-tested multi-trial algorithms).
    fn deployment_confidence(a: &LearningAlgorithmProgram) -> f64 {
        let denom = (a.trials as f64) + 4.0;
        let shrunk_gain = a.cumulative_val_gain / denom;
        let shrunk_win = (a.wins_vs_adam as f64) / denom;
        let s = shrunk_gain * 3.0 + shrunk_win * 0.65;
        if s.is_finite() { s } else { -1.0 }
    }

    pub fn best_algorithm(&self) -> LearningAlgorithmProgram {
        self.top_proven_algorithms(1)
            .into_iter()
            .next()
            .unwrap_or_else(LearningAlgorithmProgram::baseline_adam)
    }

    /// Returns up to `k` highest-confidence proven algorithms for deployment (strictly preferring
    /// multi-trial algorithms over unvalidated single-trial flukes).
    pub fn top_proven_algorithms(&self, k: usize) -> Vec<LearningAlgorithmProgram> {
        if self.algorithms.is_empty() || k == 0 {
            return Vec::new();
        }
        let multi: Vec<&LearningAlgorithmProgram> =
            self.algorithms.iter().filter(|a| a.trials >= 2).collect();
        let mut pool: Vec<&LearningAlgorithmProgram> = if !multi.is_empty() {
            multi
        } else {
            let tried: Vec<&LearningAlgorithmProgram> =
                self.algorithms.iter().filter(|a| a.trials > 0).collect();
            if !tried.is_empty() {
                tried
            } else {
                self.algorithms.iter().collect()
            }
        };
        pool.sort_by(|a, b| {
            Self::deployment_confidence(b)
                .partial_cmp(&Self::deployment_confidence(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        pool.into_iter().take(k).cloned().collect()
    }

    /// Invents a novel symbolic learning algorithm via UCB1 parent selection, optional 2-parent
    /// crossover, discrete symbolic mutation, and log-scale continuous hyperparameter mutation.
    pub fn invent_mutated_algorithm(
        &mut self,
        generation: usize,
        rng: &mut Rng,
    ) -> LearningAlgorithmProgram {
        let p1 = self.select_ucb1(rng);
        let p2 = if self.algorithms.len() >= 2 && rng.next_f64() < 0.55 {
            let mut others: Vec<&LearningAlgorithmProgram> = self
                .algorithms
                .iter()
                .filter(|a| a.id != p1.id)
                .collect();
            let tot = self.total_trials();
            others.sort_by(|a, b| {
                b.ucb1_score(tot)
                    .partial_cmp(&a.ucb1_score(tot))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let pick = rng.usize_range(others.len().min(3));
            Some(others[pick].clone())
        } else {
            None
        };

        let mut child = p1.clone();
        if let Some(ref other) = p2 {
            if rng.next_f64() < 0.5 {
                child.grad_transform = other.grad_transform;
            }
            if rng.next_f64() < 0.5 {
                child.decay_mode = other.decay_mode;
            }
            if rng.next_f64() < 0.5 {
                child.lr_schedule = other.lr_schedule;
            }
            if rng.next_f64() < 0.5 {
                child.curriculum = other.curriculum;
            }
            if rng.next_f64() < 0.5 {
                child.lr = (child.lr * other.lr).sqrt();
            }
            if rng.next_f64() < 0.5 {
                child.weight_decay = 0.5 * (child.weight_decay + other.weight_decay);
            }
            if rng.next_f64() < 0.5 {
                child.lookahead_alpha = other.lookahead_alpha;
                child.lookahead_k = other.lookahead_k;
            }
        }

        // Apply 1..=3 symbolic & continuous mutations.
        let n_muts = 1 + rng.usize_range(3);
        for _ in 0..n_muts {
            match rng.usize_range(10) {
                0 => {
                    let all = GradTransform::all();
                    child.grad_transform = all[rng.usize_range(all.len())];
                }
                1 => {
                    let all = WeightDecayMode::all();
                    child.decay_mode = all[rng.usize_range(all.len())];
                }
                2 => {
                    let all = LrSchedule::all();
                    child.lr_schedule = all[rng.usize_range(all.len())];
                }
                3 => {
                    let all = BatchCurriculum::all();
                    child.curriculum = all[rng.usize_range(all.len())];
                }
                4 => {
                    child.lr *= (rng.uniform(-0.45, 0.45)).exp();
                }
                5 => {
                    child.beta1 += rng.uniform(-0.08, 0.06);
                    child.beta2 += rng.uniform(-0.02, 0.01);
                }
                6 => {
                    let base = child.weight_decay.max(1e-5);
                    child.weight_decay = if rng.next_f64() < 0.15 {
                        0.0
                    } else {
                        base * (rng.uniform(-1.0, 1.0)).exp()
                    };
                }
                7 => {
                    child.grad_clip *= (rng.uniform(-0.4, 0.4)).exp();
                }
                8 => {
                    if rng.next_f64() < 0.35 {
                        child.lookahead_k = 0;
                        child.lookahead_alpha = 0.0;
                    } else {
                        child.lookahead_k = 3 + rng.usize_range(6); // 3..=8
                        child.lookahead_alpha = rng.uniform(0.35, 0.75);
                    }
                }
                _ => {
                    child.sgld_noise = if rng.next_f64() < 0.55 {
                        0.0
                    } else {
                        rng.uniform(0.0002, 0.004)
                    };
                    child.label_smoothing = if rng.next_f64() < 0.45 {
                        0.0
                    } else {
                        rng.uniform(0.01, 0.10)
                    };
                }
            }
        }

        let new_id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        child.id = new_id;
        child.generation_discovered = generation;
        child.parent_id = Some(p1.id);
        child.trials = 0;
        child.wins_vs_adam = 0;
        child.cumulative_val_gain = 0.0;
        child.mean_eval_ms = 0.0;
        child.name = format!(
            "synth_g{}_{}_{}",
            generation,
            child.grad_transform.name(),
            new_id
        );
        child.clamp_bounds();
        child
    }

    /// Records empirical outcome for `cand`, admits genuinely winning or Pareto-fast novel
    /// algorithms, and prunes lowest-ROI non-baseline algorithms when exceeding `max_capacity`.
    pub fn admit_or_record(
        &mut self,
        mut cand: LearningAlgorithmProgram,
        beat_adam: bool,
        val_gain: f64,
        eval_ms: f64,
    ) -> bool {
        let gain = if val_gain.is_finite() { val_gain } else { 0.0 };
        let ms = if eval_ms.is_finite() && eval_ms >= 0.0 {
            eval_ms
        } else {
            0.0
        };

        if self.algorithms.iter().any(|a| a.id == cand.id) {
            self.record_trial(cand.id, beat_adam, gain, ms);
            return beat_adam;
        }

        cand.clamp_bounds();
        cand.trials = 1;
        cand.wins_vs_adam = usize::from(beat_adam);
        cand.cumulative_val_gain = gain;
        cand.mean_eval_ms = ms;

        // Avoid admitting exact duplicate symbolic formulas.
        let cand_spec = cand.formula_spec();
        if let Some(existing) = self
            .algorithms
            .iter_mut()
            .find(|a| a.formula_spec() == cand_spec)
        {
            let existing_id = existing.id;
            self.record_trial(existing_id, beat_adam, gain, ms);
            return false;
        }

        let median_ms = self.median_eval_ms();
        let pareto_fast = median_ms > 0.0 && ms < median_ms * 0.90 && gain >= -0.005;
        let has_room = self.algorithms.len() < self.max_capacity.max(4) && gain >= -0.015;
        let should_admit = beat_adam || gain > 1e-4 || pareto_fast || has_room;

        if !should_admit {
            return false;
        }

        if cand.id >= self.next_id {
            self.next_id = cand.id.saturating_add(1);
        }
        self.algorithms.push(cand);
        self.total_discovered = self.total_discovered.saturating_add(1);
        self.prune_to_capacity();
        true
    }

    pub fn record_trial(&mut self, algo_id: usize, won: bool, val_gain: f64, eval_ms: f64) {
        let gain = if val_gain.is_finite() { val_gain } else { 0.0 };
        let ms = if eval_ms.is_finite() && eval_ms >= 0.0 {
            eval_ms
        } else {
            0.0
        };
        if let Some(algo) = self.algorithms.iter_mut().find(|a| a.id == algo_id) {
            let prev_trials = algo.trials;
            algo.trials = algo.trials.saturating_add(1);
            if won {
                algo.wins_vs_adam = algo.wins_vs_adam.saturating_add(1);
            }
            algo.cumulative_val_gain += gain;
            if prev_trials == 0 {
                algo.mean_eval_ms = ms;
            } else {
                let n = algo.trials as f64;
                algo.mean_eval_ms = ((algo.mean_eval_ms * prev_trials as f64) + ms) / n;
            }
            algo.clamp_bounds();
        }
    }

    fn median_eval_ms(&self) -> f64 {
        let mut times: Vec<f64> = self
            .algorithms
            .iter()
            .filter(|a| a.trials > 0 && a.mean_eval_ms > 0.0)
            .map(|a| a.mean_eval_ms)
            .collect();
        if times.is_empty() {
            return 0.0;
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        times[times.len() / 2]
    }

    fn prune_to_capacity(&mut self) {
        let cap = self.max_capacity.max(4);
        while self.algorithms.len() > cap {
            // Protect baseline_adam (id == 0) and top 3 elites by empirical ROI.
            let mut ranked: Vec<(usize, f64)> = self
                .algorithms
                .iter()
                .enumerate()
                .map(|(idx, a)| (idx, a.empirical_roi()))
                .collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let protected: Vec<usize> = ranked.iter().take(3).map(|&(idx, _)| idx).collect();

            let victim = self
                .algorithms
                .iter()
                .enumerate()
                .filter(|(idx, a)| a.id != 0 && !protected.contains(idx))
                .min_by(|(_, a), (_, b)| {
                    a.empirical_roi()
                        .partial_cmp(&b.empirical_roi())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx);

            if let Some(idx) = victim {
                self.algorithms.remove(idx);
                self.total_pruned = self.total_pruned.saturating_add(1);
            } else {
                break;
            }
        }
    }

    pub fn to_json(&self) -> String {
        let algos: Vec<String> = self.algorithms.iter().map(|a| a.to_json()).collect();
        format!(
            "{{\n  \"max_capacity\": {},\n  \"next_id\": {},\n  \"total_discovered\": {},\n  \"total_pruned\": {},\n  \"algorithms\": [\n    {}\n  ]\n}}",
            self.max_capacity,
            self.next_id,
            self.total_discovered,
            self.total_pruned,
            algos.join(",\n    ")
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let max_capacity = extract_json_usize_bounded(raw, "max_capacity", 64)?.clamp(4, 64);
        let next_id = extract_json_usize_bounded(raw, "next_id", 1_000_000_000)?;
        let total_discovered =
            extract_json_usize_bounded(raw, "total_discovered", 100_000_000)?;
        let total_pruned = extract_json_usize_bounded(raw, "total_pruned", 100_000_000)?;

        let section = extract_json_bracket_section(raw, "\"algorithms\"", '[', ']')
            .ok_or_else(|| "missing 'algorithms' array".to_string())?;
        let objs = split_top_level_objects(section);
        if objs.is_empty() {
            return Err("empty 'algorithms' array".to_string());
        }
        if objs.len() > MAX_LIBRARY_JSON_ITEMS {
            return Err(format!(
                "algorithm library exceeds safety bound ({} > {MAX_LIBRARY_JSON_ITEMS})",
                objs.len()
            ));
        }

        let mut algorithms = Vec::with_capacity(objs.len());
        let mut max_seen_id = 0usize;
        for obj in objs {
            let prog = LearningAlgorithmProgram::from_json(obj)?;
            max_seen_id = max_seen_id.max(prog.id);
            algorithms.push(prog);
        }

        let safe_next_id = next_id.max(max_seen_id.saturating_add(1));
        Ok(Self {
            algorithms,
            max_capacity,
            next_id: safe_next_id,
            total_discovered,
            total_pruned,
        })
    }
}

fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn extract_finite_f64(json: &str, key: &str) -> Result<f64, String> {
    let val = extract_json_number_for_key(json, key)
        .ok_or_else(|| format!("missing or non-finite numeric field '{key}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite field '{key}'"));
    }
    Ok(val)
}

fn extract_json_usize_bounded(json: &str, key: &str, max_val: usize) -> Result<usize, String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            let end = val
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(val.len());
            if end == 0 {
                return Err(format!("invalid unsigned integer for '{key}'"));
            }
            if let Some(next_ch) = val[end..].chars().next() {
                if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                    return Err(format!("non-integer token for '{key}'"));
                }
            }
            let parsed = val[..end]
                .parse::<usize>()
                .map_err(|_| format!("integer overflow for '{key}'"))?;
            if parsed > max_val {
                return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
            }
            return Ok(parsed);
        }
        search_from = abs;
    }
    Err(format!("missing integer field '{key}'"))
}

fn extract_json_optional_usize_bounded(
    json: &str,
    key: &str,
    max_val: usize,
) -> Result<Option<usize>, String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with("null") {
                return Ok(None);
            }
            let end = val
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(val.len());
            if end == 0 {
                return Err(format!("invalid optional integer for '{key}'"));
            }
            if let Some(next_ch) = val[end..].chars().next() {
                if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                    return Err(format!("non-integer token for '{key}'"));
                }
            }
            let parsed = val[..end]
                .parse::<usize>()
                .map_err(|_| format!("integer overflow for '{key}'"))?;
            if parsed > max_val {
                return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
            }
            return Ok(Some(parsed));
        }
        search_from = abs;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Activation, HyperParams};
    use crate::problem_gen::{
        generate_procedural_problem, ProceduralConceptFamily, ProceduralTaskSpec,
    };

    #[test]
    fn all_six_grad_transforms_reduce_loss_cleanly_with_finite_weights() {
        let prob = generate_procedural_problem(ProceduralTaskSpec {
            id: "algo_synth_test".to_string(),
            family: ProceduralConceptFamily::NonlinearRadialManifold,
            input_dim: 8,
            num_classes: 3,
            seed: 9001,
            n_train: 180,
            n_val: 60,
            n_unseen: 90,
        });
        let train = &prob.train_val_dataset.train;

        for (idx, &gt) in GradTransform::all().iter().enumerate() {
            let mut rng = Rng::new(500 + idx as u64);
            let mut model = NeuralModel::new_seed(
                idx,
                prob.spec.input_dim,
                12,
                prob.spec.num_classes,
                Activation::Silu,
                HyperParams::default(),
                &mut rng,
            );
            let init_loss = model.evaluate(train).loss;

            let mut algo = LearningAlgorithmProgram::baseline_adam();
            algo.grad_transform = gt;
            algo.decay_mode = WeightDecayMode::all()[idx % WeightDecayMode::all().len()];
            algo.lr_schedule = LrSchedule::all()[idx % LrSchedule::all().len()];
            algo.curriculum = BatchCurriculum::all()[idx % BatchCurriculum::all().len()];
            algo.lookahead_k = if idx % 2 == 0 { 5 } else { 0 };
            algo.lookahead_alpha = if idx % 2 == 0 { 0.5 } else { 0.0 };
            algo.sgld_noise = if idx % 3 == 0 { 0.0005 } else { 0.0 };
            algo.label_smoothing = if idx % 2 == 1 { 0.03 } else { 0.0 };
            algo.clamp_bounds();

            let final_loss = train_model_with_algorithm(&mut model, train, 35, &algo, None, 77 + idx as u64);
            assert!(final_loss.is_finite(), "transform {:?} produced non-finite loss", gt);
            assert!(
                final_loss < init_loss,
                "transform {:?} failed to reduce loss: init={init_loss:.4}, final={final_loss:.4}",
                gt
            );
            assert!(
                model.flatten_params().iter().all(|w| w.is_finite()),
                "transform {:?} left non-finite weights",
                gt
            );
            assert!(model.adam_step > 0);
        }
    }

    #[test]
    fn ewc_anchor_regularization_constrains_parameter_drift() {
        let prob = generate_procedural_problem(ProceduralTaskSpec {
            id: "ewc_test".to_string(),
            family: ProceduralConceptFamily::PiecewisePolynomial,
            input_dim: 6,
            num_classes: 3,
            seed: 5511,
            n_train: 120,
            n_val: 40,
            n_unseen: 60,
        });
        let mut rng = Rng::new(71);
        let base = NeuralModel::new_seed(
            0,
            6,
            10,
            3,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let anchor = base.flatten_params();
        let fisher = vec![10.0; anchor.len()];
        let algo = LearningAlgorithmProgram::baseline_adam();

        let mut free_model = base.clone();
        train_model_with_algorithm(&mut free_model, &prob.train_val_dataset.train, 25, &algo, None, 42);

        let mut ewc_model = base.clone();
        let anchors = [(anchor.as_slice(), fisher.as_slice(), 25.0)];
        train_model_with_algorithm(
            &mut ewc_model,
            &prob.train_val_dataset.train,
            25,
            &algo,
            Some(&anchors),
            42,
        );

        let l2_dist = |m: &NeuralModel| -> f64 {
            m.flatten_params()
                .iter()
                .zip(anchor.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
        };
        assert!(
            l2_dist(&ewc_model) < l2_dist(&free_model),
            "EWC should reduce parameter drift: ewc={:.4} vs free={:.4}",
            l2_dist(&ewc_model),
            l2_dist(&free_model)
        );
    }

    #[test]
    fn algorithm_library_json_roundtrip_overflow_bounds_and_invention() {
        let mut lib = AlgorithmLibrary::new_seeded();
        let mut rng = Rng::new(12345);

        // Invent diverse valid algorithms and admit them.
        let mut seen_specs = std::collections::HashSet::new();
        for gen in 1..=12 {
            let cand = lib.invent_mutated_algorithm(gen, &mut rng);
            assert!(cand.lr >= 1e-4 && cand.lr <= 0.15);
            assert!(cand.beta1 >= 0.50 && cand.beta1 <= 0.98);
            assert!(cand.beta2 >= 0.85 && cand.beta2 <= 0.9999);
            seen_specs.insert(cand.formula_spec());
            lib.admit_or_record(cand, gen % 2 == 0, 0.02 * (gen as f64 / 12.0), 12.5);
        }
        assert!(seen_specs.len() >= 6, "expected diverse invented algorithms");

        // Force pruning beyond capacity while protecting baseline_adam (id=0).
        lib.max_capacity = 6;
        for gen in 13..=25 {
            let cand = lib.invent_mutated_algorithm(gen, &mut rng);
            lib.admit_or_record(cand, true, 0.03, 10.0);
        }
        assert!(lib.algorithms.len() <= 6);
        assert!(lib.algorithms.iter().any(|a| a.id == 0));
        assert!(lib.total_pruned > 0);

        // Round-trip JSON serialization.
        let json = lib.to_json();
        let parsed = AlgorithmLibrary::from_json(&json).expect("library JSON must round-trip");
        assert_eq!(parsed.algorithms.len(), lib.algorithms.len());
        assert_eq!(parsed.next_id, lib.next_id);
        assert_eq!(parsed.total_discovered, lib.total_discovered);
        assert_eq!(parsed.total_pruned, lib.total_pruned);

        // Reject integer overflow / float-in-int / out-of-bounds tampered JSON.
        assert!(json.contains("\"trials\":1"));
        let bad_overflow = json.replace("\"trials\":1", "\"trials\":999999999999999999999999");
        assert!(AlgorithmLibrary::from_json(&bad_overflow).is_err());

        let bad_float_int = json.replace("\"trials\":1", "\"trials\":1.5");
        assert!(AlgorithmLibrary::from_json(&bad_float_int).is_err());

        let bad_cap = "{\"max_capacity\": 999999, \"next_id\": 1, \"total_discovered\": 0, \"total_pruned\": 0, \"algorithms\": []}";
        assert!(AlgorithmLibrary::from_json(bad_cap).is_err());
    }
}
