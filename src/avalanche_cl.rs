//! Avalanche Continual Learning & Knowledge Retention (`ContinualAI/avalanche`).
//!
//! Pure zero-dependency `std`-only Rust implementation of:
//! 1. **Sequential Bitcoin PoW Experience Stream** (`build_btc_continual_stream`):
//!    - `Exp 0`: Reduced-round `R=4`, Block Template A (height `1000`)
//!    - `Exp 1`: Reduced-round `R=4`, Shifted Block Template B (height `2000`, distinct midstate)
//!    - `Exp 2`: Harder Reduced-round `R=5`, Block Template C (height `3000`)
//!    - `Exp 3`: Full 64-round Bitcoin `SHA-256d`, Block Template D (height `4000`, avalanche wall)
//! 2. **Elastic Weight Consolidation (EWC) + Reservoir Experience Replay**:
//!    - `EwcAnchor`: parameter snapshot `theta*` and exact Empirical Fisher diagonal `F_i`.
//!    - `ReplayBuffer`: deterministic balanced reservoir buffer over past experiences.
//!    - `train_ewc_replay_step`: joint current + replay training with exact EWC gradient
//!      regularization `lambda * sum_k F_i^(k) * (theta_i - theta_i*^(k))`.
//! 3. **Exact Avalanche Continual Evaluation Metrics (`ContinualEvalReport`)**:
//!    - Full `T x T` retention matrix `R[t][j]`
//!    - `avg_accuracy`, `backward_transfer` (BWT), `avg_forgetting`
//!    - Head-to-head comparison: **Naive Continual** vs. **Avalanche EWC + Replay**.

use std::collections::HashSet;

use crate::btc_pow::{
    bytes_to_hex, encode_header_nonce_features, sha256_header_midstate,
    sha256_header_reduced_rounds, BlockHeader,
};
use crate::dataset::Sample;
use crate::model::NeuralModel;
use crate::rng::Rng;

/// One experience in the sequential Bitcoin Proof-of-Work continual learning stream.
#[derive(Clone, Debug)]
pub struct BtcExperience {
    pub id: usize,
    pub name: String,
    pub height: u32,
    pub rounds: usize,
    pub use_double_sha256: bool,
    pub midstate_hex: String,
    pub template: BlockHeader,
    pub train: Vec<Sample>,
    pub test: Vec<Sample>,
}

fn build_experience_samples(
    template: &BlockHeader,
    rounds: usize,
    use_double_sha256: bool,
    n_samples: usize,
    seed: u64,
) -> (Vec<Sample>, Vec<Sample>) {
    let total = n_samples.max(40);
    let target_hits = total / 2;
    let target_misses = total - target_hits;

    let mut rng = Rng::new(
        seed ^ ((rounds as u64).wrapping_mul(0x9E37_79B9))
            ^ if use_double_sha256 {
                0x64D0_0B1E
            } else {
                0x4ED0_CED0
            },
    );
    let mut seen: HashSet<u32> = HashSet::with_capacity(total * 3);
    let mut hits: Vec<Sample> = Vec::with_capacity(target_hits);
    let mut misses: Vec<Sample> = Vec::with_capacity(target_misses);
    let mut hdr = *template;
    let max_draws = (total * 64).max(12_000);
    let mut draws = 0usize;

    while (hits.len() < target_hits || misses.len() < target_misses) && draws < max_draws {
        draws += 1;
        let nonce = (rng.next_u64() & 0xffff_ffff) as u32;
        if !seen.insert(nonce) {
            continue;
        }
        hdr.nonce = nonce;
        let is_hit = if use_double_sha256 {
            let h = hdr.pow_hash();
            BlockHeader::leading_zero_bits_display(&h) >= 1
        } else {
            let h80 = hdr.serialize_80();
            let d = sha256_header_reduced_rounds(&h80, rounds);
            (d[0] & 0x80) == 0
        };

        // Raw `encode_header_nonce_features` is already scaled in [-1.0, +1.0] and preserves
        // block-template context (merkle & timestamp signals) across continual experiences.
        if is_hit && hits.len() < target_hits {
            hits.push(Sample {
                features: encode_header_nonce_features(&hdr),
                label: 1,
            });
        } else if !is_hit && misses.len() < target_misses {
            misses.push(Sample {
                features: encode_header_nonce_features(&hdr),
                label: 0,
            });
        }
    }

    // Balanced 75/25 train/test split without sample overlap.
    let split_h = ((hits.len() * 75) / 100).max(1).min(hits.len().saturating_sub(1));
    let split_m = ((misses.len() * 75) / 100)
        .max(1)
        .min(misses.len().saturating_sub(1));

    let mut test = Vec::with_capacity((hits.len() - split_h) + (misses.len() - split_m));
    test.extend(hits.split_off(split_h));
    test.extend(misses.split_off(split_m));

    let mut train = Vec::with_capacity(hits.len() + misses.len());
    train.extend(hits);
    train.extend(misses);

    rng.shuffle(&mut train);
    rng.shuffle(&mut test);
    (train, test)
}

/// Builds the canonical 4-experience Sequential Bitcoin PoW Continual Learning Stream:
/// - `Exp 0`: Reduced-round `R=4`, Block Template A (height `1000`)
/// - `Exp 1`: Reduced-round `R=4`, Shifted Block Template B (height `2000`, distinct midstate)
/// - `Exp 2`: Harder Reduced-round `R=5`, Block Template C (height `3000`)
/// - `Exp 3`: Full 64-round Bitcoin `SHA-256d`, Block Template D (height `4000`, avalanche wall)
pub fn build_btc_continual_stream(
    n_samples_per_exp: usize,
    difficulty_bits: u32,
    seed: u64,
) -> Vec<BtcExperience> {
    let diff = difficulty_bits.clamp(4, 20);
    let specs: [(&str, u32, usize, bool); 4] = [
        ("Exp0: R=4 Template A (h=1000)", 1000, 4, false),
        ("Exp1: R=4 Template B (h=2000)", 2000, 4, false),
        ("Exp2: R=5 Template C (h=3000)", 3000, 5, false),
        ("Exp3: Full64 SHA-256d D (h=4000)", 4000, 64, true),
    ];

    let mut stream = Vec::with_capacity(specs.len());
    for (id, &(name, height, rounds, use_double)) in specs.iter().enumerate() {
        let mut template = BlockHeader::build_candidate_template(height, diff, seed);
        // Spread low timestamp nibble cleanly across [0, 5, 10, 15] so feature 34 spans [-1.0, +1.0]
        // as unambiguous block-template context while keeping all 36 header/nonce features faithful.
        template.timestamp = (template.timestamp & !0x0f) | (((id as u32) * 5) & 0x0f);
        let midstate = sha256_header_midstate(&template.serialize_80());
        let mut mid_bytes = [0u8; 32];
        for (i, &w) in midstate.iter().enumerate() {
            mid_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let exp_seed = seed.wrapping_add(((id as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let (train, test) =
            build_experience_samples(&template, rounds, use_double, n_samples_per_exp, exp_seed);
        stream.push(BtcExperience {
            id,
            name: name.to_string(),
            height,
            rounds,
            use_double_sha256: use_double,
            midstate_hex: bytes_to_hex(&mid_bytes[..8]),
            template,
            train,
            test,
        });
    }
    stream
}

/// Elastic Weight Consolidation (EWC) anchor storing optimal task parameters `theta*`
/// and exact Empirical Fisher Information Diagonal `F_i`.
#[derive(Clone, Debug)]
pub struct EwcAnchor {
    pub experience_id: usize,
    pub theta_star: Vec<f64>,
    pub fisher_diag: Vec<f64>,
    pub fisher_trace: f64,
}

impl EwcAnchor {
    /// Snapshots `model` parameters and computes exact Empirical Fisher Information Diagonal
    /// `F_i = (1/N) sum_n (d log p(y_n | x_n) / d theta_i)^2` over `samples`.
    pub fn compute(experience_id: usize, model: &NeuralModel, samples: &[Sample]) -> Self {
        let theta_star = model.flatten_params();
        let fisher_diag = model.compute_empirical_fisher_diag(samples);
        let fisher_trace: f64 = fisher_diag.iter().copied().sum();
        Self {
            experience_id,
            theta_star,
            fisher_diag,
            fisher_trace: if fisher_trace.is_finite() {
                fisher_trace
            } else {
                0.0
            },
        }
    }

    /// Evaluates the exact quadratic EWC penalty `(lambda / 2) * sum_i F_i * (theta_i - theta_i*)^2`.
    pub fn penalty(&self, current_theta: &[f64], lambda: f64) -> f64 {
        if !lambda.is_finite()
            || lambda <= 0.0
            || current_theta.len() != self.theta_star.len()
            || current_theta.len() != self.fisher_diag.len()
        {
            return 0.0;
        }
        let mut sum = 0.0;
        for i in 0..current_theta.len() {
            let diff = current_theta[i] - self.theta_star[i];
            let f = self.fisher_diag[i];
            if diff.is_finite() && f.is_finite() && f > 0.0 {
                sum += f * diff * diff;
            }
        }
        let res = 0.5 * lambda * sum;
        if res.is_finite() { res } else { 0.0 }
    }
}

/// Deterministic experience-balanced reservoir replay buffer retaining exemplars across
/// past continual learning experiences.
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    pub capacity: usize,
    per_exp_exemplars: Vec<(usize, Vec<Sample>)>,
}

impl ReplayBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(8),
            per_exp_exemplars: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.per_exp_exemplars.iter().map(|(_, v)| v.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds a class-balanced reservoir of exemplars from `experience_id` and rebalances
    /// per-experience quotas so total stored exemplars never exceed `self.capacity`.
    pub fn add_experience(&mut self, experience_id: usize, samples: &[Sample], rng: &mut Rng) {
        if samples.is_empty() {
            return;
        }
        let num_exps = self.per_exp_exemplars.len() + 1;
        let quota = (self.capacity / num_exps).max(4);

        // Trim existing experiences evenly to respect global capacity budget.
        for (_, bucket) in &mut self.per_exp_exemplars {
            if bucket.len() > quota {
                bucket.truncate(quota);
            }
        }

        // Select class-balanced exemplars deterministically via shuffled reservoir indices.
        let mut hits: Vec<Sample> = samples.iter().filter(|s| s.label == 1).cloned().collect();
        let mut misses: Vec<Sample> = samples.iter().filter(|s| s.label == 0).cloned().collect();
        rng.shuffle(&mut hits);
        rng.shuffle(&mut misses);

        let want_hits = quota / 2;
        let want_misses = quota - want_hits;
        let mut chosen = Vec::with_capacity(quota);
        chosen.extend(hits.into_iter().take(want_hits));
        chosen.extend(misses.into_iter().take(want_misses));
        rng.shuffle(&mut chosen);

        self.per_exp_exemplars.push((experience_id, chosen));
    }

    /// Samples a deterministic balanced replay mini-batch across all stored experiences.
    pub fn sample_batch(&self, batch_size: usize, rng: &mut Rng) -> Vec<Sample> {
        let total = self.len();
        if total == 0 || batch_size == 0 {
            return Vec::new();
        }
        let mut all: Vec<Sample> = Vec::with_capacity(total);
        for (_, bucket) in &self.per_exp_exemplars {
            all.extend(bucket.iter().cloned());
        }
        rng.shuffle(&mut all);
        all.truncate(batch_size.min(all.len()));
        all
    }
}

/// Performs one Avalanche **EWC + Experience Replay** training step:
/// mixes `current_samples` with a replay mini-batch from `replay`, then calls
/// [`NeuralModel::train_adam_ewc_step`] adding exact EWC gradient
/// `lambda * sum_k F_i^(k) * (theta_i - theta_i*^(k))` with strict finiteness guards.
pub fn train_ewc_replay_step(
    model: &mut NeuralModel,
    current_samples: &[Sample],
    replay: &ReplayBuffer,
    anchors: &[EwcAnchor],
    ewc_lambda: f64,
    replay_batch_size: usize,
    rng: &mut Rng,
) -> f64 {
    let mut batch: Vec<Sample> = Vec::with_capacity(current_samples.len() + replay_batch_size);
    batch.extend_from_slice(current_samples);
    if !replay.is_empty() && replay_batch_size > 0 {
        batch.extend(replay.sample_batch(replay_batch_size, rng));
    }
    let anchor_refs: Vec<(&[f64], &[f64])> = anchors
        .iter()
        .map(|a| (a.theta_star.as_slice(), a.fisher_diag.as_slice()))
        .collect();
    model.train_adam_ewc_step(&batch, &anchor_refs, ewc_lambda)
}

/// Configuration for the Avalanche continual learning benchmark.
#[derive(Clone, Debug)]
pub struct AvalancheConfig {
    pub steps_per_experience: usize,
    pub ewc_lambda: f64,
    pub replay_capacity: usize,
    pub replay_batch_size: usize,
    pub lr: f64,
    pub seed: u64,
}

impl Default for AvalancheConfig {
    fn default() -> Self {
        Self {
            steps_per_experience: 80,
            ewc_lambda: 0.35,
            replay_capacity: 300,
            replay_batch_size: 240,
            lr: 0.025,
            seed: 42,
        }
    }
}

/// Exact Avalanche continual evaluation metrics computed from the full `T x T`
/// retention matrix `R[t][j]` (test accuracy on experience `j` after training through `t`).
#[derive(Clone, Debug)]
pub struct ContinualEvalReport {
    pub strategy_name: String,
    pub experience_names: Vec<String>,
    pub retention_matrix: Vec<Vec<f64>>,
    pub avg_accuracy: f64,
    pub backward_transfer: f64,
    pub avg_forgetting: f64,
    pub final_ewc_penalty: f64,
    pub anchor_fisher_traces: Vec<f64>,
}

/// Side-by-side comparison of **Naive Continual** vs. **Avalanche EWC + Replay**.
#[derive(Clone, Debug)]
pub struct AvalancheBenchmarkReport {
    pub naive: ContinualEvalReport,
    pub ewc_replay: ContinualEvalReport,
    pub forgetting_reduction: f64,
    pub accuracy_gain: f64,
    pub bwt_gain: f64,
}

fn compute_continual_metrics(
    strategy_name: &str,
    stream: &[BtcExperience],
    matrix: Vec<Vec<f64>>,
    final_ewc_penalty: f64,
    anchor_fisher_traces: Vec<f64>,
) -> ContinualEvalReport {
    let t = stream.len();
    let experience_names = stream.iter().map(|e| e.name.clone()).collect();
    if t == 0 || matrix.len() != t {
        return ContinualEvalReport {
            strategy_name: strategy_name.to_string(),
            experience_names,
            retention_matrix: matrix,
            avg_accuracy: 0.0,
            backward_transfer: 0.0,
            avg_forgetting: 0.0,
            final_ewc_penalty,
            anchor_fisher_traces,
        };
    }

    let last = &matrix[t - 1];
    let avg_accuracy = last.iter().sum::<f64>() / (t as f64);

    let (backward_transfer, avg_forgetting) = if t >= 2 {
        let mut bwt_sum = 0.0;
        let mut forg_sum = 0.0;
        for j in 0..(t - 1) {
            let final_acc = matrix[t - 1][j];
            let diag_acc = matrix[j][j];
            bwt_sum += final_acc - diag_acc;

            let mut best_prev = diag_acc;
            for row in matrix.iter().take(t - 1).skip(j) {
                if row[j] > best_prev {
                    best_prev = row[j];
                }
            }
            forg_sum += (best_prev - final_acc).max(0.0);
        }
        let denom = (t - 1) as f64;
        (bwt_sum / denom, forg_sum / denom)
    } else {
        (0.0, 0.0)
    };

    ContinualEvalReport {
        strategy_name: strategy_name.to_string(),
        experience_names,
        retention_matrix: matrix,
        avg_accuracy,
        backward_transfer,
        avg_forgetting,
        final_ewc_penalty,
        anchor_fisher_traces,
    }
}

/// Runs side-by-side **Naive Continual Learning** (no EWC/replay) vs.
/// **Avalanche EWC + Experience Replay** starting from identical copies of `base_model`
/// over the exact same sequential Bitcoin PoW experience stream.
///
/// Returns `(AvalancheBenchmarkReport, ewc_replay_trained_model)`.
pub fn run_avalanche_benchmark(
    base_model: &NeuralModel,
    stream: &[BtcExperience],
    cfg: &AvalancheConfig,
) -> (AvalancheBenchmarkReport, NeuralModel) {
    let t = stream.len();
    let steps = cfg.steps_per_experience.max(4);

    // 1. Naive Continual Learning baseline (no EWC, no replay).
    let mut naive_model = base_model.clone();
    naive_model.hparams.lr = cfg.lr;
    let mut naive_matrix = vec![vec![0.0; t]; t];
    for (exp_idx, exp) in stream.iter().enumerate() {
        naive_model.train_adam(&exp.train, steps, None);
        for (j, eval_exp) in stream.iter().enumerate() {
            naive_matrix[exp_idx][j] = naive_model.evaluate(&eval_exp.test).accuracy;
        }
    }
    let naive_report = compute_continual_metrics(
        "Naive Continual (No EWC/Replay)",
        stream,
        naive_matrix,
        0.0,
        Vec::new(),
    );

    // 2. Avalanche EWC + Balanced Reservoir Experience Replay.
    let mut cl_model = base_model.clone();
    cl_model.hparams.lr = cfg.lr;
    let mut rng = Rng::new(cfg.seed ^ 0xA7A1_A4C8_E009);
    let mut replay = ReplayBuffer::new(cfg.replay_capacity);
    let mut anchors: Vec<EwcAnchor> = Vec::with_capacity(t);
    let mut cl_matrix = vec![vec![0.0; t]; t];

    for (exp_idx, exp) in stream.iter().enumerate() {
        for _ in 0..steps {
            train_ewc_replay_step(
                &mut cl_model,
                &exp.train,
                &replay,
                &anchors,
                cfg.ewc_lambda,
                cfg.replay_batch_size,
                &mut rng,
            );
        }

        // Evaluate full retention row across all experiences.
        for (j, eval_exp) in stream.iter().enumerate() {
            cl_matrix[exp_idx][j] = cl_model.evaluate(&eval_exp.test).accuracy;
        }

        // Snapshot EWC anchor (theta* + Empirical Fisher diagonal) & add exemplars to ReplayBuffer.
        let anchor = EwcAnchor::compute(exp.id, &cl_model, &exp.train);
        anchors.push(anchor);
        replay.add_experience(exp.id, &exp.train, &mut rng);
    }

    let final_theta = cl_model.flatten_params();
    let final_ewc_penalty: f64 = anchors
        .iter()
        .map(|a| a.penalty(&final_theta, cfg.ewc_lambda))
        .sum();
    let fisher_traces: Vec<f64> = anchors.iter().map(|a| a.fisher_trace).collect();

    let ewc_report = compute_continual_metrics(
        "Avalanche EWC + Replay",
        stream,
        cl_matrix,
        final_ewc_penalty,
        fisher_traces,
    );

    let forgetting_reduction = naive_report.avg_forgetting - ewc_report.avg_forgetting;
    let accuracy_gain = ewc_report.avg_accuracy - naive_report.avg_accuracy;
    let bwt_gain = ewc_report.backward_transfer - naive_report.backward_transfer;

    cl_model.generation += 1;
    cl_model.lineage.push(format!(
        "avalanche(ewc_lam={:.1},replay={},avg_acc={:.1}%,forg={:.1}%)",
        cfg.ewc_lambda,
        cfg.replay_capacity,
        ewc_report.avg_accuracy * 100.0,
        ewc_report.avg_forgetting * 100.0
    ));
    // Ensure raw [-1, 1] normalization stats match the stream for standalone `predict` CLI calls.
    cl_model.norm_mean = vec![0.0; cl_model.input_dim];
    cl_model.norm_std = vec![1.0; cl_model.input_dim];
    cl_model.class_names = vec!["miss".to_string(), "hit".to_string()];

    let bench = AvalancheBenchmarkReport {
        naive: naive_report,
        ewc_replay: ewc_report,
        forgetting_reduction,
        accuracy_gain,
        bwt_gain,
    };
    (bench, cl_model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::BTC_POW_FEATURE_DIM;
    use crate::model::{Activation, HyperParams};

    #[test]
    fn fisher_diagonal_is_finite_nonnegative_and_ewc_penalty_is_zero_at_anchor() {
        let stream = build_btc_continual_stream(120, 12, 42);
        assert_eq!(stream.len(), 4);
        assert_ne!(
            stream[0].midstate_hex, stream[1].midstate_hex,
            "Template A and Template B must have distinct SHA-256 midstates"
        );

        let mut rng = Rng::new(19);
        let mut model = NeuralModel::new_seed(
            0,
            BTC_POW_FEATURE_DIM,
            8,
            2,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        model.train_adam(&stream[0].train, 12, None);

        let anchor = EwcAnchor::compute(0, &model, &stream[0].train);
        assert_eq!(anchor.fisher_diag.len(), model.param_count());
        assert!(anchor.fisher_diag.iter().all(|&f| f.is_finite() && f >= 0.0));
        assert!(anchor.fisher_trace > 0.0 && anchor.fisher_trace.is_finite());

        // Exact zero penalty at theta == theta*.
        let flat = model.flatten_params();
        assert!(anchor.penalty(&flat, 10.0).abs() < 1e-15);

        // Strictly positive penalty when parameters are perturbed.
        let perturbed: Vec<f64> = flat.iter().map(|&v| v + 0.1).collect();
        let pen = anchor.penalty(&perturbed, 10.0);
        assert!(pen > 0.0 && pen.is_finite());
    }

    #[test]
    fn run_avalanche_benchmark_produces_valid_4x4_matrices_and_finite_metrics() {
        let stream = build_btc_continual_stream(160, 12, 42);
        let mut rng = Rng::new(77);
        let base_model = NeuralModel::new_seed(
            0,
            BTC_POW_FEATURE_DIM,
            10,
            2,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );

        let cfg = AvalancheConfig {
            steps_per_experience: 24,
            ewc_lambda: 12.0,
            replay_capacity: 180,
            replay_batch_size: 120,
            lr: 0.018,
            seed: 42,
        };
        let (report, cl_model) = run_avalanche_benchmark(&base_model, &stream, &cfg);

        assert_eq!(report.naive.retention_matrix.len(), 4);
        assert_eq!(report.ewc_replay.retention_matrix.len(), 4);
        for row in &report.naive.retention_matrix {
            assert_eq!(row.len(), 4);
            assert!(row.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
        }
        for row in &report.ewc_replay.retention_matrix {
            assert_eq!(row.len(), 4);
            assert!(row.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
        }

        assert!(report.naive.backward_transfer.is_finite());
        assert!(report.naive.avg_forgetting.is_finite() && report.naive.avg_forgetting >= 0.0);
        assert!(report.ewc_replay.backward_transfer.is_finite());
        assert!(
            report.ewc_replay.avg_forgetting.is_finite()
                && report.ewc_replay.avg_forgetting >= 0.0
        );
        assert!(
            report.ewc_replay.avg_forgetting <= report.naive.avg_forgetting + 0.05,
            "expected Avalanche EWC+Replay forgetting ({:.3}) to stay below/near Naive ({:.3})",
            report.ewc_replay.avg_forgetting,
            report.naive.avg_forgetting
        );

        // Verify continually trained model produces valid JSON & finite predictions.
        let reloaded = NeuralModel::from_json(&cl_model.to_json()).expect("CL model JSON reload");
        let pred = reloaded.predict_raw(&stream[0].test[0].features).unwrap();
        assert_eq!(pred.probabilities.len(), 2);
    }
}
