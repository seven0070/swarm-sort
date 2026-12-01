//! Independent Unseen Benchmark Suite & Strict Zero-Leakage Validation (`v1.0.0`).
//!
//! Enforces mathematical separation between training/inner-validation data and
//! untouched Independent Unseen Holdout benchmarks across 4 distinct domains:
//! 1. **Geometric Manifold (`Spirals`, `2 -> 3`)**: train/val from `seed ^ 0x1111_0001`,
//!    unseen holdout (300 samples) from `seed ^ 0xD00D_F001`.
//! 2. **Compositional Bit-Logic (`BitLogic`, `5 -> 4`)**: train/val from `seed ^ 0x1111_0002`,
//!    unseen holdout (300 samples) from `seed ^ 0xD00D_F002`.
//! 3. **1D Time-Series Waveforms (`Waveforms`, `16 -> 4`)**: train/val from `seed ^ 0x1111_0003`,
//!    unseen holdout (300 samples) from `seed ^ 0xD00D_F003`.
//! 4. **Bitcoin PoW Cryptanalysis (`36 -> 2`)**:
//!    - Training, inner-validation, and Avalanche continual stream nonces MUST satisfy
//!      `(nonce & 0x8000_0000) == 0` (lower half-space).
//!    - Canonical Unseen Holdout and Fresh Novel Challenge nonces MUST satisfy
//!      `(nonce & 0x8000_0000) != 0` (upper half-space), making overlap mathematically impossible.

use std::collections::HashSet;

use crate::avalanche_cl::BtcExperience;
use crate::btc_pow::{
    bytes_to_hex, encode_header_nonce_features, sha256_header_midstate,
    sha256_header_reduced_rounds, BlockHeader,
};
use crate::dataset::{Dataset, Sample, TaskKind};
use crate::model::{argmax, softmax, NeuralModel};
use crate::neat::{evaluate_genome_binary, NeatGenome};
use crate::rng::Rng;
use crate::shinka_evolve::{
    evaluate_policy_on_inner_val_nonces, evaluate_policy_on_unseen_nonces, SearchPolicyProgram,
};

/// Training and inner-validation data bundle strictly isolated from unseen holdouts.
#[derive(Clone, Debug)]
pub struct TrainValBundle {
    pub manifold: Dataset,
    pub bitlogic: Dataset,
    pub waveforms: Dataset,
    pub btc_r4_template: BlockHeader,
    pub btc_r4_train: Vec<Sample>,
    pub btc_r4_val: Vec<Sample>,
    pub btc_train_nonces: Vec<u32>,
    pub btc_val_nonces: Vec<u32>,
    pub btc_stream: Vec<BtcExperience>,
    pub btc_stream_nonces: Vec<u32>,
}

/// Immutable Canonical Independent Unseen Holdout Suite (never exposed to training,
/// Adam gradients, GroMo gamma search, NEAT fitness, or ShinkaEvolve archive scoring).
#[derive(Clone, Debug)]
pub struct UnseenHoldoutSuite {
    pub manifold_unseen: Vec<Sample>,
    pub bitlogic_unseen: Vec<Sample>,
    pub waveforms_unseen: Vec<Sample>,
    pub btc_r4_template: BlockHeader,
    pub btc_r4_unseen: Vec<Sample>,
    pub btc_unseen_nonces: Vec<u32>,
    pub shinka_unseen_seed: u64,
}

/// Fresh per-generation unseen challenge that no prior generation has ever observed.
/// Bitcoin `btc_novel_r4_unseen` draws fresh generation-unique `MSB == 1` nonces on
/// `btc_r4_template` (while full 64-round mining mines fresh unseen regtest block headers
/// at `height = 10_000 + generation * 1000`).
#[derive(Clone, Debug)]
pub struct NovelUnseenChallenge {
    pub generation: usize,
    pub manifold_novel: Vec<Sample>,
    pub bitlogic_novel: Vec<Sample>,
    pub waveforms_novel: Vec<Sample>,
    pub btc_novel_r4_unseen: Vec<Sample>,
    pub btc_novel_nonces: Vec<u32>,
}

/// Per-generation scores on the Fresh Novel Unseen Challenge.
#[derive(Clone, Debug)]
pub struct NovelUnseenScores {
    pub manifold_acc: f64,
    pub bitlogic_acc: f64,
    pub waveforms_acc: f64,
    pub btc_r4_acc: f64,
    pub mean_novel_acc: f64,
}

/// Complete scores on the Independent Unseen Holdout Suite plus Continual & Full-64 BTC stats.
#[derive(Clone, Debug)]
pub struct UnseenSuiteScores {
    pub manifold_unseen_acc: f64,
    pub manifold_unseen_loss: f64,
    pub bitlogic_unseen_acc: f64,
    pub bitlogic_unseen_loss: f64,
    pub waveforms_unseen_acc: f64,
    pub waveforms_unseen_loss: f64,
    pub btc_r4_neural_unseen_acc: f64,
    pub btc_r4_neural_unseen_loss: f64,
    pub btc_r4_neat_unseen_acc: f64,
    pub btc_r4_neat_unseen_loss: f64,
    pub shinka_unseen_hit_rate: f64,
    pub shinka_unseen_enrichment: f64,
    pub avalanche_avg_accuracy: f64,
    pub avalanche_avg_forgetting: f64,
    pub avalanche_forgetting_reduction: f64,
    pub avalanche_bwt: f64,
    pub full64_blocks_verified: usize,
    pub full64_avg_attempts: f64,
    pub full64_bf_avg_attempts: f64,
    pub full64_hashes_per_sec: f64,
    pub full64_bf_hashes_per_sec: f64,
    pub composite_unseen_score: f64,
}

impl UnseenSuiteScores {
    /// Computes the transparent weighted composite score strictly in `[0.0, 1.0]`.
    pub fn compute_composite(&self) -> f64 {
        let shinka_norm = (self.shinka_unseen_enrichment / 2.0).clamp(0.0, 1.0);
        let retention_norm = (1.0 - self.avalanche_avg_forgetting).clamp(0.0, 1.0);
        let raw = 0.20 * self.manifold_unseen_acc.clamp(0.0, 1.0)
            + 0.20 * self.bitlogic_unseen_acc.clamp(0.0, 1.0)
            + 0.20 * self.waveforms_unseen_acc.clamp(0.0, 1.0)
            + 0.12 * self.btc_r4_neural_unseen_acc.clamp(0.0, 1.0)
            + 0.10 * self.btc_r4_neat_unseen_acc.clamp(0.0, 1.0)
            + 0.10 * shinka_norm
            + 0.08 * retention_norm;
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Strictly verifies mathematical zero-overlap between training/evolution Bitcoin nonces
/// (`MSB == 0`) and independent unseen validation nonces (`MSB == 1`).
pub fn verify_disjoint_btc_nonces(
    train_nonces: &[u32],
    unseen_nonces: &[u32],
) -> Result<(), String> {
    if train_nonces.is_empty() {
        return Err("train_nonces must not be empty".to_string());
    }
    if unseen_nonces.is_empty() {
        return Err("unseen_nonces must not be empty".to_string());
    }
    for &n in train_nonces {
        if (n & 0x8000_0000) != 0 {
            return Err(format!(
                "zero-leakage violation: training nonce 0x{n:08x} has MSB=1 (unseen half-space)"
            ));
        }
    }
    for &n in unseen_nonces {
        if (n & 0x8000_0000) == 0 {
            return Err(format!(
                "zero-leakage violation: unseen nonce 0x{n:08x} has MSB=0 (training half-space)"
            ));
        }
    }
    let train_set: HashSet<u32> = train_nonces.iter().copied().collect();
    for &n in unseen_nonces {
        if train_set.contains(&n) {
            return Err(format!(
                "zero-leakage violation: nonce 0x{n:08x} appeared in both train and unseen sets"
            ));
        }
    }
    Ok(())
}

/// Generates balanced 50/50 Bitcoin PoW samples restricted strictly to one nonce half-space:
/// - `unseen_halfspace == false` => `(nonce & 0x8000_0000) == 0`
/// - `unseen_halfspace == true`  => `(nonce & 0x8000_0000) != 0`
fn sample_btc_halfspace(
    template: &BlockHeader,
    rounds: usize,
    use_double_sha256: bool,
    n_samples: usize,
    unseen_halfspace: bool,
    seed: u64,
) -> (Vec<Sample>, Vec<u32>) {
    let total = n_samples.max(20);
    let target_hits = total / 2;
    let target_misses = total - target_hits;

    let mut rng = Rng::new(
        seed ^ ((rounds as u64).wrapping_mul(0x9E37_79B9))
            ^ if unseen_halfspace {
                0x8000_D00D_CAFE
            } else {
                0x0000_7A1A_BEEF
            },
    );
    let mut seen: HashSet<u32> = HashSet::with_capacity(total * 3);
    let mut hits: Vec<(Sample, u32)> = Vec::with_capacity(target_hits);
    let mut misses: Vec<(Sample, u32)> = Vec::with_capacity(target_misses);
    let mut hdr = *template;
    let max_draws = (total * 64).max(16_000);
    let mut draws = 0usize;

    while (hits.len() < target_hits || misses.len() < target_misses) && draws < max_draws {
        draws += 1;
        let raw = (rng.next_u64() & 0xffff_ffff) as u32;
        let nonce = if unseen_halfspace {
            raw | 0x8000_0000
        } else {
            raw & 0x7fff_ffff
        };
        if !seen.insert(nonce) {
            continue;
        }
        hdr.nonce = nonce;
        let is_hit = if use_double_sha256 {
            let h = hdr.pow_hash();
            BlockHeader::leading_zero_bits_display(&h) >= 1
        } else {
            let d = sha256_header_reduced_rounds(&hdr.serialize_80(), rounds);
            (d[0] & 0x80) == 0
        };

        if is_hit && hits.len() < target_hits {
            hits.push((
                Sample {
                    features: encode_header_nonce_features(&hdr),
                    label: 1,
                },
                nonce,
            ));
        } else if !is_hit && misses.len() < target_misses {
            misses.push((
                Sample {
                    features: encode_header_nonce_features(&hdr),
                    label: 0,
                },
                nonce,
            ));
        }
    }

    let mut combined: Vec<(Sample, u32)> = Vec::with_capacity(hits.len() + misses.len());
    combined.extend(hits);
    combined.extend(misses);
    rng.shuffle(&mut combined);

    let mut samples = Vec::with_capacity(combined.len());
    let mut nonces = Vec::with_capacity(combined.len());
    for (s, n) in combined {
        samples.push(s);
        nonces.push(n);
    }
    (samples, nonces)
}

fn generate_unseen_spirals(count: usize, seed: u64, angle_offset: f64, noise_std: f64) -> Vec<Sample> {
    let mut rng = Rng::new(seed ^ 0x51A1_D00D);
    let num_classes = 3usize;
    let per_class = (count / num_classes).max(10);
    let mut samples = Vec::with_capacity(per_class * num_classes);

    for class_idx in 0..num_classes {
        for _ in 0..per_class {
            // Draw continuous random radius so points never coincide with training grid radii.
            let r = rng.uniform(0.04, 1.0);
            let base_theta =
                (class_idx as f64) * (2.0 * std::f64::consts::PI / num_classes as f64);
            let theta = base_theta + angle_offset + r * 9.0 + rng.normal() * noise_std;
            samples.push(Sample {
                features: vec![r * theta.cos(), r * theta.sin()],
                label: class_idx,
            });
        }
    }
    rng.shuffle(&mut samples);
    samples
}

fn generate_unseen_bitlogic(count: usize, seed: u64, noise_std: f64) -> Vec<Sample> {
    let mut rng = Rng::new(seed ^ 0xB171_D00D);
    let mut samples = Vec::with_capacity(count);
    for idx in 0..count {
        let mask = (idx % 32) as u8;
        let mut bits = [0u8; 5];
        for (i, b) in bits.iter_mut().enumerate() {
            *b = (mask >> i) & 1;
        }
        let parity = (bits[0] ^ bits[1] ^ bits[2] ^ bits[3] ^ bits[4]) as usize;
        let popcount = (bits[0] + bits[1] + bits[2] + bits[3] + bits[4]) as usize;
        let majority = usize::from(popcount >= 3);
        let label = parity * 2 + majority;
        let features = bits
            .iter()
            .map(|&b| {
                let sign = if b == 1 { 1.0 } else { -1.0 };
                sign + rng.normal() * noise_std
            })
            .collect();
        samples.push(Sample { features, label });
    }
    rng.shuffle(&mut samples);
    samples
}

fn generate_unseen_waveforms(
    count: usize,
    seed: u64,
    amp_jitter: f64,
    noise_std: f64,
) -> Vec<Sample> {
    let mut rng = Rng::new(seed ^ 0xA1F0_D00D);
    let seq_len = 16usize;
    let per_class = (count / 4).max(10);
    let mut samples = Vec::with_capacity(per_class * 4);

    for class_idx in 0..4usize {
        for _ in 0..per_class {
            let phase = rng.uniform(0.0, 2.0 * std::f64::consts::PI);
            let spike_pos = rng.usize_range(seq_len - 2) + 1;
            let amp = 1.0 + rng.uniform(-amp_jitter, amp_jitter);
            let mut features = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let u = t as f64 / seq_len as f64;
                let base = match class_idx {
                    0 => (2.0 * std::f64::consts::PI * 2.0 * u + phase).sin(),
                    1 => {
                        let s = (2.0 * std::f64::consts::PI * 2.0 * u + phase).sin();
                        if s >= 0.0 { 1.0 } else { -1.0 }
                    }
                    2 => (2.0 * std::f64::consts::PI * (1.0 + 3.5 * u) * u + phase).sin(),
                    _ => {
                        if t == spike_pos {
                            1.8
                        } else if t == spike_pos + 1 {
                            -1.4
                        } else {
                            0.0
                        }
                    }
                };
                features.push(amp * base + rng.normal() * noise_std);
            }
            samples.push(Sample {
                features,
                label: class_idx,
            });
        }
    }
    rng.shuffle(&mut samples);
    samples
}

/// Builds the 4-experience Bitcoin PoW continual learning stream restricted strictly to
/// training half-space nonces (`(nonce & 0x8000_0000) == 0`).
fn build_disjoint_btc_continual_stream(
    n_samples_per_exp: usize,
    difficulty_bits: u32,
    seed: u64,
) -> (Vec<BtcExperience>, Vec<u32>) {
    let diff = difficulty_bits.clamp(4, 20);
    let specs: [(&str, u32, usize, bool); 4] = [
        ("Exp0: R=4 Template A (h=1000)", 1000, 4, false),
        ("Exp1: R=4 Template B (h=2000)", 2000, 4, false),
        ("Exp2: R=5 Template C (h=3000)", 3000, 5, false),
        ("Exp3: Full64 SHA-256d D (h=4000)", 4000, 64, true),
    ];

    let mut stream = Vec::with_capacity(specs.len());
    let mut all_nonces = Vec::new();
    for (id, &(name, height, rounds, use_double)) in specs.iter().enumerate() {
        let mut template = BlockHeader::build_candidate_template(height, diff, seed ^ 0x1111_0004);
        template.timestamp = (template.timestamp & !0x0f) | (((id as u32) * 5) & 0x0f);
        let midstate = sha256_header_midstate(&template.serialize_80());
        let mut mid_bytes = [0u8; 32];
        for (i, &w) in midstate.iter().enumerate() {
            mid_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let exp_seed = (seed ^ 0x1111_0004)
            .wrapping_add(((id as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let (mut all_samples, nonces) =
            sample_btc_halfspace(&template, rounds, use_double, n_samples_per_exp, false, exp_seed);
        all_nonces.extend(nonces);

        let split = ((all_samples.len() * 75) / 100)
            .max(1)
            .min(all_samples.len().saturating_sub(1));
        let test = all_samples.split_off(split);
        let train = all_samples;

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
    (stream, all_nonces)
}

/// Constructs the strictly separated `(TrainValBundle, UnseenHoldoutSuite)` pair.
/// Verifies zero Bitcoin nonce overlap before returning.
pub fn build_disjoint_benchmarks(
    difficulty_bits: u32,
    seed: u64,
) -> Result<(TrainValBundle, UnseenHoldoutSuite), String> {
    let manifold = Dataset::generate(TaskKind::Spirals, seed ^ 0x1111_0001);
    let bitlogic = Dataset::generate(TaskKind::BitLogic, seed ^ 0x1111_0002);
    let waveforms = Dataset::generate(TaskKind::Waveforms, seed ^ 0x1111_0003);

    let (btc_stream, btc_stream_nonces) = build_disjoint_btc_continual_stream(180, difficulty_bits, seed);
    let btc_r4_template = btc_stream[0].template;

    // Dedicated balanced R=4 train + inner-val splits strictly in lower half-space (MSB == 0).
    let (mut btc_all_trainval, mut btc_all_nonces) =
        sample_btc_halfspace(&btc_r4_template, 4, false, 320, false, seed ^ 0x1111_0004);
    let split = ((btc_all_trainval.len() * 75) / 100)
        .max(2)
        .min(btc_all_trainval.len().saturating_sub(2));
    let btc_r4_val = btc_all_trainval.split_off(split);
    let btc_r4_train = btc_all_trainval;
    let btc_val_nonces = btc_all_nonces.split_off(split);
    let btc_train_nonces = btc_all_nonces;

    // Immutable Canonical Unseen Holdout Suite (strictly separate seeds & MSB == 1 nonces).
    let manifold_unseen = generate_unseen_spirals(300, seed ^ 0xD00D_F001, 0.0, 0.14);
    let bitlogic_unseen = generate_unseen_bitlogic(300, seed ^ 0xD00D_F002, 0.16);
    let waveforms_unseen = generate_unseen_waveforms(300, seed ^ 0xD00D_F003, 0.0, 0.16);
    let (btc_r4_unseen, btc_unseen_nonces) =
        sample_btc_halfspace(&btc_r4_template, 4, false, 200, true, seed ^ 0xD00D_F004);

    let mut all_train_nonces = Vec::with_capacity(
        btc_train_nonces.len() + btc_val_nonces.len() + btc_stream_nonces.len(),
    );
    all_train_nonces.extend_from_slice(&btc_train_nonces);
    all_train_nonces.extend_from_slice(&btc_val_nonces);
    all_train_nonces.extend_from_slice(&btc_stream_nonces);
    verify_disjoint_btc_nonces(&all_train_nonces, &btc_unseen_nonces)?;

    Ok((
        TrainValBundle {
            manifold,
            bitlogic,
            waveforms,
            btc_r4_template,
            btc_r4_train,
            btc_r4_val,
            btc_train_nonces,
            btc_val_nonces,
            btc_stream,
            btc_stream_nonces,
        },
        UnseenHoldoutSuite {
            manifold_unseen,
            bitlogic_unseen,
            waveforms_unseen,
            btc_r4_template,
            btc_r4_unseen,
            btc_unseen_nonces,
            shinka_unseen_seed: seed ^ 0xD00D_8000,
        },
    ))
}

/// Builds a fresh per-generation novel unseen challenge (fresh perturbed spirals,
/// noisy bitlogic, amplitude/phase-shifted waveforms, and fresh generation-unique `MSB == 1`
/// unseen `R=4` nonces on `btc_r4_template`).
pub fn build_novel_unseen_challenge(
    generation: usize,
    btc_r4_template: &BlockHeader,
    seed: u64,
) -> NovelUnseenChallenge {
    let gen_seed = seed
        ^ 0x907E_1000_0000
        ^ ((generation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let small_angle = ((generation as f64) * 0.45).sin() * 0.06;
    let manifold_novel = generate_unseen_spirals(120, gen_seed ^ 0x1, small_angle, 0.16);
    let bitlogic_novel = generate_unseen_bitlogic(120, gen_seed ^ 0x2, 0.20);
    let waveforms_novel = generate_unseen_waveforms(120, gen_seed ^ 0x3, 0.08, 0.18);

    let (btc_novel_r4_unseen, btc_novel_nonces) =
        sample_btc_halfspace(btc_r4_template, 4, false, 100, true, gen_seed ^ 0x5);

    NovelUnseenChallenge {
        generation,
        manifold_novel,
        bitlogic_novel,
        waveforms_novel,
        btc_novel_r4_unseen,
        btc_novel_nonces,
    }
}

/// Evaluates a [`NeuralModel`] strictly on unseen samples, verifying that EVERY predicted
/// logit is finite. Returns `Ok((accuracy, cross_entropy_loss))`.
pub fn evaluate_model_unseen(
    model: &NeuralModel,
    samples: &[Sample],
) -> Result<(f64, f64), String> {
    if samples.is_empty() {
        return Err("cannot evaluate model on empty unseen sample slice".to_string());
    }
    let mut correct = 0usize;
    let mut loss_sum = 0.0;
    for (idx, s) in samples.iter().enumerate() {
        let logits = model.predict_logits(&s.features);
        if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "Tier-0 finiteness violation: non-finite or empty logits on unseen sample {idx}"
            ));
        }
        let probs = softmax(&logits);
        if !probs.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "Tier-0 finiteness violation: non-finite softmax probs on unseen sample {idx}"
            ));
        }
        let pred = argmax(&probs);
        if pred == s.label {
            correct += 1;
        }
        let p_true = probs.get(s.label).copied().unwrap_or(1e-12).max(1e-12);
        loss_sum += -p_true.ln();
    }
    let n = samples.len() as f64;
    let acc = correct as f64 / n;
    let loss = loss_sum / n;
    if !acc.is_finite() || !loss.is_finite() {
        return Err("Tier-0 finiteness violation: non-finite aggregate unseen score".to_string());
    }
    Ok((acc, loss))
}

/// Evaluates all 4 domain champions + NEAT + ShinkaEvolve policy on the immutable
/// [`UnseenHoldoutSuite`] and combines with continual-learning and verified full-64 BTC stats.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_unseen_suite(
    manifold_model: &NeuralModel,
    bitlogic_model: &NeuralModel,
    waveforms_model: &NeuralModel,
    btc_model: &NeuralModel,
    neat_champ: &NeatGenome,
    shinka_policy: &SearchPolicyProgram,
    suite: &UnseenHoldoutSuite,
    avalanche_avg_accuracy: f64,
    avalanche_avg_forgetting: f64,
    avalanche_forgetting_reduction: f64,
    avalanche_bwt: f64,
    full64_blocks_verified: usize,
    full64_avg_attempts: f64,
    full64_bf_avg_attempts: f64,
    full64_hashes_per_sec: f64,
    full64_bf_hashes_per_sec: f64,
) -> Result<UnseenSuiteScores, String> {
    let (manifold_unseen_acc, manifold_unseen_loss) =
        evaluate_model_unseen(manifold_model, &suite.manifold_unseen)?;
    let (bitlogic_unseen_acc, bitlogic_unseen_loss) =
        evaluate_model_unseen(bitlogic_model, &suite.bitlogic_unseen)?;
    let (waveforms_unseen_acc, waveforms_unseen_loss) =
        evaluate_model_unseen(waveforms_model, &suite.waveforms_unseen)?;
    let (btc_r4_neural_unseen_acc, btc_r4_neural_unseen_loss) =
        evaluate_model_unseen(btc_model, &suite.btc_r4_unseen)?;

    // Verify NEAT outputs are strictly finite on every unseen BTC sample.
    for (idx, s) in suite.btc_r4_unseen.iter().enumerate() {
        let out = neat_champ.evaluate(&s.features);
        if out.is_empty() || !out.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite NEAT output on unseen BTC sample {idx}"));
        }
    }
    let (_, btc_r4_neat_unseen_acc, btc_r4_neat_unseen_loss) =
        evaluate_genome_binary(neat_champ, &suite.btc_r4_unseen);

    let (shinka_unseen_hit_rate, shinka_unseen_enrichment) = evaluate_policy_on_unseen_nonces(
        shinka_policy,
        btc_model,
        neat_champ,
        &suite.btc_r4_template,
        8,
        suite.shinka_unseen_seed,
    );

    let mut scores = UnseenSuiteScores {
        manifold_unseen_acc,
        manifold_unseen_loss,
        bitlogic_unseen_acc,
        bitlogic_unseen_loss,
        waveforms_unseen_acc,
        waveforms_unseen_loss,
        btc_r4_neural_unseen_acc,
        btc_r4_neural_unseen_loss,
        btc_r4_neat_unseen_acc,
        btc_r4_neat_unseen_loss,
        shinka_unseen_hit_rate,
        shinka_unseen_enrichment,
        avalanche_avg_accuracy,
        avalanche_avg_forgetting,
        avalanche_forgetting_reduction,
        avalanche_bwt,
        full64_blocks_verified,
        full64_avg_attempts,
        full64_bf_avg_attempts,
        full64_hashes_per_sec,
        full64_bf_hashes_per_sec,
        composite_unseen_score: 0.0,
    };
    scores.composite_unseen_score = scores.compute_composite();
    Ok(scores)
}

/// Evaluates all 4 domain models + NEAT + ShinkaEvolve policy strictly on the
/// **Inner-Validation Splits** (`train_bundle.*.val` and `MSB == 0` Bitcoin nonces).
///
/// Used exclusively by Self-Diagnosis and selection so the Independent Unseen Holdout Suite
/// remains 100% read-only with zero feedback leakage across generations!
#[allow(clippy::too_many_arguments)]
pub fn evaluate_inner_val_suite(
    manifold_model: &NeuralModel,
    bitlogic_model: &NeuralModel,
    waveforms_model: &NeuralModel,
    btc_model: &NeuralModel,
    neat_champ: &NeatGenome,
    shinka_policy: &SearchPolicyProgram,
    train_bundle: &TrainValBundle,
    inner_val_seed: u64,
    avalanche_avg_accuracy: f64,
    avalanche_avg_forgetting: f64,
    avalanche_forgetting_reduction: f64,
    avalanche_bwt: f64,
    full64_blocks_verified: usize,
    full64_avg_attempts: f64,
    full64_bf_avg_attempts: f64,
    full64_hashes_per_sec: f64,
    full64_bf_hashes_per_sec: f64,
) -> Result<UnseenSuiteScores, String> {
    let (manifold_acc, manifold_loss) =
        evaluate_model_unseen(manifold_model, &train_bundle.manifold.val)?;
    let (bitlogic_acc, bitlogic_loss) =
        evaluate_model_unseen(bitlogic_model, &train_bundle.bitlogic.val)?;
    let (waveforms_acc, waveforms_loss) =
        evaluate_model_unseen(waveforms_model, &train_bundle.waveforms.val)?;
    let (btc_neural_acc, btc_neural_loss) =
        evaluate_model_unseen(btc_model, &train_bundle.btc_r4_val)?;

    for (idx, s) in train_bundle.btc_r4_val.iter().enumerate() {
        let out = neat_champ.evaluate(&s.features);
        if out.is_empty() || !out.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite NEAT output on inner-val BTC sample {idx}"));
        }
    }
    let (_, btc_neat_acc, btc_neat_loss) =
        evaluate_genome_binary(neat_champ, &train_bundle.btc_r4_val);

    let (shinka_hr, shinka_enr) = evaluate_policy_on_inner_val_nonces(
        shinka_policy,
        btc_model,
        neat_champ,
        &train_bundle.btc_r4_template,
        8,
        inner_val_seed,
    );

    let mut scores = UnseenSuiteScores {
        manifold_unseen_acc: manifold_acc,
        manifold_unseen_loss: manifold_loss,
        bitlogic_unseen_acc: bitlogic_acc,
        bitlogic_unseen_loss: bitlogic_loss,
        waveforms_unseen_acc: waveforms_acc,
        waveforms_unseen_loss: waveforms_loss,
        btc_r4_neural_unseen_acc: btc_neural_acc,
        btc_r4_neural_unseen_loss: btc_neural_loss,
        btc_r4_neat_unseen_acc: btc_neat_acc,
        btc_r4_neat_unseen_loss: btc_neat_loss,
        shinka_unseen_hit_rate: shinka_hr,
        shinka_unseen_enrichment: shinka_enr,
        avalanche_avg_accuracy,
        avalanche_avg_forgetting,
        avalanche_forgetting_reduction,
        avalanche_bwt,
        full64_blocks_verified,
        full64_avg_attempts,
        full64_bf_avg_attempts,
        full64_hashes_per_sec,
        full64_bf_hashes_per_sec,
        composite_unseen_score: 0.0,
    };
    scores.composite_unseen_score = scores.compute_composite();
    Ok(scores)
}

/// Evaluates all 4 promoted models on a fresh per-generation [`NovelUnseenChallenge`].
pub fn evaluate_novel_unseen_challenge(
    manifold_model: &NeuralModel,
    bitlogic_model: &NeuralModel,
    waveforms_model: &NeuralModel,
    btc_model: &NeuralModel,
    challenge: &NovelUnseenChallenge,
) -> Result<NovelUnseenScores, String> {
    let (manifold_acc, _) = evaluate_model_unseen(manifold_model, &challenge.manifold_novel)?;
    let (bitlogic_acc, _) = evaluate_model_unseen(bitlogic_model, &challenge.bitlogic_novel)?;
    let (waveforms_acc, _) = evaluate_model_unseen(waveforms_model, &challenge.waveforms_novel)?;
    let (btc_r4_acc, _) = evaluate_model_unseen(btc_model, &challenge.btc_novel_r4_unseen)?;
    let mean_novel_acc = 0.25 * (manifold_acc + bitlogic_acc + waveforms_acc + btc_r4_acc);
    Ok(NovelUnseenScores {
        manifold_acc,
        bitlogic_acc,
        waveforms_acc,
        btc_r4_acc,
        mean_novel_acc,
    })
}

/// Helper to build a [`Dataset`] view wrapping `(train, val)` for `SwarmSortEngine`
/// while NEVER placing any unseen holdout samples into `Dataset.test` (uses `val` copy
/// as internal test slot so unseen holdouts stay 100% untouched!).
pub fn make_leak_free_btc_dataset(train: &[Sample], val: &[Sample]) -> Dataset {
    Dataset {
        name: "Bitcoin R=4 PoW (MSB=0 Training Half-Space)".to_string(),
        input_dim: crate::btc_pow::BTC_POW_FEATURE_DIM,
        num_classes: 2,
        class_names: vec!["miss".to_string(), "hit".to_string()],
        norm_mean: vec![0.0; crate::btc_pow::BTC_POW_FEATURE_DIM],
        norm_std: vec![1.0; crate::btc_pow::BTC_POW_FEATURE_DIM],
        train: train.to_vec(),
        val: val.to_vec(),
        test: val.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::BTC_POW_FEATURE_DIM;
    use crate::model::{Activation, HyperParams};
    use crate::neat::{NeatConfig, NeatEngine};
    use crate::shinka_evolve::StrideMode;

    #[test]
    fn btc_train_and_unseen_nonces_are_mathematically_disjoint() {
        let (train_bundle, unseen_suite) = build_disjoint_benchmarks(12, 42).expect("build benchmarks");
        assert_eq!(unseen_suite.manifold_unseen.len(), 300);
        assert_eq!(unseen_suite.bitlogic_unseen.len(), 300);
        assert_eq!(unseen_suite.waveforms_unseen.len(), 300);
        assert_eq!(unseen_suite.btc_r4_unseen.len(), 200);

        let mut all_train = Vec::new();
        all_train.extend_from_slice(&train_bundle.btc_train_nonces);
        all_train.extend_from_slice(&train_bundle.btc_val_nonces);
        all_train.extend_from_slice(&train_bundle.btc_stream_nonces);
        verify_disjoint_btc_nonces(&all_train, &unseen_suite.btc_unseen_nonces).unwrap();

        // Fresh novel challenge nonces must also be strictly disjoint (MSB == 1).
        let novel = build_novel_unseen_challenge(1, &train_bundle.btc_r4_template, 42);
        verify_disjoint_btc_nonces(&all_train, &novel.btc_novel_nonces).unwrap();
        assert_eq!(novel.btc_novel_r4_unseen.len(), 100);

        // Verify violation detector catches any leaked nonce immediately.
        assert!(verify_disjoint_btc_nonces(&[0x8000_0001], &[0x8000_0002]).is_err());
        assert!(verify_disjoint_btc_nonces(&[0x0000_0001], &[0x0000_0002]).is_err());
    }

    #[test]
    fn unseen_suite_evaluation_is_deterministic_and_bounded() {
        let (train_bundle, unseen_suite) = build_disjoint_benchmarks(10, 99).unwrap();
        let mut rng = Rng::new(99);
        let m_man = NeuralModel::new_seed(0, 2, 6, 3, Activation::Tanh, HyperParams::default(), &mut rng);
        let m_bit = NeuralModel::new_seed(1, 5, 6, 4, Activation::Tanh, HyperParams::default(), &mut rng);
        let m_wav = NeuralModel::new_seed(2, 16, 6, 4, Activation::Tanh, HyperParams::default(), &mut rng);
        let m_btc = NeuralModel::new_seed(
            3,
            BTC_POW_FEATURE_DIM,
            6,
            2,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let neat = NeatEngine::new(NeatConfig {
            pop_size: 12,
            generations: 2,
            seed: 99,
            ..NeatConfig::default()
        })
        .evolve(BTC_POW_FEATURE_DIM, &train_bundle.btc_r4_train, &train_bundle.btc_r4_val)
        .champion;

        let pol = SearchPolicyProgram {
            id: 1,
            island_id: 0,
            generation: 0,
            parent_id: None,
            name: "test_pol".to_string(),
            w_gromo: 0.8,
            w_neat: 0.6,
            w_bit_balance: 0.0,
            exploration_eps: 0.05,
            stride_mode: StrideMode::GoldenRatioStride,
            batch_size: 16,
            rescore_top_k: 4,
            notes: String::new(),
            proposed_by: "test".to_string(),
            r4_hit_rate: 0.5,
            r4_enrichment: 1.0,
            full64_hashes_per_sec: 1000.0,
            full64_blocks_verified: 1,
            combined_score: 1.0,
            behavior_signature: Vec::new(),
            novelty_distance: 1.0,
            children_spawned: 0,
        };

        let s1 = evaluate_unseen_suite(
            &m_man, &m_bit, &m_wav, &m_btc, &neat, &pol, &unseen_suite,
            0.70, 0.05, 0.10, -0.02, 2, 1024.0, 1020.0, 50_000.0, 200_000.0,
        )
        .unwrap();
        let s2 = evaluate_unseen_suite(
            &m_man, &m_bit, &m_wav, &m_btc, &neat, &pol, &unseen_suite,
            0.70, 0.05, 0.10, -0.02, 2, 1024.0, 1020.0, 50_000.0, 200_000.0,
        )
        .unwrap();

        assert!((s1.composite_unseen_score - s2.composite_unseen_score).abs() < 1e-12);
        assert!((0.0..=1.0).contains(&s1.composite_unseen_score));
    }
}
