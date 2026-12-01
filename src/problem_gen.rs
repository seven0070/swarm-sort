//! Zero-Hardcoding Procedural Unseen Problem Generator & Blind Transfer Suite (`v2.0.0`).
//!
//! Generates diverse, well-conditioned, balanced classification problems of arbitrary
//! input dimensionality (`D in [4, 20]`) and class count (`K in [2, 5]`) across five
//! mathematically distinct concept families — with zero task-name hardcoding and strict
//! train-only z-score normalization so `inner_val` and `unseen_holdout` can never leak.

use std::f64::consts::PI;
use std::path::Path;

use crate::dataset::{Dataset, Sample};
use crate::model::ModelFamily;
use crate::rng::Rng;

const CONCEPT_SALT: u64 = 0xC0CE_9700_0001;
const CALIBRATION_SALT: u64 = 0xC0CE_9700_0002;
const TRAIN_SPLIT_SALT: u64 = 0xA110_0001;
const VAL_SPLIT_SALT: u64 = 0xB220_0002;
const UNSEEN_SPLIT_SALT: u64 = 0xD00D_F00D_3333;
const BLIND_SUITE_SALT: u64 = 0xB11D_7A57_CAFE_0001;

/// Mathematical concept families for procedurally synthesized classification problems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProceduralConceptFamily {
    RandomTeacherMlp,
    NonlinearRadialManifold,
    ModularParityInteraction,
    ShiftedTemporalSignal,
    PiecewisePolynomial,
}

impl ProceduralConceptFamily {
    pub fn name(self) -> &'static str {
        match self {
            Self::RandomTeacherMlp => "random_teacher_mlp",
            Self::NonlinearRadialManifold => "nonlinear_radial_manifold",
            Self::ModularParityInteraction => "modular_parity_interaction",
            Self::ShiftedTemporalSignal => "shifted_temporal_signal",
            Self::PiecewisePolynomial => "piecewise_polynomial",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "random_teacher_mlp" | "teacher_mlp" | "teacher" => Ok(Self::RandomTeacherMlp),
            "nonlinear_radial_manifold" | "radial_manifold" | "radial" | "manifold" => {
                Ok(Self::NonlinearRadialManifold)
            }
            "modular_parity_interaction" | "parity" | "modular_parity" => {
                Ok(Self::ModularParityInteraction)
            }
            "shifted_temporal_signal" | "temporal_signal" | "temporal" | "signal" => {
                Ok(Self::ShiftedTemporalSignal)
            }
            "piecewise_polynomial" | "polynomial" | "poly" => Ok(Self::PiecewisePolynomial),
            other => Err(format!("unknown procedural concept family '{other}'")),
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::RandomTeacherMlp,
            Self::NonlinearRadialManifold,
            Self::ModularParityInteraction,
            Self::ShiftedTemporalSignal,
            Self::PiecewisePolynomial,
        ]
    }
}

/// Complete specification for generating a deterministic procedural classification task.
#[derive(Clone, Debug)]
pub struct ProceduralTaskSpec {
    pub id: String,
    pub family: ProceduralConceptFamily,
    pub input_dim: usize,
    pub num_classes: usize,
    pub seed: u64,
    pub n_train: usize,
    pub n_val: usize,
    pub n_unseen: usize,
}

/// Purely data-driven statistical profile computed strictly from the `train` split only.
#[derive(Clone, Debug)]
pub struct DatasetProfile {
    pub input_dim: usize,
    pub num_classes: usize,
    pub n_train: usize,
    pub lag1_autocorr: f64,
    pub binary_fraction: f64,
    pub feature_variance_spread: f64,
}

impl DatasetProfile {
    /// Computes dataset statistics strictly from `train` samples and train-only `norm_std`.
    pub fn from_train_and_stds(
        train: &[Sample],
        norm_std: &[f64],
        input_dim: usize,
        num_classes: usize,
    ) -> Self {
        let n_train = train.len();
        if n_train == 0 || input_dim == 0 {
            return Self {
                input_dim,
                num_classes,
                n_train,
                lag1_autocorr: 0.0,
                binary_fraction: 0.0,
                feature_variance_spread: 0.0,
            };
        }

        // 1. Lag-1 autocorrelation along feature indices (detects 1D temporal structure).
        let lag1_autocorr = if input_dim >= 2 {
            let mut sum_corr = 0.0;
            let mut valid = 0usize;
            for s in train {
                if s.features.len() < input_dim {
                    continue;
                }
                let mean = s.features[..input_dim].iter().sum::<f64>() / input_dim as f64;
                let mut num = 0.0;
                let mut den_a = 0.0;
                let mut den_b = 0.0;
                for t in 0..(input_dim - 1) {
                    let a = s.features[t] - mean;
                    let b = s.features[t + 1] - mean;
                    num += a * b;
                    den_a += a * a;
                    den_b += b * b;
                }
                let denom = (den_a * den_b).sqrt();
                if denom > 1e-12 && num.is_finite() {
                    sum_corr += (num / denom).clamp(-1.0, 1.0);
                    valid += 1;
                }
            }
            if valid > 0 {
                sum_corr / valid as f64
            } else {
                0.0
            }
        } else {
            0.0
        };

        // 2. Affine-invariant bimodal/binary feature fraction (2-means explained variance R^2 > 0.86).
        let mut binary_cols = 0usize;
        for j in 0..input_dim {
            let mut mean = 0.0;
            for s in train {
                mean += s.features[j];
            }
            mean /= n_train as f64;

            let mut low_sum = 0.0;
            let mut low_cnt = 0usize;
            let mut high_sum = 0.0;
            let mut high_cnt = 0usize;
            let mut total_var = 0.0;
            for s in train {
                let v = s.features[j];
                let d = v - mean;
                total_var += d * d;
                if v < mean {
                    low_sum += v;
                    low_cnt += 1;
                } else {
                    high_sum += v;
                    high_cnt += 1;
                }
            }
            if total_var > 1e-12 && low_cnt > 0 && high_cnt > 0 {
                let m_low = low_sum / low_cnt as f64;
                let m_high = high_sum / high_cnt as f64;
                let mut within_var = 0.0;
                for s in train {
                    let v = s.features[j];
                    let c = if v < mean { m_low } else { m_high };
                    let d = v - c;
                    within_var += d * d;
                }
                let r2 = 1.0 - (within_var / total_var);
                if r2.is_finite() && r2 > 0.86 {
                    binary_cols += 1;
                }
            }
        }
        let binary_fraction = binary_cols as f64 / input_dim as f64;

        // 3. Coefficient of variation of raw train feature variances.
        let feature_variance_spread = if norm_std.len() >= input_dim {
            let vars: Vec<f64> = norm_std[..input_dim]
                .iter()
                .map(|&sd| if sd.is_finite() { sd * sd } else { 1.0 })
                .collect();
            let mean_v = vars.iter().sum::<f64>() / input_dim as f64;
            if mean_v > 1e-12 {
                let var_of_vars = vars
                    .iter()
                    .map(|&v| {
                        let d = v - mean_v;
                        d * d
                    })
                    .sum::<f64>()
                    / input_dim as f64;
                (var_of_vars.sqrt() / mean_v).max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        Self {
            input_dim,
            num_classes,
            n_train,
            lag1_autocorr,
            binary_fraction,
            feature_variance_spread,
        }
    }

    /// Suggests an initial architecture family purely from train-split data statistics
    /// (zero task-name inspection).
    pub fn suggest_initial_family(&self) -> ModelFamily {
        if self.lag1_autocorr > 0.35 && self.input_dim >= 8 {
            ModelFamily::Conv1d
        } else if self.binary_fraction > 0.6 {
            ModelFamily::Moe
        } else {
            ModelFamily::Mlp
        }
    }
}

/// A self-contained procedural classification task with strictly isolated `unseen_holdout`.
#[derive(Clone, Debug)]
pub struct ProceduralProblem {
    pub spec: ProceduralTaskSpec,
    pub profile: DatasetProfile,
    /// Contains strictly `train` and `val` (`test` mirrors `val` so trainers never see `unseen_holdout`).
    pub train_val_dataset: Dataset,
    /// Completely untouched unseen holdout normalized strictly using `train` mean/std.
    pub unseen_holdout: Vec<Sample>,
}

/// Generates a complete zero-leakage procedural problem from `spec`.
pub fn generate_procedural_problem(mut spec: ProceduralTaskSpec) -> ProceduralProblem {
    spec.input_dim = spec.input_dim.clamp(4, 20);
    spec.num_classes = spec.num_classes.clamp(2, 5);
    spec.n_train = spec.n_train.max(spec.num_classes * 8);
    spec.n_val = spec.n_val.max(spec.num_classes * 4);
    spec.n_unseen = spec.n_unseen.max(spec.num_classes * 6);

    let concept = ConceptInstance::build(&spec);

    let mut rng_train = Rng::new(spec.seed ^ TRAIN_SPLIT_SALT);
    let mut rng_val = Rng::new(spec.seed ^ VAL_SPLIT_SALT);
    let mut rng_unseen = Rng::new(spec.seed ^ UNSEEN_SPLIT_SALT);

    let mut train = concept.sample_balanced_split(spec.n_train, &mut rng_train);
    let mut inner_val = concept.sample_balanced_split(spec.n_val, &mut rng_val);
    let mut unseen_holdout = concept.sample_balanced_split(spec.n_unseen, &mut rng_unseen);

    // Fit z-score normalization STRICTLY on train ONLY.
    let (norm_mean, norm_std) = fit_train_zscore(&train, spec.input_dim);
    apply_zscore(&mut train, &norm_mean, &norm_std);
    apply_zscore(&mut inner_val, &norm_mean, &norm_std);
    apply_zscore(&mut unseen_holdout, &norm_mean, &norm_std);

    // Compute DatasetProfile STRICTLY on train ONLY.
    let profile =
        DatasetProfile::from_train_and_stds(&train, &norm_std, spec.input_dim, spec.num_classes);

    let class_names: Vec<String> = (0..spec.num_classes).map(|c| format!("class_{c}")).collect();
    let train_val_dataset = Dataset {
        name: format!(
            "Procedural[{}] ({}, {}D->{}C)",
            spec.id,
            spec.family.name(),
            spec.input_dim,
            spec.num_classes
        ),
        input_dim: spec.input_dim,
        num_classes: spec.num_classes,
        class_names,
        norm_mean,
        norm_std,
        train,
        test: inner_val.clone(),
        val: inner_val,
    };

    ProceduralProblem {
        spec,
        profile,
        train_val_dataset,
        unseen_holdout,
    }
}

/// Generates a diverse 4-task evolution curriculum spanning distinct procedural concept families
/// and arbitrary dimensions.
pub fn generate_evolution_curriculum(seed: u64) -> Vec<ProceduralProblem> {
    let mut rng = Rng::new(seed ^ 0xE010_C001_5EED);
    let fourth_family = if rng.next_u64() % 2 == 0 {
        ProceduralConceptFamily::RandomTeacherMlp
    } else {
        ProceduralConceptFamily::PiecewisePolynomial
    };

    let specs = vec![
        ProceduralTaskSpec {
            id: format!("curr_radial_{seed:x}"),
            family: ProceduralConceptFamily::NonlinearRadialManifold,
            input_dim: 6 + rng.usize_range(5), // 6..=10
            num_classes: 3,
            seed: rng.next_u64(),
            n_train: 240,
            n_val: 84,
            n_unseen: 150,
        },
        ProceduralTaskSpec {
            id: format!("curr_parity_{seed:x}"),
            family: ProceduralConceptFamily::ModularParityInteraction,
            input_dim: 6 + rng.usize_range(5), // 6..=10
            num_classes: 4,
            seed: rng.next_u64(),
            n_train: 240,
            n_val: 84,
            n_unseen: 160,
        },
        ProceduralTaskSpec {
            id: format!("curr_temporal_{seed:x}"),
            family: ProceduralConceptFamily::ShiftedTemporalSignal,
            input_dim: 12 + rng.usize_range(5), // 12..=16
            num_classes: 4,
            seed: rng.next_u64(),
            n_train: 240,
            n_val: 84,
            n_unseen: 160,
        },
        ProceduralTaskSpec {
            id: format!("curr_poly_teacher_{seed:x}"),
            family: fourth_family,
            input_dim: 8 + rng.usize_range(7), // 8..=14
            num_classes: 3 + rng.usize_range(2), // 3..=4
            seed: rng.next_u64(),
            n_train: 240,
            n_val: 84,
            n_unseen: 150,
        },
    ];

    specs.into_iter().map(generate_procedural_problem).collect()
}

/// Generates `count` completely unseen blind transfer tasks from a cryptographically isolated
/// holdout salt (`master_seed ^ 0xB11D_7A57_CAFE_0001`) with fresh unseen dimensions (`D in [5, 20]`),
/// fresh class counts (`K in [2, 5]`), and fresh concept parameters never seen during evolution.
pub fn generate_blind_transfer_suite(master_seed: u64, count: usize) -> Vec<ProceduralProblem> {
    let mut rng = Rng::new(master_seed ^ BLIND_SUITE_SALT);
    let families = ProceduralConceptFamily::all();
    let mut suite = Vec::with_capacity(count);

    for idx in 0..count {
        let family = families[idx % families.len()];
        let input_dim = match family {
            ProceduralConceptFamily::ShiftedTemporalSignal => 10 + rng.usize_range(11), // 10..=20
            _ => 5 + rng.usize_range(16),                                               // 5..=20
        };
        let num_classes = 2 + rng.usize_range(4); // 2..=5
        let task_seed = rng.next_u64() ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let spec = ProceduralTaskSpec {
            id: format!("blind_{idx}_{}", family.name()),
            family,
            input_dim,
            num_classes,
            seed: task_seed,
            n_train: 240,
            n_val: 80,
            n_unseen: 160,
        };
        suite.push(generate_procedural_problem(spec));
    }

    suite
}

/// Wraps any arbitrary user-supplied CSV dataset into a zero-leakage [`ProceduralProblem`].
/// `Dataset::from_csv` fits z-score normalization strictly on the 60% train split; this wrapper
/// isolates the untouched 20% test split as `unseen_holdout` and mirrors `val` into `test`.
pub fn load_arbitrary_csv_problem(path: &Path, seed: u64) -> Result<ProceduralProblem, String> {
    let mut ds = Dataset::from_csv(path, seed)?;
    let unseen_holdout = ds.test.clone();
    ds.test = ds.val.clone();

    let profile = DatasetProfile::from_train_and_stds(
        &ds.train,
        &ds.norm_std,
        ds.input_dim,
        ds.num_classes,
    );

    let file_label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("custom_csv")
        .to_string();

    let spec = ProceduralTaskSpec {
        id: format!("csv:{file_label}"),
        family: ProceduralConceptFamily::RandomTeacherMlp,
        input_dim: ds.input_dim,
        num_classes: ds.num_classes,
        seed,
        n_train: ds.train.len(),
        n_val: ds.val.len(),
        n_unseen: unseen_holdout.len(),
    };

    Ok(ProceduralProblem {
        spec,
        profile,
        train_val_dataset: ds,
        unseen_holdout,
    })
}

fn fit_train_zscore(train: &[Sample], input_dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; input_dim];
    let mut std = vec![1.0; input_dim];
    if train.is_empty() || input_dim == 0 {
        return (mean, std);
    }
    let inv_n = 1.0 / train.len() as f64;
    for s in train {
        for j in 0..input_dim {
            mean[j] += s.features[j];
        }
    }
    for m in &mut mean {
        *m *= inv_n;
    }
    let mut var = vec![0.0; input_dim];
    for s in train {
        for j in 0..input_dim {
            let d = s.features[j] - mean[j];
            var[j] += d * d;
        }
    }
    for j in 0..input_dim {
        let sd = (var[j] * inv_n).sqrt();
        std[j] = if sd.is_finite() && sd > 1e-6 { sd } else { 1.0 };
    }
    (mean, std)
}

fn apply_zscore(samples: &mut [Sample], mean: &[f64], std: &[f64]) {
    let dim = mean.len().min(std.len());
    for s in samples {
        for j in 0..dim.min(s.features.len()) {
            let v = (s.features[j] - mean[j]) / std[j];
            s.features[j] = if v.is_finite() { v } else { 0.0 };
        }
    }
}

fn generate_orthonormal_basis(dim: usize, rank: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
    let r = rank.min(dim);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(r);
    for _ in 0..r {
        for _attempt in 0..32 {
            let mut v: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();
            for prev in &basis {
                let dot: f64 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                    *vi -= dot * pi;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-6 {
                for vi in &mut v {
                    *vi /= norm;
                }
                basis.push(v);
                break;
            }
        }
    }
    while basis.len() < r {
        let idx = basis.len();
        let mut e = vec![0.0; dim];
        e[idx % dim] = 1.0;
        basis.push(e);
    }
    basis
}

fn balanced_quotas(total: usize, num_classes: usize) -> Vec<usize> {
    let base = total / num_classes;
    let rem = total % num_classes;
    (0..num_classes)
        .map(|c| base + usize::from(c < rem))
        .collect()
}

enum ConceptInstance {
    TeacherMlp {
        dim: usize,
        num_classes: usize,
        hidden: usize,
        feat_scales: Vec<f64>,
        w1: Vec<f64>,
        b1: Vec<f64>,
        w2: Vec<f64>,
        b2: Vec<f64>,
    },
    RadialManifold {
        dim: usize,
        num_classes: usize,
        basis: Vec<Vec<f64>>,
        feat_scales: Vec<f64>,
        twist: f64,
        phase_offset: f64,
    },
    ModularParity {
        dim: usize,
        num_classes: usize,
        channel_group: Vec<Option<usize>>,
        channel_sign: Vec<f64>,
        class_signatures: Vec<[u8; 4]>,
    },
    TemporalSignal {
        dim: usize,
        num_classes: usize,
        base_freq: f64,
        morph_order: Vec<usize>,
    },
    PiecewisePoly {
        dim: usize,
        num_classes: usize,
        basis: Vec<Vec<f64>>,
        feat_scales: Vec<f64>,
        /// Two regimes (`reg=0`, `reg=1`) x `num_classes` x 9 polynomial coeffs over latent `(z0, z1, z2)`.
        coeffs: Vec<Vec<[f64; 9]>>,
        offsets: Vec<f64>,
    },
}

impl ConceptInstance {
    fn build(spec: &ProceduralTaskSpec) -> Self {
        let mut crng = Rng::new(spec.seed ^ CONCEPT_SALT);
        let dim = spec.input_dim;
        let k = spec.num_classes;

        match spec.family {
            ProceduralConceptFamily::RandomTeacherMlp => {
                let hidden = 8usize;
                let feat_scales: Vec<f64> = (0..dim).map(|_| crng.uniform(0.6, 2.2)).collect();
                let s1 = (2.4 / dim as f64).sqrt();
                let w1: Vec<f64> = (0..hidden * dim).map(|_| crng.normal() * s1).collect();
                let b1: Vec<f64> = (0..hidden).map(|_| crng.uniform(-0.4, 0.4)).collect();
                let s2 = (2.8 / hidden as f64).sqrt();
                let w2: Vec<f64> = (0..k * hidden).map(|_| crng.normal() * s2).collect();
                let mut b2 = vec![0.0; k];

                // Calibrate output biases on an independent calibration draw so every class is balanced.
                let mut cal_rng = Rng::new(spec.seed ^ CALIBRATION_SALT);
                let mut mean_logits = vec![0.0; k];
                let n_cal = 512usize;
                for _ in 0..n_cal {
                    let z: Vec<f64> = (0..dim).map(|_| cal_rng.normal()).collect();
                    let logits = eval_teacher_logits(&z, dim, hidden, k, &w1, &b1, &w2, &b2);
                    for c in 0..k {
                        mean_logits[c] += logits[c];
                    }
                }
                for c in 0..k {
                    b2[c] = -(mean_logits[c] / n_cal as f64);
                }

                // Refine bias offsets via 12 soft frequency-balancing steps.
                for _ in 0..12 {
                    let mut counts = vec![0usize; k];
                    for _ in 0..256 {
                        let z: Vec<f64> = (0..dim).map(|_| cal_rng.normal()).collect();
                        let logits = eval_teacher_logits(&z, dim, hidden, k, &w1, &b1, &w2, &b2);
                        let lbl = argmax_slice(&logits);
                        counts[lbl] += 1;
                    }
                    let target = 256.0 / k as f64;
                    for c in 0..k {
                        let err = (target - counts[c] as f64) / target;
                        b2[c] += 0.25 * err;
                    }
                }

                Self::TeacherMlp {
                    dim,
                    num_classes: k,
                    hidden,
                    feat_scales,
                    w1,
                    b1,
                    w2,
                    b2,
                }
            }
            ProceduralConceptFamily::NonlinearRadialManifold => {
                let basis = generate_orthonormal_basis(dim, 3, &mut crng);
                let feat_scales: Vec<f64> = (0..dim).map(|_| crng.uniform(0.7, 1.9)).collect();
                let twist = crng.uniform(3.0, 4.4);
                let phase_offset = crng.uniform(0.0, 2.0 * PI);
                Self::RadialManifold {
                    dim,
                    num_classes: k,
                    basis,
                    feat_scales,
                    twist,
                    phase_offset,
                }
            }
            ProceduralConceptFamily::ModularParityInteraction => {
                // Partition channels into 4 latent binary groups (randomly permuted) + optional 1-2 distractors.
                let mut indices: Vec<usize> = (0..dim).collect();
                crng.shuffle(&mut indices);
                let distractor_count = if dim >= 10 {
                    2
                } else if dim >= 6 {
                    1
                } else {
                    0
                };
                let active_channels = dim - distractor_count;
                let mut channel_group = vec![None; dim];
                let mut channel_sign = vec![1.0; dim];
                for (pos, &ch) in indices.iter().enumerate() {
                    if pos < active_channels {
                        channel_group[ch] = Some(pos % 4);
                    }
                    channel_sign[ch] = if crng.next_u64() % 2 == 0 { 1.0 } else { -1.0 };
                }

                // Build balanced nonlinear XOR class signatures over 4 logical bits (b0, b1, b2, b3).
                // Every class is composed of bit states where single-bit marginals are strictly balanced!
                let mut signatures: Vec<[u8; 4]> = Vec::new();
                for mask in 0u8..16u8 {
                    let b = [
                        mask & 1,
                        (mask >> 1) & 1,
                        (mask >> 2) & 1,
                        (mask >> 3) & 1,
                    ];
                    signatures.push(b);
                }

                Self::ModularParity {
                    dim,
                    num_classes: k,
                    channel_group,
                    channel_sign,
                    class_signatures: signatures,
                }
            }
            ProceduralConceptFamily::ShiftedTemporalSignal => {
                let base_freq = crng.uniform(0.95, 1.45);
                let mut morph_order = vec![0usize, 1, 2, 3, 4];
                crng.shuffle(&mut morph_order);
                morph_order.truncate(k);
                Self::TemporalSignal {
                    dim,
                    num_classes: k,
                    base_freq,
                    morph_order,
                }
            }
            ProceduralConceptFamily::PiecewisePolynomial => {
                let basis = generate_orthonormal_basis(dim, 3, &mut crng);
                let feat_scales: Vec<f64> = (0..dim).map(|_| crng.uniform(0.65, 2.1)).collect();
                let mut coeffs = Vec::with_capacity(2);
                for _reg in 0..2 {
                    let mut reg_c = Vec::with_capacity(k);
                    for _c in 0..k {
                        let mut arr = [0.0; 9];
                        for v in &mut arr {
                            *v = crng.normal() * 0.9;
                        }
                        reg_c.push(arr);
                    }
                    coeffs.push(reg_c);
                }
                let mut offsets = vec![0.0; k];

                // Calibrate class offsets strictly on independent calibration samples.
                let mut cal_rng = Rng::new(spec.seed ^ CALIBRATION_SALT);
                for _ in 0..14 {
                    let mut counts = vec![0usize; k];
                    for _ in 0..256 {
                        let z = [cal_rng.normal(), cal_rng.normal(), cal_rng.normal()];
                        let logits = eval_piecewise_poly_logits(z, &coeffs, &offsets);
                        counts[argmax_slice(&logits)] += 1;
                    }
                    let target = 256.0 / k as f64;
                    for c in 0..k {
                        let err = (target - counts[c] as f64) / target;
                        offsets[c] += 0.28 * err;
                    }
                }

                Self::PiecewisePoly {
                    dim,
                    num_classes: k,
                    basis,
                    feat_scales,
                    coeffs,
                    offsets,
                }
            }
        }
    }

    fn sample_balanced_split(&self, total: usize, rng: &mut Rng) -> Vec<Sample> {
        match self {
            Self::TeacherMlp {
                dim,
                num_classes,
                hidden,
                feat_scales,
                w1,
                b1,
                w2,
                b2,
            } => {
                let quotas = balanced_quotas(total, *num_classes);
                let mut buckets: Vec<Vec<Sample>> = (0..*num_classes).map(|_| Vec::new()).collect();
                let mut remaining = total;
                let max_draws = total * 40 + 400;
                for draw in 0..max_draws {
                    if remaining == 0 {
                        break;
                    }
                    let z: Vec<f64> = (0..*dim).map(|_| rng.normal()).collect();
                    let logits = eval_teacher_logits(&z, *dim, *hidden, *num_classes, w1, b1, w2, b2);
                    let (best, margin) = top1_and_margin(&logits);
                    let min_margin = if draw < max_draws / 2 { 0.14 } else { 0.0 };
                    if margin >= min_margin && buckets[best].len() < quotas[best] {
                        let features: Vec<f64> = (0..*dim)
                            .map(|j| (z[j] + rng.normal() * 0.06) * feat_scales[j])
                            .collect();
                        buckets[best].push(Sample {
                            features,
                            label: best,
                        });
                        remaining -= 1;
                    }
                }
                // Deterministic fallback if any rare class fell short of quota.
                for c in 0..*num_classes {
                    while buckets[c].len() < quotas[c] {
                        let mut best_z = vec![0.0; *dim];
                        let mut best_score = f64::NEG_INFINITY;
                        for _ in 0..24 {
                            let z: Vec<f64> = (0..*dim).map(|_| rng.normal()).collect();
                            let logits = eval_teacher_logits(
                                &z,
                                *dim,
                                *hidden,
                                *num_classes,
                                w1,
                                b1,
                                w2,
                                b2,
                            );
                            if logits[c] > best_score {
                                best_score = logits[c];
                                best_z = z;
                            }
                        }
                        let features: Vec<f64> = (0..*dim)
                            .map(|j| (best_z[j] + rng.normal() * 0.06) * feat_scales[j])
                            .collect();
                        buckets[c].push(Sample { features, label: c });
                    }
                }
                let mut all: Vec<Sample> = buckets.into_iter().flatten().collect();
                rng.shuffle(&mut all);
                all
            }
            Self::RadialManifold {
                dim,
                num_classes,
                basis,
                feat_scales,
                twist,
                phase_offset,
            } => {
                let quotas = balanced_quotas(total, *num_classes);
                let mut all = Vec::with_capacity(total);
                for (c, &cnt) in quotas.iter().enumerate() {
                    for _ in 0..cnt {
                        let t = rng.uniform(0.15, 1.0);
                        let phi = phase_offset
                            + (c as f64) * (2.0 * PI / *num_classes as f64)
                            + twist * t;
                        let r = 0.40 + 1.15 * t;
                        let z0 = r * phi.cos();
                        let z1 = r * phi.sin();
                        let z2 = 0.70 * (2.0 * phi + c as f64).sin() * (0.45 + 0.55 * t);

                        // Small orthogonal background + latent projection.
                        let mut x = vec![0.0; *dim];
                        for j in 0..*dim {
                            let signal = z0 * basis[0][j] + z1 * basis[1][j] + z2 * basis[2][j];
                            x[j] = (signal + rng.normal() * 0.085) * feat_scales[j];
                        }
                        all.push(Sample {
                            features: x,
                            label: c,
                        });
                    }
                }
                rng.shuffle(&mut all);
                all
            }
            Self::ModularParity {
                dim,
                num_classes,
                channel_group,
                channel_sign,
                class_signatures,
            } => {
                // Partition the 16 4-bit patterns by nonlinear XOR combinations.
                let mut by_class: Vec<Vec<[u8; 4]>> = (0..*num_classes).map(|_| Vec::new()).collect();
                for &b in class_signatures {
                    let p01 = (b[0] ^ b[1]) as usize;
                    let p23 = (b[2] ^ b[3]) as usize;
                    let p02 = (b[0] ^ b[2]) as usize;
                    let assigned = match *num_classes {
                        2 => Some(p01 ^ (b[2] as usize)),
                        3 => {
                            let code = p01 * 2 + p23;
                            if code < 3 { Some(code) } else { None }
                        }
                        4 => Some(p01 * 2 + p23),
                        _ => {
                            // K = 5: 5 balanced nonlinear parity states out of 8.
                            let code = p01 * 4 + p23 * 2 + p02;
                            if code < 5 { Some(code) } else { None }
                        }
                    };
                    if let Some(c) = assigned {
                        by_class[c].push(b);
                    }
                }

                let quotas = balanced_quotas(total, *num_classes);
                let mut all = Vec::with_capacity(total);
                for (c, &cnt) in quotas.iter().enumerate() {
                    let patterns = &by_class[c];
                    for _ in 0..cnt {
                        let pat = patterns[rng.usize_range(patterns.len())];
                        let mut x = Vec::with_capacity(*dim);
                        for ch in 0..*dim {
                            let bit_val = match channel_group[ch] {
                                Some(g) => {
                                    let sign = if pat[g] == 1 { 1.0 } else { -1.0 };
                                    sign * channel_sign[ch]
                                }
                                None => {
                                    if rng.next_u64() % 2 == 0 {
                                        1.0
                                    } else {
                                        -1.0
                                    }
                                }
                            };
                            x.push(bit_val + rng.normal() * 0.14);
                        }
                        all.push(Sample {
                            features: x,
                            label: c,
                        });
                    }
                }
                rng.shuffle(&mut all);
                all
            }
            Self::TemporalSignal {
                dim,
                num_classes,
                base_freq,
                morph_order,
            } => {
                let quotas = balanced_quotas(total, *num_classes);
                let mut all = Vec::with_capacity(total);
                for (c, &cnt) in quotas.iter().enumerate() {
                    let morph = morph_order[c];
                    for _ in 0..cnt {
                        let phase = rng.uniform(0.0, 2.0 * PI);
                        let center = rng.uniform(1.5, (*dim as f64 - 2.5).max(1.6));
                        let width = (*dim as f64 * 0.17).max(1.25);
                        let mut x = Vec::with_capacity(*dim);
                        for t in 0..*dim {
                            let u = t as f64 / *dim as f64;
                            let val = match morph {
                                0 => {
                                    // Pure low-frequency sine wave.
                                    1.25 * (2.0 * PI * base_freq * u + phase).sin()
                                }
                                1 => {
                                    // Smooth bipolar square wave (high plateau density).
                                    let s = (2.0 * PI * base_freq * u + phase).sin();
                                    1.20 * (4.5 * s).tanh()
                                }
                                2 => {
                                    // Rising-frequency chirp wave.
                                    let f_inst = 0.65 * base_freq + 1.55 * base_freq * u;
                                    1.25 * (2.0 * PI * f_inst * u + phase).sin()
                                }
                                3 => {
                                    // Shift-invariant smooth Gaussian pulse / wavelet.
                                    let d = (t as f64 - center) / width;
                                    2.35 * (-0.5 * d * d).exp() - 0.55
                                }
                                _ => {
                                    // Asymmetric harmonic triangle/sawtooth wave.
                                    let arg = 2.0 * PI * base_freq * u + phase;
                                    let tri = (2.0 / PI) * arg.sin().asin();
                                    1.20 * tri + 0.50 * (2.0 * arg + 0.4).sin()
                                }
                            };
                            x.push(val + rng.normal() * 0.11);
                        }
                        all.push(Sample {
                            features: x,
                            label: c,
                        });
                    }
                }
                rng.shuffle(&mut all);
                all
            }
            Self::PiecewisePoly {
                dim,
                num_classes,
                basis,
                feat_scales,
                coeffs,
                offsets,
            } => {
                let quotas = balanced_quotas(total, *num_classes);
                let mut buckets: Vec<Vec<Sample>> = (0..*num_classes).map(|_| Vec::new()).collect();
                let mut remaining = total;
                let max_draws = total * 40 + 400;
                for draw in 0..max_draws {
                    if remaining == 0 {
                        break;
                    }
                    let z = [rng.normal(), rng.normal(), rng.normal()];
                    let logits = eval_piecewise_poly_logits(z, coeffs, offsets);
                    let (best, margin) = top1_and_margin(&logits);
                    let min_margin = if draw < max_draws / 2 { 0.16 } else { 0.0 };
                    if margin >= min_margin && buckets[best].len() < quotas[best] {
                        let mut x = vec![0.0; *dim];
                        for j in 0..*dim {
                            let proj = z[0] * basis[0][j] + z[1] * basis[1][j] + z[2] * basis[2][j];
                            x[j] = (proj + rng.normal() * 0.08) * feat_scales[j];
                        }
                        buckets[best].push(Sample {
                            features: x,
                            label: best,
                        });
                        remaining -= 1;
                    }
                }
                for c in 0..*num_classes {
                    while buckets[c].len() < quotas[c] {
                        let mut best_z = [0.0; 3];
                        let mut best_score = f64::NEG_INFINITY;
                        for _ in 0..24 {
                            let z = [rng.normal(), rng.normal(), rng.normal()];
                            let logits = eval_piecewise_poly_logits(z, coeffs, offsets);
                            if logits[c] > best_score {
                                best_score = logits[c];
                                best_z = z;
                            }
                        }
                        let mut x = vec![0.0; *dim];
                        for j in 0..*dim {
                            let proj = best_z[0] * basis[0][j]
                                + best_z[1] * basis[1][j]
                                + best_z[2] * basis[2][j];
                            x[j] = (proj + rng.normal() * 0.08) * feat_scales[j];
                        }
                        buckets[c].push(Sample {
                            features: x,
                            label: c,
                        });
                    }
                }
                let mut all: Vec<Sample> = buckets.into_iter().flatten().collect();
                rng.shuffle(&mut all);
                all
            }
        }
    }
}

fn eval_teacher_logits(
    z: &[f64],
    dim: usize,
    hidden: usize,
    num_classes: usize,
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
) -> Vec<f64> {
    let mut h = vec![0.0; hidden];
    for o in 0..hidden {
        let mut acc = b1[o];
        let row = o * dim;
        for i in 0..dim {
            acc += w1[row + i] * z[i];
        }
        h[o] = acc.tanh();
    }
    let mut logits = vec![0.0; num_classes];
    for c in 0..num_classes {
        let mut acc = b2[c];
        let row = c * hidden;
        for i in 0..hidden {
            acc += w2[row + i] * h[i];
        }
        logits[c] = acc;
    }
    logits
}

fn eval_piecewise_poly_logits(
    z: [f64; 3],
    coeffs: &[Vec<[f64; 9]>],
    offsets: &[f64],
) -> Vec<f64> {
    let reg = usize::from(z[0] >= 0.0);
    let basis = [
        z[0],
        z[1],
        z[2],
        z[0] * z[0] - 1.0,
        z[1] * z[1] - 1.0,
        z[2] * z[2] - 1.0,
        z[0] * z[1],
        z[1] * z[2],
        (z[0] * z[2]).tanh(),
    ];
    let reg_c = &coeffs[reg];
    let mut logits = Vec::with_capacity(reg_c.len());
    for (c, w) in reg_c.iter().enumerate() {
        let mut acc = offsets[c];
        for i in 0..9 {
            acc += w[i] * basis[i];
        }
        logits.push(acc);
    }
    logits
}

fn argmax_slice(vals: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn top1_and_margin(vals: &[f64]) -> (usize, f64) {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut second_v = f64::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    (best_i, best_v - second_v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fs;

    fn sample_signature(s: &Sample) -> Vec<u64> {
        s.features.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn procedural_problems_have_train_only_norm_balance_and_zero_split_overlap() {
        for (idx, &family) in ProceduralConceptFamily::all().iter().enumerate() {
            let dim = if family == ProceduralConceptFamily::ShiftedTemporalSignal {
                14
            } else {
                7 + idx * 2
            };
            let k = 2 + (idx % 4); // 2, 3, 4, 5, 2
            let spec = ProceduralTaskSpec {
                id: format!("test_{}", family.name()),
                family,
                input_dim: dim,
                num_classes: k,
                seed: 1001 + idx as u64 * 97,
                n_train: 200,
                n_val: 80,
                n_unseen: 120,
            };
            let prob = generate_procedural_problem(spec);
            let ds = &prob.train_val_dataset;

            // 1. Train-only z-score normalization: train mean ~ 0 and std ~ 1.
            for j in 0..dim {
                let m = ds.train.iter().map(|s| s.features[j]).sum::<f64>() / ds.train.len() as f64;
                let v = ds
                    .train
                    .iter()
                    .map(|s| {
                        let d = s.features[j] - m;
                        d * d
                    })
                    .sum::<f64>()
                    / ds.train.len() as f64;
                assert!(m.abs() < 1e-8, "family {:?} feat {j} mean={m}", family);
                assert!((v.sqrt() - 1.0).abs() < 1e-6, "family {:?} feat {j} std={}", family, v.sqrt());
            }

            // 2. All features strictly finite across train, val, unseen.
            for split in [&ds.train, &ds.val, &prob.unseen_holdout] {
                for s in split {
                    assert_eq!(s.features.len(), dim);
                    assert!(s.label < k);
                    assert!(s.features.iter().all(|v| v.is_finite()));
                }
            }

            // 3. Train/val dataset hides unseen holdout (test mirrors val).
            assert_eq!(ds.test.len(), ds.val.len());
            assert_eq!(prob.unseen_holdout.len(), 120);

            // 4. Exact/near-exact class balance in unseen holdout.
            let mut counts = vec![0usize; k];
            for s in &prob.unseen_holdout {
                counts[s.label] += 1;
            }
            let min_c = *counts.iter().min().unwrap();
            let max_c = *counts.iter().max().unwrap();
            assert!(
                max_c - min_c <= 1,
                "unbalanced classes for {:?}: {:?}",
                family,
                counts
            );

            // 5. Zero overlap between train, val, and unseen feature vectors.
            let train_set: HashSet<Vec<u64>> = ds.train.iter().map(sample_signature).collect();
            let val_set: HashSet<Vec<u64>> = ds.val.iter().map(sample_signature).collect();
            for s in &ds.val {
                assert!(!train_set.contains(&sample_signature(s)));
            }
            for s in &prob.unseen_holdout {
                let sig = sample_signature(s);
                assert!(!train_set.contains(&sig));
                assert!(!val_set.contains(&sig));
            }
        }
    }

    #[test]
    fn dataset_profile_detects_temporal_autocorr_and_binary_structure() {
        let temporal = generate_procedural_problem(ProceduralTaskSpec {
            id: "prof_temporal".to_string(),
            family: ProceduralConceptFamily::ShiftedTemporalSignal,
            input_dim: 16,
            num_classes: 4,
            seed: 4242,
            n_train: 240,
            n_val: 80,
            n_unseen: 120,
        });
        assert!(
            temporal.profile.lag1_autocorr > 0.35,
            "expected high lag1_autocorr on temporal signal, got {}",
            temporal.profile.lag1_autocorr
        );
        assert_eq!(temporal.profile.suggest_initial_family(), ModelFamily::Conv1d);

        let parity = generate_procedural_problem(ProceduralTaskSpec {
            id: "prof_parity".to_string(),
            family: ProceduralConceptFamily::ModularParityInteraction,
            input_dim: 10,
            num_classes: 4,
            seed: 4243,
            n_train: 240,
            n_val: 80,
            n_unseen: 120,
        });
        assert!(
            parity.profile.binary_fraction > 0.6,
            "expected high binary_fraction on parity task, got {}",
            parity.profile.binary_fraction
        );
        assert_eq!(parity.profile.suggest_initial_family(), ModelFamily::Moe);

        let radial = generate_procedural_problem(ProceduralTaskSpec {
            id: "prof_radial".to_string(),
            family: ProceduralConceptFamily::NonlinearRadialManifold,
            input_dim: 10,
            num_classes: 3,
            seed: 4244,
            n_train: 240,
            n_val: 80,
            n_unseen: 120,
        });
        assert!(radial.profile.lag1_autocorr <= 0.35);
        assert!(radial.profile.binary_fraction <= 0.6);
        assert_eq!(radial.profile.suggest_initial_family(), ModelFamily::Mlp);
    }

    #[test]
    fn curriculum_blind_suite_and_csv_loader_work_seamlessly() {
        let curr = generate_evolution_curriculum(77);
        assert_eq!(curr.len(), 4);

        let blind = generate_blind_transfer_suite(77, 6);
        assert_eq!(blind.len(), 6);
        for p in &blind {
            assert!((5..=20).contains(&p.spec.input_dim));
            assert!((2..=5).contains(&p.spec.num_classes));
            assert!(!p.unseen_holdout.is_empty());
        }

        let tmp = std::env::temp_dir().join("swarm_v2_problem_gen_csv_test.csv");
        let mut csv = String::from("f0,f1,f2,f3,label\n");
        for i in 0..60 {
            let lbl = if i % 3 == 0 {
                "alpha"
            } else if i % 3 == 1 {
                "beta"
            } else {
                "gamma"
            };
            csv.push_str(&format!(
                "{:.3},{:.3},{:.3},{:.3},{lbl}\n",
                (i as f64) * 0.1,
                ((i % 5) as f64) * 1.2,
                ((i * 3) as f64).sin(),
                ((i % 2) as f64) * 2.0 - 1.0
            ));
        }
        fs::write(&tmp, csv).unwrap();
        let csv_prob = load_arbitrary_csv_problem(&tmp, 19).expect("csv problem should load");
        let _ = fs::remove_file(&tmp);

        assert_eq!(csv_prob.spec.input_dim, 4);
        assert_eq!(csv_prob.spec.num_classes, 3);
        assert_eq!(
            csv_prob.train_val_dataset.test.len(),
            csv_prob.train_val_dataset.val.len()
        );
        assert!(!csv_prob.unseen_holdout.is_empty());
    }

    #[test]
    fn all_five_procedural_families_are_well_conditioned_and_learnable_on_unseen_holdout() {
        use crate::algo_synth::{train_model_with_algorithm, LearningAlgorithmProgram};
        use crate::model::{Activation, HyperParams, NeuralModel};

        let algo = LearningAlgorithmProgram::baseline_adamw_cosine();
        for (idx, &family) in ProceduralConceptFamily::all().iter().enumerate() {
            let dim = match family {
                ProceduralConceptFamily::ShiftedTemporalSignal => 14,
                ProceduralConceptFamily::ModularParityInteraction => 10,
                _ => 8 + idx * 2,
            };
            let k = 3 + (idx % 2); // 3 or 4 classes
            let prob = generate_procedural_problem(ProceduralTaskSpec {
                id: format!("learn_{}", family.name()),
                family,
                input_dim: dim,
                num_classes: k,
                seed: 7001 + idx as u64 * 131,
                n_train: 280,
                n_val: 84,
                n_unseen: 160,
            });

            let suggested = prob.profile.suggest_initial_family();
            let mut rng = Rng::new(404 + idx as u64);
            let mut model = NeuralModel::new_seed_for_family(
                idx,
                suggested,
                dim,
                16,
                k,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut rng,
            );
            let before = model.evaluate(&prob.unseen_holdout).accuracy;
            train_model_with_algorithm(
                &mut model,
                &prob.train_val_dataset.train,
                110,
                &algo,
                None,
                900 + idx as u64,
            );
            let after = model.evaluate(&prob.unseen_holdout).accuracy;
            assert!(
                after >= 0.75,
                "family {:?} ({dim}D->{k}C, suggested={:?}) unseen acc too low: before={before:.3}, after={after:.3}",
                family,
                suggested
            );
        }
    }
}
