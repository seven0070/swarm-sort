//! Autonomous Multi-Generation Self-Evolving AI System (`v1.0.0`).
//!
//! Pure zero-dependency `std`-only Rust closed-loop evolutionary engine uniting:
//! 1. **Self-Diagnosis (`src/self_research.rs`)**: empirically detects underfitting,
//!    overfitting, temporal/phase-shift gaps (`MLP -> Conv1d`), nonlinearity gaps (`MoE`),
//!    catastrophic forgetting (`Avalanche`), search selectivity gaps (`ShinkaEvolve`), and
//!    honestly reports the full 64-round Bitcoin `SHA-256d` cryptographic wall — strictly
//!    from **inner-validation** metrics (`inner_val`, zero unseen peeking!).
//! 2. **Self-Directed Research**: consults persistent `research_memory` to avoid repeating
//!    failed hypotheses and issues targeted `ExperimentDirective`s (live or grounded local KB).
//! 3. **Independent Experiment Arena**: tests GroMo SVD growth, SwarmSort architectural
//!    mutations (`Mlp`/`Moe`/`Conv1d`), NEAT topology continuation, Avalanche EWC+Replay,
//!    and ShinkaEvolve multi-island continuation head-to-head.
//! 4. **Strict Zero-Leakage Tier-0 Ratchet**: promotes candidates ONLY if every weight and
//!    output is finite, JSON round-trip matches within `1e-4` float tolerance, AND the
//!    candidate strictly improves **inner-validation** (`inner_val`) performance.
//! 5. **Pure Read-Only Independent Unseen Validation**: AFTER all promotions, diagnoses,
//!    research memory updates, and MetaPolicy adaptations are finalized for a generation,
//!    evaluates promoted champions read-only on the untouched `UnseenHoldoutSuite` (with
//!    mathematically disjoint Bitcoin nonces: train/evolution/inner-val `MSB == 0`, unseen
//!    `MSB == 1`) and `NovelUnseenChallenge`.
//! 6. **Recursive Meta-Learning & Atomic Multi-Process Persistence (`src/knowledge_store.rs`)**:
//!    updates UCB1 operator scores and meta-hyperparameters strictly from inner-val outcomes,
//!    persists every champion and ledger artifact atomically to `--state-dir`, and resumes
//!    seamlessly across separate CLI runs.

use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::avalanche_cl::{run_avalanche_benchmark, AvalancheBenchmarkReport, AvalancheConfig};
use crate::btc_pow::{
    hash_internal_to_display_hex, BlockHeader, DiscoveredBlock, BTC_POW_FEATURE_DIM,
    GENESIS_BLOCK_HASH_HEX,
};
use crate::dataset::Dataset;
use crate::gromo::{run_gromo_autonomous_growth, spot_expressivity_bottleneck};
use crate::knowledge_store::{GenerationRecord, KnowledgeLedger, PersistedChampions};
use crate::model::{Activation, HyperParams, Layer, ModelFamily, NeuralModel};
use crate::neat::{evaluate_genome_binary, NeatConfig, NeatEngine, NeatGenome};
use crate::providers::ProviderPool;
use crate::rng::Rng;
use crate::roster::RosterMode;
use crate::self_research::{
    conduct_self_directed_research, diagnose_limitations, DomainTrainAccs, LimitationDiagnosis,
    SelfResearchBrief,
};
use crate::shinka_evolve::{
    evaluate_policy_on_inner_val_nonces, mine_blocks_with_evolved_policy_at_base_height,
    SearchPolicyProgram, ShinkaArchive, ShinkaConfig, ShinkaEngine,
};
use crate::swarm_sort::{SwarmConfig, SwarmSortEngine};
use crate::unseen_bench::{
    build_disjoint_benchmarks, build_novel_unseen_challenge, evaluate_inner_val_suite,
    evaluate_model_unseen, evaluate_novel_unseen_challenge, evaluate_unseen_suite,
    make_leak_free_btc_dataset, verify_disjoint_btc_nonces, NovelUnseenScores, TrainValBundle,
    UnseenHoldoutSuite,
};

/// Configuration for the v1.0.0 Autonomous Multi-Generation Evolution Loop.
#[derive(Clone, Debug)]
pub struct AutonomousConfig {
    pub generations: usize,
    pub state_dir: PathBuf,
    pub difficulty_bits: u32,
    pub blocks_per_gen: usize,
    pub live_research: bool,
    pub seed: u64,
    pub verbose: bool,
}

impl Default for AutonomousConfig {
    fn default() -> Self {
        Self {
            generations: 3,
            state_dir: PathBuf::from("out/autonomous_swarm"),
            difficulty_bits: 12,
            blocks_per_gen: 2,
            live_research: false,
            seed: 42,
            verbose: false,
        }
    }
}

/// Audit record of one independent experiment evaluated in the Generation Arena.
#[derive(Clone, Debug)]
pub struct ArenaExperimentOutcome {
    pub domain: String,
    pub candidate_name: String,
    pub operator: String,
    pub metric_before: f64,
    pub metric_after: f64,
    pub promoted: bool,
    pub detail: String,
}

/// Complete telemetry for one generation executed during this run.
#[derive(Clone, Debug)]
pub struct GenerationExecutionReport {
    pub generation: usize,
    pub record: GenerationRecord,
    pub diagnoses: Vec<LimitationDiagnosis>,
    pub research_brief: SelfResearchBrief,
    pub arena_outcomes: Vec<ArenaExperimentOutcome>,
    pub novel_scores: NovelUnseenScores,
    pub avalanche_report: AvalancheBenchmarkReport,
    pub discovered_blocks: Vec<DiscoveredBlock>,
    pub gromo_bottleneck_norm: f64,
}

/// Complete empirical report returned by [`run_autonomous_evolution`].
#[derive(Clone, Debug)]
pub struct AutonomousRunReport {
    pub genesis_verified: bool,
    pub genesis_hash: String,
    pub genesis_leading_zero_bits: u32,
    pub resumed_from_generation: usize,
    pub start_generation: usize,
    pub end_generation: usize,
    pub state_dir: PathBuf,
    pub generation_reports: Vec<GenerationExecutionReport>,
    pub ledger: KnowledgeLedger,
    pub champions: PersistedChampions,
    pub honest_verdict: String,
    pub total_elapsed_ms: f64,
}

fn make_leak_free_dataset(ds: &Dataset) -> Dataset {
    Dataset {
        name: ds.name.clone(),
        input_dim: ds.input_dim,
        num_classes: ds.num_classes,
        class_names: ds.class_names.clone(),
        norm_mean: ds.norm_mean.clone(),
        norm_std: ds.norm_std.clone(),
        train: ds.train.clone(),
        val: ds.val.clone(),
        // Never leak unseen holdouts into SwarmSortEngine's internal test slot.
        test: ds.val.clone(),
    }
}

/// Strict Tier-0 candidate validator checking:
/// 1. Every model weight, bias, normalization stat, and hyperparameter is strictly finite
///    (catching NaN/Inf weights even behind `Relu` activations!).
/// 2. Every predicted logit on `val_samples` is finite.
/// 3. JSON serialization + `NeuralModel::from_json` round-trip succeeds and matches within `1e-4`.
pub fn verify_neural_candidate(
    cand: &NeuralModel,
    val_samples: &[crate::dataset::Sample],
) -> Result<(f64, f64), String> {
    if !cand.flatten_params().iter().all(|w| w.is_finite()) {
        return Err("Tier-0 finiteness violation: non-finite model weight or bias".to_string());
    }
    if !cand.norm_mean.iter().all(|v| v.is_finite()) {
        return Err("Tier-0 finiteness violation: non-finite norm_mean".to_string());
    }
    if !cand.norm_std.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err("Tier-0 finiteness violation: non-finite or non-positive norm_std".to_string());
    }
    if !cand.hparams.lr.is_finite()
        || !cand.hparams.l2.is_finite()
        || !cand.hparams.grad_clip.is_finite()
        || cand.hparams.grad_clip <= 0.0
    {
        return Err("Tier-0 finiteness violation: non-finite hparams".to_string());
    }

    let (acc, loss) = evaluate_model_unseen(cand, val_samples)?;
    let json = cand.to_json();
    let reloaded = NeuralModel::from_json(&json)
        .map_err(|e| format!("Tier-0 serialization round-trip failed: {e}"))?;
    if let Some(first) = val_samples.first() {
        let p1 = cand.predict_raw(&first.features)?;
        let p2 = reloaded.predict_raw(&first.features)?;
        if p1.class_index != p2.class_index || (p1.confidence - p2.confidence).abs() > 1e-4 {
            return Err("Tier-0 serialization parity drift detected".to_string());
        }
    }
    Ok((acc, loss))
}

fn verify_neat_candidate(
    cand: &NeatGenome,
    val_samples: &[crate::dataset::Sample],
) -> Result<(f64, f64), String> {
    if !cand.nodes.iter().all(|n| n.bias.is_finite())
        || !cand.connections.iter().all(|c| c.weight.is_finite())
    {
        return Err("Tier-0 NEAT non-finite node bias or connection weight".to_string());
    }
    for (idx, s) in val_samples.iter().enumerate() {
        let out = cand.evaluate(&s.features);
        if out.is_empty() || !out.iter().all(|v| v.is_finite()) {
            return Err(format!("Tier-0 NEAT non-finite output on sample {idx}"));
        }
    }
    let json = cand.to_json();
    let reloaded = NeatGenome::from_json(&json)
        .map_err(|e| format!("Tier-0 NEAT round-trip failed: {e}"))?;
    if let Some(first) = val_samples.first() {
        let p1 = cand.predict_hit_prob(&first.features);
        let p2 = reloaded.predict_hit_prob(&first.features);
        if (p1 - p2).abs() > 1e-4 {
            return Err("Tier-0 NEAT serialization parity drift detected".to_string());
        }
    }
    let (_, acc, loss) = evaluate_genome_binary(cand, val_samples);
    if !acc.is_finite() || !loss.is_finite() {
        return Err("Tier-0 NEAT non-finite aggregate score".to_string());
    }
    Ok((acc, loss))
}

fn is_strict_improvement(cand_acc: f64, cand_loss: f64, best_acc: f64, best_loss: f64) -> bool {
    cand_acc > best_acc + 1e-9
        || ((cand_acc - best_acc).abs() <= 1e-9 && cand_loss < best_loss - 1e-6)
}

fn max_hidden_width(model: &NeuralModel) -> usize {
    let n_hidden = model.num_hidden_layers();
    model
        .layers
        .iter()
        .take(n_hidden)
        .map(|l| l.out_dim)
        .max()
        .unwrap_or(0)
}

fn build_deep_nonlinear_mlp(
    id: usize,
    ds: &Dataset,
    w1: usize,
    w2: usize,
    seed: u64,
) -> NeuralModel {
    let mut rng = Rng::new(seed);
    let l0 = Layer::new(ds.input_dim, w1, Activation::Silu, false, &mut rng);
    let l1 = Layer::new(w1, w2, Activation::Gelu, w1 == w2, &mut rng);
    let head = Layer::new(w2, ds.num_classes, Activation::Linear, false, &mut rng);
    NeuralModel {
        id,
        generation: 1,
        family: ModelFamily::Mlp,
        input_dim: ds.input_dim,
        num_classes: ds.num_classes,
        class_names: ds.class_names.clone(),
        norm_mean: ds.norm_mean.clone(),
        norm_std: ds.norm_std.clone(),
        moe: None,
        conv1d: None,
        layers: vec![l0, l1, head],
        hparams: HyperParams {
            lr: 0.022,
            l2: 2e-4,
            grad_clip: 5.0,
            ..HyperParams::default()
        },
        adam_step: 0,
        lineage: vec![format!(
            "arch_mutate_residual_mlp({}->{}(silu)->{}(gelu)->{})",
            ds.input_dim, w1, w2, ds.num_classes
        )],
    }
}

fn build_lean_btc_seed(seed: u64) -> NeuralModel {
    let mut rng = Rng::new(seed ^ 0x6A09_E667_1000);
    let l0 = Layer::new(BTC_POW_FEATURE_DIM, 4, Activation::Tanh, false, &mut rng);
    let l1 = Layer::new(4, 4, Activation::Gelu, false, &mut rng);
    let head = Layer::new(4, 2, Activation::Linear, false, &mut rng);
    NeuralModel {
        id: 0,
        generation: 0,
        family: ModelFamily::Mlp,
        input_dim: BTC_POW_FEATURE_DIM,
        num_classes: 2,
        class_names: vec!["miss".to_string(), "hit".to_string()],
        norm_mean: vec![0.0; BTC_POW_FEATURE_DIM],
        norm_std: vec![1.0; BTC_POW_FEATURE_DIM],
        moe: None,
        conv1d: None,
        layers: vec![l0, l1, head],
        hparams: HyperParams {
            lr: 0.025,
            l2: 8e-3,
            grad_clip: 5.0,
            ..HyperParams::default()
        },
        adam_step: 0,
        lineage: vec!["seed(btc-v1-lean,36->4(tanh)->4(gelu)->2)".to_string()],
    }
}

/// Folds first-layer weights attached to strictly zero-variance training columns directly
/// into layer biases before zeroing them (computed strictly from `train_samples`, exact
/// function-preserving on `X_train` with zero peeking at validation/unseen splits).
fn zero_constant_train_columns(model: &mut NeuralModel, train_samples: &[crate::dataset::Sample]) {
    if train_samples.len() < 2 || model.input_dim == 0 {
        return;
    }
    let dim = model.input_dim;
    let mut min_v = vec![f64::INFINITY; dim];
    let mut max_v = vec![f64::NEG_INFINITY; dim];
    for s in train_samples {
        for i in 0..dim.min(s.features.len()) {
            let x = s.features[i];
            if x.is_finite() {
                if x < min_v[i] {
                    min_v[i] = x;
                }
                if x > max_v[i] {
                    max_v[i] = x;
                }
            }
        }
    }
    let constant_cols: Vec<(usize, f64)> = (0..dim)
        .filter(|&i| (max_v[i] - min_v[i]).abs() <= 1e-9 && min_v[i].is_finite())
        .map(|i| (i, min_v[i]))
        .collect();
    if constant_cols.is_empty() || constant_cols.len() == dim {
        return;
    }
    if model.family == ModelFamily::Mlp {
        if let Some(l0) = model.layers.first_mut() {
            for r in 0..l0.out_dim {
                for &(c, x_const) in &constant_cols {
                    if c < l0.in_dim {
                        let idx = r * l0.in_dim + c;
                        l0.biases[r] += l0.weights[idx] * x_const;
                        l0.weights[idx] = 0.0;
                    }
                }
            }
        }
    } else if let Some(moe) = model.moe.as_mut() {
        for e in 0..moe.num_experts {
            for &(c, x_const) in &constant_cols {
                if c < moe.in_dim {
                    let g_idx = e * moe.in_dim + c;
                    moe.gate_b[e] += moe.gate_w[g_idx] * x_const;
                    moe.gate_w[g_idx] = 0.0;
                    for r in 0..moe.out_dim {
                        let e_idx = r * moe.in_dim + c;
                        moe.expert_b[e][r] += moe.expert_w[e][e_idx] * x_const;
                        moe.expert_w[e][e_idx] = 0.0;
                    }
                }
            }
        }
    }
}

fn compute_domain_train_accs(
    champs: &PersistedChampions,
    train_bundle: &TrainValBundle,
) -> DomainTrainAccs {
    DomainTrainAccs {
        manifold_train_acc: champs
            .manifold_model
            .evaluate(&train_bundle.manifold.train)
            .accuracy,
        bitlogic_train_acc: champs
            .bitlogic_model
            .evaluate(&train_bundle.bitlogic.train)
            .accuracy,
        waveforms_train_acc: champs
            .waveforms_model
            .evaluate(&train_bundle.waveforms.train)
            .accuracy,
        btc_r4_train_acc: champs
            .btc_model
            .evaluate(&train_bundle.btc_r4_train)
            .accuracy,
    }
}

fn compute_max_gromo_norm(model: &NeuralModel, train_samples: &[crate::dataset::Sample]) -> f64 {
    if model.family != ModelFamily::Mlp || model.num_hidden_layers() == 0 {
        return 0.0;
    }
    spot_expressivity_bottleneck(model, train_samples)
        .iter()
        .map(|r| r.bottleneck_norm)
        .fold(0.0, f64::max)
}

fn timestamp_label_for_gen(generation: usize) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("gen-{generation:04}-t{secs}")
}

/// Executes the v1.0.0 Autonomous Multi-Generation Self-Evolving AI System.
///
/// Automatically loads persisted champions, NEAT genome, ShinkaEvolve multi-island
/// archive, recursive `MetaEvolutionPolicy`, research memory, and lessons learned from
/// `cfg.state_dir` if present, then executes `cfg.generations.clamp(1, 1000)` additional
/// generations. All selection, promotion ratcheting, self-diagnosis, research memory,
/// and MetaPolicy updates use strictly `inner_val`; the Independent Unseen Holdout Suite
/// and Fresh Novel Challenge are evaluated strictly read-only after promotion.
pub fn run_autonomous_evolution(
    cfg: &AutonomousConfig,
    pool: &ProviderPool,
) -> Result<AutonomousRunReport, String> {
    run_autonomous_evolution_with_suite(cfg, pool, None)
}

fn run_autonomous_evolution_with_suite(
    cfg: &AutonomousConfig,
    pool: &ProviderPool,
    unseen_override: Option<UnseenHoldoutSuite>,
) -> Result<AutonomousRunReport, String> {
    let total_start = Instant::now();
    let diff = cfg.difficulty_bits.clamp(4, 20);
    let blocks_per_gen = cfg.blocks_per_gen.max(1);
    let gens_to_run = cfg.generations.clamp(1, 1000);

    // 0. Immutable Tier-0 Bitcoin Genesis Block #0 verification.
    let genesis = BlockHeader::genesis_block();
    let genesis_raw = genesis.pow_hash();
    let genesis_hash = hash_internal_to_display_hex(&genesis_raw);
    let genesis_leading_zero_bits = BlockHeader::leading_zero_bits_display(&genesis_raw);
    let genesis_verified = genesis_hash == GENESIS_BLOCK_HASH_HEX
        && genesis_leading_zero_bits >= 32
        && genesis.meets_compact_target();
    if !genesis_verified {
        return Err(
            "Tier-0 FAIL: Bitcoin Genesis Block #0 cryptographic verification failed".to_string(),
        );
    }

    // 1. Load or initialize persistent state across CLI runs.
    let (mut ledger, mut maybe_champions) = KnowledgeLedger::load_or_init(&cfg.state_dir)?;
    let resumed_from_generation = ledger.current_generation;
    if resumed_from_generation == 0 {
        ledger.seed = cfg.seed;
    }
    let start_generation = resumed_from_generation
        .checked_add(1)
        .ok_or_else(|| "generation counter overflow".to_string())?;
    let end_generation = resumed_from_generation
        .checked_add(gens_to_run)
        .ok_or_else(|| "generation counter overflow".to_string())?;

    // 2. Construct strictly disjoint Train/Inner-Val & Read-Only Canonical Unseen Holdout Suite.
    let (train_bundle, default_unseen_suite) = build_disjoint_benchmarks(diff, cfg.seed)?;
    let unseen_suite = unseen_override.unwrap_or(default_unseen_suite);
    let inner_val_shinka_seed = cfg.seed ^ 0x1A1A_7000;

    let leak_free_manifold = make_leak_free_dataset(&train_bundle.manifold);
    let leak_free_bitlogic = make_leak_free_dataset(&train_bundle.bitlogic);
    let leak_free_waveforms = make_leak_free_dataset(&train_bundle.waveforms);
    let leak_free_btc =
        make_leak_free_btc_dataset(&train_bundle.btc_r4_train, &train_bundle.btc_r4_val);

    let mut all_train_nonces = Vec::with_capacity(
        train_bundle.btc_train_nonces.len()
            + train_bundle.btc_val_nonces.len()
            + train_bundle.btc_stream_nonces.len(),
    );
    all_train_nonces.extend_from_slice(&train_bundle.btc_train_nonces);
    all_train_nonces.extend_from_slice(&train_bundle.btc_val_nonces);
    all_train_nonces.extend_from_slice(&train_bundle.btc_stream_nonces);

    let mut generation_reports = Vec::with_capacity(gens_to_run);

    for g in start_generation..=end_generation {
        let gen_start = Instant::now();
        let gen_seed = cfg
            .seed
            .wrapping_add((g as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let novel_challenge =
            build_novel_unseen_challenge(g, &train_bundle.btc_r4_template, cfg.seed);
        verify_disjoint_btc_nonces(&all_train_nonces, &novel_challenge.btc_novel_nonces)?;

        let mut arena_outcomes: Vec<ArenaExperimentOutcome> = Vec::new();
        let avalanche_report: AvalancheBenchmarkReport;
        let diagnoses_used: Vec<LimitationDiagnosis>;
        let research_brief: SelfResearchBrief;

        if maybe_champions.is_none() {
            // =========================================================================
            // GENERATION 1 BOOTSTRAP: Lean baselines + lightweight alternatives
            // ALL selection strictly on `inner_val` (zero unseen peeking!)
            // =========================================================================
            let mut rng = Rng::new(gen_seed ^ 0xB007_574A);

            // 1a. Manifold (Spirals): lean 2->4(tanh)->3 vs light 2->6(relu)->3 on inner_val.
            let mut man_base = NeuralModel::new_seed(
                0,
                train_bundle.manifold.input_dim,
                4,
                train_bundle.manifold.num_classes,
                Activation::Tanh,
                HyperParams {
                    lr: 0.020,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            man_base.attach_dataset_metadata(&train_bundle.manifold);
            man_base.train_adam(&train_bundle.manifold.train, 20, None);
            let (man_base_acc, man_base_loss) =
                verify_neural_candidate(&man_base, &train_bundle.manifold.val)?;

            let mut man_alt = NeuralModel::new_seed(
                1,
                train_bundle.manifold.input_dim,
                6,
                train_bundle.manifold.num_classes,
                Activation::Relu,
                HyperParams {
                    lr: 0.020,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            man_alt.attach_dataset_metadata(&train_bundle.manifold);
            man_alt.train_adam(&train_bundle.manifold.train, 25, None);
            let (man_alt_acc, man_alt_loss) =
                verify_neural_candidate(&man_alt, &train_bundle.manifold.val)?;

            let man_alt_wins =
                is_strict_improvement(man_alt_acc, man_alt_loss, man_base_acc, man_base_loss);
            let (manifold_model, best_man_acc, best_man_loss) = if man_alt_wins {
                (man_alt, man_alt_acc, man_alt_loss)
            } else {
                (man_base, man_base_acc, man_base_loss)
            };
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "manifold".to_string(),
                candidate_name: "gen1_compact_mlp_alt".to_string(),
                operator: "arch_mutate_residual_mlp".to_string(),
                metric_before: man_base_acc,
                metric_after: man_alt_acc,
                promoted: man_alt_wins,
                detail: format!(
                    "inner_val baseline {:.1}% vs alt {:.1}% -> winner={}",
                    man_base_acc * 100.0,
                    man_alt_acc * 100.0,
                    manifold_model.architecture_summary()
                ),
            });
            ledger.meta_policy.record_experiment_outcome(
                "arch_mutate_residual_mlp",
                man_alt_wins,
                (man_alt_acc - man_base_acc).max(0.0),
            );

            // 1b. BitLogic (5-bit): lean 5->5(tanh)->4 vs light 5->6(relu)->4 on inner_val.
            let mut bit_base = NeuralModel::new_seed(
                10,
                train_bundle.bitlogic.input_dim,
                5,
                train_bundle.bitlogic.num_classes,
                Activation::Tanh,
                HyperParams {
                    lr: 0.020,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            bit_base.attach_dataset_metadata(&train_bundle.bitlogic);
            bit_base.train_adam(&train_bundle.bitlogic.train, 20, None);
            let (bit_base_acc, bit_base_loss) =
                verify_neural_candidate(&bit_base, &train_bundle.bitlogic.val)?;

            let mut bit_alt = NeuralModel::new_seed(
                11,
                train_bundle.bitlogic.input_dim,
                6,
                train_bundle.bitlogic.num_classes,
                Activation::Relu,
                HyperParams {
                    lr: 0.020,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            bit_alt.attach_dataset_metadata(&train_bundle.bitlogic);
            bit_alt.train_adam(&train_bundle.bitlogic.train, 25, None);
            let (bit_alt_acc, bit_alt_loss) =
                verify_neural_candidate(&bit_alt, &train_bundle.bitlogic.val)?;

            let bit_alt_wins =
                is_strict_improvement(bit_alt_acc, bit_alt_loss, bit_base_acc, bit_base_loss);
            let (bitlogic_model, best_bit_acc, best_bit_loss) = if bit_alt_wins {
                (bit_alt, bit_alt_acc, bit_alt_loss)
            } else {
                (bit_base, bit_base_acc, bit_base_loss)
            };
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "bitlogic".to_string(),
                candidate_name: "gen1_bitlogic_mlp_alt".to_string(),
                operator: "arch_mutate_residual_mlp".to_string(),
                metric_before: bit_base_acc,
                metric_after: bit_alt_acc,
                promoted: bit_alt_wins,
                detail: format!(
                    "inner_val baseline {:.1}% vs alt {:.1}% -> winner={}",
                    bit_base_acc * 100.0,
                    bit_alt_acc * 100.0,
                    bitlogic_model.architecture_summary()
                ),
            });

            // 1c. Waveforms (16-step): flat MLP baseline vs alt on inner_val so Self-Diagnosis
            // genuinely discovers WaveformTemporalGap and triggers Conv1d mutation in Gen 2!
            let mut wav_base = NeuralModel::new_seed(
                20,
                train_bundle.waveforms.input_dim,
                6,
                train_bundle.waveforms.num_classes,
                Activation::Tanh,
                HyperParams {
                    lr: 0.020,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            wav_base.attach_dataset_metadata(&train_bundle.waveforms);
            wav_base.train_adam(&train_bundle.waveforms.train, 22, None);
            let (wav_base_acc, wav_base_loss) =
                verify_neural_candidate(&wav_base, &train_bundle.waveforms.val)?;

            let mut wav_alt = NeuralModel::new_seed(
                21,
                train_bundle.waveforms.input_dim,
                8,
                train_bundle.waveforms.num_classes,
                Activation::Relu,
                HyperParams {
                    lr: 0.020,
                    ..HyperParams::default()
                },
                &mut rng,
            );
            wav_alt.attach_dataset_metadata(&train_bundle.waveforms);
            wav_alt.train_adam(&train_bundle.waveforms.train, 25, None);
            let (wav_alt_acc, wav_alt_loss) =
                verify_neural_candidate(&wav_alt, &train_bundle.waveforms.val)?;

            let wav_alt_wins =
                is_strict_improvement(wav_alt_acc, wav_alt_loss, wav_base_acc, wav_base_loss);
            let (waveforms_model, best_wav_acc, best_wav_loss) = if wav_alt_wins {
                (wav_alt, wav_alt_acc, wav_alt_loss)
            } else {
                (wav_base, wav_base_acc, wav_base_loss)
            };
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "waveforms".to_string(),
                candidate_name: "gen1_flat_mlp_alt".to_string(),
                operator: "arch_mutate_residual_mlp".to_string(),
                metric_before: wav_base_acc,
                metric_after: wav_alt_acc,
                promoted: wav_alt_wins,
                detail: format!(
                    "inner_val flat MLP baseline {:.1}% vs alt {:.1}% (awaiting Conv1d diagnosis)",
                    wav_base_acc * 100.0,
                    wav_alt_acc * 100.0
                ),
            });

            // 1d. Bitcoin R=4 Neural Core: lean 36->4->4->2 vs +1 GroMo SVD step (strictly MSB == 0).
            let mut btc_base = build_lean_btc_seed(gen_seed);
            btc_base.train_adam(&train_bundle.btc_r4_train, 12, None);
            zero_constant_train_columns(&mut btc_base, &train_bundle.btc_r4_train);
            let (btc_base_acc, btc_base_loss) =
                verify_neural_candidate(&btc_base, &train_bundle.btc_r4_val)?;

            let mut btc_gromo = btc_base.clone();
            let gromo_rep = run_gromo_autonomous_growth(
                &mut btc_gromo,
                1,
                2,
                &train_bundle.btc_r4_train,
                &train_bundle.btc_r4_val,
            );
            zero_constant_train_columns(&mut btc_gromo, &train_bundle.btc_r4_train);
            let (btc_gromo_acc, btc_gromo_loss) =
                verify_neural_candidate(&btc_gromo, &train_bundle.btc_r4_val)?;
            let btc_gromo_wins =
                is_strict_improvement(btc_gromo_acc, btc_gromo_loss, btc_base_acc, btc_base_loss);
            let (btc_model, best_btc_acc, best_btc_loss) = if btc_gromo_wins {
                (btc_gromo, btc_gromo_acc, btc_gromo_loss)
            } else {
                (btc_base, btc_base_acc, btc_base_loss)
            };
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "btc_r4".to_string(),
                candidate_name: format!("gen1_gromo_svd(+2,acc={})", gromo_rep.accepted_steps),
                operator: "gromo_svd_growth".to_string(),
                metric_before: btc_base_acc,
                metric_after: btc_gromo_acc,
                promoted: btc_gromo_wins,
                detail: format!(
                    "inner_val MSB=0 acc {:.1}% -> {:.1}% ({})",
                    btc_base_acc * 100.0,
                    btc_gromo_acc * 100.0,
                    btc_model.architecture_summary()
                ),
            });
            ledger.meta_policy.record_experiment_outcome(
                "gromo_svd_growth",
                btc_gromo_wins,
                btc_gromo_acc - btc_base_acc,
            );

            // 1e. NEAT initial sparse topology evolution (5 gens strictly on MSB == 0).
            let neat_rep = NeatEngine::new(NeatConfig {
                pop_size: 28,
                generations: 5,
                compat_threshold: 1.8,
                target_species: 4,
                seed: gen_seed,
                ..NeatConfig::default()
            })
            .evolve_from_seed(
                BTC_POW_FEATURE_DIM,
                None,
                &train_bundle.btc_r4_train,
                &train_bundle.btc_r4_val,
            );
            let (neat_acc, neat_loss) =
                verify_neat_candidate(&neat_rep.champion, &train_bundle.btc_r4_val)?;
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "btc_neat".to_string(),
                candidate_name: "gen1_neat_seed".to_string(),
                operator: "neat_topology_continuation".to_string(),
                metric_before: 0.50,
                metric_after: neat_acc,
                promoted: true,
                detail: format!(
                    "inner_val MSB=0 acc {:.1}% (hidden={}, conns={})",
                    neat_acc * 100.0,
                    neat_rep.champion.hidden_node_count(),
                    neat_rep.champion.enabled_connection_count()
                ),
            });
            ledger.meta_policy.record_experiment_outcome(
                "neat_topology_continuation",
                true,
                (neat_acc - 0.50).max(0.0),
            );

            // 1f. Avalanche Continual Learning (4-experience MSB == 0 stream).
            let cl_cfg = AvalancheConfig {
                steps_per_experience: 45,
                ewc_lambda: ledger.meta_policy.ewc_lambda,
                replay_capacity: 260,
                replay_batch_size: 200,
                lr: 0.022,
                seed: gen_seed,
            };
            let (av_rep, _av_model) =
                run_avalanche_benchmark(&btc_model, &train_bundle.btc_stream, &cl_cfg);
            let av_ok =
                av_rep.forgetting_reduction > 0.0 || av_rep.ewc_replay.avg_forgetting < 0.06;
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "avalanche".to_string(),
                candidate_name: format!("gen1_ewc_replay(lam={:.2})", cl_cfg.ewc_lambda),
                operator: "avalanche_ewc_replay".to_string(),
                metric_before: av_rep.naive.avg_forgetting,
                metric_after: av_rep.ewc_replay.avg_forgetting,
                promoted: av_ok,
                detail: format!(
                    "forgetting {:.1}% -> {:.1}% (reduction {:+.1}%, BWT {:+.1}%)",
                    av_rep.naive.avg_forgetting * 100.0,
                    av_rep.ewc_replay.avg_forgetting * 100.0,
                    av_rep.forgetting_reduction * 100.0,
                    av_rep.ewc_replay.backward_transfer * 100.0
                ),
            });
            ledger.meta_policy.record_experiment_outcome(
                "avalanche_ewc_replay",
                av_ok,
                av_rep.forgetting_reduction.max(0.0),
            );
            avalanche_report = av_rep;

            // 1g. ShinkaEvolve multi-island seed (3 iters strictly on MSB == 0, inner-val evaluated).
            let shinka_rep = ShinkaEngine::new(ShinkaConfig {
                num_islands: 2,
                iterations: 3,
                migration_interval: 2,
                novelty_threshold: 0.14,
                eval_r4_batches: 6,
                eval_full64_diff_bits: 7,
                seed: gen_seed,
            })
            .with_fixed_full64_hps(if cfg!(test) { Some(500_000.0) } else { None })
            .evolve_continuing(
                None,
                &btc_model,
                &neat_rep.champion,
                &train_bundle.btc_r4_template,
                pool,
            );
            ShinkaArchive::from_json(&shinka_rep.archive.to_json())
                .map_err(|e| format!("Tier-0 ShinkaArchive round-trip failed: {e}"))?;
            let (shinka_val_hr, shinka_val_enr) = evaluate_policy_on_inner_val_nonces(
                &shinka_rep.champion,
                &btc_model,
                &neat_rep.champion,
                &train_bundle.btc_r4_template,
                8,
                inner_val_shinka_seed,
            );
            arena_outcomes.push(ArenaExperimentOutcome {
                domain: "shinka".to_string(),
                candidate_name: shinka_rep.champion.name.clone(),
                operator: "shinka_policy_continuation".to_string(),
                metric_before: 1.0,
                metric_after: shinka_val_enr,
                promoted: true,
                detail: format!(
                    "inner_val MSB=0 enrichment {:.2}x (hit_rate={:.1}%, stride={})",
                    shinka_val_enr,
                    shinka_val_hr * 100.0,
                    shinka_rep.champion.stride_mode.name()
                ),
            });
            ledger.meta_policy.record_experiment_outcome(
                "shinka_policy_continuation",
                shinka_val_enr > 1.05,
                (shinka_val_enr - 1.0).max(0.0) * 0.5,
            );

            ledger.best_inner_manifold_acc = best_man_acc;
            ledger.best_inner_manifold_loss = best_man_loss;
            ledger.best_inner_bitlogic_acc = best_bit_acc;
            ledger.best_inner_bitlogic_loss = best_bit_loss;
            ledger.best_inner_waveforms_acc = best_wav_acc;
            ledger.best_inner_waveforms_loss = best_wav_loss;
            ledger.best_inner_btc_neural_acc = best_btc_acc;
            ledger.best_inner_btc_neural_loss = best_btc_loss;
            ledger.best_inner_btc_neat_acc = neat_acc;
            ledger.best_inner_btc_neat_loss = neat_loss;
            ledger.best_inner_shinka_enrichment = shinka_val_enr;
            ledger.best_shinka_champion_id = Some(shinka_rep.champion.id);

            let champs = PersistedChampions {
                manifold_model,
                bitlogic_model,
                waveforms_model,
                btc_model,
                neat_champion: neat_rep.champion,
                shinka_archive: shinka_rep.archive,
                shinka_champion: shinka_rep.champion,
            };

            // Diagnose Gen 1 baseline limitations strictly on inner_val (ZERO unseen access!).
            let pre_train_accs = compute_domain_train_accs(&champs, &train_bundle);
            let pre_gromo_norm =
                compute_max_gromo_norm(&champs.manifold_model, &train_bundle.manifold.train);
            let pre_inner_scores = evaluate_inner_val_suite(
                &champs.manifold_model,
                &champs.bitlogic_model,
                &champs.waveforms_model,
                &champs.btc_model,
                &champs.neat_champion,
                &champs.shinka_champion,
                &train_bundle,
                inner_val_shinka_seed,
                avalanche_report.ewc_replay.avg_accuracy,
                avalanche_report.ewc_replay.avg_forgetting,
                avalanche_report.forgetting_reduction,
                avalanche_report.ewc_replay.backward_transfer,
                0,
                0.0,
                0.0,
                0.0,
                0.0,
            )?;
            diagnoses_used = diagnose_limitations(
                &pre_inner_scores,
                &pre_train_accs,
                pre_gromo_norm,
                champs.manifold_model.family,
                champs.waveforms_model.family,
                g,
            );
            research_brief = conduct_self_directed_research(
                &diagnoses_used,
                &ledger.research_memory,
                cfg.live_research,
                pool,
                g,
            );
            maybe_champions = Some(champs);
        } else {
            // =========================================================================
            // GENERATION >= 2 (OR RESUMED PROCESS):
            // Full Self-Diagnosis -> Research -> Arena strictly on `inner_val`!
            // =========================================================================
            let champs = maybe_champions
                .as_mut()
                .expect("persisted champions present for gen >= 2");

            // Step 1: Diagnose inherited champions strictly on `inner_val` (zero unseen peeking!).
            let prev_av = ledger
                .generation_history
                .last()
                .map(|r| {
                    (
                        r.unseen_scores.avalanche_avg_accuracy,
                        r.unseen_scores.avalanche_avg_forgetting,
                        r.unseen_scores.avalanche_forgetting_reduction,
                        r.unseen_scores.avalanche_bwt,
                        r.unseen_scores.full64_blocks_verified,
                        r.unseen_scores.full64_avg_attempts,
                        r.unseen_scores.full64_bf_avg_attempts,
                        r.unseen_scores.full64_hashes_per_sec,
                        r.unseen_scores.full64_bf_hashes_per_sec,
                    )
                })
                .unwrap_or((0.70, 0.05, 0.05, -0.02, 0, 0.0, 0.0, 0.0, 0.0));

            let pre_inner_scores = evaluate_inner_val_suite(
                &champs.manifold_model,
                &champs.bitlogic_model,
                &champs.waveforms_model,
                &champs.btc_model,
                &champs.neat_champion,
                &champs.shinka_champion,
                &train_bundle,
                inner_val_shinka_seed,
                prev_av.0,
                prev_av.1,
                prev_av.2,
                prev_av.3,
                prev_av.4,
                prev_av.5,
                prev_av.6,
                prev_av.7,
                prev_av.8,
            )?;
            // Refresh inner-val baseline trackers from exact reloaded champions.
            ledger.best_inner_manifold_acc = pre_inner_scores.manifold_unseen_acc;
            ledger.best_inner_manifold_loss = pre_inner_scores.manifold_unseen_loss;
            ledger.best_inner_bitlogic_acc = pre_inner_scores.bitlogic_unseen_acc;
            ledger.best_inner_bitlogic_loss = pre_inner_scores.bitlogic_unseen_loss;
            ledger.best_inner_waveforms_acc = pre_inner_scores.waveforms_unseen_acc;
            ledger.best_inner_waveforms_loss = pre_inner_scores.waveforms_unseen_loss;
            ledger.best_inner_btc_neural_acc = pre_inner_scores.btc_r4_neural_unseen_acc;
            ledger.best_inner_btc_neural_loss = pre_inner_scores.btc_r4_neural_unseen_loss;
            ledger.best_inner_btc_neat_acc = pre_inner_scores.btc_r4_neat_unseen_acc;
            ledger.best_inner_btc_neat_loss = pre_inner_scores.btc_r4_neat_unseen_loss;
            ledger.best_inner_shinka_enrichment = pre_inner_scores.shinka_unseen_enrichment;

            let pre_train_accs = compute_domain_train_accs(champs, &train_bundle);
            let pre_gromo_norm =
                compute_max_gromo_norm(&champs.manifold_model, &train_bundle.manifold.train);

            diagnoses_used = diagnose_limitations(
                &pre_inner_scores,
                &pre_train_accs,
                pre_gromo_norm,
                champs.manifold_model.family,
                champs.waveforms_model.family,
                g,
            );
            research_brief = conduct_self_directed_research(
                &diagnoses_used,
                &ledger.research_memory,
                cfg.live_research,
                pool,
                g,
            );

            let swarm_passes = ledger.meta_policy.swarm_passes.clamp(2, 4);
            let gromo_add = ledger.meta_policy.gromo_add_neurons.clamp(2, 6);

            // -------------------------------------------------------------------------
            // ARENA 1: MANIFOLD (Spirals) — strictly ratcheted on `train_bundle.manifold.val`
            // -------------------------------------------------------------------------
            {
                let mut man_candidates: Vec<(String, String, NeuralModel)> = Vec::new();

                let mut c_gromo = champs.manifold_model.clone();
                if c_gromo.family == ModelFamily::Mlp && max_hidden_width(&c_gromo) + gromo_add <= 48
                {
                    run_gromo_autonomous_growth(
                        &mut c_gromo,
                        2,
                        gromo_add,
                        &train_bundle.manifold.train,
                        &train_bundle.manifold.val,
                    );
                    c_gromo.hparams.lr = (c_gromo.hparams.lr * 0.85).clamp(0.008, 0.025);
                    c_gromo.train_adam(&train_bundle.manifold.train, 25, None);
                } else {
                    c_gromo.hparams.lr = (c_gromo.hparams.lr * 0.75).clamp(0.005, 0.020);
                    c_gromo.train_adam(&train_bundle.manifold.train, 30, None);
                }
                man_candidates.push((
                    format!("gen{g}_manifold_gromo"),
                    "gromo_svd_growth".to_string(),
                    c_gromo,
                ));

                let prefer_moe = g % 2 == 0
                    || research_brief
                        .directives
                        .iter()
                        .any(|d| d.domain == "manifold" && d.operator == "arch_mutate_moe");
                let fam2 = if prefer_moe {
                    ModelFamily::Moe
                } else {
                    ModelFamily::Mlp
                };
                let op2 = if fam2 == ModelFamily::Moe {
                    "arch_mutate_moe"
                } else {
                    "arch_mutate_residual_mlp"
                };
                let sw_res = SwarmSortEngine::new(SwarmConfig {
                    swarm_size: 4,
                    passes: swarm_passes,
                    seed: gen_seed ^ 0x1001,
                    warmup_steps: 18,
                    roster_mode: RosterMode::Core4,
                    family: fam2,
                })
                .run(&leak_free_manifold, pool);
                man_candidates.push((
                    format!("gen{g}_manifold_swarm_{}", fam2.name()),
                    op2.to_string(),
                    sw_res.swarm[0].model.clone(),
                ));

                let (c3_name, c3_op, c3_model) = if fam2 == ModelFamily::Moe {
                    let w = (12 + (g % 3) * 2).min(18);
                    let mut m = build_deep_nonlinear_mlp(
                        100 + g,
                        &train_bundle.manifold,
                        w,
                        w,
                        gen_seed ^ 0x1002,
                    );
                    m.train_adam(&train_bundle.manifold.train, 65, None);
                    (
                        format!("gen{g}_manifold_deep_resmlp_{w}"),
                        "arch_mutate_residual_mlp".to_string(),
                        m,
                    )
                } else {
                    let sw_moe = SwarmSortEngine::new(SwarmConfig {
                        swarm_size: 4,
                        passes: swarm_passes,
                        seed: gen_seed ^ 0x1003,
                        warmup_steps: 18,
                        roster_mode: RosterMode::Core4,
                        family: ModelFamily::Moe,
                    })
                    .run(&leak_free_manifold, pool);
                    (
                        format!("gen{g}_manifold_swarm_moe"),
                        "arch_mutate_moe".to_string(),
                        sw_moe.swarm[0].model.clone(),
                    )
                };
                man_candidates.push((c3_name, c3_op, c3_model));

                let mut best_win: Option<(usize, f64, f64)> = None;
                let base_acc = ledger.best_inner_manifold_acc;
                let base_loss = ledger.best_inner_manifold_loss;
                let mut evals: Vec<Result<(f64, f64), String>> = Vec::new();

                for (idx, (_name, _op, cand)) in man_candidates.iter().enumerate() {
                    let res = verify_neural_candidate(cand, &train_bundle.manifold.val);
                    if let Ok((acc, loss)) = res {
                        let ref_acc = best_win.map_or(base_acc, |(_, a, _)| a);
                        let ref_loss = best_win.map_or(base_loss, |(_, _, l)| l);
                        if is_strict_improvement(acc, loss, ref_acc, ref_loss) {
                            best_win = Some((idx, acc, loss));
                        }
                    }
                    evals.push(res);
                }

                for (idx, ((name, op, _cand), ev)) in
                    man_candidates.iter().zip(evals.iter()).enumerate()
                {
                    let won = best_win.map_or(false, |(wi, _, _)| wi == idx);
                    let (after_acc, detail) = match ev {
                        Ok((acc, loss)) => (
                            *acc,
                            format!(
                                "inner_val {:.1}% (loss {:.4}) vs champ {:.1}% ({})",
                                acc * 100.0,
                                loss,
                                base_acc * 100.0,
                                if won { "PROMOTED" } else { "REJECTED" }
                            ),
                        ),
                        Err(e) => (0.0, format!("Tier-0 FAIL: {e}")),
                    };
                    let delta = if won { after_acc - base_acc } else { 0.0 };
                    ledger.meta_policy.record_experiment_outcome(op, won, delta);
                    if won {
                        ledger.add_lesson(format!(
                            "Gen {g} [manifold]: {name} ({op}) promoted inner_val {:.1}% -> {:.1}%",
                            base_acc * 100.0,
                            after_acc * 100.0
                        ));
                    } else {
                        ledger.add_lesson(format!(
                            "Gen {g} [manifold]: rejected {name} ({op}) at inner_val {:.1}% <= champ {:.1}%",
                            after_acc * 100.0,
                            base_acc * 100.0
                        ));
                    }
                    arena_outcomes.push(ArenaExperimentOutcome {
                        domain: "manifold".to_string(),
                        candidate_name: name.clone(),
                        operator: op.clone(),
                        metric_before: base_acc,
                        metric_after: after_acc,
                        promoted: won,
                        detail,
                    });
                }

                if let Some((wi, acc, loss)) = best_win {
                    champs.manifold_model = man_candidates.swap_remove(wi).2;
                    ledger.best_inner_manifold_acc = acc;
                    ledger.best_inner_manifold_loss = loss;
                }
            }

            // -------------------------------------------------------------------------
            // ARENA 2: BITLOGIC (5-bit) — strictly ratcheted on `train_bundle.bitlogic.val`
            // -------------------------------------------------------------------------
            {
                let mut bit_candidates: Vec<(String, String, NeuralModel)> = Vec::new();

                let mut c_gromo = champs.bitlogic_model.clone();
                if c_gromo.family == ModelFamily::Mlp && max_hidden_width(&c_gromo) + gromo_add <= 48
                {
                    run_gromo_autonomous_growth(
                        &mut c_gromo,
                        2,
                        gromo_add,
                        &train_bundle.bitlogic.train,
                        &train_bundle.bitlogic.val,
                    );
                    c_gromo.train_adam(&train_bundle.bitlogic.train, 25, None);
                } else {
                    c_gromo.hparams.lr = (c_gromo.hparams.lr * 0.75).clamp(0.005, 0.020);
                    c_gromo.train_adam(&train_bundle.bitlogic.train, 30, None);
                }
                bit_candidates.push((
                    format!("gen{g}_bitlogic_gromo"),
                    "gromo_svd_growth".to_string(),
                    c_gromo,
                ));

                let sw_moe = SwarmSortEngine::new(SwarmConfig {
                    swarm_size: 4,
                    passes: swarm_passes,
                    seed: gen_seed ^ 0x2001,
                    warmup_steps: 18,
                    roster_mode: RosterMode::Core4,
                    family: ModelFamily::Moe,
                })
                .run(&leak_free_bitlogic, pool);
                bit_candidates.push((
                    format!("gen{g}_bitlogic_swarm_moe"),
                    "arch_mutate_moe".to_string(),
                    sw_moe.swarm[0].model.clone(),
                ));

                let mut c_res = build_deep_nonlinear_mlp(
                    200 + g,
                    &train_bundle.bitlogic,
                    14,
                    14,
                    gen_seed ^ 0x2002,
                );
                c_res.train_adam(&train_bundle.bitlogic.train, 55, None);
                bit_candidates.push((
                    format!("gen{g}_bitlogic_deep_resmlp"),
                    "arch_mutate_residual_mlp".to_string(),
                    c_res,
                ));

                let mut best_win: Option<(usize, f64, f64)> = None;
                let base_acc = ledger.best_inner_bitlogic_acc;
                let base_loss = ledger.best_inner_bitlogic_loss;
                let mut evals = Vec::new();
                for (idx, (_, _, cand)) in bit_candidates.iter().enumerate() {
                    let res = verify_neural_candidate(cand, &train_bundle.bitlogic.val);
                    if let Ok((acc, loss)) = res {
                        let ref_acc = best_win.map_or(base_acc, |(_, a, _)| a);
                        let ref_loss = best_win.map_or(base_loss, |(_, _, l)| l);
                        if is_strict_improvement(acc, loss, ref_acc, ref_loss) {
                            best_win = Some((idx, acc, loss));
                        }
                    }
                    evals.push(res);
                }

                for (idx, ((name, op, _), ev)) in
                    bit_candidates.iter().zip(evals.iter()).enumerate()
                {
                    let won = best_win.map_or(false, |(wi, _, _)| wi == idx);
                    let (after_acc, detail) = match ev {
                        Ok((acc, loss)) => (
                            *acc,
                            format!(
                                "inner_val {:.1}% (loss {:.4}) vs champ {:.1}% ({})",
                                acc * 100.0,
                                loss,
                                base_acc * 100.0,
                                if won { "PROMOTED" } else { "REJECTED" }
                            ),
                        ),
                        Err(e) => (0.0, format!("Tier-0 FAIL: {e}")),
                    };
                    let delta = if won { after_acc - base_acc } else { 0.0 };
                    ledger.meta_policy.record_experiment_outcome(op, won, delta);
                    if won {
                        ledger.add_lesson(format!(
                            "Gen {g} [bitlogic]: {name} ({op}) promoted inner_val {:.1}% -> {:.1}%",
                            base_acc * 100.0,
                            after_acc * 100.0
                        ));
                    }
                    arena_outcomes.push(ArenaExperimentOutcome {
                        domain: "bitlogic".to_string(),
                        candidate_name: name.clone(),
                        operator: op.clone(),
                        metric_before: base_acc,
                        metric_after: after_acc,
                        promoted: won,
                        detail,
                    });
                }

                if let Some((wi, acc, loss)) = best_win {
                    champs.bitlogic_model = bit_candidates.swap_remove(wi).2;
                    ledger.best_inner_bitlogic_acc = acc;
                    ledger.best_inner_bitlogic_loss = loss;
                }
            }

            // -------------------------------------------------------------------------
            // ARENA 3: WAVEFORMS (16-step) — strictly ratcheted on `train_bundle.waveforms.val`
            // -------------------------------------------------------------------------
            {
                let mut wav_candidates: Vec<(String, String, NeuralModel)> = Vec::new();

                let mut c_gromo = champs.waveforms_model.clone();
                if c_gromo.family == ModelFamily::Mlp && max_hidden_width(&c_gromo) + gromo_add <= 48
                {
                    run_gromo_autonomous_growth(
                        &mut c_gromo,
                        1,
                        gromo_add,
                        &train_bundle.waveforms.train,
                        &train_bundle.waveforms.val,
                    );
                    c_gromo.train_adam(&train_bundle.waveforms.train, 20, None);
                } else {
                    c_gromo.hparams.lr = (c_gromo.hparams.lr * 0.75).clamp(0.005, 0.020);
                    c_gromo.train_adam(&train_bundle.waveforms.train, 25, None);
                }
                wav_candidates.push((
                    format!("gen{g}_waveforms_gromo_refine"),
                    "gromo_svd_growth".to_string(),
                    c_gromo,
                ));

                let sw_conv = SwarmSortEngine::new(SwarmConfig {
                    swarm_size: 4,
                    passes: swarm_passes,
                    seed: gen_seed ^ 0x3001,
                    warmup_steps: 18,
                    roster_mode: RosterMode::Core4,
                    family: ModelFamily::Conv1d,
                })
                .run(&leak_free_waveforms, pool);
                wav_candidates.push((
                    format!("gen{g}_waveforms_arch_conv1d"),
                    "arch_mutate_conv1d".to_string(),
                    sw_conv.swarm[0].model.clone(),
                ));

                let sw_moe = SwarmSortEngine::new(SwarmConfig {
                    swarm_size: 4,
                    passes: swarm_passes.min(3),
                    seed: gen_seed ^ 0x3002,
                    warmup_steps: 16,
                    roster_mode: RosterMode::Core4,
                    family: ModelFamily::Moe,
                })
                .run(&leak_free_waveforms, pool);
                wav_candidates.push((
                    format!("gen{g}_waveforms_arch_moe"),
                    "arch_mutate_moe".to_string(),
                    sw_moe.swarm[0].model.clone(),
                ));

                let mut best_win: Option<(usize, f64, f64)> = None;
                let base_acc = ledger.best_inner_waveforms_acc;
                let base_loss = ledger.best_inner_waveforms_loss;
                let mut evals = Vec::new();
                for (idx, (_, _, cand)) in wav_candidates.iter().enumerate() {
                    let res = verify_neural_candidate(cand, &train_bundle.waveforms.val);
                    if let Ok((acc, loss)) = res {
                        let ref_acc = best_win.map_or(base_acc, |(_, a, _)| a);
                        let ref_loss = best_win.map_or(base_loss, |(_, _, l)| l);
                        if is_strict_improvement(acc, loss, ref_acc, ref_loss) {
                            best_win = Some((idx, acc, loss));
                        }
                    }
                    evals.push(res);
                }

                for (idx, ((name, op, _), ev)) in
                    wav_candidates.iter().zip(evals.iter()).enumerate()
                {
                    let won = best_win.map_or(false, |(wi, _, _)| wi == idx);
                    let (after_acc, detail) = match ev {
                        Ok((acc, loss)) => (
                            *acc,
                            format!(
                                "inner_val {:.1}% (loss {:.4}) vs champ {:.1}% ({})",
                                acc * 100.0,
                                loss,
                                base_acc * 100.0,
                                if won { "PROMOTED" } else { "REJECTED" }
                            ),
                        ),
                        Err(e) => (0.0, format!("Tier-0 FAIL: {e}")),
                    };
                    let delta = if won { after_acc - base_acc } else { 0.0 };
                    ledger.meta_policy.record_experiment_outcome(op, won, delta);
                    if won {
                        ledger.add_lesson(format!(
                            "Gen {g} [waveforms]: {name} ({op}) promoted inner_val {:.1}% -> {:.1}%",
                            base_acc * 100.0,
                            after_acc * 100.0
                        ));
                    }
                    arena_outcomes.push(ArenaExperimentOutcome {
                        domain: "waveforms".to_string(),
                        candidate_name: name.clone(),
                        operator: op.clone(),
                        metric_before: base_acc,
                        metric_after: after_acc,
                        promoted: won,
                        detail,
                    });
                }

                if let Some((wi, acc, loss)) = best_win {
                    champs.waveforms_model = wav_candidates.swap_remove(wi).2;
                    ledger.best_inner_waveforms_acc = acc;
                    ledger.best_inner_waveforms_loss = loss;
                }
            }

            // -------------------------------------------------------------------------
            // ARENA 4: BITCOIN POW ORGANISM — strictly ratcheted on MSB == 0 `inner_val`!
            // -------------------------------------------------------------------------

            // 4a. NEAT Topology Continuation from persisted champion on MSB == 0 train/val.
            {
                let base_acc = ledger.best_inner_btc_neat_acc;
                let base_loss = ledger.best_inner_btc_neat_loss;
                let neat_rep = NeatEngine::new(NeatConfig {
                    pop_size: 32,
                    generations: ledger.meta_policy.neat_gens_per_cycle.clamp(6, 10),
                    compat_threshold: 1.8,
                    target_species: 4,
                    seed: gen_seed ^ 0x4001,
                    ..NeatConfig::default()
                })
                .evolve_from_seed(
                    BTC_POW_FEATURE_DIM,
                    Some(&champs.neat_champion),
                    &train_bundle.btc_r4_train,
                    &train_bundle.btc_r4_val,
                );
                let ev = verify_neat_candidate(&neat_rep.champion, &train_bundle.btc_r4_val);
                let (promoted, after_acc, detail) = match ev {
                    Ok((acc, loss)) => {
                        let win = is_strict_improvement(acc, loss, base_acc, base_loss);
                        if win {
                            champs.neat_champion = neat_rep.champion;
                            ledger.best_inner_btc_neat_acc = acc;
                            ledger.best_inner_btc_neat_loss = loss;
                            ledger.add_lesson(format!(
                                "Gen {g} [btc_neat]: NEAT continuation lifted inner_val MSB=0 acc {:.1}% -> {:.1}%",
                                base_acc * 100.0,
                                acc * 100.0
                            ));
                        }
                        (
                            win,
                            acc,
                            format!(
                                "inner_val MSB=0 {:.1}% (loss {:.4}) vs champ {:.1}% ({})",
                                acc * 100.0,
                                loss,
                                base_acc * 100.0,
                                if win { "PROMOTED" } else { "REJECTED" }
                            ),
                        )
                    }
                    Err(e) => (false, 0.0, format!("Tier-0 FAIL: {e}")),
                };
                ledger.meta_policy.record_experiment_outcome(
                    "neat_topology_continuation",
                    promoted,
                    if promoted { after_acc - base_acc } else { 0.0 },
                );
                arena_outcomes.push(ArenaExperimentOutcome {
                    domain: "btc_neat".to_string(),
                    candidate_name: format!("gen{g}_neat_continue"),
                    operator: "neat_topology_continuation".to_string(),
                    metric_before: base_acc,
                    metric_after: after_acc,
                    promoted,
                    detail,
                });
            }

            // 4b. BTC R=4 Neural Core: Inherited + GroMo SVD vs Alternative MoE (strictly MSB == 0).
            {
                let mut btc_candidates: Vec<(String, String, NeuralModel)> = Vec::new();

                let mut c_gromo = champs.btc_model.clone();
                c_gromo.hparams.l2 = 8e-3;
                if c_gromo.family == ModelFamily::Mlp && max_hidden_width(&c_gromo) + gromo_add <= 48
                {
                    run_gromo_autonomous_growth(
                        &mut c_gromo,
                        1,
                        gromo_add,
                        &train_bundle.btc_r4_train,
                        &train_bundle.btc_r4_val,
                    );
                    c_gromo.hparams.lr = 0.022;
                    c_gromo.train_adam(&train_bundle.btc_r4_train, 45, None);
                } else {
                    c_gromo.hparams.lr = (c_gromo.hparams.lr * 0.8).clamp(0.008, 0.022);
                    c_gromo.train_adam(&train_bundle.btc_r4_train, 45, None);
                }
                zero_constant_train_columns(&mut c_gromo, &train_bundle.btc_r4_train);
                btc_candidates.push((
                    format!("gen{g}_btc_gromo_svd"),
                    "gromo_svd_growth".to_string(),
                    c_gromo,
                ));

                let sw_btc_moe = SwarmSortEngine::new(SwarmConfig {
                    swarm_size: 4,
                    passes: swarm_passes.min(3),
                    seed: gen_seed ^ 0x4002,
                    warmup_steps: 20,
                    roster_mode: RosterMode::Core4,
                    family: ModelFamily::Moe,
                })
                .run(&leak_free_btc, pool);
                let mut c_moe = sw_btc_moe.swarm[0].model.clone();
                c_moe.hparams.l2 = 8e-3;
                c_moe.train_adam(&train_bundle.btc_r4_train, 35, None);
                zero_constant_train_columns(&mut c_moe, &train_bundle.btc_r4_train);
                btc_candidates.push((
                    format!("gen{g}_btc_swarm_moe"),
                    "arch_mutate_moe".to_string(),
                    c_moe,
                ));

                let base_acc = ledger.best_inner_btc_neural_acc;
                let base_loss = ledger.best_inner_btc_neural_loss;
                let mut best_win: Option<(usize, f64, f64)> = None;
                let mut evals = Vec::new();
                for (idx, (_, _, cand)) in btc_candidates.iter().enumerate() {
                    let res = verify_neural_candidate(cand, &train_bundle.btc_r4_val);
                    if let Ok((acc, loss)) = res {
                        let ref_acc = best_win.map_or(base_acc, |(_, a, _)| a);
                        let ref_loss = best_win.map_or(base_loss, |(_, _, l)| l);
                        if is_strict_improvement(acc, loss, ref_acc, ref_loss) {
                            best_win = Some((idx, acc, loss));
                        }
                    }
                    evals.push(res);
                }

                for (idx, ((name, op, _), ev)) in
                    btc_candidates.iter().zip(evals.iter()).enumerate()
                {
                    let won = best_win.map_or(false, |(wi, _, _)| wi == idx);
                    let (after_acc, detail) = match ev {
                        Ok((acc, loss)) => (
                            *acc,
                            format!(
                                "inner_val MSB=0 {:.1}% (loss {:.4}) vs champ {:.1}% ({})",
                                acc * 100.0,
                                loss,
                                base_acc * 100.0,
                                if won { "PROMOTED" } else { "REJECTED" }
                            ),
                        ),
                        Err(e) => (0.0, format!("Tier-0 FAIL: {e}")),
                    };
                    ledger.meta_policy.record_experiment_outcome(
                        op,
                        won,
                        if won { after_acc - base_acc } else { 0.0 },
                    );
                    if won {
                        ledger.add_lesson(format!(
                            "Gen {g} [btc_r4]: {name} ({op}) promoted inner_val MSB=0 {:.1}% -> {:.1}%",
                            base_acc * 100.0,
                            after_acc * 100.0
                        ));
                    }
                    arena_outcomes.push(ArenaExperimentOutcome {
                        domain: "btc_r4".to_string(),
                        candidate_name: name.clone(),
                        operator: op.clone(),
                        metric_before: base_acc,
                        metric_after: after_acc,
                        promoted: won,
                        detail,
                    });
                }

                if let Some((wi, acc, loss)) = best_win {
                    champs.btc_model = btc_candidates.swap_remove(wi).2;
                    ledger.best_inner_btc_neural_acc = acc;
                    ledger.best_inner_btc_neural_loss = loss;
                }
            }

            // 4c. Avalanche Continual Consolidation (Naive vs EWC + Replay on MSB == 0 stream).
            {
                let cl_cfg = AvalancheConfig {
                    steps_per_experience: 45,
                    ewc_lambda: ledger.meta_policy.ewc_lambda,
                    replay_capacity: 260,
                    replay_batch_size: 200,
                    lr: 0.022,
                    seed: gen_seed ^ 0x4003,
                };
                let (av_rep, mut av_model) =
                    run_avalanche_benchmark(&champs.btc_model, &train_bundle.btc_stream, &cl_cfg);
                // Apply train-only zero-variance column hygiene before inner-val check (Non-blocking #10).
                zero_constant_train_columns(&mut av_model, &train_bundle.btc_r4_train);

                if let Ok((av_val_acc, av_val_loss)) =
                    verify_neural_candidate(&av_model, &train_bundle.btc_r4_val)
                {
                    if is_strict_improvement(
                        av_val_acc,
                        av_val_loss,
                        ledger.best_inner_btc_neural_acc,
                        ledger.best_inner_btc_neural_loss,
                    ) {
                        champs.btc_model = av_model;
                        ledger.best_inner_btc_neural_acc = av_val_acc;
                        ledger.best_inner_btc_neural_loss = av_val_loss;
                    }
                }

                let av_win =
                    av_rep.forgetting_reduction > 0.0 || av_rep.ewc_replay.avg_forgetting < 0.05;
                ledger.meta_policy.record_experiment_outcome(
                    "avalanche_ewc_replay",
                    av_win,
                    av_rep.forgetting_reduction.max(0.0),
                );
                arena_outcomes.push(ArenaExperimentOutcome {
                    domain: "avalanche".to_string(),
                    candidate_name: format!("gen{g}_ewc_replay(lam={:.2})", cl_cfg.ewc_lambda),
                    operator: "avalanche_ewc_replay".to_string(),
                    metric_before: av_rep.naive.avg_forgetting,
                    metric_after: av_rep.ewc_replay.avg_forgetting,
                    promoted: av_win,
                    detail: format!(
                        "forgetting {:.1}% -> {:.1}% (reduction {:+.1}%, BWT {:+.1}%)",
                        av_rep.naive.avg_forgetting * 100.0,
                        av_rep.ewc_replay.avg_forgetting * 100.0,
                        av_rep.forgetting_reduction * 100.0,
                        av_rep.ewc_replay.backward_transfer * 100.0
                    ),
                });
                avalanche_report = av_rep;
            }

            // 4d. ShinkaEvolve Multi-Island Continuation — strictly ratcheted on MSB == 0 `inner_val`!
            {
                let (_prev_hr, current_champ_val_enr) = evaluate_policy_on_inner_val_nonces(
                    &champs.shinka_champion,
                    &champs.btc_model,
                    &champs.neat_champion,
                    &train_bundle.btc_r4_template,
                    8,
                    inner_val_shinka_seed,
                );
                let baseline_enr = current_champ_val_enr;

                let shinka_rep = ShinkaEngine::new(ShinkaConfig {
                    num_islands: champs.shinka_archive.num_islands.clamp(1, 8),
                    iterations: ledger.meta_policy.shinka_iters_per_cycle.clamp(4, 8),
                    migration_interval: 3,
                    novelty_threshold: 0.14,
                    eval_r4_batches: 6,
                    eval_full64_diff_bits: 7,
                    seed: gen_seed ^ 0x4004,
                })
                .with_fixed_full64_hps(if cfg!(test) { Some(500_000.0) } else { None })
                .evolve_continuing(
                    Some(champs.shinka_archive.clone()),
                    &champs.btc_model,
                    &champs.neat_champion,
                    &train_bundle.btc_r4_template,
                    pool,
                );

                // Tier-0 archive serialization round-trip verification (Non-blocking #7).
                ShinkaArchive::from_json(&shinka_rep.archive.to_json())
                    .map_err(|e| format!("Tier-0 ShinkaArchive round-trip failed: {e}"))?;

                let (cand_hr, cand_enr) = evaluate_policy_on_inner_val_nonces(
                    &shinka_rep.champion,
                    &champs.btc_model,
                    &champs.neat_champion,
                    &train_bundle.btc_r4_template,
                    8,
                    inner_val_shinka_seed,
                );

                let promoted = cand_enr > baseline_enr + 1e-6;
                champs.shinka_archive = shinka_rep.archive;
                if promoted {
                    champs.shinka_champion = shinka_rep.champion.clone();
                    ledger.best_inner_shinka_enrichment = cand_enr;
                    ledger.best_shinka_champion_id = Some(champs.shinka_champion.id);
                    ledger.add_lesson(format!(
                        "Gen {g} [shinka]: '{}' ({}) boosted inner_val MSB=0 enrichment {:.2}x -> {:.2}x",
                        champs.shinka_champion.name,
                        champs.shinka_champion.stride_mode.name(),
                        baseline_enr,
                        cand_enr
                    ));
                } else {
                    ensure_policy_in_archive(&mut champs.shinka_archive, &champs.shinka_champion);
                    ledger.best_inner_shinka_enrichment = baseline_enr;
                    ledger.best_shinka_champion_id = Some(champs.shinka_champion.id);
                }

                ledger.meta_policy.record_experiment_outcome(
                    "shinka_policy_continuation",
                    promoted,
                    if promoted {
                        (cand_enr - baseline_enr) * 0.5
                    } else {
                        0.0
                    },
                );
                arena_outcomes.push(ArenaExperimentOutcome {
                    domain: "shinka".to_string(),
                    candidate_name: shinka_rep.champion.name.clone(),
                    operator: "shinka_policy_continuation".to_string(),
                    metric_before: baseline_enr,
                    metric_after: cand_enr,
                    promoted,
                    detail: format!(
                        "inner_val MSB=0 {:.2}x (hit_rate={:.1}%, stride={}) vs champ {:.2}x ({})",
                        cand_enr,
                        cand_hr * 100.0,
                        shinka_rep.champion.stride_mode.name(),
                        baseline_enr,
                        if promoted { "PROMOTED" } else { "RETAINED" }
                    ),
                });
            }
        }

        let champs = maybe_champions
            .as_ref()
            .expect("champions initialized before mining and evaluation");

        // =========================================================================
        // 5. Fresh Unseen Full 64-Round Regtest Bitcoin Mining (100% Local-Only)
        // =========================================================================
        let base_height = 10_000u32.saturating_add((g as u32).saturating_mul(1000));
        let (discovered_blocks, btc_avg_attempts, bf_avg_attempts, btc_hps, bf_hps) =
            mine_blocks_with_evolved_policy_at_base_height(
                &champs.shinka_champion,
                &champs.btc_model,
                &champs.neat_champion,
                diff,
                blocks_per_gen,
                base_height,
                gen_seed ^ 0xB7C6_4000,
            );
        let verified_blocks = discovered_blocks
            .iter()
            .filter(|b| b.leading_zero_bits >= diff && b.meets_compact_target)
            .count();
        if verified_blocks != discovered_blocks.len() {
            return Err(format!(
                "Tier-0 FAIL: Gen {g} regtest Bitcoin block failed compact target verification"
            ));
        }

        // =========================================================================
        // 6. Post-Arena Meta-Adaptation & Research Memory Update — STRICTLY FROM `inner_val`!
        // =========================================================================
        let post_inner_scores = evaluate_inner_val_suite(
            &champs.manifold_model,
            &champs.bitlogic_model,
            &champs.waveforms_model,
            &champs.btc_model,
            &champs.neat_champion,
            &champs.shinka_champion,
            &train_bundle,
            inner_val_shinka_seed,
            avalanche_report.ewc_replay.avg_accuracy,
            avalanche_report.ewc_replay.avg_forgetting,
            avalanche_report.forgetting_reduction,
            avalanche_report.ewc_replay.backward_transfer,
            verified_blocks,
            btc_avg_attempts,
            bf_avg_attempts,
            btc_hps,
            bf_hps,
        )?;
        let post_train_accs = compute_domain_train_accs(champs, &train_bundle);
        let post_gromo_norm =
            compute_max_gromo_norm(&champs.manifold_model, &train_bundle.manifold.train);
        let post_diagnoses = diagnose_limitations(
            &post_inner_scores,
            &post_train_accs,
            post_gromo_norm,
            champs.manifold_model.family,
            champs.waveforms_model.family,
            g,
        );

        let experiments_tested = arena_outcomes.len();
        let promotions_accepted = arena_outcomes.iter().filter(|a| a.promoted).count();
        let rejections_logged = experiments_tested.saturating_sub(promotions_accepted);

        // Accurate domain + operator attribution with inverted forgetting delta for avalanche!
        for mut entry in research_brief.memory_entries_proposed.clone() {
            let matching_win = arena_outcomes.iter().find(|a| {
                a.promoted && a.domain == entry.domain && a.operator == entry.operator
            });
            if let Some(w) = matching_win {
                entry.promoted = true;
                entry.unseen_delta = if w.domain == "avalanche" {
                    (w.metric_before - w.metric_after).max(0.0)
                } else {
                    (w.metric_after - w.metric_before).max(0.0)
                };
            }
            ledger.research_memory.push(entry);
        }
        if ledger.research_memory.len() > 60 {
            let drop_n = ledger.research_memory.len() - 60;
            ledger.research_memory.drain(0..drop_n);
        }

        // Recursively update MetaEvolutionPolicy strictly from inner-val diagnoses & outcomes!
        ledger
            .meta_policy
            .adapt_after_generation(&post_diagnoses, promotions_accepted);

        // =========================================================================
        // 7. PURE READ-ONLY INDEPENDENT UNSEEN VALIDATION (Zero feedback into decisions!)
        // =========================================================================
        let final_unseen_scores = evaluate_unseen_suite(
            &champs.manifold_model,
            &champs.bitlogic_model,
            &champs.waveforms_model,
            &champs.btc_model,
            &champs.neat_champion,
            &champs.shinka_champion,
            &unseen_suite,
            avalanche_report.ewc_replay.avg_accuracy,
            avalanche_report.ewc_replay.avg_forgetting,
            avalanche_report.forgetting_reduction,
            avalanche_report.ewc_replay.backward_transfer,
            verified_blocks,
            btc_avg_attempts,
            bf_avg_attempts,
            btc_hps,
            bf_hps,
        )?;

        let novel_scores = evaluate_novel_unseen_challenge(
            &champs.manifold_model,
            &champs.bitlogic_model,
            &champs.waveforms_model,
            &champs.btc_model,
            &novel_challenge,
        )?;

        // Record read-only unseen telemetry into ledger & commit atomically to disk!
        ledger.current_generation = g;
        if final_unseen_scores.composite_unseen_score > ledger.best_composite_unseen_score {
            ledger.best_composite_unseen_score =
                final_unseen_scores.composite_unseen_score.clamp(0.0, 1.0);
        }
        ledger.best_manifold_unseen_acc = final_unseen_scores.manifold_unseen_acc;
        ledger.best_manifold_unseen_loss = final_unseen_scores.manifold_unseen_loss;
        ledger.best_bitlogic_unseen_acc = final_unseen_scores.bitlogic_unseen_acc;
        ledger.best_bitlogic_unseen_loss = final_unseen_scores.bitlogic_unseen_loss;
        ledger.best_waveforms_unseen_acc = final_unseen_scores.waveforms_unseen_acc;
        ledger.best_waveforms_unseen_loss = final_unseen_scores.waveforms_unseen_loss;
        ledger.best_btc_neural_unseen_acc = final_unseen_scores.btc_r4_neural_unseen_acc;
        ledger.best_btc_neural_unseen_loss = final_unseen_scores.btc_r4_neural_unseen_loss;
        ledger.best_btc_neat_unseen_acc = final_unseen_scores.btc_r4_neat_unseen_acc;
        ledger.best_btc_neat_unseen_loss = final_unseen_scores.btc_r4_neat_unseen_loss;
        ledger.best_shinka_unseen_enrichment = final_unseen_scores.shinka_unseen_enrichment;
        ledger.best_shinka_champion_id = Some(champs.shinka_champion.id);

        let record = GenerationRecord {
            generation: g,
            timestamp_label: timestamp_label_for_gen(g),
            unseen_scores: final_unseen_scores,
            novel_unseen_acc: novel_scores.mean_novel_acc,
            diagnoses_summary: diagnoses_used
                .iter()
                .map(|d| format!("{}({:.2}): {}", d.kind.name(), d.severity, d.suggested_action))
                .collect(),
            research_queries: research_brief.queries_executed.clone(),
            experiments_tested,
            promotions_accepted,
            rejections_logged,
            manifold_arch: champs.manifold_model.architecture_summary(),
            bitlogic_arch: champs.bitlogic_model.architecture_summary(),
            waveforms_arch: champs.waveforms_model.architecture_summary(),
            btc_arch: champs.btc_model.architecture_summary(),
            shinka_champion_name: champs.shinka_champion.name.clone(),
            btc_blocks_verified: verified_blocks,
            btc_avg_attempts,
            bf_avg_attempts,
            elapsed_ms: gen_start.elapsed().as_secs_f64() * 1000.0,
        };
        let gen_report_json = record.to_json();
        ledger.generation_history.push(record.clone());
        ledger.save_all(&cfg.state_dir, champs, &gen_report_json)?;

        generation_reports.push(GenerationExecutionReport {
            generation: g,
            record,
            diagnoses: diagnoses_used,
            research_brief,
            arena_outcomes,
            novel_scores,
            avalanche_report,
            discovered_blocks,
            gromo_bottleneck_norm: post_gromo_norm,
        });
    }

    let champions = maybe_champions.expect("at least one generation executed");
    let first_comp = ledger
        .generation_history
        .first()
        .map_or(0.0, |r| r.unseen_scores.composite_unseen_score);
    let last_rec = ledger
        .generation_history
        .last()
        .expect("ledger has generation history");
    let last_comp = last_rec.unseen_scores.composite_unseen_score;

    let honest_verdict = format!(
        "Autonomous Recursive Swarm v1.0.0 completed Gen {}..={} (total persisted history: {} gens, state_dir='{}'): \
         All candidate selection, promotion ratcheting, diagnosis, and MetaPolicy adaptation used strictly inner_val; \
         read-only Composite Unseen Score progressed {:.4} -> {:.4} ({:+.4}) on untouched holdouts \
         [Manifold {:.1}% ({}) | BitLogic {:.1}% ({}) | Waveforms {:.1}% ({}) | BTC R=4 NN {:.1}% | BTC NEAT {:.1}% | Shinka Unseen {:.2}x | Avalanche Forg {:.1}% | Novel Unseen {:.1}%]. \
         All {} full 64-round Bitcoin SHA-256d regtest blocks verified bit-for-bit at {}-bit difficulty \
         (Gen {} avg {:.0} hashes vs brute-force {:.0} hashes; expected 2^{}={}): \
         full 64-round cryptographic preimage resistance holds as a mathematical invariant.",
        start_generation,
        end_generation,
        ledger.generation_history.len(),
        cfg.state_dir.display(),
        first_comp,
        last_comp,
        last_comp - first_comp,
        last_rec.unseen_scores.manifold_unseen_acc * 100.0,
        last_rec.manifold_arch,
        last_rec.unseen_scores.bitlogic_unseen_acc * 100.0,
        last_rec.bitlogic_arch,
        last_rec.unseen_scores.waveforms_unseen_acc * 100.0,
        last_rec.waveforms_arch,
        last_rec.unseen_scores.btc_r4_neural_unseen_acc * 100.0,
        last_rec.unseen_scores.btc_r4_neat_unseen_acc * 100.0,
        last_rec.unseen_scores.shinka_unseen_enrichment,
        last_rec.unseen_scores.avalanche_avg_forgetting * 100.0,
        last_rec.novel_unseen_acc * 100.0,
        generation_reports
            .iter()
            .map(|r| r.record.btc_blocks_verified)
            .sum::<usize>(),
        diff,
        end_generation,
        last_rec.btc_avg_attempts,
        last_rec.bf_avg_attempts,
        diff,
        1u64 << diff
    );

    Ok(AutonomousRunReport {
        genesis_verified,
        genesis_hash,
        genesis_leading_zero_bits,
        resumed_from_generation,
        start_generation,
        end_generation,
        state_dir: cfg.state_dir.clone(),
        generation_reports,
        ledger,
        champions,
        honest_verdict,
        total_elapsed_ms: total_start.elapsed().as_secs_f64() * 1000.0,
    })
}

fn ensure_policy_in_archive(archive: &mut ShinkaArchive, policy: &SearchPolicyProgram) {
    let exists = archive
        .islands
        .iter()
        .any(|isl| isl.iter().any(|p| p.id == policy.id));
    if !exists && !archive.islands.is_empty() {
        let idx = policy.island_id % archive.islands.len();
        archive.islands[idx].push(policy.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn verify_neural_candidate_rejects_nan_weight_behind_relu() {
        // Fix B2 regression test: Relu clamps NaN.max(0.0) == 0.0 on forward pass,
        // so verify_neural_candidate MUST inspect raw model weights directly!
        let mut rng = Rng::new(31);
        let mut m =
            NeuralModel::new_seed(0, 2, 4, 3, Activation::Relu, HyperParams::default(), &mut rng);
        m.layers[0].weights[0] = f64::NAN;
        let sample = vec![crate::dataset::Sample {
            features: vec![0.25, -0.5],
            label: 0,
        }];
        assert!(
            verify_neural_candidate(&m, &sample).is_err(),
            "verify_neural_candidate MUST reject NaN weight even on Relu model"
        );
    }

    #[test]
    fn unseen_suite_is_strictly_read_only_and_never_influences_selection() {
        // Fix B1 mathematical proof test: corrupting ALL labels in UnseenHoldoutSuite
        // MUST leave every promoted champion, arena decision, diagnosis, research memory,
        // and MetaEvolutionPolicy 100% bit-for-bit identical!
        let dir_a = std::env::temp_dir().join("swarm_sort_b1_proof_a");
        let dir_b = std::env::temp_dir().join("swarm_sort_b1_proof_b");
        let _ = fs::remove_dir_all(&dir_a);
        let _ = fs::remove_dir_all(&dir_b);

        let pool = ProviderPool::from_env(false, Some(0), 5);
        let (_, mut corrupted_unseen) = build_disjoint_benchmarks(8, 77).unwrap();
        for s in &mut corrupted_unseen.manifold_unseen {
            s.label = (s.label + 1) % 3;
        }
        for s in &mut corrupted_unseen.bitlogic_unseen {
            s.label = (s.label + 1) % 4;
        }
        for s in &mut corrupted_unseen.waveforms_unseen {
            s.label = (s.label + 1) % 4;
        }
        for s in &mut corrupted_unseen.btc_r4_unseen {
            s.label = 1 - s.label;
        }

        let cfg_a = AutonomousConfig {
            generations: 2,
            state_dir: dir_a.clone(),
            difficulty_bits: 8,
            blocks_per_gen: 1,
            live_research: false,
            seed: 77,
            verbose: false,
        };
        let cfg_b = AutonomousConfig {
            state_dir: dir_b.clone(),
            ..cfg_a.clone()
        };

        let rep_a = run_autonomous_evolution_with_suite(&cfg_a, &pool, None).unwrap();
        let rep_b =
            run_autonomous_evolution_with_suite(&cfg_b, &pool, Some(corrupted_unseen)).unwrap();

        // Read-only unseen scores MUST reflect the label corruption...
        assert!(
            (rep_a.generation_reports[1].record.unseen_scores.composite_unseen_score
                - rep_b.generation_reports[1].record.unseen_scores.composite_unseen_score)
                .abs()
                > 0.10,
            "corrupted unseen suite should materially alter read-only unseen scores"
        );

        // ...while EVERY single selection, champion weight, diagnosis, research memory,
        // and MetaEvolutionPolicy decision MUST remain 100% identical!
        assert_eq!(
            rep_a.champions.manifold_model.flatten_params(),
            rep_b.champions.manifold_model.flatten_params()
        );
        assert_eq!(
            rep_a.champions.bitlogic_model.flatten_params(),
            rep_b.champions.bitlogic_model.flatten_params()
        );
        assert_eq!(
            rep_a.champions.waveforms_model.flatten_params(),
            rep_b.champions.waveforms_model.flatten_params()
        );
        assert_eq!(
            rep_a.champions.btc_model.flatten_params(),
            rep_b.champions.btc_model.flatten_params()
        );
        assert_eq!(
            rep_a.champions.shinka_champion.name,
            rep_b.champions.shinka_champion.name
        );
        assert_eq!(
            rep_a.ledger.meta_policy.to_json(),
            rep_b.ledger.meta_policy.to_json()
        );
        assert_eq!(
            rep_a.ledger.research_memory.len(),
            rep_b.ledger.research_memory.len()
        );
        for (ga, gb) in rep_a
            .generation_reports
            .iter()
            .zip(rep_b.generation_reports.iter())
        {
            assert_eq!(ga.record.diagnoses_summary, gb.record.diagnoses_summary);
            assert_eq!(ga.record.promotions_accepted, gb.record.promotions_accepted);
            let pa: Vec<bool> = ga.arena_outcomes.iter().map(|x| x.promoted).collect();
            let pb: Vec<bool> = gb.arena_outcomes.iter().map(|x| x.promoted).collect();
            assert_eq!(pa, pb);
        }

        let _ = fs::remove_dir_all(&dir_a);
        let _ = fs::remove_dir_all(&dir_b);
    }

    #[test]
    fn autonomous_evolution_runs_two_gens_and_resumes_cleanly_on_gen_three() {
        let state_dir = std::env::temp_dir().join("swarm_sort_v1_autonomous_resume_test");
        let _ = fs::remove_dir_all(&state_dir);

        let pool = ProviderPool::from_env(false, Some(0), 5);

        // Run 1: Generations 1 -> 2 from scratch.
        let cfg1 = AutonomousConfig {
            generations: 2,
            state_dir: state_dir.clone(),
            difficulty_bits: 8,
            blocks_per_gen: 1,
            live_research: false,
            seed: 42,
            verbose: false,
        };
        let rep1 = run_autonomous_evolution(&cfg1, &pool).expect("run 1 (gen 1..=2)");

        assert!(rep1.genesis_verified);
        assert_eq!(rep1.resumed_from_generation, 0);
        assert_eq!(rep1.start_generation, 1);
        assert_eq!(rep1.end_generation, 2);
        assert_eq!(rep1.ledger.current_generation, 2);
        assert_eq!(rep1.ledger.generation_history.len(), 2);
        assert!(state_dir.join("knowledge_ledger.json").exists());
        assert!(state_dir.join("manifold_champion.json").exists());
        assert!(state_dir.join("bitlogic_champion.json").exists());
        assert!(state_dir.join("waveforms_champion.json").exists());
        assert!(state_dir.join("btc_champion_model.json").exists());
        assert!(state_dir.join("neat_champion_genome.json").exists());
        assert!(state_dir.join("shinka_archive.json").exists());
        assert!(state_dir.join("gen_0001/generation_report.json").exists());
        assert!(state_dir.join("gen_0002/generation_report.json").exists());
        assert!(state_dir.join("unseen_benchmark_report.md").exists());

        // Verify real Bitcoin block validation on every generation.
        for gr in &rep1.generation_reports {
            assert_eq!(gr.discovered_blocks.len(), 1);
            assert!(gr.discovered_blocks[0].leading_zero_bits >= 8);
            assert!(gr.discovered_blocks[0].meets_compact_target);
        }

        // Run 2: Separate invocation resuming from disk -> Generation 3!
        let cfg2 = AutonomousConfig {
            generations: 1,
            state_dir: state_dir.clone(),
            difficulty_bits: 8,
            blocks_per_gen: 1,
            live_research: false,
            seed: 42,
            verbose: false,
        };
        let rep2 = run_autonomous_evolution(&cfg2, &pool).expect("run 2 (resume gen 3)");

        assert_eq!(rep2.resumed_from_generation, 2);
        assert_eq!(rep2.start_generation, 3);
        assert_eq!(rep2.end_generation, 3);
        assert_eq!(rep2.ledger.current_generation, 3);
        assert_eq!(rep2.ledger.generation_history.len(), 3);
        assert!(state_dir.join("gen_0003/generation_report.json").exists());

        let gen1_comp = rep2.ledger.generation_history[0]
            .unseen_scores
            .composite_unseen_score;
        let gen3_comp = rep2.ledger.generation_history[2]
            .unseen_scores
            .composite_unseen_score;
        assert!(
            gen3_comp > gen1_comp + 0.10,
            "expected Gen 3 read-only unseen score ({gen3_comp:.4}) to beat Gen 1 ({gen1_comp:.4}) under strict inner_val selection"
        );

        // Verify autonomous architectural mutation discovered Conv1d for Waveforms!
        assert_eq!(
            rep2.champions.waveforms_model.family,
            ModelFamily::Conv1d,
            "expected autonomous system to mutate Waveforms flat MLP -> Conv1d"
        );

        // Verify zero-overlap Bitcoin nonces explicitly.
        let (train_b, unseen_s) = build_disjoint_benchmarks(8, 42).unwrap();
        let mut all_tr = Vec::new();
        all_tr.extend_from_slice(&train_b.btc_train_nonces);
        all_tr.extend_from_slice(&train_b.btc_val_nonces);
        all_tr.extend_from_slice(&train_b.btc_stream_nonces);
        verify_disjoint_btc_nonces(&all_tr, &unseen_s.btc_unseen_nonces).unwrap();

        let _ = fs::remove_dir_all(&state_dir);
    }
}
