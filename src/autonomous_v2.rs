//! Production Autonomous Recursive Swarm Orchestrator (`v4.0.0`).
//!
//! Unifies hierarchical macro-primitive discovery, dead-code elimination, evolved loss
//! equations, live compiled-kernel execution & version-controlled engine self-modification
//! with automatic SHA-256 rollback (`primitive_discovery`), 6-domain unfamiliar continual
//! learning & statistically powered 24-task blind unseen transfer + 6-system ODE regression
//! + 4-environment closed-loop control (`unfamiliar_domains`), open-ended curriculum
//! escalation, MAP-Elites & stagnation resolution for 10,000+ continuous generations
//! (`sustained_evo`), real BIP-141 live mempool SegWit block assembly & Stratum v1 / RPC
//! loopback verification (`btc_live_pool`), alongside all v1–v3 foundations (`expr_vm`,
//! `self_modify`, `continual_general`, `btc_mainnet_live`, `problem_gen`, `algo_synth`,
//! `op_evolution`, `recovery`, `btc_mainnet`, `btc_arch_evolve`, `gromo`, `neat`,
//! `avalanche_cl`, `shinka_evolve`, `self_research`) into a `#![forbid(unsafe_code)]`
//! pure-Rust autonomous system with strict zero-leakage unseen validation.

#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use crate::algo_synth::{
    train_model_with_algorithm, AlgorithmLibrary, LearningAlgorithmProgram,
};
use crate::avalanche_cl::{run_avalanche_benchmark, AvalancheConfig};
use crate::btc_arch_evolve::{
    clamp_bench_hashes, clamp_num_blocks, evolve_btc_mining_architectures_with_models,
    BtcArchEvolveConfig, BtcMiningShootoutReport,
};
use crate::btc_live_pool::{
    assemble_full_segwit_mainnet_block, fetch_live_mainnet_mempool_txs,
    verify_stratum_and_rpc_end_to_end_loopback, AssembledFullBlock, ProtocolLoopbackReport,
};
use crate::btc_mainnet::{verify_mainnet_historical_blocks, MainnetVectorReport};
use crate::btc_mainnet_live::{
    run_live_mainnet_mining_benchmark, LiveMainnetMiningConfig, LiveMainnetMiningReport,
    DEFAULT_AI_EVAL_HASHES, DEFAULT_BENCHMARK_WALLET, DEFAULT_LIVE_HASHES_BUDGET,
    DEFAULT_STAT_HASHES_PER_STRATEGY, MAX_LIVE_HASHES_BUDGET, MAX_STAT_HASHES_PER_STRATEGY,
    MIN_LIVE_HASHES_BUDGET, MIN_STAT_HASHES_PER_STRATEGY,
};
use crate::btc_pow::BTC_POW_FEATURE_DIM;
use crate::continual_general::{
    run_compute_matched_blind_suite, run_general_continual_benchmark, ComputeMatchedBlindReport,
    GeneralContinualReport,
};
use crate::dataset::Sample;
use crate::expr_vm::{
    train_model_with_expr_rule, EngineSelectionExpr, EvolvedActivationExpr, EvolvedActivationNet,
    ExprEngineArchive, ExprOp, ExprProgram, UPDATE_RULE_INPUT_NAMES,
};
use crate::gromo::run_gromo_autonomous_growth;
use crate::model::{
    extract_json_bracket_section, extract_json_string_array, split_top_level_objects, Activation,
    HyperParams, Layer, ModelFamily, NeuralModel,
};
use crate::neat::{evaluate_genome_binary, NeatConfig, NeatEngine, NeatGenome};
use crate::op_evolution::{
    execute_operator, EvolutionaryOperatorProgram, OperatorLibrary,
};
use crate::primitive_discovery::{
    eliminate_dead_code, sanitize_selection_policy, train_model_with_evolved_loss,
    CompiledKernelRunner, EnginePatchVcs, EngineVcsCommit, EvolvedLossExpr, MacroPrimitiveLibrary,
};
use crate::problem_gen::{
    generate_blind_transfer_suite, generate_evolution_curriculum, load_arbitrary_csv_problem,
    ProceduralProblem,
};
use crate::providers::{
    extract_json_bool_for_key, extract_json_number_for_key, extract_json_string_for_key,
    json_escape, ProviderPool,
};
use crate::recovery::{
    atomic_write_bytes, autonomous_recover_if_corrupted, write_verified_checkpoint, RecoveryReport,
    ResourceOptimizer,
};
use crate::rng::Rng;
use crate::self_modify::{
    synthesize_compile_and_verify_activation, synthesize_compile_and_verify_selection_policy,
    synthesize_compile_and_verify_update_rule, SynthesizedModuleRecord, SynthesizedModuleRegistry,
};
use crate::self_research::{
    conduct_self_directed_research, diagnose_limitations, DomainTrainAccs, ResearchMemoryEntry,
};
use crate::shinka_evolve::{
    evaluate_policy_on_inner_val_nonces, evaluate_policy_on_unseen_nonces, ShinkaArchive,
    ShinkaConfig, ShinkaEngine,
};
use crate::sustained_evo::{
    compute_swarm_diversity_entropy, MapElitesGrid, OpenEndedCurriculumManager, StagnationAction,
};
use crate::unfamiliar_domains::{
    run_large_blind_unseen_suite, run_six_domain_continual_benchmark, LargeBlindUnseenReport,
    SixDomainContinualReport,
};
use crate::unseen_bench::{
    build_disjoint_benchmarks, evaluate_model_unseen, verify_disjoint_btc_nonces,
    UnseenSuiteScores,
};

const MAX_LESSONS_CAP: usize = 200;
const MAX_RESEARCH_MEMORY_CAP: usize = 100;
const MAX_RECOVERY_INCIDENTS_CAP: usize = 64;
const MAX_CHECKPOINT_HISTORY_CAP: usize = 500;
const MAX_MODEL_PARAMS_GUARD: usize = 2_500;
const MAX_MODEL_LAYERS_GUARD: usize = 6;
const MAX_OPERATOR_LIB_SIZE: usize = 24;
const MAX_RETAINED_CHECKPOINTS: usize = 5;

/// Configuration for the v4.0.0 Production Autonomous Multi-Generation Swarm Engine.
#[derive(Clone, Debug)]
pub struct AutonomousV2Config {
    pub generations: usize,
    pub state_dir: PathBuf,
    pub custom_csv: Option<PathBuf>,
    pub budget_ms_per_gen: f64,
    pub checkpoint_interval: usize,
    pub difficulty_bits: u32,
    pub blocks_per_audit: usize,
    pub btc_bench_hashes: u64,
    pub blind_transfer_tasks: usize,
    pub live_research: bool,
    pub seed: u64,
    pub verbose: bool,
    // v3.0.0 Engine-Level Self-Modification & Live Bitcoin Mainnet fields
    pub enable_rustc_self_modify: bool,
    pub btc_wallet: String,
    pub btc_rpc_url: Option<String>,
    pub btc_rpc_user: Option<String>,
    pub btc_rpc_pass: Option<String>,
    pub stratum_url: Option<String>,
    pub stratum_user: Option<String>,
    pub stratum_pass: Option<String>,
    pub live_mainnet_hashes: u64,
    pub mainnet_stat_hashes: u64,
    pub mainnet_online: bool,
    // v4.0.0 Open-Ended Escalation, 24-Task Blind Suite & Live Mempool / Stratum Pool fields
    pub enable_curriculum_escalation: bool,
    pub enable_large_24task_blind_suite: bool,
    pub enable_live_mempool_assembly: bool,
}

impl Default for AutonomousV2Config {
    fn default() -> Self {
        Self {
            generations: 20,
            state_dir: PathBuf::from("out/autonomous_v2"),
            custom_csv: None,
            budget_ms_per_gen: 50.0,
            checkpoint_interval: 0,
            difficulty_bits: 16,
            blocks_per_audit: 2,
            btc_bench_hashes: 60_000,
            blind_transfer_tasks: 6,
            live_research: false,
            seed: 42,
            verbose: false,
            enable_rustc_self_modify: true,
            btc_wallet: DEFAULT_BENCHMARK_WALLET.to_string(),
            btc_rpc_url: None,
            btc_rpc_user: None,
            btc_rpc_pass: None,
            stratum_url: None,
            stratum_user: None,
            stratum_pass: None,
            live_mainnet_hashes: DEFAULT_LIVE_HASHES_BUDGET,
            mainnet_stat_hashes: DEFAULT_STAT_HASHES_PER_STRATEGY,
            mainnet_online: true,
            enable_curriculum_escalation: true,
            enable_large_24task_blind_suite: true,
            enable_live_mempool_assembly: true,
        }
    }
}

impl AutonomousV2Config {
    /// Resolves the effective checkpoint / deep-audit cadence (`0` = automatic scaling).
    pub fn effective_checkpoint_interval(&self, gens: usize) -> usize {
        if self.checkpoint_interval > 0 {
            self.checkpoint_interval
        } else if gens <= 10 {
            2
        } else if gens <= 100 {
            10
        } else if gens <= 2_000 {
            50
        } else if gens <= 10_000 {
            250
        } else {
            1_000
        }
    }
}

/// Snapshot recorded strictly during periodic deep audits and checkpoints.
#[derive(Clone, Debug)]
pub struct V2CheckpointRecord {
    pub generation: usize,
    pub mean_inner_val_acc: f64,
    pub mean_unseen_acc: f64,
    pub mean_unseen_loss: f64,
    pub btc_r4_unseen_acc: f64,
    pub btc_neat_unseen_acc: f64,
    pub shinka_unseen_enrich: f64,
    pub avalanche_forgetting: f64,
    pub algos_discovered: usize,
    pub ops_created: usize,
    pub total_promotions: usize,
    pub cumulative_wall_ms: f64,
}

impl V2CheckpointRecord {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"generation\":{},\"mean_inner_val_acc\":{:.6},\"mean_unseen_acc\":{:.6},\"mean_unseen_loss\":{:.6},\"btc_r4_unseen_acc\":{:.6},\"btc_neat_unseen_acc\":{:.6},\"shinka_unseen_enrich\":{:.6},\"avalanche_forgetting\":{:.6},\"algos_discovered\":{},\"ops_created\":{},\"total_promotions\":{},\"cumulative_wall_ms\":{:.3}}}",
            self.generation,
            sanitize_f64(self.mean_inner_val_acc, 0.0),
            sanitize_f64(self.mean_unseen_acc, 0.0),
            sanitize_f64(self.mean_unseen_loss, 0.0),
            sanitize_f64(self.btc_r4_unseen_acc, 0.0),
            sanitize_f64(self.btc_neat_unseen_acc, 0.0),
            sanitize_f64(self.shinka_unseen_enrich, 1.0),
            sanitize_f64(self.avalanche_forgetting, 0.0),
            self.algos_discovered,
            self.ops_created,
            self.total_promotions,
            sanitize_f64(self.cumulative_wall_ms, 0.0).max(0.0),
        )
    }

    pub fn from_json(obj: &str) -> Result<Self, String> {
        Ok(Self {
            generation: extract_json_usize_bounded(obj, "generation", 100_000_000)?,
            mean_inner_val_acc: extract_finite_f64(obj, "mean_inner_val_acc")?.clamp(0.0, 1.0),
            mean_unseen_acc: extract_finite_f64(obj, "mean_unseen_acc")?.clamp(0.0, 1.0),
            mean_unseen_loss: extract_finite_f64(obj, "mean_unseen_loss")?.max(0.0),
            btc_r4_unseen_acc: extract_finite_f64(obj, "btc_r4_unseen_acc")?.clamp(0.0, 1.0),
            btc_neat_unseen_acc: extract_finite_f64(obj, "btc_neat_unseen_acc")?.clamp(0.0, 1.0),
            shinka_unseen_enrich: extract_finite_f64(obj, "shinka_unseen_enrich")?.clamp(0.0, 10.0),
            avalanche_forgetting: extract_finite_f64(obj, "avalanche_forgetting")?.clamp(0.0, 1.0),
            algos_discovered: extract_json_usize_bounded(obj, "algos_discovered", 100_000_000)?,
            ops_created: extract_json_usize_bounded(obj, "ops_created", 100_000_000)?,
            total_promotions: extract_json_usize_bounded(obj, "total_promotions", 100_000_000)?,
            cumulative_wall_ms: extract_finite_f64(obj, "cumulative_wall_ms")?.max(0.0),
        })
    }
}

/// Persistent v4.0.0 cross-generation knowledge ledger stored atomically and SHA-256 verified
/// (backwards compatible with v2.0.0 and v3.0.0 ledgers).
#[derive(Clone, Debug)]
pub struct V2Ledger {
    pub version: String,
    pub seed: u64,
    pub current_generation: usize,
    pub total_experiments: usize,
    pub total_promotions: usize,
    pub total_rejections: usize,
    pub total_algorithms_discovered: usize,
    pub total_operators_created: usize,
    pub total_expr_rules_discovered: usize,
    pub total_expr_activations_discovered: usize,
    pub total_engine_policies_evolved: usize,
    pub total_rustc_modules_promoted: usize,
    pub total_rustc_modules_rolled_back: usize,
    pub total_macros_discovered: usize,
    pub total_macros_composed: usize,
    pub max_macro_depth: usize,
    pub total_loss_exprs_discovered: usize,
    pub total_curriculum_escalations: usize,
    pub total_vcs_promotions: usize,
    pub total_vcs_rollbacks: usize,
    pub peak_rss_kib: u64,
    pub recovery_incidents: Vec<String>,
    pub lessons_learned: Vec<String>,
    pub research_memory: Vec<ResearchMemoryEntry>,
    pub task_best_inner_val: Vec<(String, f64, f64)>,
    pub checkpoint_history: Vec<V2CheckpointRecord>,
    pub best_btc_r4_inner_acc: f64,
    pub best_btc_r4_inner_loss: f64,
    pub best_btc_neat_inner_acc: f64,
    pub best_btc_neat_inner_loss: f64,
    pub best_shinka_inner_enrich: f64,
    pub adaptive_ewc_lambda: f64,
    pub best_btc_hashrate_hps: f64,
    pub best_btc_arch_name: String,
}

impl V2Ledger {
    pub fn new(seed: u64) -> Self {
        Self {
            version: "4.0.0".to_string(),
            seed,
            current_generation: 0,
            total_experiments: 0,
            total_promotions: 0,
            total_rejections: 0,
            total_algorithms_discovered: 0,
            total_operators_created: 0,
            total_expr_rules_discovered: 0,
            total_expr_activations_discovered: 0,
            total_engine_policies_evolved: 0,
            total_rustc_modules_promoted: 0,
            total_rustc_modules_rolled_back: 0,
            total_macros_discovered: 0,
            total_macros_composed: 0,
            max_macro_depth: 0,
            total_loss_exprs_discovered: 0,
            total_curriculum_escalations: 0,
            total_vcs_promotions: 0,
            total_vcs_rollbacks: 0,
            peak_rss_kib: 0,
            recovery_incidents: Vec::new(),
            lessons_learned: Vec::new(),
            research_memory: Vec::new(),
            task_best_inner_val: Vec::new(),
            checkpoint_history: Vec::new(),
            best_btc_r4_inner_acc: 0.0,
            best_btc_r4_inner_loss: 10.0,
            best_btc_neat_inner_acc: 0.0,
            best_btc_neat_inner_loss: 10.0,
            best_shinka_inner_enrich: 1.0,
            adaptive_ewc_lambda: 0.40,
            best_btc_hashrate_hps: 0.0,
            best_btc_arch_name: "unbenchmarked".to_string(),
        }
    }

    pub fn push_lesson(&mut self, lesson: String) {
        push_capped(&mut self.lessons_learned, lesson, MAX_LESSONS_CAP);
    }

    pub fn push_research_memory(&mut self, entry: ResearchMemoryEntry) {
        push_capped(&mut self.research_memory, entry, MAX_RESEARCH_MEMORY_CAP);
    }

    pub fn push_recovery_incident(&mut self, incident: String) {
        push_capped(
            &mut self.recovery_incidents,
            incident,
            MAX_RECOVERY_INCIDENTS_CAP,
        );
    }

    pub fn push_checkpoint_record(&mut self, record: V2CheckpointRecord) {
        push_capped(
            &mut self.checkpoint_history,
            record,
            MAX_CHECKPOINT_HISTORY_CAP,
        );
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"version\": \"{}\",\n",
            json_escape(&self.version)
        ));
        out.push_str(&format!("  \"seed\": {},\n", self.seed));
        out.push_str(&format!(
            "  \"current_generation\": {},\n",
            self.current_generation
        ));
        out.push_str(&format!(
            "  \"total_experiments\": {},\n",
            self.total_experiments
        ));
        out.push_str(&format!(
            "  \"total_promotions\": {},\n",
            self.total_promotions
        ));
        out.push_str(&format!(
            "  \"total_rejections\": {},\n",
            self.total_rejections
        ));
        out.push_str(&format!(
            "  \"total_algorithms_discovered\": {},\n",
            self.total_algorithms_discovered
        ));
        out.push_str(&format!(
            "  \"total_operators_created\": {},\n",
            self.total_operators_created
        ));
        out.push_str(&format!(
            "  \"total_expr_rules_discovered\": {},\n",
            self.total_expr_rules_discovered
        ));
        out.push_str(&format!(
            "  \"total_expr_activations_discovered\": {},\n",
            self.total_expr_activations_discovered
        ));
        out.push_str(&format!(
            "  \"total_engine_policies_evolved\": {},\n",
            self.total_engine_policies_evolved
        ));
        out.push_str(&format!(
            "  \"total_rustc_modules_promoted\": {},\n",
            self.total_rustc_modules_promoted
        ));
        out.push_str(&format!(
            "  \"total_rustc_modules_rolled_back\": {},\n",
            self.total_rustc_modules_rolled_back
        ));
        out.push_str(&format!(
            "  \"total_macros_discovered\": {},\n",
            self.total_macros_discovered
        ));
        out.push_str(&format!(
            "  \"total_macros_composed\": {},\n",
            self.total_macros_composed
        ));
        out.push_str(&format!(
            "  \"max_macro_depth\": {},\n",
            self.max_macro_depth
        ));
        out.push_str(&format!(
            "  \"total_loss_exprs_discovered\": {},\n",
            self.total_loss_exprs_discovered
        ));
        out.push_str(&format!(
            "  \"total_curriculum_escalations\": {},\n",
            self.total_curriculum_escalations
        ));
        out.push_str(&format!(
            "  \"total_vcs_promotions\": {},\n",
            self.total_vcs_promotions
        ));
        out.push_str(&format!(
            "  \"total_vcs_rollbacks\": {},\n",
            self.total_vcs_rollbacks
        ));
        out.push_str(&format!(
            "  \"peak_rss_kib\": {},\n",
            self.peak_rss_kib
        ));
        out.push_str(&format!(
            "  \"best_btc_r4_inner_acc\": {:.6},\n",
            sanitize_f64(self.best_btc_r4_inner_acc, 0.0)
        ));
        out.push_str(&format!(
            "  \"best_btc_r4_inner_loss\": {:.6},\n",
            sanitize_f64(self.best_btc_r4_inner_loss, 10.0)
        ));
        out.push_str(&format!(
            "  \"best_btc_neat_inner_acc\": {:.6},\n",
            sanitize_f64(self.best_btc_neat_inner_acc, 0.0)
        ));
        out.push_str(&format!(
            "  \"best_btc_neat_inner_loss\": {:.6},\n",
            sanitize_f64(self.best_btc_neat_inner_loss, 10.0)
        ));
        out.push_str(&format!(
            "  \"best_shinka_inner_enrich\": {:.6},\n",
            sanitize_f64(self.best_shinka_inner_enrich, 1.0)
        ));
        out.push_str(&format!(
            "  \"adaptive_ewc_lambda\": {:.6},\n",
            sanitize_f64(self.adaptive_ewc_lambda, 0.40)
        ));
        out.push_str(&format!(
            "  \"best_btc_hashrate_hps\": {:.3},\n",
            sanitize_f64(self.best_btc_hashrate_hps, 0.0).max(0.0)
        ));
        out.push_str(&format!(
            "  \"best_btc_arch_name\": \"{}\",\n",
            json_escape(&self.best_btc_arch_name)
        ));

        let inc_items: Vec<String> = self
            .recovery_incidents
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect();
        out.push_str(&format!(
            "  \"recovery_incidents\": [{}],\n",
            inc_items.join(", ")
        ));

        let lesson_items: Vec<String> = self
            .lessons_learned
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect();
        out.push_str(&format!(
            "  \"lessons_learned\": [{}],\n",
            lesson_items.join(", ")
        ));

        let rm_items: Vec<String> = self
            .research_memory
            .iter()
            .map(|e| {
                format!(
                    "{{\"generation\":{},\"domain\":\"{}\",\"operator\":\"{}\",\"query\":\"{}\",\"limitation\":\"{}\",\"source_summary\":\"{}\",\"hypothesis\":\"{}\",\"promoted\":{},\"unseen_delta\":{:.6}}}",
                    e.generation,
                    json_escape(&e.domain),
                    json_escape(&e.operator),
                    json_escape(&e.query),
                    json_escape(&e.limitation),
                    json_escape(&e.source_summary),
                    json_escape(&e.hypothesis),
                    e.promoted,
                    sanitize_f64(e.unseen_delta, 0.0),
                )
            })
            .collect();
        out.push_str(&format!(
            "  \"research_memory\": [\n    {}\n  ],\n",
            rm_items.join(",\n    ")
        ));

        let task_items: Vec<String> = self
            .task_best_inner_val
            .iter()
            .map(|(tid, acc, loss)| {
                format!(
                    "{{\"task_id\":\"{}\",\"best_inner_acc\":{:.6},\"best_inner_loss\":{:.6}}}",
                    json_escape(tid),
                    sanitize_f64(*acc, 0.0),
                    sanitize_f64(*loss, 10.0),
                )
            })
            .collect();
        out.push_str(&format!(
            "  \"task_best_inner_val\": [\n    {}\n  ],\n",
            task_items.join(",\n    ")
        ));

        let ckpt_items: Vec<String> = self
            .checkpoint_history
            .iter()
            .map(V2CheckpointRecord::to_json)
            .collect();
        out.push_str(&format!(
            "  \"checkpoint_history\": [\n    {}\n  ]\n",
            ckpt_items.join(",\n    ")
        ));
        out.push_str("}\n");
        out
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return Err("v2_ledger.json is truncated or malformed (missing outer braces)".to_string());
        }

        let version = extract_json_string_for_key(trimmed, "version")
            .ok_or_else(|| "missing 'version' in v2_ledger.json".to_string())?;
        if version != "2.0.0" && version != "3.0.0" && version != "4.0.0" {
            return Err(format!(
                "unsupported ledger version '{version}' (expected '2.0.0', '3.0.0', or '4.0.0')"
            ));
        }
        let seed = extract_json_u64_exact(trimmed, "seed")?;
        let current_generation =
            extract_json_usize_bounded(trimmed, "current_generation", 100_000_000)?;
        let total_experiments =
            extract_json_usize_bounded(trimmed, "total_experiments", 1_000_000_000)?;
        let total_promotions =
            extract_json_usize_bounded(trimmed, "total_promotions", 1_000_000_000)?;
        let total_rejections =
            extract_json_usize_bounded(trimmed, "total_rejections", 1_000_000_000)?;
        let total_algorithms_discovered =
            extract_json_usize_bounded(trimmed, "total_algorithms_discovered", 100_000_000)?;
        let total_operators_created =
            extract_json_usize_bounded(trimmed, "total_operators_created", 100_000_000)?;
        let total_expr_rules_discovered = extract_json_usize_optional_bounded(
            trimmed,
            "total_expr_rules_discovered",
            100_000_000,
        )?;
        let total_expr_activations_discovered = extract_json_usize_optional_bounded(
            trimmed,
            "total_expr_activations_discovered",
            100_000_000,
        )?;
        let total_engine_policies_evolved = extract_json_usize_optional_bounded(
            trimmed,
            "total_engine_policies_evolved",
            100_000_000,
        )?;
        let total_rustc_modules_promoted = extract_json_usize_optional_bounded(
            trimmed,
            "total_rustc_modules_promoted",
            100_000_000,
        )?;
        let total_rustc_modules_rolled_back = extract_json_usize_optional_bounded(
            trimmed,
            "total_rustc_modules_rolled_back",
            100_000_000,
        )?;
        let total_macros_discovered = extract_json_usize_optional_bounded(
            trimmed,
            "total_macros_discovered",
            100_000_000,
        )?;
        let total_macros_composed = extract_json_usize_optional_bounded(
            trimmed,
            "total_macros_composed",
            100_000_000,
        )?;
        let max_macro_depth = extract_json_usize_optional_bounded(
            trimmed,
            "max_macro_depth",
            100,
        )?;
        let total_loss_exprs_discovered = extract_json_usize_optional_bounded(
            trimmed,
            "total_loss_exprs_discovered",
            100_000_000,
        )?;
        let total_curriculum_escalations = extract_json_usize_optional_bounded(
            trimmed,
            "total_curriculum_escalations",
            100_000_000,
        )?;
        let total_vcs_promotions = extract_json_usize_optional_bounded(
            trimmed,
            "total_vcs_promotions",
            100_000_000,
        )?;
        let total_vcs_rollbacks = extract_json_usize_optional_bounded(
            trimmed,
            "total_vcs_rollbacks",
            100_000_000,
        )?;
        let peak_rss_kib = extract_json_u64_optional(trimmed, "peak_rss_kib")?;

        let best_btc_r4_inner_acc =
            extract_finite_f64(trimmed, "best_btc_r4_inner_acc")?.clamp(0.0, 1.0);
        let best_btc_r4_inner_loss = extract_finite_f64(trimmed, "best_btc_r4_inner_loss")
            .unwrap_or(10.0)
            .max(0.0);
        let best_btc_neat_inner_acc =
            extract_finite_f64(trimmed, "best_btc_neat_inner_acc")?.clamp(0.0, 1.0);
        let best_btc_neat_inner_loss = extract_finite_f64(trimmed, "best_btc_neat_inner_loss")
            .unwrap_or(10.0)
            .max(0.0);
        let best_shinka_inner_enrich =
            extract_finite_f64(trimmed, "best_shinka_inner_enrich")?.clamp(0.0, 10.0);
        let adaptive_ewc_lambda =
            extract_finite_f64(trimmed, "adaptive_ewc_lambda")?.clamp(0.10, 2.0);
        let best_btc_hashrate_hps =
            extract_finite_f64(trimmed, "best_btc_hashrate_hps")?.max(0.0);
        let best_btc_arch_name = extract_json_string_for_key(trimmed, "best_btc_arch_name")
            .ok_or_else(|| "missing 'best_btc_arch_name' in v2_ledger.json".to_string())?;

        let mut recovery_incidents =
            extract_json_string_array(trimmed, "\"recovery_incidents\"")
                .ok_or_else(|| "missing 'recovery_incidents' array".to_string())?;
        if recovery_incidents.len() > MAX_RECOVERY_INCIDENTS_CAP {
            let drain_n = recovery_incidents.len() - MAX_RECOVERY_INCIDENTS_CAP;
            recovery_incidents.drain(0..drain_n);
        }

        let mut lessons_learned = extract_json_string_array(trimmed, "\"lessons_learned\"")
            .ok_or_else(|| "missing 'lessons_learned' array".to_string())?;
        if lessons_learned.len() > MAX_LESSONS_CAP {
            let drain_n = lessons_learned.len() - MAX_LESSONS_CAP;
            lessons_learned.drain(0..drain_n);
        }

        let rm_section = extract_json_bracket_section(trimmed, "\"research_memory\"", '[', ']')
            .ok_or_else(|| "missing 'research_memory' array".to_string())?;
        let rm_objs = split_top_level_objects(rm_section);
        let mut research_memory = Vec::with_capacity(rm_objs.len().min(MAX_RESEARCH_MEMORY_CAP));
        for obj in rm_objs {
            let entry = ResearchMemoryEntry {
                generation: extract_json_usize_bounded(obj, "generation", 100_000_000)?,
                domain: extract_json_string_for_key(obj, "domain")
                    .ok_or_else(|| "missing research_memory 'domain'".to_string())?,
                operator: extract_json_string_for_key(obj, "operator")
                    .ok_or_else(|| "missing research_memory 'operator'".to_string())?,
                query: extract_json_string_for_key(obj, "query")
                    .ok_or_else(|| "missing research_memory 'query'".to_string())?,
                limitation: extract_json_string_for_key(obj, "limitation")
                    .ok_or_else(|| "missing research_memory 'limitation'".to_string())?,
                source_summary: extract_json_string_for_key(obj, "source_summary")
                    .ok_or_else(|| "missing research_memory 'source_summary'".to_string())?,
                hypothesis: extract_json_string_for_key(obj, "hypothesis")
                    .ok_or_else(|| "missing research_memory 'hypothesis'".to_string())?,
                promoted: extract_json_bool_for_key(obj, "promoted").unwrap_or(false),
                unseen_delta: extract_finite_f64(obj, "unseen_delta").unwrap_or(0.0),
            };
            push_capped(&mut research_memory, entry, MAX_RESEARCH_MEMORY_CAP);
        }

        let task_section =
            extract_json_bracket_section(trimmed, "\"task_best_inner_val\"", '[', ']')
                .ok_or_else(|| "missing 'task_best_inner_val' array".to_string())?;
        let task_objs = split_top_level_objects(task_section);
        if task_objs.len() > 128 {
            return Err(format!(
                "task_best_inner_val count {} exceeds safety bound 128",
                task_objs.len()
            ));
        }
        let mut task_best_inner_val = Vec::with_capacity(task_objs.len());
        for obj in task_objs {
            let tid = extract_json_string_for_key(obj, "task_id")
                .ok_or_else(|| "missing task_best_inner_val 'task_id'".to_string())?;
            let acc = extract_finite_f64(obj, "best_inner_acc")?.clamp(0.0, 1.0);
            let loss = extract_finite_f64(obj, "best_inner_loss")?.max(0.0);
            task_best_inner_val.push((tid, acc, loss));
        }

        let ckpt_section =
            extract_json_bracket_section(trimmed, "\"checkpoint_history\"", '[', ']')
                .ok_or_else(|| "missing 'checkpoint_history' array".to_string())?;
        let ckpt_objs = split_top_level_objects(ckpt_section);
        let mut checkpoint_history =
            Vec::with_capacity(ckpt_objs.len().min(MAX_CHECKPOINT_HISTORY_CAP));
        for obj in ckpt_objs {
            let rec = V2CheckpointRecord::from_json(obj)?;
            push_capped(&mut checkpoint_history, rec, MAX_CHECKPOINT_HISTORY_CAP);
        }

        Ok(Self {
            version,
            seed,
            current_generation,
            total_experiments,
            total_promotions,
            total_rejections,
            total_algorithms_discovered,
            total_operators_created,
            total_expr_rules_discovered,
            total_expr_activations_discovered,
            total_engine_policies_evolved,
            total_rustc_modules_promoted,
            total_rustc_modules_rolled_back,
            total_macros_discovered,
            total_macros_composed,
            max_macro_depth,
            total_loss_exprs_discovered,
            total_curriculum_escalations,
            total_vcs_promotions,
            total_vcs_rollbacks,
            peak_rss_kib,
            recovery_incidents,
            lessons_learned,
            research_memory,
            task_best_inner_val,
            checkpoint_history,
            best_btc_r4_inner_acc,
            best_btc_r4_inner_loss,
            best_btc_neat_inner_acc,
            best_btc_neat_inner_loss,
            best_shinka_inner_enrich,
            adaptive_ewc_lambda,
            best_btc_hashrate_hps,
            best_btc_arch_name,
        })
    }
}

/// Per-task head-to-head result from the Blind Unseen Generalization Transfer Benchmark.
#[derive(Clone, Debug)]
pub struct BlindTransferTaskResult {
    pub task_id: String,
    pub concept_family: String,
    pub input_dim: usize,
    pub num_classes: usize,
    pub suggested_family: String,
    pub evolved_family: String,
    pub baseline_params: usize,
    pub evolved_params: usize,
    pub baseline_steps: usize,
    pub evolved_steps: usize,
    pub candidates_evaluated: usize,
    pub baseline_unseen_acc: f64,
    pub baseline_unseen_loss: f64,
    pub evolved_unseen_acc: f64,
    pub evolved_unseen_loss: f64,
    pub acc_delta: f64,
    pub loss_delta: f64,
    pub winner: String,
}

/// Complete Blind Unseen Generalization Transfer Benchmark report.
#[derive(Clone, Debug)]
pub struct BlindTransferReport {
    pub tasks: Vec<BlindTransferTaskResult>,
    pub baseline_mean_unseen_acc: f64,
    pub baseline_mean_unseen_loss: f64,
    pub evolved_mean_unseen_acc: f64,
    pub evolved_mean_unseen_loss: f64,
    pub mean_acc_delta: f64,
    pub mean_loss_delta: f64,
    pub baseline_total_steps: usize,
    pub evolved_total_steps: usize,
    pub candidates_per_task: usize,
    pub evolved_wins: usize,
    pub ties: usize,
    pub baseline_wins: usize,
    pub elapsed_ms: f64,
}

impl BlindTransferReport {
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"baseline_mean_unseen_acc\": {:.6},\n",
            self.baseline_mean_unseen_acc
        ));
        out.push_str(&format!(
            "  \"baseline_mean_unseen_loss\": {:.6},\n",
            self.baseline_mean_unseen_loss
        ));
        out.push_str(&format!(
            "  \"evolved_mean_unseen_acc\": {:.6},\n",
            self.evolved_mean_unseen_acc
        ));
        out.push_str(&format!(
            "  \"evolved_mean_unseen_loss\": {:.6},\n",
            self.evolved_mean_unseen_loss
        ));
        out.push_str(&format!("  \"mean_acc_delta\": {:.6},\n", self.mean_acc_delta));
        out.push_str(&format!(
            "  \"mean_loss_delta\": {:.6},\n",
            self.mean_loss_delta
        ));
        out.push_str(&format!(
            "  \"baseline_total_steps\": {},\n",
            self.baseline_total_steps
        ));
        out.push_str(&format!(
            "  \"evolved_total_steps\": {},\n",
            self.evolved_total_steps
        ));
        out.push_str(&format!(
            "  \"candidates_per_task\": {},\n",
            self.candidates_per_task
        ));
        out.push_str(&format!("  \"evolved_wins\": {},\n", self.evolved_wins));
        out.push_str(&format!("  \"ties\": {},\n", self.ties));
        out.push_str(&format!("  \"baseline_wins\": {},\n", self.baseline_wins));
        out.push_str(&format!("  \"elapsed_ms\": {:.3},\n", self.elapsed_ms));
        out.push_str("  \"tasks\": [\n");
        for (i, t) in self.tasks.iter().enumerate() {
            let comma = if i + 1 < self.tasks.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"task_id\":\"{}\",\"concept_family\":\"{}\",\"input_dim\":{},\"num_classes\":{},\"suggested_family\":\"{}\",\"evolved_family\":\"{}\",\"baseline_params\":{},\"evolved_params\":{},\"baseline_steps\":{},\"evolved_steps\":{},\"candidates_evaluated\":{},\"baseline_unseen_acc\":{:.6},\"baseline_unseen_loss\":{:.6},\"evolved_unseen_acc\":{:.6},\"evolved_unseen_loss\":{:.6},\"acc_delta\":{:.6},\"loss_delta\":{:.6},\"winner\":\"{}\"}}{comma}\n",
                json_escape(&t.task_id),
                json_escape(&t.concept_family),
                t.input_dim,
                t.num_classes,
                json_escape(&t.suggested_family),
                json_escape(&t.evolved_family),
                t.baseline_params,
                t.evolved_params,
                t.baseline_steps,
                t.evolved_steps,
                t.candidates_evaluated,
                t.baseline_unseen_acc,
                t.baseline_unseen_loss,
                t.evolved_unseen_acc,
                t.evolved_unseen_loss,
                t.acc_delta,
                t.loss_delta,
                json_escape(&t.winner),
            ));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }
}

/// Complete empirical production report returned by [`run_autonomous_v2`].
#[derive(Clone, Debug)]
pub struct AutonomousV2Report {
    pub mainnet_verification: MainnetVectorReport,
    pub recovery_report: RecoveryReport,
    pub resumed_from_generation: usize,
    pub start_generation: usize,
    pub end_generation: usize,
    pub state_dir: PathBuf,
    pub curriculum_task_ids: Vec<String>,
    pub ledger: V2Ledger,
    pub algo_library: AlgorithmLibrary,
    pub op_library: OperatorLibrary,
    pub expr_archive: ExprEngineArchive,
    pub macro_library: MacroPrimitiveLibrary,
    pub best_loss_expr: EvolvedLossExpr,
    pub map_elites_occupied: usize,
    pub map_elites_total_cells: usize,
    pub module_registry: SynthesizedModuleRegistry,
    pub newly_synthesized_modules: Vec<SynthesizedModuleRecord>,
    pub compiled_kernel_parity: Option<(f64, f64, f64)>,
    pub vcs_commits: Vec<EngineVcsCommit>,
    pub vcs_chain_verified: bool,
    pub curriculum_escalations: usize,
    pub curriculum_max_era: usize,
    pub resource_optimizer: ResourceOptimizer,
    pub task_champions: Vec<NeuralModel>,
    pub btc_champion: NeuralModel,
    pub neat_champion: NeatGenome,
    pub shinka_archive: ShinkaArchive,
    pub general_continual: GeneralContinualReport,
    pub six_domain_continual: SixDomainContinualReport,
    pub compute_matched_blind: ComputeMatchedBlindReport,
    pub large_24task_blind: Option<LargeBlindUnseenReport>,
    pub blind_transfer: BlindTransferReport,
    pub btc_shootout: BtcMiningShootoutReport,
    pub live_mainnet_report: LiveMainnetMiningReport,
    pub full_segwit_block: Option<AssembledFullBlock>,
    pub protocol_loopback: Option<ProtocolLoopbackReport>,
    pub total_elapsed_ms: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct InternalTestOverrides {
    flip_unseen_labels: bool,
    fixed_eval_ms: Option<f64>,
    skip_btc_shootout_mine: bool,
}

/// Evaluates transfer generalization on brand-new unseen procedural tasks NEVER observed
/// during evolution, comparing a standard `Mlp + baseline_adam` builder head-to-head against
/// the Swarm Sort v2.0 evolved `AlgorithmLibrary` + `OperatorLibrary` builder (selecting
/// strictly on `inner_val` and evaluating 100% read-only on `unseen_holdout`).
pub fn run_blind_transfer_benchmark(
    master_seed: u64,
    task_count: usize,
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    _resource_opt: &ResourceOptimizer,
) -> Result<BlindTransferReport, String> {
    let t0 = Instant::now();
    let suite = generate_blind_transfer_suite(master_seed, task_count.max(1));
    let baseline_adam = LearningAlgorithmProgram::baseline_adam();
    let best_evolved_algo = algo_lib.best_algorithm();

    let mut tasks = Vec::with_capacity(suite.len());
    let mut base_acc_sum = 0.0;
    let mut base_loss_sum = 0.0;
    let mut evo_acc_sum = 0.0;
    let mut evo_loss_sum = 0.0;
    let mut baseline_total_steps = 0usize;
    let mut evolved_total_steps = 0usize;
    let mut candidates_per_task = 0usize;
    let mut evolved_wins = 0usize;
    let mut ties = 0usize;
    let mut baseline_wins = 0usize;

    for (idx, prob) in suite.iter().enumerate() {
        let task_seed = master_seed
            ^ 0x7A45_FE00
            ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let train = &prob.train_val_dataset.train;
        let inner_val = &prob.train_val_dataset.val;
        let unseen = &prob.unseen_holdout;

        // 1. Baseline Builder: single-shot static MLP trained with baseline_adam for 48 steps.
        let baseline_steps = 48usize;
        let mut base_rng = Rng::new(task_seed ^ 0xBA5E_0001);
        let mut base_model = NeuralModel::new_seed_for_family(
            0,
            ModelFamily::Mlp,
            prob.spec.input_dim,
            12,
            prob.spec.num_classes,
            prob.train_val_dataset.class_names.clone(),
            prob.train_val_dataset.norm_mean.clone(),
            prob.train_val_dataset.norm_std.clone(),
            Activation::Tanh,
            HyperParams::default(),
            &mut base_rng,
        );
        train_model_with_algorithm(
            &mut base_model,
            train,
            baseline_steps,
            &baseline_adam,
            None,
            task_seed ^ 0xBA5E_0002,
        );
        let (base_unseen_acc, base_unseen_loss) = evaluate_model_unseen(&base_model, unseen)?;

        // 2. Swarm Sort v2.0 Evolved Builder (system-level Best-of-5 inner-val selection):
        //    - Zero-hardcoding family initialization via train-only DatasetProfile
        //    - Top Bayesian-LCB proven learning algorithms from AlgorithmLibrary
        //    - Top 3 empirically proven elite operators (`select_proven_elites`) from OperatorLibrary
        //    - Selection STRICTLY on inner_val (ZERO unseen peeking!)
        let mut evo_rng = Rng::new(task_seed ^ 0xE701_0001);
        let suggested_family = prob.profile.suggest_initial_family();
        let proven_algos = algo_lib.top_proven_algorithms(2);
        let primary_algo = proven_algos
            .first()
            .cloned()
            .unwrap_or_else(|| best_evolved_algo.clone());
        let secondary_algo = proven_algos
            .get(1)
            .cloned()
            .unwrap_or_else(LearningAlgorithmProgram::baseline_adamw_cosine);

        let mut evo_seed_model = NeuralModel::new_seed_for_family(
            1,
            suggested_family,
            prob.spec.input_dim,
            12,
            prob.spec.num_classes,
            prob.train_val_dataset.class_names.clone(),
            prob.train_val_dataset.norm_mean.clone(),
            prob.train_val_dataset.norm_std.clone(),
            Activation::Silu,
            HyperParams::default(),
            &mut evo_rng,
        );
        let seed_steps = 48usize;
        train_model_with_algorithm(
            &mut evo_seed_model,
            train,
            seed_steps,
            &primary_algo,
            None,
            task_seed ^ 0xE701_0002,
        );
        let mut evolved_steps = seed_steps;
        let mut candidates_evaluated = 1usize;
        let (mut best_val_acc, mut best_val_loss) =
            verify_neural_candidate_v2(&evo_seed_model, inner_val, prob.spec.input_dim, prob.spec.num_classes)
                .unwrap_or_else(|_| {
                    let e = evo_seed_model.evaluate(inner_val);
                    (e.accuracy, e.loss)
                });
        let mut best_evo_model = evo_seed_model.clone();

        // Candidate A: alternate proven evolved algorithm on same suggested family (48 steps).
        let alt_steps = 48usize;
        let mut alt_cand = NeuralModel::new_seed_for_family(
            2,
            suggested_family,
            prob.spec.input_dim,
            12,
            prob.spec.num_classes,
            prob.train_val_dataset.class_names.clone(),
            prob.train_val_dataset.norm_mean.clone(),
            prob.train_val_dataset.norm_std.clone(),
            Activation::Tanh,
            HyperParams::default(),
            &mut evo_rng,
        );
        train_model_with_algorithm(
            &mut alt_cand,
            train,
            alt_steps,
            &secondary_algo,
            None,
            task_seed ^ 0xE701_0003,
        );
        evolved_steps = evolved_steps.saturating_add(alt_steps);
        candidates_evaluated = candidates_evaluated.saturating_add(1);
        if let Ok((acc, loss)) = verify_neural_candidate_v2(
            &alt_cand,
            inner_val,
            prob.spec.input_dim,
            prob.spec.num_classes,
        ) {
            if is_strict_ratchet_improvement(acc, loss, best_val_acc, best_val_loss) {
                best_val_acc = acc;
                best_val_loss = loss;
                best_evo_model = alt_cand;
            }
        }

        // Candidates B..D: top 3 empirically proven elite operators applied to the best seed.
        let top_ops = op_lib.select_proven_elites(3);
        let op_base = best_evo_model.clone();
        for op in &top_ops {
            let exec = execute_operator(
                op,
                &op_base,
                train,
                inner_val,
                algo_lib,
                1.0,
                &mut evo_rng,
            );
            evolved_steps = evolved_steps.saturating_add(exec.actual_train_steps);
            candidates_evaluated = candidates_evaluated.saturating_add(1);
            if let Ok((acc, loss)) = verify_neural_candidate_v2(
                &exec.candidate,
                inner_val,
                prob.spec.input_dim,
                prob.spec.num_classes,
            ) {
                if is_strict_ratchet_improvement(acc, loss, best_val_acc, best_val_loss) {
                    best_val_acc = acc;
                    best_val_loss = loss;
                    best_evo_model = exec.candidate;
                }
            }
        }

        // 100% READ-ONLY evaluation on blind task's untouched unseen holdout.
        let (evo_unseen_acc, evo_unseen_loss) = evaluate_model_unseen(&best_evo_model, unseen)?;
        let acc_delta = evo_unseen_acc - base_unseen_acc;
        let loss_delta = evo_unseen_loss - base_unseen_loss;

        let winner = if acc_delta > 1e-6 || (acc_delta.abs() <= 1e-6 && loss_delta < -1e-4) {
            evolved_wins += 1;
            "evolved".to_string()
        } else if acc_delta < -1e-6 || (acc_delta.abs() <= 1e-6 && loss_delta > 1e-4) {
            baseline_wins += 1;
            "baseline".to_string()
        } else {
            ties += 1;
            "tie".to_string()
        };

        base_acc_sum += base_unseen_acc;
        base_loss_sum += base_unseen_loss;
        evo_acc_sum += evo_unseen_acc;
        evo_loss_sum += evo_unseen_loss;
        baseline_total_steps = baseline_total_steps.saturating_add(baseline_steps);
        evolved_total_steps = evolved_total_steps.saturating_add(evolved_steps);
        candidates_per_task = candidates_per_task.max(candidates_evaluated);

        tasks.push(BlindTransferTaskResult {
            task_id: prob.spec.id.clone(),
            concept_family: prob.spec.family.name().to_string(),
            input_dim: prob.spec.input_dim,
            num_classes: prob.spec.num_classes,
            suggested_family: suggested_family.name().to_string(),
            evolved_family: best_evo_model.family.name().to_string(),
            baseline_params: base_model.param_count(),
            evolved_params: best_evo_model.param_count(),
            baseline_steps,
            evolved_steps,
            candidates_evaluated,
            baseline_unseen_acc: base_unseen_acc,
            baseline_unseen_loss: base_unseen_loss,
            evolved_unseen_acc: evo_unseen_acc,
            evolved_unseen_loss: evo_unseen_loss,
            acc_delta,
            loss_delta,
            winner,
        });
    }

    let n = tasks.len().max(1) as f64;
    let baseline_mean_unseen_acc = base_acc_sum / n;
    let baseline_mean_unseen_loss = base_loss_sum / n;
    let evolved_mean_unseen_acc = evo_acc_sum / n;
    let evolved_mean_unseen_loss = evo_loss_sum / n;

    Ok(BlindTransferReport {
        tasks,
        baseline_mean_unseen_acc,
        baseline_mean_unseen_loss,
        evolved_mean_unseen_acc,
        evolved_mean_unseen_loss,
        mean_acc_delta: evolved_mean_unseen_acc - baseline_mean_unseen_acc,
        mean_loss_delta: evolved_mean_unseen_loss - baseline_mean_unseen_loss,
        baseline_total_steps,
        evolved_total_steps,
        candidates_per_task,
        evolved_wins,
        ties,
        baseline_wins,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Runs the production v2.0.0 Autonomous Multi-Generation Recursive Swarm Engine.
pub fn run_autonomous_v2(
    cfg: &AutonomousV2Config,
    pool: &ProviderPool,
) -> Result<AutonomousV2Report, String> {
    run_autonomous_v2_inner(cfg, pool, InternalTestOverrides::default())
}

fn run_autonomous_v2_inner(
    cfg: &AutonomousV2Config,
    pool: &ProviderPool,
    overrides: InternalTestOverrides,
) -> Result<AutonomousV2Report, String> {
    let total_start = Instant::now();
    let gens_to_run = cfg.generations.clamp(1, 100_000);
    let diff = cfg.difficulty_bits.clamp(4, 20);
    let budget_ms = if cfg.budget_ms_per_gen.is_finite() {
        cfg.budget_ms_per_gen.clamp(5.0, 10_000.0)
    } else {
        50.0
    };
    let ckpt_interval = cfg.effective_checkpoint_interval(gens_to_run);

    // 1. Immutable Tier-0 Bitcoin Mainnet 4-Block Historical Verification (#0, #170, #210k, #840k).
    let mainnet_verification = verify_mainnet_historical_blocks();
    if !mainnet_verification.all_verified || mainnet_verification.verified_count != 4 {
        return Err(format!(
            "Tier-0 FAIL: Bitcoin Mainnet historical verification failed ({}/{} verified)",
            mainnet_verification.verified_count, mainnet_verification.total_count
        ));
    }

    fs::create_dir_all(&cfg.state_dir).map_err(|e| {
        format!(
            "failed to create v2 state_dir '{}': {e}",
            cfg.state_dir.display()
        )
    })?;

    // 2. Autonomous Startup Integrity Check & SHA-256 Failure Recovery.
    let recovery_report = match autonomous_recover_if_corrupted(&cfg.state_dir) {
        Ok(rep) => rep,
        Err(err) => {
            // Even if every checkpoint was destroyed, quarantine/log incident and rebuild cleanly — NEVER crash!
            RecoveryReport {
                recovered: true,
                restored_generation: 0,
                quarantine_dir: None,
                issues_detected: Vec::new(),
                summary: format!("clean fallback after unrecoverable state error: {err}"),
            }
        }
    };

    // 3. Load or initialize V2Ledger, AlgorithmLibrary, OperatorLibrary, ExprEngineArchive,
    //    MacroPrimitiveLibrary, SynthesizedModuleRegistry, and ResourceOptimizer.
    let mut extra_incidents: Vec<String> = Vec::new();
    let mut ledger = load_or_init_ledger(&cfg.state_dir, cfg.seed, &mut extra_incidents);
    ledger.version = "4.0.0".to_string();
    if recovery_report.recovered {
        ledger.push_recovery_incident(recovery_report.summary.clone());
    }
    for inc in extra_incidents.drain(..) {
        ledger.push_recovery_incident(inc);
    }

    let mut algo_lib = load_or_init_algo_lib(&cfg.state_dir, &mut ledger);
    let mut op_lib = load_or_init_op_lib(&cfg.state_dir, &mut ledger);
    let mut expr_archive = load_or_init_expr_archive(&cfg.state_dir, &mut ledger);
    let mut macro_lib = load_or_init_macro_lib(&cfg.state_dir, &mut ledger);
    let mut module_registry = load_or_init_module_registry(&cfg.state_dir, &mut ledger);
    let mut resource_opt = load_or_init_resource_opt(&cfg.state_dir, budget_ms, &mut ledger);
    let (mut loss_expr_pool, mut next_loss_id) =
        load_or_init_loss_expr_pool(&cfg.state_dir, &mut ledger);
    let mut best_loss_expr = loss_expr_pool
        .first()
        .cloned()
        .unwrap_or_else(EvolvedLossExpr::seed_cross_entropy);
    resource_opt.budget_ms_per_gen = budget_ms.clamp(10.0, 600_000.0);
    ledger.total_expr_rules_discovered = expr_archive.total_rules_invented;
    ledger.total_expr_activations_discovered = expr_archive.total_acts_invented;
    ledger.total_engine_policies_evolved = expr_archive.total_policies_invented;
    ledger.total_rustc_modules_promoted = module_registry.total_promoted;
    ledger.total_rustc_modules_rolled_back = module_registry.total_rolled_back;
    ledger.total_macros_discovered = ledger.total_macros_discovered.max(macro_lib.total_discovered);
    ledger.total_macros_composed = ledger.total_macros_composed.max(macro_lib.total_composed);
    ledger.max_macro_depth = ledger.max_macro_depth.max(macro_lib.max_depth());

    let resumed_from_generation = ledger.current_generation;
    let start_generation = resumed_from_generation
        .checked_add(1)
        .ok_or_else(|| "generation counter overflow at start_generation".to_string())?;
    let end_generation = resumed_from_generation
        .checked_add(gens_to_run)
        .ok_or_else(|| "generation counter overflow at end_generation".to_string())?;

    // 4. Build Zero-Hardcoding Procedural Curriculum (+ optional arbitrary CSV task)
    //    and deterministically restore any escalated `era > 1` slots from `curriculum_state.json`
    //    BEFORE loading `task_{idx}_champion.json` in step 6!
    let mut curriculum: Vec<ProceduralProblem> = generate_evolution_curriculum(ledger.seed);
    if let Some(ref csv_path) = cfg.custom_csv {
        let csv_prob = load_arbitrary_csv_problem(csv_path, ledger.seed)?;
        curriculum.push(csv_prob);
    }
    let stag_limit = if gens_to_run >= 2_000 { 160 } else { 200 };
    let mut curriculum_mgr =
        OpenEndedCurriculumManager::new(ledger.seed, curriculum.len(), start_generation);
    curriculum_mgr.resolver = curriculum_mgr.resolver.with_thresholds(0.955, stag_limit);
    let curriculum_state_path = cfg.state_dir.join("curriculum_state.json");
    if curriculum_state_path.exists() {
        match fs::read_to_string(&curriculum_state_path)
            .map_err(|e| e.to_string())
            .and_then(|s| curriculum_mgr.restore_from_state_json(&s, &mut curriculum))
        {
            Ok(()) => {
                ledger.total_curriculum_escalations = ledger
                    .total_curriculum_escalations
                    .max(curriculum_mgr.resolver.total_escalations);
            }
            Err(e) => {
                ledger.push_recovery_incident(format!(
                    "rebuilt corrupt curriculum_state.json: {e}"
                ));
                curriculum = generate_evolution_curriculum(ledger.seed);
                if let Some(ref csv_path) = cfg.custom_csv {
                    let csv_prob = load_arbitrary_csv_problem(csv_path, ledger.seed)?;
                    curriculum.push(csv_prob);
                }
                curriculum_mgr = OpenEndedCurriculumManager::new(
                    ledger.seed,
                    curriculum.len(),
                    start_generation,
                );
                curriculum_mgr.resolver = curriculum_mgr.resolver.with_thresholds(0.955, stag_limit);
            }
        }
    }
    ledger.peak_rss_kib = ledger.peak_rss_kib.max(curriculum_mgr.resolver.sample_rss());

    if overrides.flip_unseen_labels {
        for task in &mut curriculum {
            let k = task.spec.num_classes.max(2);
            for s in &mut task.unseen_holdout {
                s.label = (s.label + 1) % k;
            }
        }
    }

    // 5. Build Disjoint Bitcoin R=4 Split (MSB == 0 train/inner_val vs MSB == 1 strictly read-only unseen).
    let (train_bundle, mut btc_unseen_suite) = build_disjoint_benchmarks(diff, ledger.seed)?;
    let mut all_train_nonces = Vec::with_capacity(
        train_bundle.btc_train_nonces.len()
            + train_bundle.btc_val_nonces.len()
            + train_bundle.btc_stream_nonces.len(),
    );
    all_train_nonces.extend_from_slice(&train_bundle.btc_train_nonces);
    all_train_nonces.extend_from_slice(&train_bundle.btc_val_nonces);
    all_train_nonces.extend_from_slice(&train_bundle.btc_stream_nonces);
    verify_disjoint_btc_nonces(&all_train_nonces, &btc_unseen_suite.btc_unseen_nonces)?;
    if overrides.flip_unseen_labels {
        for s in &mut btc_unseen_suite.btc_r4_unseen {
            s.label = 1 - (s.label & 1);
        }
    }
    let inner_val_shinka_seed = ledger.seed ^ 0x1A1A_7000;

    // 6. Load or initialize task champions + BTC neural/NEAT/Shinka champions with strict validation.
    let mut task_champions: Vec<NeuralModel> = Vec::with_capacity(curriculum.len());
    let mut task_best_scores: Vec<(String, f64, f64)> = Vec::with_capacity(curriculum.len());

    for (idx, task) in curriculum.iter().enumerate() {
        let champ_file = format!("task_{idx}_champion.json");
        let champ_path = cfg.state_dir.join(&champ_file);
        let loaded = load_validated_neural_model(
            &champ_path,
            task.spec.input_dim,
            task.spec.num_classes,
            &task.train_val_dataset.val,
            &mut ledger,
        );
        let model = match loaded {
            Some(m) => m,
            None => build_initial_task_champion(idx, task, ledger.seed),
        };
        let (acc, loss) = evaluate_model_unseen(&model, &task.train_val_dataset.val)
            .unwrap_or((0.0, 10.0));
        task_best_scores.push((task.spec.id.clone(), acc, loss));
        task_champions.push(model);
    }
    ledger.task_best_inner_val = task_best_scores;

    let mut btc_champion = match load_validated_neural_model(
        &cfg.state_dir.join("btc_champion_model.json"),
        BTC_POW_FEATURE_DIM,
        2,
        &train_bundle.btc_r4_val,
        &mut ledger,
    ) {
        Some(m) => m,
        None => {
            let mut m = build_lean_btc_seed(ledger.seed);
            let base_algo = LearningAlgorithmProgram::baseline_adam();
            train_model_with_algorithm(
                &mut m,
                &train_bundle.btc_r4_train,
                16,
                &base_algo,
                None,
                ledger.seed ^ 0xB7C0_0001,
            );
            zero_constant_train_columns(&mut m, &train_bundle.btc_r4_train);
            m
        }
    };
    let (btc_init_acc, btc_init_loss) =
        evaluate_model_unseen(&btc_champion, &train_bundle.btc_r4_val).unwrap_or((0.5, 1.0));
    ledger.best_btc_r4_inner_acc = btc_init_acc;
    ledger.best_btc_r4_inner_loss = btc_init_loss;

    let mut neat_champion = load_or_init_neat_champion(
        &cfg.state_dir.join("neat_champion_genome.json"),
        &train_bundle.btc_r4_train,
        &train_bundle.btc_r4_val,
        ledger.seed,
        &mut ledger,
    );
    let (_, neat_init_acc, neat_init_loss) =
        evaluate_genome_binary(&neat_champion, &train_bundle.btc_r4_val);
    ledger.best_btc_neat_inner_acc = neat_init_acc;
    ledger.best_btc_neat_inner_loss = neat_init_loss;

    let fixed_shinka_hps = overrides.fixed_eval_ms.map(|_| 500_000.0);
    let mut shinka_archive = load_or_init_shinka_archive(
        &cfg.state_dir.join("shinka_archive.json"),
        &btc_champion,
        &neat_champion,
        &train_bundle.btc_r4_template,
        ledger.seed,
        fixed_shinka_hps,
        pool,
        &mut ledger,
    );
    if let Some(champ_pol) = shinka_archive.champion() {
        let (_, enr) = evaluate_policy_on_inner_val_nonces(
            champ_pol,
            &btc_champion,
            &neat_champion,
            &train_bundle.btc_r4_template,
            6,
            inner_val_shinka_seed,
        );
        if enr.is_finite() {
            ledger.best_shinka_inner_enrich = enr;
        }
    }

    let tracked_file_names = build_tracked_file_names(curriculum.len());
    let mut csv_buffer: Vec<String> = Vec::with_capacity(ckpt_interval.min(64) + 2);
    let mut last_avalanche_forgetting = 0.05f64;
    let mut last_avalanche_acc = 0.72f64;
    let mut last_avalanche_reduction = 0.05f64;
    let mut last_avalanche_bwt = -0.02f64;

    // v4.0.0 Scalable Cadence, MAP-Elites, Evolved Loss Pool & Open-Ended Curriculum Escalation.
    let algo_interval = if gens_to_run >= 2_000 { 25 } else { 5 };
    let expr_interval = if gens_to_run >= 2_000 { 40 } else { 10 };
    let sel_policy_interval = if gens_to_run >= 2_000 { 80 } else { 20 };
    let op_create_interval = if gens_to_run >= 2_000 { 16 } else { 4 };
    let macro_interval = if gens_to_run >= 2_000 { 100 } else { 25 };
    let loss_expr_interval = if gens_to_run >= 2_000 { 120 } else { 30 };
    let fast_long_mode = gens_to_run >= 2_000 && budget_ms <= 25.0;

    // Separate per-species MAP-Elites grids (8-input update rules vs 1-input activations).
    let mut rule_elites = MapElitesGrid::new();
    let mut act_elites = MapElitesGrid::new();

    // =========================================================================
    // 7. ZERO-HARDCODING MULTI-GENERATION AUTONOMOUS EVOLUTION LOOP (v4.0.0)
    // =========================================================================
    for g in start_generation..=end_generation {
        let gen_start = Instant::now();
        let gen_seed = ledger
            .seed
            .wrapping_add((g as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Rng::new(gen_seed ^ 0xA070_7200);

        // 7a. Autonomous Task Focus (alternate round-robin & largest inner_val accuracy gap).
        let active_idx = select_active_task_index(g, &ledger.task_best_inner_val, curriculum.len());
        let active_task_id = curriculum[active_idx].spec.id.clone();

        // 7b. Recursive Learning Algorithm Discovery & Multi-Task Re-Validation.
        if g == 1 || g == start_generation || g % algo_interval == 0 {
            let active_task = &curriculum[active_idx];
            let train_samples = &active_task.train_val_dataset.train;
            let inner_val = &active_task.train_val_dataset.val;
            let eval_steps = if fast_long_mode {
                ((12.0 * resource_opt.current_train_steps_scale).round() as usize).clamp(8, 16)
            } else {
                ((16.0 * resource_opt.current_train_steps_scale).round() as usize).clamp(12, 22)
            };
            let mut seed_rng = Rng::new(gen_seed ^ 0xA160_5EED);
            let base_seed_model = NeuralModel::new_seed_for_family(
                g,
                active_task.profile.suggest_initial_family(),
                active_task.spec.input_dim,
                10,
                active_task.spec.num_classes,
                active_task.train_val_dataset.class_names.clone(),
                active_task.train_val_dataset.norm_mean.clone(),
                active_task.train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut seed_rng,
            );

            let mut m_adam = base_seed_model.clone();
            let adam_prog = LearningAlgorithmProgram::baseline_adam();
            let eval_seed = gen_seed ^ 0xA160_E7A1;

            let t_adam = Instant::now();
            train_model_with_algorithm(&mut m_adam, train_samples, eval_steps, &adam_prog, None, eval_seed);
            let adam_eval_ms = overrides
                .fixed_eval_ms
                .unwrap_or_else(|| t_adam.elapsed().as_secs_f64() * 1000.0);
            let (adam_acc, adam_loss) =
                evaluate_model_unseen(&m_adam, inner_val).unwrap_or((0.0, 10.0));

            // Re-validate 1 existing non-baseline library algorithm on this task so discovered
            // algorithms accumulate genuine multi-task empirical trials (preventing 1-trial flukes).
            let ucb_existing = algo_lib.select_ucb1(&mut rng);
            if ucb_existing.id != 0 {
                let mut m_ex = base_seed_model.clone();
                let t_ex = Instant::now();
                train_model_with_algorithm(&mut m_ex, train_samples, eval_steps, &ucb_existing, None, eval_seed);
                let ex_ms = overrides
                    .fixed_eval_ms
                    .unwrap_or_else(|| t_ex.elapsed().as_secs_f64() * 1000.0);
                let (ex_acc, ex_loss) =
                    evaluate_model_unseen(&m_ex, inner_val).unwrap_or((0.0, 10.0));
                let ex_beat = is_strict_ratchet_improvement(ex_acc, ex_loss, adam_acc, adam_loss);
                let ex_raw = ex_acc - adam_acc;
                let ex_gain = if ex_raw.abs() <= 1e-6 {
                    ((adam_loss - ex_loss).clamp(-0.5, 0.5)) * 0.05
                } else {
                    ex_raw
                };
                algo_lib.record_trial(ucb_existing.id, ex_beat, ex_gain, ex_ms);
            }

            // Invent 2 novel symbolic learning algorithms and admit the stronger contender.
            let mut best_novel: Option<(LearningAlgorithmProgram, bool, f64, f64, f64, f64)> = None;
            for _ in 0..2 {
                let cand_algo = algo_lib.invent_mutated_algorithm(g, &mut rng);
                let mut m_cand = base_seed_model.clone();
                let t_cand = Instant::now();
                train_model_with_algorithm(&mut m_cand, train_samples, eval_steps, &cand_algo, None, eval_seed);
                let cand_eval_ms = overrides
                    .fixed_eval_ms
                    .unwrap_or_else(|| t_cand.elapsed().as_secs_f64() * 1000.0);

                let flops_disc = m_cand
                    .estimate_flops_per_sample()
                    .saturating_mul(train_samples.len() as u64)
                    .saturating_mul(eval_steps as u64)
                    .saturating_mul(3);
                resource_opt.record_flops(flops_disc);

                let (cand_acc, cand_loss) =
                    evaluate_model_unseen(&m_cand, inner_val).unwrap_or((0.0, 10.0));
                let beat_adam = is_strict_ratchet_improvement(cand_acc, cand_loss, adam_acc, adam_loss);
                let raw_gain = cand_acc - adam_acc;
                let val_gain = if raw_gain.abs() <= 1e-6 {
                    ((adam_loss - cand_loss).clamp(-0.5, 0.5)) * 0.05
                } else {
                    raw_gain
                };

                let replace = match &best_novel {
                    None => true,
                    Some((_, _, prev_gain, _, prev_acc, prev_loss)) => {
                        is_strict_ratchet_improvement(cand_acc, cand_loss, *prev_acc, *prev_loss)
                            || val_gain > *prev_gain + 1e-6
                    }
                };
                if replace {
                    best_novel = Some((cand_algo, beat_adam, val_gain, cand_eval_ms, cand_acc, cand_loss));
                }
            }

            if let Some((cand_algo, beat_adam, val_gain, cand_eval_ms, cand_acc, _)) = best_novel {
                let admitted =
                    algo_lib.admit_or_record(cand_algo.clone(), beat_adam, val_gain, cand_eval_ms);
                algo_lib.record_trial(0, !beat_adam, -val_gain, adam_eval_ms);
                ledger.total_algorithms_discovered = algo_lib.total_discovered;
                if admitted && beat_adam {
                    ledger.push_lesson(format!(
                        "Gen {g}: discovered learning algo '{}' beating Adam on {} inner_val ({:.1}% vs {:.1}%)",
                        cand_algo.name,
                        active_task.spec.id,
                        cand_acc * 100.0,
                        adam_acc * 100.0
                    ));
                }
            }
        }

        // 7b-v3a. Open-Ended Engine-Level Symbolic Expression Discovery + Macro Composition + DCE (STRICTLY inner_val!).
        if g == 1 || g == start_generation || g % expr_interval == 0 {
            let active_task = &curriculum[active_idx];
            let train_samples = &active_task.train_val_dataset.train;
            let inner_val = &active_task.train_val_dataset.val;
            let expr_steps = if fast_long_mode {
                ((12.0 * resource_opt.current_train_steps_scale).round() as usize).clamp(8, 16)
            } else {
                ((16.0 * resource_opt.current_train_steps_scale).round() as usize).clamp(12, 20)
            };
            let mut expr_seed_rng = Rng::new(gen_seed ^ 0xE790_5EED);
            let base_expr_model = NeuralModel::new_seed_for_family(
                g,
                active_task.profile.suggest_initial_family(),
                active_task.spec.input_dim,
                10,
                active_task.spec.num_classes,
                active_task.train_val_dataset.class_names.clone(),
                active_task.train_val_dataset.norm_mean.clone(),
                active_task.train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut expr_seed_rng,
            );
            let eval_seed = gen_seed ^ 0xE790_E7A1;

            let mut m_adam = base_expr_model.clone();
            let adam_prog = LearningAlgorithmProgram::baseline_adam();
            train_model_with_algorithm(&mut m_adam, train_samples, expr_steps, &adam_prog, None, eval_seed);
            let (adam_acc, adam_loss) =
                evaluate_model_unseen(&m_adam, inner_val).unwrap_or((0.0, 10.0));

            // Re-validate 1 existing update rule selected by our own archive policy so proven winners
            // accumulate genuine multi-task empirical trials (`trials >= 2`).
            let existing_rule = expr_archive.select_update_rule(g, &mut rng);
            {
                let mut m_ex = base_expr_model.clone();
                train_model_with_expr_rule(&mut m_ex, train_samples, expr_steps, &existing_rule, None, eval_seed);
                let (ex_acc, ex_loss) =
                    evaluate_model_unseen(&m_ex, inner_val).unwrap_or((0.0, 10.0));
                let ex_beat = is_strict_ratchet_improvement(ex_acc, ex_loss, adam_acc, adam_loss);
                let ex_raw = ex_acc - adam_acc;
                let ex_gain = if ex_raw.abs() <= 1e-6 {
                    ((adam_loss - ex_loss).clamp(-0.5, 0.5)) * 0.05
                } else {
                    ex_raw
                };
                expr_archive.record_update_rule(existing_rule, ex_beat, ex_gain);
            }

            // Invent a brand-new symbolic ExprProgram optimizer update rule (35% via hierarchical macro composition) & apply DCE!
            let mut cand_rule = expr_archive.invent_update_rule(g, &mut rng);
            let mut used_rule_macros: Vec<u64> = Vec::new();
            if !macro_lib.macros.is_empty() && rng.next_f64() < 0.35 {
                if let Some((prog, used_ids)) = macro_lib.synthesize_composed_program(
                    UPDATE_RULE_INPUT_NAMES.len(),
                    20,
                    g,
                    &mut rng,
                ) {
                    cand_rule.program = prog;
                    cand_rule.name = format!("macro_opt_g{g}_{}", cand_rule.id);
                    used_rule_macros = used_ids;
                }
            }
            cand_rule.program = eliminate_dead_code(&cand_rule.program);

            let mut m_expr = base_expr_model;
            train_model_with_expr_rule(&mut m_expr, train_samples, expr_steps, &cand_rule, None, eval_seed);
            let flops_expr = m_expr
                .estimate_flops_per_sample()
                .saturating_mul(train_samples.len() as u64)
                .saturating_mul(expr_steps as u64)
                .saturating_mul(3);
            resource_opt.record_flops(flops_expr);

            let (expr_acc, expr_loss) =
                evaluate_model_unseen(&m_expr, inner_val).unwrap_or((0.0, 10.0));
            let beat_adam = is_strict_ratchet_improvement(expr_acc, expr_loss, adam_acc, adam_loss);
            let raw_gain = expr_acc - adam_acc;
            let val_gain = if raw_gain.abs() <= 1e-6 {
                ((adam_loss - expr_loss).clamp(-0.5, 0.5)) * 0.05
            } else {
                raw_gain
            };
            if !used_rule_macros.is_empty() {
                macro_lib.record_outcome(&used_rule_macros, val_gain, beat_adam);
            }
            rule_elites.try_insert(cand_rule.name.clone(), &cand_rule.program, expr_acc, g);
            let rule_name = cand_rule.name.clone();
            let rule_formula = cand_rule.formula();
            let admitted = expr_archive.record_update_rule(cand_rule, beat_adam, val_gain);
            ledger.total_expr_rules_discovered = expr_archive.total_rules_invented;
            if admitted && beat_adam {
                ledger.push_lesson(format!(
                    "Gen {g}: invented ExprProgram optimizer '{rule_name}' beating Adam on {} inner_val ({:.1}% vs {:.1}%): {}",
                    active_task.spec.id,
                    expr_acc * 100.0,
                    adam_acc * 100.0,
                    rule_formula
                ));
            }

            // Open-Ended Differentiable Activation Discovery (35% macro-composed + DCE): matched-size EvolvedActivationNet vs standard Tanh.
            let mut act_init_rng = Rng::new(gen_seed ^ 0xAC71_5EED);
            let base_act_net = EvolvedActivationNet::new(
                active_task.spec.input_dim,
                12,
                10,
                active_task.spec.num_classes,
                standard_tanh_activation_expr(),
                &mut act_init_rng,
            );
            let mut tanh_net = base_act_net.clone();
            tanh_net.train_adam(train_samples, expr_steps, 0.025, 5e-4);
            let (tanh_acc, tanh_loss) = tanh_net.evaluate(inner_val);

            // Re-validate 1 existing archive activation so multi-task trials accumulate.
            if !expr_archive.activations.is_empty() {
                let ex_act = expr_archive.activations[g % expr_archive.activations.len()].clone();
                let mut ex_net = base_act_net.clone();
                ex_net.activation = ex_act.clone();
                ex_net.train_adam(train_samples, expr_steps, 0.025, 5e-4);
                let (ex_acc, ex_loss) = ex_net.evaluate(inner_val);
                let ex_won = ex_acc.is_finite()
                    && ex_loss.is_finite()
                    && is_strict_ratchet_improvement(ex_acc, ex_loss, tanh_acc, tanh_loss);
                let ex_raw = ex_acc - tanh_acc;
                let ex_gain = if ex_raw.abs() <= 1e-6 {
                    ((tanh_loss - ex_loss).clamp(-0.5, 0.5)) * 0.05
                } else {
                    ex_raw
                };
                expr_archive.record_activation(ex_act, ex_won, ex_gain);
            }

            let mut cand_act = expr_archive.invent_activation(g, &mut rng);
            let mut used_act_macros: Vec<u64> = Vec::new();
            if !macro_lib.macros.is_empty() && rng.next_f64() < 0.35 {
                if let Some((prog, used_ids)) =
                    macro_lib.synthesize_composed_program(1, 16, g, &mut rng)
                {
                    cand_act.program = prog;
                    cand_act.name = format!("macro_act_g{g}_{}", cand_act.id);
                    used_act_macros = used_ids;
                }
            }
            cand_act.program = eliminate_dead_code(&cand_act.program);

            let mut cand_net = base_act_net;
            cand_net.activation = cand_act.clone();
            cand_net.train_adam(train_samples, expr_steps, 0.025, 5e-4);
            let (act_acc, act_loss) = cand_net.evaluate(inner_val);
            let act_won = act_acc.is_finite()
                && act_loss.is_finite()
                && is_strict_ratchet_improvement(act_acc, act_loss, tanh_acc, tanh_loss);
            let act_raw = act_acc - tanh_acc;
            let act_gain = if act_raw.abs() <= 1e-6 {
                ((tanh_loss - act_loss).clamp(-0.5, 0.5)) * 0.05
            } else {
                act_raw
            };
            if !used_act_macros.is_empty() {
                macro_lib.record_outcome(&used_act_macros, act_gain, act_won);
            }
            if act_acc.is_finite() {
                act_elites.try_insert(cand_act.name.clone(), &cand_act.program, act_acc, g);
            }
            let act_name = cand_act.name.clone();
            let act_formula = cand_act.formula();
            let act_admitted = expr_archive.record_activation(cand_act, act_won, act_gain);
            ledger.total_expr_activations_discovered = expr_archive.total_acts_invented;
            if act_admitted && act_won {
                ledger.push_lesson(format!(
                    "Gen {g}: invented differentiable activation '{act_name}' beating Tanh on {} inner_val ({:.1}% vs {:.1}%): {}",
                    active_task.spec.id,
                    act_acc * 100.0,
                    tanh_acc * 100.0,
                    act_formula
                ));
            }
        }

        // 7b-v3b. Self-Improving Evolutionary Engine Selection Policy (sanitized against trivial dead-register collapse!).
        if g == 1 || g == start_generation || g % sel_policy_interval == 0 {
            // Re-evaluate 1 existing selection policy on the latest live op_lib empirical history.
            if !expr_archive.selection_policies.is_empty() {
                let ex_pol = expr_archive.selection_policies
                    [g % expr_archive.selection_policies.len()]
                .clone();
                let (ex_won, ex_vel) = evaluate_selection_policy_vs_ucb1(
                    &ex_pol,
                    &op_lib,
                    g,
                    resource_opt.budget_ms_per_gen,
                );
                expr_archive.record_selection_policy(ex_pol, ex_won, ex_vel);
            }

            let mut cand_sel = expr_archive.invent_selection_policy(g, &mut rng);
            cand_sel.program = sanitize_selection_policy(&cand_sel.program);
            let (sel_won, sel_vel) = evaluate_selection_policy_vs_ucb1(
                &cand_sel,
                &op_lib,
                g,
                resource_opt.budget_ms_per_gen,
            );
            let sel_name = cand_sel.name.clone();
            let sel_admitted = expr_archive.record_selection_policy(cand_sel, sel_won, sel_vel);
            ledger.total_engine_policies_evolved = expr_archive.total_policies_invented;
            if sel_admitted && sel_won {
                ledger.push_lesson(format!(
                    "Gen {g}: evolved EngineSelectionExpr '{sel_name}' outperforming UCB1 on live inner_val operator history (vel_gain={:+.4})",
                    sel_vel
                ));
            }
        }

        // 7b-v4a. Hierarchical Macro-Primitive Extraction & Higher-Order Composition (depth >= 2!).
        if g == 1 || g == start_generation || g % macro_interval == 0 {
            let mut source_progs: Vec<(&str, &ExprProgram, f64)> = Vec::new();
            for r in expr_archive.update_rules.iter().take(6) {
                source_progs.push((r.name.as_str(), &r.program, r.deployment_confidence() + 0.5));
            }
            for a in expr_archive.activations.iter().take(6) {
                source_progs.push((a.name.as_str(), &a.program, a.deployment_confidence() + 0.5));
            }
            for p in expr_archive.selection_policies.iter().take(4) {
                source_progs.push((p.name.as_str(), &p.program, p.deployment_confidence() + 0.5));
            }
            let newly_extracted = macro_lib.extract_and_register_from_programs(&source_progs, g);
            let composed = macro_lib.compose_higher_order_macro(g, &mut rng);
            ledger.total_macros_discovered = macro_lib.total_discovered;
            ledger.total_macros_composed = macro_lib.total_composed;
            ledger.max_macro_depth = macro_lib.max_depth();
            if let Some(ref cm) = composed {
                ledger.push_lesson(format!(
                    "Gen {g}: composed depth-{} macro '{}' (arity={}): {}",
                    cm.depth, cm.name, cm.arity, cm.formula
                ));
            } else if !newly_extracted.is_empty() {
                ledger.push_lesson(format!(
                    "Gen {g}: extracted {} depth-1 macro primitive(s) (active={}, max_depth={})",
                    newly_extracted.len(),
                    macro_lib.macros.len(),
                    macro_lib.max_depth()
                ));
            }
        }

        // 7b-v4b. Open-Ended Evolved Differentiable Loss Function Discovery (STRICTLY inner_val!).
        if g == 1 || g == start_generation || g % loss_expr_interval == 0 {
            let active_task = &curriculum[active_idx];
            let inner_val = &active_task.train_val_dataset.val;
            let loss_steps = if fast_long_mode {
                ((12.0 * resource_opt.current_train_steps_scale).round() as usize).clamp(8, 16)
            } else {
                ((16.0 * resource_opt.current_train_steps_scale).round() as usize).clamp(12, 20)
            };
            let mut loss_seed_rng = Rng::new(gen_seed ^ 0x1055_5EED);
            let base_loss_model = NeuralModel::new_seed_for_family(
                g,
                active_task.profile.suggest_initial_family(),
                active_task.spec.input_dim,
                10,
                active_task.spec.num_classes,
                active_task.train_val_dataset.class_names.clone(),
                active_task.train_val_dataset.norm_mean.clone(),
                active_task.train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut loss_seed_rng,
            );
            let loss_eval_seed = gen_seed ^ 0x1055_E7A1;
            let top_rule = expr_archive.best_update_rule();
            let ce_seed = EvolvedLossExpr::seed_cross_entropy();

            let mut m_ce = base_loss_model.clone();
            train_model_with_evolved_loss(
                &mut m_ce,
                &ce_seed,
                Some(&top_rule),
                &active_task.train_val_dataset,
                loss_steps,
                0.025,
                loss_eval_seed,
            );
            let (ce_acc, ce_loss) =
                evaluate_model_unseen(&m_ce, inner_val).unwrap_or((0.0, 10.0));

            // Multi-trial re-validation of 1 existing loss_expr_pool entry on this task's inner_val
            // so trials & wins accumulate genuinely across curriculum tasks.
            if !loss_expr_pool.is_empty() {
                let non_ce_indices: Vec<usize> = loss_expr_pool
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.id != 0)
                    .map(|(i, _)| i)
                    .collect();
                let ex_idx = if !non_ce_indices.is_empty() {
                    non_ce_indices[g % non_ce_indices.len()]
                } else {
                    g % loss_expr_pool.len()
                };
                let mut m_ex = base_loss_model.clone();
                let (_, ex_steps_done) = train_model_with_evolved_loss(
                    &mut m_ex,
                    &loss_expr_pool[ex_idx],
                    Some(&top_rule),
                    &active_task.train_val_dataset,
                    loss_steps,
                    0.025,
                    loss_eval_seed,
                );
                let flops_ex = m_ex
                    .estimate_flops_per_sample()
                    .saturating_mul(active_task.train_val_dataset.train.len() as u64)
                    .saturating_mul(ex_steps_done.max(1) as u64)
                    .saturating_mul(3);
                resource_opt.record_flops(flops_ex);

                let (ex_acc, ex_val_loss) =
                    evaluate_model_unseen(&m_ex, inner_val).unwrap_or((0.0, 10.0));
                let ex_won = ex_acc.is_finite()
                    && ex_val_loss.is_finite()
                    && is_strict_ratchet_improvement(ex_acc, ex_val_loss, ce_acc, ce_loss);
                let ex_raw = ex_acc - ce_acc;
                let ex_gain = if ex_raw.abs() <= 1e-6 {
                    ((ce_loss - ex_val_loss).clamp(-0.5, 0.5)) * 0.05
                } else {
                    ex_raw
                };
                let entry = &mut loss_expr_pool[ex_idx];
                entry.trials = entry.trials.saturating_add(1);
                entry.wins = entry.wins.saturating_add(usize::from(ex_won));
                entry.cumulative_val_gain += ex_gain;
                if !entry.cumulative_val_gain.is_finite() {
                    entry.cumulative_val_gain = 0.0;
                }
            }

            let parent_idx = if rng.next_f64() < 0.65 {
                0
            } else {
                rng.usize_range(loss_expr_pool.len().max(1))
            };
            let mut cand_loss = loss_expr_pool[parent_idx].mutate(
                next_loss_id,
                g,
                Some(&macro_lib),
                &mut rng,
            );
            next_loss_id = next_loss_id.saturating_add(1);

            let mut m_cand = base_loss_model;
            let (_, steps_done) = train_model_with_evolved_loss(
                &mut m_cand,
                &cand_loss,
                Some(&top_rule),
                &active_task.train_val_dataset,
                loss_steps,
                0.025,
                loss_eval_seed,
            );
            let flops_loss = m_cand
                .estimate_flops_per_sample()
                .saturating_mul(active_task.train_val_dataset.train.len() as u64)
                .saturating_mul(steps_done.max(1) as u64)
                .saturating_mul(3);
            resource_opt.record_flops(flops_loss);

            let (cand_acc, cand_val_loss) =
                evaluate_model_unseen(&m_cand, inner_val).unwrap_or((0.0, 10.0));
            let loss_won = cand_acc.is_finite()
                && cand_val_loss.is_finite()
                && is_strict_ratchet_improvement(cand_acc, cand_val_loss, ce_acc, ce_loss);
            let raw_l = cand_acc - ce_acc;
            let l_gain = if raw_l.abs() <= 1e-6 {
                ((ce_loss - cand_val_loss).clamp(-0.5, 0.5)) * 0.05
            } else {
                raw_l
            };
            cand_loss.trials = 1;
            cand_loss.wins = usize::from(loss_won);
            cand_loss.cumulative_val_gain = l_gain;
            ledger.total_loss_exprs_discovered = ledger.total_loss_exprs_discovered.saturating_add(1);
            if loss_won || loss_expr_pool.len() < 8 {
                if loss_won {
                    ledger.push_lesson(format!(
                        "Gen {g}: invented EvolvedLossExpr '{}' beating CE on {} inner_val ({:.1}% vs {:.1}%): {}",
                        cand_loss.name,
                        active_task.spec.id,
                        cand_acc * 100.0,
                        ce_acc * 100.0,
                        cand_loss.formula()
                    ));
                }
                loss_expr_pool.push(cand_loss);
            }
            loss_expr_pool.sort_by(|a, b| {
                b.deployment_confidence()
                    .partial_cmp(&a.deployment_confidence())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if loss_expr_pool.len() > 8 {
                loss_expr_pool.truncate(8);
            }
            if let Some(top_l) = loss_expr_pool.first() {
                best_loss_expr = top_l.clone();
            }
        }

        // 7c. Dynamic Evolutionary Operator Creation.
        let fresh_op: Option<EvolutionaryOperatorProgram> =
            if g == 1 || g == start_generation || g % op_create_interval == 0 {
                Some(op_lib.create_evolved_operator(
                    g,
                    &algo_lib,
                    resource_opt.budget_ms_per_gen,
                    &mut rng,
                ))
            } else {
                None
            };

        // 7d. Independent Experiment Arena (STRICTLY inner_val — ZERO unseen leakage!).
        //     Uses the evolved EngineSelectionExpr LIVE alongside UCB1 exploration when proven!
        let max_arena_width = if fast_long_mode { 2 } else { 4 };
        let k = resource_opt.current_arena_width.clamp(2, max_arena_width);
        let arena_step_scale = if fast_long_mode {
            resource_opt.current_train_steps_scale.min(0.65)
        } else {
            resource_opt.current_train_steps_scale
        };
        let mut arena_ops: Vec<(EvolutionaryOperatorProgram, bool)> = select_arena_operators_live(
            &op_lib,
            &expr_archive,
            k,
            g,
            resource_opt.budget_ms_per_gen,
            &mut rng,
        )
        .into_iter()
        .map(|o| (o, false))
        .collect();
        if let Some(new_op) = fresh_op {
            if arena_ops.len() >= max_arena_width {
                arena_ops.pop();
            }
            arena_ops.push((new_op, true));
        }

        let current_champ = task_champions[active_idx].clone();
        let (best_inner_acc, best_inner_loss) = (
            ledger.task_best_inner_val[active_idx].1,
            ledger.task_best_inner_val[active_idx].2,
        );
        let active_task = &curriculum[active_idx];
        let train_samples = &active_task.train_val_dataset.train;
        let inner_val = &active_task.train_val_dataset.val;

        struct ArenaEval {
            op: EvolutionaryOperatorProgram,
            is_fresh: bool,
            candidate: NeuralModel,
            algo_used_id: usize,
            elapsed_ms: f64,
            param_delta: isize,
            valid: bool,
            val_acc: f64,
            val_loss: f64,
            pareto_score: f64,
            beats_champ: bool,
        }

        let mut evals: Vec<ArenaEval> = Vec::with_capacity(arena_ops.len());
        for (op, is_fresh) in arena_ops {
            let exec = execute_operator(
                &op,
                &current_champ,
                train_samples,
                inner_val,
                &algo_lib,
                arena_step_scale,
                &mut rng,
            );
            let eval_ms = overrides.fixed_eval_ms.unwrap_or(exec.elapsed_ms);
            let est_steps = exec.actual_train_steps;
            let flops = exec
                .candidate
                .estimate_flops_per_sample()
                .saturating_mul(train_samples.len() as u64)
                .saturating_mul(est_steps.max(1) as u64)
                .saturating_mul(3);
            resource_opt.record_flops(flops);

            ledger.total_experiments = ledger.total_experiments.saturating_add(1);

            match verify_neural_candidate_v2(
                &exec.candidate,
                inner_val,
                active_task.spec.input_dim,
                active_task.spec.num_classes,
            ) {
                Ok((val_acc, val_loss)) => {
                    let pareto_score = resource_opt.pareto_utility(
                        val_acc,
                        exec.candidate.param_count(),
                        eval_ms,
                    );
                    let beats_champ = is_strict_ratchet_improvement(
                        val_acc,
                        val_loss,
                        best_inner_acc,
                        best_inner_loss,
                    );
                    evals.push(ArenaEval {
                        op,
                        is_fresh,
                        candidate: exec.candidate,
                        algo_used_id: exec.algo_used_id,
                        elapsed_ms: eval_ms,
                        param_delta: exec.param_delta,
                        valid: true,
                        val_acc,
                        val_loss,
                        pareto_score,
                        beats_champ,
                    });
                }
                Err(_) => {
                    evals.push(ArenaEval {
                        op,
                        is_fresh,
                        candidate: exec.candidate,
                        algo_used_id: exec.algo_used_id,
                        elapsed_ms: eval_ms,
                        param_delta: exec.param_delta,
                        valid: false,
                        val_acc: 0.0,
                        val_loss: 10.0,
                        pareto_score: f64::NEG_INFINITY,
                        beats_champ: false,
                    });
                }
            }
        }

        // Select the single best valid candidate satisfying the strict Tier-0 Inner-Val Ratchet.
        let winner_idx = evals
            .iter()
            .enumerate()
            .filter(|(_, e)| e.valid && e.beats_champ)
            .max_by(|(_, a), (_, b)| {
                a.val_acc
                    .partial_cmp(&b.val_acc)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        b.val_loss
                            .partial_cmp(&a.val_loss)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        a.pareto_score
                            .partial_cmp(&b.pareto_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
            .map(|(i, _)| i);

        let mut promoted_this_gen = false;
        for (idx, ev) in evals.into_iter().enumerate() {
            let is_winner = winner_idx == Some(idx);
            let val_gain = if ev.valid {
                let d_acc = ev.val_acc - best_inner_acc;
                if d_acc.abs() <= 1e-6 {
                    ((best_inner_loss - ev.val_loss).clamp(-0.5, 0.5)) * 0.05
                } else {
                    d_acc
                }
            } else {
                -0.05
            };

            if ev.is_fresh {
                let mut admitted_op = ev.op;
                admitted_op.trials = 1;
                admitted_op.verified_wins = usize::from(is_winner);
                admitted_op.cumulative_val_gain = val_gain;
                admitted_op.avg_cost_ms = ev.elapsed_ms;
                admitted_op.avg_param_delta = ev.param_delta as f64;
                op_lib.admit_and_prune(admitted_op, MAX_OPERATOR_LIB_SIZE);
                ledger.total_operators_created = op_lib.total_created;
            } else {
                op_lib.record_outcome(
                    ev.op.id,
                    is_winner,
                    val_gain,
                    ev.elapsed_ms,
                    ev.param_delta,
                );
            }
            if is_winner {
                algo_lib.record_trial(ev.algo_used_id, true, val_gain.max(0.0), ev.elapsed_ms);
            }

            if is_winner {
                promoted_this_gen = true;
                let mut promoted_model = ev.candidate;
                promoted_model.generation = g;
                task_champions[active_idx] = promoted_model;
                ledger.task_best_inner_val[active_idx].1 = ev.val_acc;
                ledger.task_best_inner_val[active_idx].2 = ev.val_loss;
                ledger.total_promotions = ledger.total_promotions.saturating_add(1);
                if ev.val_acc > best_inner_acc + 0.01 {
                    ledger.push_lesson(format!(
                        "Gen {g}: PROMOTED on {} inner_val {:.1}%->{:.1}% (loss {:.4}->{:.4}) via {}",
                        active_task.spec.id,
                        best_inner_acc * 100.0,
                        ev.val_acc * 100.0,
                        best_inner_loss,
                        ev.val_loss,
                        task_champions[active_idx].architecture_summary()
                    ));
                }
            } else {
                ledger.total_rejections = ledger.total_rejections.saturating_add(1);
                if !ev.valid {
                    ledger.push_lesson(format!(
                        "Gen {g}: REJECTED invalid candidate on {} (Tier-0 finiteness/cap gate)",
                        active_task.spec.id
                    ));
                }
            }
        }

        // 7d-v4. Open-Ended Curriculum Escalation & Stagnation Resolution (STRICTLY inner_val!).
        curriculum_mgr.resolver.record_slot_step(active_idx, promoted_this_gen);
        if cfg.enable_curriculum_escalation && gens_to_run >= 100 {
            let diversity_entropy =
                compute_swarm_diversity_entropy(&algo_lib, &op_lib, &expr_archive);
            let slot_inner_acc = ledger.task_best_inner_val[active_idx].1;
            let action =
                curriculum_mgr
                    .resolver
                    .diagnose(active_idx, slot_inner_acc, g, diversity_entropy);
            match action {
                StagnationAction::EscalateCurriculumSlot { slot_idx, reason } => {
                    let (new_task, retired_rec) = curriculum_mgr.retire_and_escalate(
                        slot_idx,
                        &curriculum[slot_idx],
                        &task_champions[slot_idx],
                        ledger.task_best_inner_val[slot_idx].1,
                        g,
                        reason,
                    );
                    curriculum[slot_idx] = new_task;
                    let mut fresh_champ = build_initial_task_champion(
                        slot_idx,
                        &curriculum[slot_idx],
                        gen_seed ^ 0xE5CA_1A7E,
                    );
                    let warm_algo = algo_lib.best_algorithm();
                    train_model_with_algorithm(
                        &mut fresh_champ,
                        &curriculum[slot_idx].train_val_dataset.train,
                        12,
                        &warm_algo,
                        None,
                        gen_seed ^ 0xE5CA_A160,
                    );
                    let (new_acc, new_loss) = evaluate_model_unseen(
                        &fresh_champ,
                        &curriculum[slot_idx].train_val_dataset.val,
                    )
                    .unwrap_or((0.0, 10.0));
                    task_champions[slot_idx] = fresh_champ;
                    ledger.task_best_inner_val[slot_idx] =
                        (curriculum[slot_idx].spec.id.clone(), new_acc, new_loss);
                    ledger.total_curriculum_escalations =
                        ledger.total_curriculum_escalations.saturating_add(1);
                    ledger.push_lesson(format!(
                        "Gen {g}: ESCALATED slot {slot_idx} era {}->{} (retired '{}' inner={:.1}% -> '{}' [{}D->{}C] init_inner={:.1}%)",
                        retired_rec.era,
                        retired_rec.era + 1,
                        retired_rec.task_id,
                        retired_rec.mastered_inner_val_acc * 100.0,
                        curriculum[slot_idx].spec.id,
                        curriculum[slot_idx].spec.input_dim,
                        curriculum[slot_idx].spec.num_classes,
                        new_acc * 100.0
                    ));
                }
                StagnationAction::DiversityHypermutation { .. } => {
                    let _ = macro_lib.compose_higher_order_macro(g, &mut rng);
                    if let Some(elite_prog) = rule_elites.sample_elite_program(&mut rng).cloned() {
                        let mut seeded_rule = expr_archive.invent_update_rule(g, &mut rng);
                        seeded_rule.program =
                            crate::sustained_evo::mutate_expr_program_light(&elite_prog, &mut rng);
                        seeded_rule.name = format!("map_elite_rule_reseed_g{g}_{}", seeded_rule.id);
                        expr_archive.record_update_rule(seeded_rule, false, 0.0);
                    }
                    if let Some(elite_act) = act_elites.sample_elite_program(&mut rng).cloned() {
                        let mut seeded_act = expr_archive.invent_activation(g, &mut rng);
                        seeded_act.program =
                            crate::sustained_evo::mutate_expr_program_light(&elite_act, &mut rng);
                        seeded_act.name = format!("map_elite_act_reseed_g{g}_{}", seeded_act.id);
                        expr_archive.record_activation(seeded_act, false, 0.0);
                    }
                    let fresh_div_op = op_lib.create_evolved_operator(
                        g,
                        &algo_lib,
                        resource_opt.budget_ms_per_gen,
                        &mut rng,
                    );
                    op_lib.admit_and_prune(fresh_div_op, MAX_OPERATOR_LIB_SIZE);
                    ledger.total_operators_created = op_lib.total_created;
                    ledger.total_macros_discovered = macro_lib.total_discovered;
                    ledger.total_macros_composed = macro_lib.total_composed;
                    ledger.max_macro_depth = macro_lib.max_depth();
                    ledger.total_expr_rules_discovered = expr_archive.total_rules_invented;
                    ledger.total_expr_activations_discovered = expr_archive.total_acts_invented;
                }
                StagnationAction::CompactMemory { rss_kib } => {
                    ledger.peak_rss_kib = ledger.peak_rss_kib.max(rss_kib);
                    curriculum_mgr.compact_memory();
                    let _ = flush_trajectory_csv(&cfg.state_dir, &mut csv_buffer);
                    csv_buffer.shrink_to_fit();
                    ledger.lessons_learned.shrink_to_fit();
                    ledger.research_memory.shrink_to_fit();
                    ledger.recovery_incidents.shrink_to_fit();
                    ledger.checkpoint_history.shrink_to_fit();
                    algo_lib.algorithms.shrink_to_fit();
                    op_lib.operators.shrink_to_fit();
                    expr_archive.update_rules.shrink_to_fit();
                    expr_archive.activations.shrink_to_fit();
                    expr_archive.selection_policies.shrink_to_fit();
                    macro_lib.macros.shrink_to_fit();
                    loss_expr_pool.shrink_to_fit();
                }
                StagnationAction::None => {}
            }
        }

        // 7e. Resource Optimization & Trajectory Row.
        let gen_elapsed_ms = overrides
            .fixed_eval_ms
            .unwrap_or_else(|| gen_start.elapsed().as_secs_f64() * 1000.0);
        let total_params: usize = task_champions
            .iter()
            .map(NeuralModel::param_count)
            .sum::<usize>()
            .saturating_add(btc_champion.param_count());
        let peak_params = task_champions
            .iter()
            .map(NeuralModel::param_count)
            .max()
            .unwrap_or(0)
            .max(btc_champion.param_count());
        resource_opt.adapt_budget(gen_elapsed_ms, peak_params);
        ledger.current_generation = g;

        let mean_inner_val_acc = compute_mean_inner_val_acc(&ledger.task_best_inner_val);
        csv_buffer.push(format!(
            "{},{},{:.6},{},{},{},{:.3},{},{:.4}",
            g,
            active_task_id,
            mean_inner_val_acc,
            algo_lib.algorithms.len(),
            op_lib.operators.len(),
            usize::from(promoted_this_gen),
            gen_elapsed_ms,
            total_params,
            resource_opt.current_train_steps_scale,
        ));

        // 7f. Periodic Deep Audit & SHA-256 Checksummed Checkpoint.
        let is_audit_gen = g == start_generation || g == end_generation || g % ckpt_interval == 0;
        if is_audit_gen {
            let audit_seed = gen_seed ^ 0xA0D1_7000;

            // (i) Self-Diagnosis & Self-Directed Research STRICTLY from inner_val gaps!
            let inner_t0_acc = ledger
                .task_best_inner_val
                .first()
                .map_or(0.5, |t| t.1);
            let inner_t1_acc = ledger
                .task_best_inner_val
                .get(1)
                .map_or(inner_t0_acc, |t| t.1);
            let inner_t2_acc = ledger
                .task_best_inner_val
                .get(2)
                .map_or(inner_t0_acc, |t| t.1);
            let train_t0_acc = task_champions
                .first()
                .map_or(0.5, |m| m.evaluate(&curriculum[0].train_val_dataset.train).accuracy);
            let train_t1_acc = task_champions
                .get(1)
                .map_or(train_t0_acc, |m| m.evaluate(&curriculum[1].train_val_dataset.train).accuracy);
            let train_t2_acc = task_champions
                .get(2)
                .map_or(train_t0_acc, |m| m.evaluate(&curriculum[2].train_val_dataset.train).accuracy);
            let train_btc_acc = btc_champion.evaluate(&train_bundle.btc_r4_train).accuracy;

            let inner_diag_scores = UnseenSuiteScores {
                manifold_unseen_acc: inner_t0_acc,
                manifold_unseen_loss: ledger.task_best_inner_val.first().map_or(1.0, |t| t.2),
                bitlogic_unseen_acc: inner_t1_acc,
                bitlogic_unseen_loss: ledger.task_best_inner_val.get(1).map_or(1.0, |t| t.2),
                waveforms_unseen_acc: inner_t2_acc,
                waveforms_unseen_loss: ledger.task_best_inner_val.get(2).map_or(1.0, |t| t.2),
                btc_r4_neural_unseen_acc: ledger.best_btc_r4_inner_acc,
                btc_r4_neural_unseen_loss: ledger.best_btc_r4_inner_loss,
                btc_r4_neat_unseen_acc: ledger.best_btc_neat_inner_acc,
                btc_r4_neat_unseen_loss: ledger.best_btc_neat_inner_loss,
                shinka_unseen_hit_rate: (ledger.best_shinka_inner_enrich * 0.5).clamp(0.0, 1.0),
                shinka_unseen_enrichment: ledger.best_shinka_inner_enrich,
                avalanche_avg_accuracy: last_avalanche_acc,
                avalanche_avg_forgetting: last_avalanche_forgetting,
                avalanche_forgetting_reduction: last_avalanche_reduction,
                avalanche_bwt: last_avalanche_bwt,
                full64_blocks_verified: cfg.blocks_per_audit,
                full64_avg_attempts: (1u64 << diff.min(20)) as f64,
                full64_bf_avg_attempts: (1u64 << diff.min(20)) as f64,
                full64_hashes_per_sec: ledger.best_btc_hashrate_hps,
                full64_bf_hashes_per_sec: ledger.best_btc_hashrate_hps,
                composite_unseen_score: mean_inner_val_acc,
            };
            let diag_train_accs = DomainTrainAccs {
                manifold_train_acc: train_t0_acc,
                bitlogic_train_acc: train_t1_acc,
                waveforms_train_acc: train_t2_acc,
                btc_r4_train_acc: train_btc_acc,
            };
            let fam0 = task_champions
                .first()
                .map_or(ModelFamily::Mlp, |m| m.family);
            let fam2 = task_champions
                .get(2)
                .map_or(ModelFamily::Mlp, |m| m.family);
            let diagnoses = diagnose_limitations(
                &inner_diag_scores,
                &diag_train_accs,
                0.08,
                fam0,
                fam2,
                g,
            );
            let allow_live = cfg.live_research && (g == start_generation || g == end_generation);
            let brief = conduct_self_directed_research(
                &diagnoses,
                &ledger.research_memory,
                allow_live,
                pool,
                g,
            );

            // (ii) Bitcoin Reduced-Round Evolution (STRICTLY MSB == 0 selection/ratchet!).
            let btc_before = ledger.best_btc_r4_inner_acc;
            {
                let mut btc_cand = btc_champion.clone();
                if btc_cand.family == ModelFamily::Mlp && btc_cand.param_count() < 1_500 {
                    run_gromo_autonomous_growth(
                        &mut btc_cand,
                        1,
                        2,
                        &train_bundle.btc_r4_train,
                        &train_bundle.btc_r4_val,
                    );
                }
                let algo_btc = algo_lib.best_algorithm();
                train_model_with_algorithm(
                    &mut btc_cand,
                    &train_bundle.btc_r4_train,
                    16,
                    &algo_btc,
                    None,
                    audit_seed ^ 0xB7C1,
                );
                zero_constant_train_columns(&mut btc_cand, &train_bundle.btc_r4_train);
                ledger.total_experiments = ledger.total_experiments.saturating_add(1);
                if let Ok((acc, loss)) = verify_neural_candidate_v2(
                    &btc_cand,
                    &train_bundle.btc_r4_val,
                    BTC_POW_FEATURE_DIM,
                    2,
                ) {
                    if is_strict_ratchet_improvement(
                        acc,
                        loss,
                        ledger.best_btc_r4_inner_acc,
                        ledger.best_btc_r4_inner_loss,
                    ) {
                        btc_cand.generation = g;
                        btc_champion = btc_cand;
                        ledger.best_btc_r4_inner_acc = acc;
                        ledger.best_btc_r4_inner_loss = loss;
                        ledger.total_promotions = ledger.total_promotions.saturating_add(1);
                    } else {
                        ledger.total_rejections = ledger.total_rejections.saturating_add(1);
                    }
                } else {
                    ledger.total_rejections = ledger.total_rejections.saturating_add(1);
                }
            }

            // NEAT continuation strictly on MSB == 0.
            {
                let neat_rep = NeatEngine::new(NeatConfig {
                    pop_size: 20,
                    generations: 3,
                    compat_threshold: 1.8,
                    target_species: 4,
                    seed: audit_seed ^ 0x4EA7,
                    ..NeatConfig::default()
                })
                .evolve_from_seed(
                    BTC_POW_FEATURE_DIM,
                    Some(&neat_champion),
                    &train_bundle.btc_r4_train,
                    &train_bundle.btc_r4_val,
                );
                ledger.total_experiments = ledger.total_experiments.saturating_add(1);
                if let Ok((acc, loss)) =
                    verify_neat_candidate_v2(&neat_rep.champion, &train_bundle.btc_r4_val)
                {
                    if is_strict_ratchet_improvement(
                        acc,
                        loss,
                        ledger.best_btc_neat_inner_acc,
                        ledger.best_btc_neat_inner_loss,
                    ) {
                        neat_champion = neat_rep.champion;
                        ledger.best_btc_neat_inner_acc = acc;
                        ledger.best_btc_neat_inner_loss = loss;
                        ledger.total_promotions = ledger.total_promotions.saturating_add(1);
                    } else {
                        ledger.total_rejections = ledger.total_rejections.saturating_add(1);
                    }
                } else {
                    ledger.total_rejections = ledger.total_rejections.saturating_add(1);
                }
            }

            // Avalanche Continual Learning (EWC + Replay strictly on MSB == 0 stream).
            {
                let av_cfg = AvalancheConfig {
                    steps_per_experience: 20,
                    ewc_lambda: ledger.adaptive_ewc_lambda,
                    replay_capacity: 200,
                    replay_batch_size: 120,
                    lr: 0.022,
                    seed: audit_seed ^ 0xA7A1,
                };
                let (av_rep, _av_model) =
                    run_avalanche_benchmark(&btc_champion, &train_bundle.btc_stream, &av_cfg);
                last_avalanche_acc = av_rep.ewc_replay.avg_accuracy;
                last_avalanche_forgetting = av_rep.ewc_replay.avg_forgetting;
                last_avalanche_reduction = av_rep.forgetting_reduction;
                last_avalanche_bwt = av_rep.ewc_replay.backward_transfer;
                if last_avalanche_forgetting > 0.05 {
                    ledger.adaptive_ewc_lambda = (ledger.adaptive_ewc_lambda + 0.10).clamp(0.15, 1.50);
                } else {
                    ledger.adaptive_ewc_lambda = (ledger.adaptive_ewc_lambda - 0.02).clamp(0.15, 1.50);
                }
            }

            // ShinkaEvolve multi-island continuation strictly on MSB == 0.
            {
                let shinka_rep = ShinkaEngine::new(ShinkaConfig {
                    num_islands: 2,
                    iterations: 2,
                    migration_interval: 2,
                    novelty_threshold: 0.14,
                    eval_r4_batches: 4,
                    eval_full64_diff_bits: 6,
                    seed: audit_seed ^ 0x5414,
                })
                .with_fixed_full64_hps(fixed_shinka_hps)
                .evolve_continuing(
                    Some(shinka_archive.clone()),
                    &btc_champion,
                    &neat_champion,
                    &train_bundle.btc_r4_template,
                    pool,
                );
                ledger.total_experiments = ledger.total_experiments.saturating_add(1);
                if let Some(cand_pol) = shinka_rep.archive.champion() {
                    let (_, cand_enr) = evaluate_policy_on_inner_val_nonces(
                        cand_pol,
                        &btc_champion,
                        &neat_champion,
                        &train_bundle.btc_r4_template,
                        6,
                        inner_val_shinka_seed,
                    );
                    if cand_enr.is_finite() && cand_enr > ledger.best_shinka_inner_enrich + 1e-4 {
                        shinka_archive = shinka_rep.archive;
                        ledger.best_shinka_inner_enrich = cand_enr;
                        ledger.total_promotions = ledger.total_promotions.saturating_add(1);
                    } else {
                        ledger.total_rejections = ledger.total_rejections.saturating_add(1);
                    }
                }
            }

            // Record self-research memory outcomes STRICTLY from inner_val deltas!
            let btc_inner_delta = ledger.best_btc_r4_inner_acc - btc_before;
            for mut mem in brief.memory_entries_proposed {
                mem.promoted = promoted_this_gen || btc_inner_delta > 1e-6;
                mem.unseen_delta = if mem.domain.starts_with("btc") {
                    btc_inner_delta
                } else {
                    0.0
                };
                ledger.push_research_memory(mem);
            }

            // (iii) 100% READ-ONLY Unseen Holdout Evaluation across ALL curriculum tasks + BTC MSB == 1.
            //       ZERO feedback into algo_lib, op_lib, resource_opt, research_memory, or promotion!
            let mut unseen_acc_sum = 0.0;
            let mut unseen_loss_sum = 0.0;
            for (idx, task) in curriculum.iter().enumerate() {
                let (u_acc, u_loss) =
                    evaluate_model_unseen(&task_champions[idx], &task.unseen_holdout)?;
                unseen_acc_sum += u_acc;
                unseen_loss_sum += u_loss;
            }
            let n_tasks = curriculum.len().max(1) as f64;
            let mean_unseen_acc = unseen_acc_sum / n_tasks;
            let mean_unseen_loss = unseen_loss_sum / n_tasks;

            let (btc_r4_unseen_acc, _) =
                evaluate_model_unseen(&btc_champion, &btc_unseen_suite.btc_r4_unseen)?;
            let (_, btc_neat_unseen_acc, _) =
                evaluate_genome_binary(&neat_champion, &btc_unseen_suite.btc_r4_unseen);
            let shinka_unseen_enrich = shinka_archive
                .champion()
                .map(|pol| {
                    let (_, enr) = evaluate_policy_on_unseen_nonces(
                        pol,
                        &btc_champion,
                        &neat_champion,
                        &btc_unseen_suite.btc_r4_template,
                        6,
                        btc_unseen_suite.shinka_unseen_seed,
                    );
                    if enr.is_finite() { enr } else { 1.0 }
                })
                .unwrap_or(1.0);

            ledger.push_checkpoint_record(V2CheckpointRecord {
                generation: g,
                mean_inner_val_acc: compute_mean_inner_val_acc(&ledger.task_best_inner_val),
                mean_unseen_acc,
                mean_unseen_loss,
                btc_r4_unseen_acc,
                btc_neat_unseen_acc,
                shinka_unseen_enrich,
                avalanche_forgetting: last_avalanche_forgetting,
                algos_discovered: algo_lib.total_discovered,
                ops_created: op_lib.total_created,
                total_promotions: ledger.total_promotions,
                cumulative_wall_ms: resource_opt.cumulative_wall_ms,
            });

            // Sample OS RSS telemetry at audit boundaries.
            let rss_now = curriculum_mgr.resolver.sample_rss();
            ledger.peak_rss_kib = ledger
                .peak_rss_kib
                .max(curriculum_mgr.resolver.peak_rss_kib)
                .max(rss_now);

            // (iv) Atomic Persist + SHA-256 Checksummed Checkpoint (retaining rolling 5).
            let curriculum_state_json = curriculum_mgr.to_state_json(&curriculum);
            let loss_expr_pool_json = serialize_loss_expr_pool(&loss_expr_pool);
            persist_all_state_and_checkpoint(
                &cfg.state_dir,
                g,
                &tracked_file_names,
                &ledger,
                &algo_lib,
                &op_lib,
                &expr_archive,
                &macro_lib,
                &module_registry,
                &resource_opt,
                &curriculum_state_json,
                &loss_expr_pool_json,
                &task_champions,
                &btc_champion,
                &neat_champion,
                &shinka_archive,
            )?;
            flush_trajectory_csv(&cfg.state_dir, &mut csv_buffer)?;

            if cfg.verbose {
                println!(
                    "  [v4 Gen {:>5}] inner_val={:.1}% | read_only_unseen={:.1}% | btc_r4_unseen={:.1}% | algos=+{} | ops=+{} | macros=+{}(d{}) | esc={} | rss={}KiB | wall={:.0}ms",
                    g,
                    compute_mean_inner_val_acc(&ledger.task_best_inner_val) * 100.0,
                    mean_unseen_acc * 100.0,
                    btc_r4_unseen_acc * 100.0,
                    algo_lib.total_discovered,
                    op_lib.total_created,
                    macro_lib.total_discovered,
                    macro_lib.max_depth(),
                    ledger.total_curriculum_escalations,
                    ledger.peak_rss_kib,
                    resource_opt.cumulative_wall_ms,
                );
            }
        }
    }

    flush_trajectory_csv(&cfg.state_dir, &mut csv_buffer)?;

    // =========================================================================
    // 8. END-OF-RUN INDEPENDENT PRODUCTION BENCHMARKS & SANDBOXED SELF-MODIFICATION (v4.0.0)
    //    (a)  Sandboxed `rustc` Code Synthesis, Security Audit & Bit-Exact Verification
    //    (a1) Live `CompiledKernelRunner` 256-row Native Batch Execution Parity
    //    (a2) Version-Controlled `EnginePatchVcs` Promotion + Automatic SHA-256 Rollback Proof
    //    (b)  4-Domain & (b2) 6-Domain Unfamiliar Cross-Domain Continual Learning
    //    (c)  Compute-Matched 8-Task & (c2) Statistically Powered 24-Task Blind Unseen Suite
    //    (d)  Legacy Blind Transfer Report (backwards compatibility)
    //    (e)  8-Engine Mainnet-Compatible Full 64-Round Bitcoin SHA-256d Shootout (incl. 16-lane)
    //    (f)  Live Bitcoin Mainnet Mining, (f2) BIP-141 Live Mempool Assembly & Protocol Loopback
    // =========================================================================

    // (a) Sandboxed `rustc -O -D warnings` self-modification of top discovered ExprPrograms
    let mut newly_synthesized_modules: Vec<SynthesizedModuleRecord> = Vec::new();
    let mut compiled_kernel_parity: Option<(f64, f64, f64)> = None;
    let mut vcs_commits: Vec<EngineVcsCommit> = Vec::new();
    let mut vcs_chain_verified = false;
    if cfg.enable_rustc_self_modify {
        let base_mod_id = module_registry.total_attempted.saturating_add(1);
        let top_rule = expr_archive.best_update_rule();
        let top_act = expr_archive.best_activation();
        let top_policy = expr_archive.best_selection_policy();

        let rec_rule = synthesize_compile_and_verify_update_rule(
            &cfg.state_dir,
            &top_rule,
            end_generation,
            base_mod_id,
        );
        let rec_act = synthesize_compile_and_verify_activation(
            &cfg.state_dir,
            &top_act,
            end_generation,
            base_mod_id.saturating_add(1),
        );
        let rec_pol = synthesize_compile_and_verify_selection_policy(
            &cfg.state_dir,
            &top_policy,
            end_generation,
            base_mod_id.saturating_add(2),
        );

        for rec in [rec_rule, rec_act, rec_pol] {
            if rec.promoted {
                ledger.push_lesson(format!(
                    "Gen {end_generation}: sandboxed rustc PROMOTED {} '{}' (diff={:.2e}, speedup={:.2}x, sha256={}..)",
                    rec.kind,
                    rec.name,
                    rec.max_abs_diff,
                    rec.compiled_speedup_x,
                    &rec.source_sha256[..rec.source_sha256.len().min(12)]
                ));
            }
            module_registry.record(rec.clone());
            newly_synthesized_modules.push(rec);
        }
        ledger.total_rustc_modules_promoted = module_registry.total_promoted;
        ledger.total_rustc_modules_rolled_back = module_registry.total_rolled_back;

        // (a1) Live CompiledKernelRunner 256-row Native Batch Execution
        let kernel_dir = cfg.state_dir.join("compiled_kernels");
        match CompiledKernelRunner::compile_kernel(
            &top_rule.program,
            "update_rule",
            &top_rule.name,
            &kernel_dir,
        ) {
            Ok(runner) => {
                let mut batch_rng = Rng::new(ledger.seed ^ 0xC0DE_0256);
                let inputs: Vec<Vec<f64>> = (0..256)
                    .map(|_| {
                        (0..top_rule.program.num_inputs)
                            .map(|_| batch_rng.uniform(-1.5, 1.5))
                            .collect()
                    })
                    .collect();
                match runner.verify_live_batch_parity(&top_rule.program, &inputs) {
                    Ok((max_diff, native_ms, vm_ms)) => {
                        compiled_kernel_parity = Some((max_diff, native_ms, vm_ms));
                        ledger.push_lesson(format!(
                            "Gen {end_generation}: CompiledKernelRunner verified 256-row live native batch for '{}' (max_abs_diff={:.2e}, native={:.3}ms, vm={:.3}ms)",
                            top_rule.name, max_diff, native_ms, vm_ms
                        ));
                    }
                    Err(e) => {
                        ledger.push_recovery_incident(format!("CompiledKernelRunner parity note: {e}"));
                    }
                }
            }
            Err(e) => {
                ledger.push_recovery_incident(format!("CompiledKernelRunner compile note: {e}"));
            }
        }

        // (a2) Version-Controlled Engine Self-Modification (`EnginePatchVcs`) + Automatic Rollback Proof
        //      Uses REAL measured inner_val evaluation on curriculum[0]: baseline_adam() vs top_rule!
        let vcs_dir = cfg.state_dir.join("engine_vcs");
        match EnginePatchVcs::init_or_load(&vcs_dir) {
            Ok(mut vcs) => {
                let (baseline_val_acc, candidate_val_acc) = if let Some(eval_task) =
                    curriculum.first()
                {
                    let mut vcs_seed_rng =
                        Rng::new(ledger.seed ^ 0x7C50_5EED ^ (end_generation as u64));
                    let vcs_seed_model = NeuralModel::new_seed_for_family(
                        end_generation,
                        eval_task.profile.suggest_initial_family(),
                        eval_task.spec.input_dim,
                        10,
                        eval_task.spec.num_classes,
                        eval_task.train_val_dataset.class_names.clone(),
                        eval_task.train_val_dataset.norm_mean.clone(),
                        eval_task.train_val_dataset.norm_std.clone(),
                        Activation::Silu,
                        HyperParams::default(),
                        &mut vcs_seed_rng,
                    );
                    let vcs_eval_seed = ledger.seed ^ 0x7C50_E7A1 ^ (end_generation as u64);

                    let mut m_vcs_base = vcs_seed_model.clone();
                    let adam_base = LearningAlgorithmProgram::baseline_adam();
                    train_model_with_algorithm(
                        &mut m_vcs_base,
                        &eval_task.train_val_dataset.train,
                        16,
                        &adam_base,
                        None,
                        vcs_eval_seed,
                    );
                    let (b_acc, _) =
                        evaluate_model_unseen(&m_vcs_base, &eval_task.train_val_dataset.val)
                            .unwrap_or((0.0, 10.0));

                    let mut m_vcs_cand = vcs_seed_model;
                    train_model_with_expr_rule(
                        &mut m_vcs_cand,
                        &eval_task.train_val_dataset.train,
                        16,
                        &top_rule,
                        None,
                        vcs_eval_seed,
                    );
                    let (c_acc, _) =
                        evaluate_model_unseen(&m_vcs_cand, &eval_task.train_val_dataset.val)
                            .unwrap_or((0.0, 10.0));

                    (b_acc, c_acc)
                } else {
                    (0.5, 0.5)
                };

                if let Ok(c_promo) = vcs.propose_program_patch(
                    end_generation,
                    "update_rule",
                    &top_rule.name,
                    "evolved_update_rule_v4",
                    &top_rule.program,
                    &UPDATE_RULE_INPUT_NAMES,
                    Some(&macro_lib),
                    baseline_val_acc,
                    candidate_val_acc,
                    0.02,
                ) {
                    if c_promo.status == "PROMOTED" {
                        ledger.total_vcs_promotions = ledger.total_vcs_promotions.saturating_add(1);
                    } else if c_promo.status == "ROLLED_BACK" {
                        ledger.total_vcs_rollbacks = ledger.total_vcs_rollbacks.saturating_add(1);
                    }
                    vcs_commits.push(c_promo);
                }
                // Deliberate regression probe to empirically verify automatic SHA-256 rollback!
                if let Ok(c_rb) = vcs.propose_program_patch(
                    end_generation,
                    "update_rule_regression_test",
                    &format!("{}_regression_probe", top_rule.name),
                    "regression_probe_kernel",
                    &top_rule.program,
                    &UPDATE_RULE_INPUT_NAMES,
                    None,
                    baseline_val_acc,
                    baseline_val_acc - 0.15,
                    0.02,
                ) {
                    if c_rb.status == "PROMOTED" {
                        ledger.total_vcs_promotions = ledger.total_vcs_promotions.saturating_add(1);
                    } else if c_rb.status == "ROLLED_BACK" {
                        ledger.total_vcs_rollbacks = ledger.total_vcs_rollbacks.saturating_add(1);
                    }
                    vcs_commits.push(c_rb);
                }
                vcs_chain_verified = vcs.verify_vcs_chain_integrity().is_ok();
            }
            Err(e) => {
                ledger.push_recovery_incident(format!("EnginePatchVcs init error: {e}"));
            }
        }
    }

    // (b) 4-Domain Unfamiliar Cross-Domain Continual Learning (Graph -> Chaos -> Temporal -> Radial)
    let general_continual =
        run_general_continual_benchmark(ledger.seed, ledger.adaptive_ewc_lambda);

    // (b2) 6-Domain Unfamiliar Cross-Domain Continual Learning (incl. CA, DynamicalControl & ProtocolAnomaly)
    let six_domain_continual =
        run_six_domain_continual_benchmark(ledger.seed, ledger.adaptive_ewc_lambda);

    // (c) Strict Compute-Matched 8-Task Blind Unseen Generalization Suite
    let compute_matched_blind =
        run_compute_matched_blind_suite(ledger.seed, &algo_lib, &op_lib, &expr_archive)?;

    // (c2) Statistically Powered 24-Task Blind Unseen Suite (incl. 6-ODE regression & 4-env closed-loop control)
    let large_24task_blind =
        if cfg.enable_large_24task_blind_suite && !overrides.skip_btc_shootout_mine {
            Some(run_large_blind_unseen_suite(
                ledger.seed,
                &algo_lib,
                &op_lib,
                &expr_archive,
            )?)
        } else {
            None
        };

    // (d) Legacy Blind Transfer Report (preserved for compatibility)
    let blind_transfer = run_blind_transfer_benchmark(
        ledger.seed,
        cfg.blind_transfer_tasks.max(1),
        &algo_lib,
        &op_lib,
        &resource_opt,
    )?;

    // (e) 8-Engine Mainnet-Compatible Full 64-Round Bitcoin SHA-256d Architecture Shootout (incl. 16-lane)
    let btc_cfg = BtcArchEvolveConfig {
        difficulty_bits: if overrides.skip_btc_shootout_mine {
            8
        } else {
            diff.max(8)
        },
        num_blocks: if overrides.skip_btc_shootout_mine {
            1
        } else {
            clamp_num_blocks(cfg.blocks_per_audit)
        },
        bench_hashes: if overrides.skip_btc_shootout_mine {
            1_024
        } else {
            clamp_bench_hashes(cfg.btc_bench_hashes)
        },
        iters: if overrides.skip_btc_shootout_mine { 2 } else { 6 },
        seed: ledger.seed ^ 0xB7C2_0000,
        threads: thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 8),
    };
    let btc_shootout = evolve_btc_mining_architectures_with_models(
        &btc_cfg,
        Some(&btc_champion),
        Some(&neat_champion),
    );
    if btc_shootout.winner.hashrate_hps > ledger.best_btc_hashrate_hps {
        ledger.best_btc_hashrate_hps = btc_shootout.winner.hashrate_hps;
        ledger.best_btc_arch_name = btc_shootout.winner.config.name.clone();
    }

    // (f) Live Bitcoin Mainnet Mining Integration & Statistical Hypothesis Benchmark
    let mainnet_cfg = LiveMainnetMiningConfig {
        wallet_address: cfg.btc_wallet.clone(),
        rpc_url: cfg.btc_rpc_url.clone(),
        rpc_user: cfg.btc_rpc_user.clone(),
        rpc_pass: cfg.btc_rpc_pass.clone(),
        stratum_url: cfg.stratum_url.clone(),
        stratum_worker: cfg.stratum_user.clone(),
        stratum_password: cfg.stratum_pass.clone(),
        live_hashes_budget: if overrides.skip_btc_shootout_mine {
            MIN_LIVE_HASHES_BUDGET
        } else {
            cfg.live_mainnet_hashes
                .clamp(MIN_LIVE_HASHES_BUDGET, MAX_LIVE_HASHES_BUDGET)
        },
        stat_hashes_per_strategy: if overrides.skip_btc_shootout_mine {
            MIN_STAT_HASHES_PER_STRATEGY
        } else {
            cfg.mainnet_stat_hashes
                .clamp(MIN_STAT_HASHES_PER_STRATEGY, MAX_STAT_HASHES_PER_STRATEGY)
        },
        ai_eval_hashes: if overrides.skip_btc_shootout_mine {
            512
        } else {
            DEFAULT_AI_EVAL_HASHES
        },
        online: if overrides.skip_btc_shootout_mine {
            false
        } else {
            cfg.mainnet_online
        },
        seed: ledger.seed ^ 0xB7C3_0000,
        threads: thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 8),
        timeout_secs: 10,
    };
    let live_mainnet_report = run_live_mainnet_mining_benchmark(&mainnet_cfg)?;
    if live_mainnet_report.live_hashrate_hps > ledger.best_btc_hashrate_hps {
        ledger.best_btc_hashrate_hps = live_mainnet_report.live_hashrate_hps;
    }

    // (f2) Real BIP-141 Live Mempool Raw-Tx Block Assembly + End-to-End Protocol Loopback Verification
    let full_segwit_block = if cfg.enable_live_mempool_assembly
        && cfg.mainnet_online
        && live_mainnet_report.template.fetched_live
        && !overrides.skip_btc_shootout_mine
    {
        match fetch_live_mainnet_mempool_txs(8) {
            Ok(txs) if !txs.is_empty() => assemble_full_segwit_mainnet_block(
                live_mainnet_report.template.height,
                &live_mainnet_report.template.prev_hash_display,
                live_mainnet_report.template.bits,
                live_mainnet_report.template.curtime,
                &live_mainnet_report.template.wallet.script_pubkey,
                &txs,
                b"swarm-sort-v4.0",
            )
            .ok(),
            _ => None,
        }
    } else {
        None
    };
    let protocol_loopback = verify_stratum_and_rpc_end_to_end_loopback().ok();

    let final_rss = curriculum_mgr.resolver.sample_rss();
    ledger.peak_rss_kib = ledger
        .peak_rss_kib
        .max(curriculum_mgr.resolver.peak_rss_kib)
        .max(final_rss);
    let curriculum_state_json = curriculum_mgr.to_state_json(&curriculum);
    let loss_expr_pool_json = serialize_loss_expr_pool(&loss_expr_pool);
    let curriculum_summary_json = curriculum_mgr.to_summary_json();
    let curriculum_escalations = curriculum_mgr.resolver.total_escalations;
    let curriculum_max_era = curriculum_mgr.resolver.max_era();
    let map_elites_occupied = rule_elites.occupied_cells() + act_elites.occupied_cells();
    let map_elites_total_cells = rule_elites.total_cells() + act_elites.total_cells();

    // 9. Final Verified Checkpoint + Production Reports.
    persist_all_state_and_checkpoint(
        &cfg.state_dir,
        end_generation,
        &tracked_file_names,
        &ledger,
        &algo_lib,
        &op_lib,
        &expr_archive,
        &macro_lib,
        &module_registry,
        &resource_opt,
        &curriculum_state_json,
        &loss_expr_pool_json,
        &task_champions,
        &btc_champion,
        &neat_champion,
        &shinka_archive,
    )?;

    atomic_write_bytes(
        &cfg.state_dir.join("curriculum_escalation_report.json"),
        curriculum_summary_json.as_bytes(),
    )?;
    atomic_write_bytes(
        &cfg.state_dir.join("general_continual_report.json"),
        general_continual.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &cfg.state_dir.join("six_domain_continual_report.json"),
        six_domain_continual.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &cfg.state_dir.join("compute_matched_blind_report.json"),
        compute_matched_blind.to_json().as_bytes(),
    )?;
    if let Some(ref l24) = large_24task_blind {
        atomic_write_bytes(
            &cfg.state_dir.join("large_24task_blind_report.json"),
            l24.to_json().as_bytes(),
        )?;
    }
    atomic_write_bytes(
        &cfg.state_dir.join("blind_transfer_report.json"),
        blind_transfer.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &cfg.state_dir.join("btc_mining_shootout.json"),
        btc_shootout.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &cfg.state_dir.join("btc_live_mainnet_report.json"),
        live_mainnet_report.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &cfg.state_dir.join("btc_live_mainnet_report.md"),
        live_mainnet_report.to_markdown().as_bytes(),
    )?;
    if let Some(ref segwit_blk) = full_segwit_block {
        atomic_write_bytes(
            &cfg.state_dir.join("btc_full_segwit_block.json"),
            segwit_blk.to_json().as_bytes(),
        )?;
    }
    if let Some(ref lb) = protocol_loopback {
        atomic_write_bytes(
            &cfg.state_dir.join("btc_protocol_loopback_report.json"),
            lb.to_json().as_bytes(),
        )?;
    }

    let total_elapsed_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    let curriculum_task_ids: Vec<String> = curriculum.iter().map(|t| t.spec.id.clone()).collect();

    let md_report = build_production_markdown_report(
        &mainnet_verification,
        &recovery_report,
        resumed_from_generation,
        start_generation,
        end_generation,
        &curriculum,
        &ledger,
        &algo_lib,
        &op_lib,
        &expr_archive,
        &macro_lib,
        &best_loss_expr,
        map_elites_occupied,
        map_elites_total_cells,
        &module_registry,
        &newly_synthesized_modules,
        compiled_kernel_parity,
        &vcs_commits,
        vcs_chain_verified,
        curriculum_escalations,
        curriculum_max_era,
        &resource_opt,
        &general_continual,
        &six_domain_continual,
        &compute_matched_blind,
        large_24task_blind.as_ref(),
        &blind_transfer,
        &btc_shootout,
        &live_mainnet_report,
        full_segwit_block.as_ref(),
        protocol_loopback.as_ref(),
        total_elapsed_ms,
    );
    atomic_write_bytes(
        &cfg.state_dir.join("production_benchmark_report.md"),
        md_report.as_bytes(),
    )?;

    Ok(AutonomousV2Report {
        mainnet_verification,
        recovery_report,
        resumed_from_generation,
        start_generation,
        end_generation,
        state_dir: cfg.state_dir.clone(),
        curriculum_task_ids,
        ledger,
        algo_library: algo_lib,
        op_library: op_lib,
        expr_archive,
        macro_library: macro_lib,
        best_loss_expr,
        map_elites_occupied,
        map_elites_total_cells,
        module_registry,
        newly_synthesized_modules,
        compiled_kernel_parity,
        vcs_commits,
        vcs_chain_verified,
        curriculum_escalations,
        curriculum_max_era,
        resource_optimizer: resource_opt,
        task_champions,
        btc_champion,
        neat_champion,
        shinka_archive,
        general_continual,
        six_domain_continual,
        compute_matched_blind,
        large_24task_blind,
        blind_transfer,
        btc_shootout,
        live_mainnet_report,
        full_segwit_block,
        protocol_loopback,
        total_elapsed_ms,
    })
}

// -----------------------------------------------------------------------------
// Internal Helpers: Strict Validation, Persistence, Recovery & Reporting
// -----------------------------------------------------------------------------

fn build_tracked_file_names(num_tasks: usize) -> Vec<String> {
    let mut files = vec![
        "v2_ledger.json".to_string(),
        "algorithms_library.json".to_string(),
        "operators_library.json".to_string(),
        "expr_engine_archive.json".to_string(),
        "macro_primitives_library.json".to_string(),
        "synthesized_modules_registry.json".to_string(),
        "resource_optimizer.json".to_string(),
        "curriculum_state.json".to_string(),
        "loss_expr_pool.json".to_string(),
    ];
    for idx in 0..num_tasks {
        files.push(format!("task_{idx}_champion.json"));
    }
    files.push("btc_champion_model.json".to_string());
    files.push("neat_champion_genome.json".to_string());
    files.push("shinka_archive.json".to_string());
    files
}

#[allow(clippy::too_many_arguments)]
fn persist_all_state_and_checkpoint(
    state_dir: &Path,
    generation: usize,
    tracked_file_names: &[String],
    ledger: &V2Ledger,
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
    macro_lib: &MacroPrimitiveLibrary,
    module_registry: &SynthesizedModuleRegistry,
    resource_opt: &ResourceOptimizer,
    curriculum_state_json: &str,
    loss_expr_pool_json: &str,
    task_champions: &[NeuralModel],
    btc_champion: &NeuralModel,
    neat_champion: &NeatGenome,
    shinka_archive: &ShinkaArchive,
) -> Result<(), String> {
    atomic_write_bytes(&state_dir.join("v2_ledger.json"), ledger.to_json().as_bytes())?;
    atomic_write_bytes(
        &state_dir.join("algorithms_library.json"),
        algo_lib.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("operators_library.json"),
        op_lib.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("expr_engine_archive.json"),
        expr_archive.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("macro_primitives_library.json"),
        macro_lib.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("synthesized_modules_registry.json"),
        module_registry.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("resource_optimizer.json"),
        resource_opt.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("curriculum_state.json"),
        curriculum_state_json.as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("loss_expr_pool.json"),
        loss_expr_pool_json.as_bytes(),
    )?;
    for (idx, model) in task_champions.iter().enumerate() {
        atomic_write_bytes(
            &state_dir.join(format!("task_{idx}_champion.json")),
            model.to_json().as_bytes(),
        )?;
    }
    atomic_write_bytes(
        &state_dir.join("btc_champion_model.json"),
        btc_champion.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("neat_champion_genome.json"),
        neat_champion.to_json().as_bytes(),
    )?;
    atomic_write_bytes(
        &state_dir.join("shinka_archive.json"),
        shinka_archive.to_json().as_bytes(),
    )?;

    let tracked_refs: Vec<&str> = tracked_file_names.iter().map(String::as_str).collect();
    write_verified_checkpoint(state_dir, generation, &tracked_refs, MAX_RETAINED_CHECKPOINTS)?;
    Ok(())
}

fn flush_trajectory_csv(state_dir: &Path, rows: &mut Vec<String>) -> Result<(), String> {
    if rows.is_empty() {
        return Ok(());
    }
    let csv_path = state_dir.join("generation_trajectory.csv");
    let need_header = !csv_path.exists() || fs::metadata(&csv_path).map_or(true, |m| m.len() == 0);
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&csv_path)
        .map_err(|e| format!("failed to open '{}': {e}", csv_path.display()))?;
    if need_header {
        writeln!(
            f,
            "generation,active_task,best_mean_inner_val,algos_in_lib,ops_in_lib,promoted,gen_ms,total_params,pareto_step_scale"
        )
        .map_err(|e| format!("failed to write trajectory CSV header: {e}"))?;
    }
    for row in rows.drain(..) {
        writeln!(f, "{row}").map_err(|e| format!("failed to write trajectory CSV row: {e}"))?;
    }
    let _ = f.sync_all();
    Ok(())
}

fn load_or_init_ledger(
    state_dir: &Path,
    default_seed: u64,
    incidents: &mut Vec<String>,
) -> V2Ledger {
    let path = state_dir.join("v2_ledger.json");
    if !path.exists() {
        return V2Ledger::new(default_seed);
    }
    match fs::read_to_string(&path).and_then(|s| {
        V2Ledger::from_json(&s).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }) {
        Ok(l) => l,
        Err(e) => {
            incidents.push(format!("reinitialized corrupt v2_ledger.json: {e}"));
            V2Ledger::new(default_seed)
        }
    }
}

fn load_or_init_algo_lib(state_dir: &Path, ledger: &mut V2Ledger) -> AlgorithmLibrary {
    let path = state_dir.join("algorithms_library.json");
    if !path.exists() {
        return AlgorithmLibrary::new_seeded();
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| AlgorithmLibrary::from_json(&s))
    {
        Ok(lib) => lib,
        Err(e) => {
            ledger.push_recovery_incident(format!("rebuilt corrupt algorithms_library.json: {e}"));
            AlgorithmLibrary::new_seeded()
        }
    }
}

fn load_or_init_op_lib(state_dir: &Path, ledger: &mut V2Ledger) -> OperatorLibrary {
    let path = state_dir.join("operators_library.json");
    if !path.exists() {
        return OperatorLibrary::new_seeded();
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| OperatorLibrary::from_json(&s))
    {
        Ok(lib) => lib,
        Err(e) => {
            ledger.push_recovery_incident(format!("rebuilt corrupt operators_library.json: {e}"));
            OperatorLibrary::new_seeded()
        }
    }
}

fn load_or_init_resource_opt(
    state_dir: &Path,
    budget_ms: f64,
    ledger: &mut V2Ledger,
) -> ResourceOptimizer {
    let path = state_dir.join("resource_optimizer.json");
    if !path.exists() {
        return ResourceOptimizer::new(budget_ms, 2_048);
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| ResourceOptimizer::from_json(&s))
    {
        Ok(opt) => opt,
        Err(e) => {
            ledger.push_recovery_incident(format!("rebuilt corrupt resource_optimizer.json: {e}"));
            ResourceOptimizer::new(budget_ms, 2_048)
        }
    }
}

fn load_validated_neural_model(
    path: &Path,
    expected_in: usize,
    expected_classes: usize,
    val_samples: &[Sample],
    ledger: &mut V2Ledger,
) -> Option<NeuralModel> {
    if !path.exists() {
        return None;
    }
    let parsed = fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|raw| NeuralModel::from_json(&raw));
    match parsed {
        Ok(model) => {
            if model.input_dim == expected_in
                && model.num_classes == expected_classes
                && model.flatten_params().iter().all(|v| v.is_finite())
                && evaluate_model_unseen(&model, val_samples).is_ok()
            {
                Some(model)
            } else {
                ledger.push_recovery_incident(format!(
                    "rebuilt model '{}' due to shape/finiteness mismatch (got {}->{}, expected {}->{})",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                    model.input_dim,
                    model.num_classes,
                    expected_in,
                    expected_classes
                ));
                None
            }
        }
        Err(e) => {
            ledger.push_recovery_incident(format!(
                "rebuilt corrupt model '{}': {e}",
                path.file_name().and_then(|s| s.to_str()).unwrap_or("model")
            ));
            None
        }
    }
}

fn load_or_init_neat_champion(
    path: &Path,
    btc_train: &[Sample],
    btc_val: &[Sample],
    seed: u64,
    ledger: &mut V2Ledger,
) -> NeatGenome {
    if path.exists() {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(g) = NeatGenome::from_json(&raw) {
                if verify_neat_candidate_v2(&g, btc_val).is_ok() {
                    return g;
                }
            }
        }
        ledger.push_recovery_incident("rebuilt corrupt neat_champion_genome.json".to_string());
    }
    NeatEngine::new(NeatConfig {
        pop_size: 20,
        generations: 3,
        compat_threshold: 1.8,
        target_species: 4,
        seed: seed ^ 0x4EA7_0001,
        ..NeatConfig::default()
    })
    .evolve_from_seed(BTC_POW_FEATURE_DIM, None, btc_train, btc_val)
    .champion
}

fn load_or_init_shinka_archive(
    path: &Path,
    btc_champion: &NeuralModel,
    neat_champion: &NeatGenome,
    r4_template: &crate::btc_pow::BlockHeader,
    seed: u64,
    fixed_shinka_hps: Option<f64>,
    pool: &ProviderPool,
    ledger: &mut V2Ledger,
) -> ShinkaArchive {
    if path.exists() {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(arch) = ShinkaArchive::from_json(&raw) {
                if arch.champion().is_some() {
                    return arch;
                }
            }
        }
        ledger.push_recovery_incident("rebuilt corrupt shinka_archive.json".to_string());
    }
    ShinkaEngine::new(ShinkaConfig {
        num_islands: 2,
        iterations: 2,
        migration_interval: 2,
        novelty_threshold: 0.14,
        eval_r4_batches: 4,
        eval_full64_diff_bits: 6,
        seed: seed ^ 0x5414_0001,
    })
    .with_fixed_full64_hps(fixed_shinka_hps)
    .evolve_continuing(None, btc_champion, neat_champion, r4_template, pool)
    .archive
}

fn build_initial_task_champion(idx: usize, task: &ProceduralProblem, seed: u64) -> NeuralModel {
    let mut rng = Rng::new(seed ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0x7A5C_0001);
    let init_family = task.profile.suggest_initial_family();
    let mut model = NeuralModel::new_seed_for_family(
        idx,
        init_family,
        task.spec.input_dim,
        10,
        task.spec.num_classes,
        task.train_val_dataset.class_names.clone(),
        task.train_val_dataset.norm_mean.clone(),
        task.train_val_dataset.norm_std.clone(),
        Activation::Silu,
        HyperParams::default(),
        &mut rng,
    );
    let base_algo = LearningAlgorithmProgram::baseline_adam();
    train_model_with_algorithm(
        &mut model,
        &task.train_val_dataset.train,
        18,
        &base_algo,
        None,
        seed ^ ((idx as u64) + 17),
    );
    model
}

fn build_lean_btc_seed(seed: u64) -> NeuralModel {
    let mut rng = Rng::new(seed ^ 0x6A09_E667_2000);
    let l0 = Layer::new(BTC_POW_FEATURE_DIM, 6, Activation::Tanh, false, &mut rng);
    let l1 = Layer::new(6, 6, Activation::Gelu, false, &mut rng);
    let head = Layer::new(6, 2, Activation::Linear, false, &mut rng);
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
            l2: 6e-3,
            grad_clip: 5.0,
            ..HyperParams::default()
        },
        adam_step: 0,
        lineage: vec!["seed(btc-v2-lean,36->6(tanh)->6(gelu)->2)".to_string()],
    }
}

fn zero_constant_train_columns(model: &mut NeuralModel, train_samples: &[Sample]) {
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
    }
}

fn select_active_task_index(
    generation: usize,
    task_best_inner_val: &[(String, f64, f64)],
    num_tasks: usize,
) -> usize {
    if num_tasks <= 1 {
        return 0;
    }
    if generation % 2 == 0 {
        // Round-robin fairness guarantee so every curriculum task evolves continuously.
        (generation / 2) % num_tasks
    } else {
        // Gap-focused selection: allocate extra generations to the task with the largest inner_val gap.
        task_best_inner_val
            .iter()
            .enumerate()
            .take(num_tasks)
            .max_by(|(_, a), (_, b)| {
                let gap_a = (1.0 - a.1).max(0.0);
                let gap_b = (1.0 - b.1).max(0.0);
                gap_a
                    .partial_cmp(&gap_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
            })
            .map_or(generation % num_tasks, |(idx, _)| idx)
    }
}

fn verify_neural_candidate_v2(
    cand: &NeuralModel,
    val_samples: &[Sample],
    expected_in: usize,
    expected_classes: usize,
) -> Result<(f64, f64), String> {
    if cand.input_dim != expected_in || cand.num_classes != expected_classes {
        return Err("Tier-0 shape mismatch".to_string());
    }
    if cand.param_count() > MAX_MODEL_PARAMS_GUARD || cand.layers.len() > MAX_MODEL_LAYERS_GUARD {
        return Err(format!(
            "Tier-0 complexity guard exceeded (params={}, layers={})",
            cand.param_count(),
            cand.layers.len()
        ));
    }
    if !cand.flatten_params().iter().all(|w| w.is_finite()) {
        return Err("Tier-0 finiteness violation: non-finite weights".to_string());
    }
    if !cand.norm_mean.iter().all(|v| v.is_finite())
        || !cand.norm_std.iter().all(|v| v.is_finite() && *v > 0.0)
    {
        return Err("Tier-0 finiteness violation: invalid norm stats".to_string());
    }
    if !cand.hparams.lr.is_finite()
        || !cand.hparams.l2.is_finite()
        || !cand.hparams.grad_clip.is_finite()
        || cand.hparams.grad_clip <= 0.0
    {
        return Err("Tier-0 finiteness violation: invalid hparams".to_string());
    }

    let (acc, loss) = evaluate_model_unseen(cand, val_samples)?;
    let json = cand.to_json();
    let reloaded = NeuralModel::from_json(&json)
        .map_err(|e| format!("Tier-0 JSON round-trip failed: {e}"))?;
    if let Some(first) = val_samples.first() {
        let p1 = cand.predict_raw(&first.features)?;
        let p2 = reloaded.predict_raw(&first.features)?;
        if p1.class_index != p2.class_index || (p1.confidence - p2.confidence).abs() > 1e-4 {
            return Err("Tier-0 serialization parity drift".to_string());
        }
    }
    Ok((acc, loss))
}

fn verify_neat_candidate_v2(
    cand: &NeatGenome,
    val_samples: &[Sample],
) -> Result<(f64, f64), String> {
    if !cand.nodes.iter().all(|n| n.bias.is_finite())
        || !cand.connections.iter().all(|c| c.weight.is_finite())
    {
        return Err("Tier-0 NEAT non-finite params".to_string());
    }
    for s in val_samples {
        let out = cand.evaluate(&s.features);
        if out.is_empty() || !out.iter().all(|v| v.is_finite()) {
            return Err("Tier-0 NEAT non-finite output".to_string());
        }
    }
    let json = cand.to_json();
    let reloaded = NeatGenome::from_json(&json)
        .map_err(|e| format!("Tier-0 NEAT round-trip failed: {e}"))?;
    if let Some(first) = val_samples.first() {
        let p1 = cand.predict_hit_prob(&first.features);
        let p2 = reloaded.predict_hit_prob(&first.features);
        if (p1 - p2).abs() > 1e-4 {
            return Err("Tier-0 NEAT parity drift".to_string());
        }
    }
    let (_, acc, loss) = evaluate_genome_binary(cand, val_samples);
    if !acc.is_finite() || !loss.is_finite() {
        return Err("Tier-0 NEAT non-finite score".to_string());
    }
    Ok((acc, loss))
}

fn is_strict_ratchet_improvement(
    cand_acc: f64,
    cand_loss: f64,
    best_acc: f64,
    best_loss: f64,
) -> bool {
    cand_acc > best_acc + 1e-6
        || ((cand_acc - best_acc).abs() <= 1e-6 && cand_loss < best_loss - 1e-4)
}

fn compute_mean_inner_val_acc(task_scores: &[(String, f64, f64)]) -> f64 {
    if task_scores.is_empty() {
        return 0.0;
    }
    let sum: f64 = task_scores.iter().map(|t| t.1).sum();
    (sum / task_scores.len() as f64).clamp(0.0, 1.0)
}

fn push_capped<T>(vec: &mut Vec<T>, item: T, cap: usize) {
    if cap == 0 {
        return;
    }
    if vec.len() >= cap {
        let overflow = vec.len() - cap + 1;
        vec.drain(0..overflow);
    }
    vec.push(item);
}

fn sanitize_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

fn extract_finite_f64(json: &str, key: &str) -> Result<f64, String> {
    let val = extract_json_number_for_key(json, key)
        .ok_or_else(|| format!("missing numeric field '{key}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite numeric field '{key}'"));
    }
    Ok(val)
}

fn find_depth1_json_value_start(json: &str, key: &str) -> Option<usize> {
    let bytes = json.as_bytes();
    let needle = format!("\"{key}\"");
    let needle_bytes = needle.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                if depth == 1 && &bytes[start..i] == needle_bytes {
                    let mut j = i;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        j += 1;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        return Some(j);
                    }
                }
                continue;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_u64_at_value_start(json: &str, val_start: usize, key: &str) -> Result<u64, String> {
    let val = &json[val_start..];
    let end = val.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return Err(format!("invalid u64 for '{key}'"));
    }
    let trailing = val[end..].trim_start_matches(|c: char| c.is_ascii_whitespace());
    if let Some(next_ch) = trailing.chars().next() {
        if !matches!(next_ch, ',' | '}' | ']') {
            return Err(format!("non-integer token for '{key}'"));
        }
    }
    val[..end]
        .parse::<u64>()
        .map_err(|_| format!("u64 overflow for '{key}'"))
}

fn extract_json_u64_exact(json: &str, key: &str) -> Result<u64, String> {
    let Some(val_start) = find_depth1_json_value_start(json, key) else {
        return Err(format!("missing u64 field '{key}'"));
    };
    parse_u64_at_value_start(json, val_start, key)
}

fn extract_json_usize_bounded(json: &str, key: &str, max_val: usize) -> Result<usize, String> {
    let raw = extract_json_u64_exact(json, key)?;
    let parsed = usize::try_from(raw).map_err(|_| format!("usize overflow for '{key}'"))?;
    if parsed > max_val {
        return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
    }
    Ok(parsed)
}

fn extract_json_usize_optional_bounded(
    json: &str,
    key: &str,
    max_val: usize,
) -> Result<usize, String> {
    let Some(val_start) = find_depth1_json_value_start(json, key) else {
        return Ok(0);
    };
    let raw = parse_u64_at_value_start(json, val_start, key)?;
    let parsed = usize::try_from(raw).map_err(|_| format!("usize overflow for '{key}'"))?;
    if parsed > max_val {
        return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
    }
    Ok(parsed)
}

fn extract_json_u64_optional(json: &str, key: &str) -> Result<u64, String> {
    let Some(val_start) = find_depth1_json_value_start(json, key) else {
        return Ok(0);
    };
    parse_u64_at_value_start(json, val_start, key)
}

fn serialize_loss_expr_pool(pool: &[EvolvedLossExpr]) -> String {
    let items: Vec<String> = pool.iter().map(EvolvedLossExpr::to_json).collect();
    format!("[\n  {}\n]\n", items.join(",\n  "))
}

fn deserialize_loss_expr_pool(raw: &str) -> Result<Vec<EvolvedLossExpr>, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Err("loss_expr_pool.json must be a JSON array".to_string());
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let mut objs: Vec<&str> = Vec::new();
    let mut expect_comma = false;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if expect_comma {
            if bytes[i] != b',' {
                return Err("expected ',' between loss_expr_pool elements".to_string());
            }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("trailing comma in loss_expr_pool.json".to_string());
            }
        }
        if bytes[i] != b'{' {
            return Err("expected '{' object inside loss_expr_pool.json".to_string());
        }
        let start = i;
        let mut depth = 0i32;
        let mut in_str = false;
        let mut closed = false;
        while i < bytes.len() {
            if in_str {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if bytes[i] == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            match bytes[i] {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        i += 1;
                        objs.push(&inner[start..i]);
                        closed = true;
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if !closed {
            return Err("unterminated object in loss_expr_pool.json".to_string());
        }
        if objs.len() > 32 {
            return Err("loss_expr_pool.json exceeds safety cap of 32 entries".to_string());
        }
        expect_comma = true;
    }
    if objs.is_empty() {
        return Err("loss_expr_pool.json is empty".to_string());
    }
    let mut pool = Vec::with_capacity(objs.len());
    for obj in objs {
        pool.push(EvolvedLossExpr::from_json(obj)?);
    }
    pool.sort_by(|a, b| {
        b.deployment_confidence()
            .partial_cmp(&a.deployment_confidence())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(pool)
}

fn load_or_init_loss_expr_pool(
    state_dir: &Path,
    ledger: &mut V2Ledger,
) -> (Vec<EvolvedLossExpr>, u64) {
    let default_pool = || {
        (
            vec![
                EvolvedLossExpr::seed_cross_entropy(),
                EvolvedLossExpr::seed_focal_like(),
            ],
            2u64,
        )
    };
    let path = state_dir.join("loss_expr_pool.json");
    if !path.exists() {
        return default_pool();
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| deserialize_loss_expr_pool(&s))
    {
        Ok(pool) => {
            let next_id = pool
                .iter()
                .map(|e| e.id)
                .max()
                .unwrap_or(1)
                .saturating_add(1);
            (pool, next_id)
        }
        Err(e) => {
            ledger.push_recovery_incident(format!("rebuilt corrupt loss_expr_pool.json: {e}"));
            default_pool()
        }
    }
}

fn load_or_init_expr_archive(state_dir: &Path, ledger: &mut V2Ledger) -> ExprEngineArchive {
    let path = state_dir.join("expr_engine_archive.json");
    if !path.exists() {
        return ExprEngineArchive::new_seeded();
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| ExprEngineArchive::from_json(&s))
    {
        Ok(arch) => arch,
        Err(e) => {
            ledger.push_recovery_incident(format!(
                "rebuilt corrupt expr_engine_archive.json: {e}"
            ));
            ExprEngineArchive::new_seeded()
        }
    }
}

fn load_or_init_macro_lib(state_dir: &Path, ledger: &mut V2Ledger) -> MacroPrimitiveLibrary {
    let path = state_dir.join("macro_primitives_library.json");
    if !path.exists() {
        return MacroPrimitiveLibrary::new();
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| MacroPrimitiveLibrary::from_json(&s))
    {
        Ok(lib) => lib,
        Err(e) => {
            ledger.push_recovery_incident(format!(
                "rebuilt corrupt macro_primitives_library.json: {e}"
            ));
            MacroPrimitiveLibrary::new()
        }
    }
}

fn load_or_init_module_registry(
    state_dir: &Path,
    ledger: &mut V2Ledger,
) -> SynthesizedModuleRegistry {
    let path = state_dir.join("synthesized_modules_registry.json");
    if !path.exists() {
        return SynthesizedModuleRegistry::new();
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| SynthesizedModuleRegistry::from_json(&s))
    {
        Ok(reg) => reg,
        Err(e) => {
            ledger.push_recovery_incident(format!(
                "rebuilt corrupt synthesized_modules_registry.json: {e}"
            ));
            SynthesizedModuleRegistry::new()
        }
    }
}

fn standard_tanh_activation_expr() -> EvolvedActivationExpr {
    EvolvedActivationExpr {
        id: usize::MAX,
        name: "baseline_tanh_expr".to_string(),
        generation: 0,
        parent_id: None,
        program: ExprProgram::new(1, vec![ExprOp::Input(0), ExprOp::Tanh(0)])
            .expect("valid standard tanh ExprProgram"),
        trials: 0,
        wins: 0,
        cumulative_val_gain: 0.0,
    }
}

fn empirical_operator_quality(op: &EvolutionaryOperatorProgram) -> f64 {
    if op.trials == 0 {
        return 0.0;
    }
    let n = op.trials as f64;
    let win_rate = op.verified_wins as f64 / n;
    let mean_gain = (op.cumulative_val_gain / n).clamp(-1.0, 1.0);
    0.55 * win_rate + 0.45 * (mean_gain * 5.0).clamp(-1.0, 1.5)
}

/// Benchmarks a candidate [`EngineSelectionExpr`] strictly against standard UCB1-Pareto on
/// past `inner_val` operator outcomes (`op_lib.operators`, ZERO unseen leakage).
fn evaluate_selection_policy_vs_ucb1(
    sel: &EngineSelectionExpr,
    op_lib: &OperatorLibrary,
    generation: usize,
    budget_ms: f64,
) -> (bool, f64) {
    struct OpSnap {
        trials: usize,
        wins: usize,
        cum_gain: f64,
        cost_ratio: f64,
        recency: f64,
        ucb1_score: f64,
        emp_quality: f64,
    }

    let tried_count = op_lib.operators.iter().filter(|o| o.trials > 0).count();
    let mut snaps: Vec<OpSnap> = Vec::new();
    let total_trials: usize;

    if tried_count >= 3 {
        total_trials = op_lib.total_trials().max(1);
        for op in &op_lib.operators {
            let cost_ratio = (op.avg_cost_ms / budget_ms.max(1.0)).clamp(0.0, 4.0);
            let recency = if generation == 0 {
                1.0
            } else {
                (op.generation_created as f64 / generation as f64).clamp(0.0, 1.0)
            };
            snaps.push(OpSnap {
                trials: op.trials,
                wins: op.verified_wins,
                cum_gain: op.cumulative_val_gain,
                cost_ratio,
                recency,
                ucb1_score: op.ucb1_pareto_score(total_trials, budget_ms),
                emp_quality: empirical_operator_quality(op),
            });
        }
    } else {
        // Deterministic Gen-1 bootstrap telemetry snapshot (pure synthetic inner-val history).
        let bootstrap: [(usize, usize, f64, f64, f64); 6] = [
            (8, 5, 0.34, 0.45, 0.85),
            (6, 3, 0.19, 0.65, 0.70),
            (10, 2, 0.04, 1.20, 0.25),
            (4, 3, 0.22, 0.55, 0.95),
            (7, 1, -0.06, 1.40, 0.20),
            (5, 2, 0.11, 0.80, 0.60),
        ];
        total_trials = bootstrap.iter().map(|b| b.0).sum();
        let ln_tot = (total_trials as f64).ln().max(0.0);
        for &(tr, w, cg, cr, rec) in &bootstrap {
            let n = tr as f64;
            let wr = w as f64 / n;
            let mg = (cg / n).clamp(-1.0, 1.0);
            let ucb = 0.50 * wr
                + 0.50 * (mg * 5.0).clamp(-1.0, 1.5)
                + 1.15 * (ln_tot / n).sqrt()
                - 0.08 * cr;
            let eq = 0.55 * wr + 0.45 * (mg * 5.0).clamp(-1.0, 1.5);
            snaps.push(OpSnap {
                trials: tr,
                wins: w,
                cum_gain: cg,
                cost_ratio: cr,
                recency: rec,
                ucb1_score: ucb,
                emp_quality: eq,
            });
        }
    }

    let top_k = 3usize.min(snaps.len());
    if top_k == 0 {
        return (false, 0.0);
    }

    let mut sel_scores: Vec<(usize, f64)> = Vec::with_capacity(snaps.len());
    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    for (idx, s) in snaps.iter().enumerate() {
        let sc = sel.score_candidate(
            s.trials,
            s.wins,
            s.cum_gain,
            total_trials,
            s.cost_ratio,
            s.recency,
        );
        if !sc.is_finite() {
            return (false, -0.10);
        }
        if sc < min_s {
            min_s = sc;
        }
        if sc > max_s {
            max_s = sc;
        }
        sel_scores.push((idx, sc));
    }

    // Reject degenerate constant selection policies.
    if (max_s - min_s).abs() < 1e-6 {
        return (false, -0.05);
    }

    let mut ucb_scores: Vec<(usize, f64)> = snaps
        .iter()
        .enumerate()
        .map(|(idx, s)| (idx, s.ucb1_score))
        .collect();

    sel_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ucb_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let sel_avg_q = sel_scores
        .iter()
        .take(top_k)
        .map(|&(idx, _)| snaps[idx].emp_quality)
        .sum::<f64>()
        / (top_k as f64);
    let ucb_avg_q = ucb_scores
        .iter()
        .take(top_k)
        .map(|&(idx, _)| snaps[idx].emp_quality)
        .sum::<f64>()
        / (top_k as f64);

    let sel_avg_cost = sel_scores
        .iter()
        .take(top_k)
        .map(|&(idx, _)| snaps[idx].cost_ratio)
        .sum::<f64>()
        / (top_k as f64);
    let ucb_avg_cost = ucb_scores
        .iter()
        .take(top_k)
        .map(|&(idx, _)| snaps[idx].cost_ratio)
        .sum::<f64>()
        / (top_k as f64);

    let q_delta = (sel_avg_q - ucb_avg_q).clamp(-1.0, 1.0);
    let cost_tiebreak = ((ucb_avg_cost - sel_avg_cost) * 0.02).clamp(-0.02, 0.02);
    let velocity_gain = if q_delta.abs() <= 1e-6 {
        cost_tiebreak
    } else {
        q_delta
    };
    let won = q_delta > 1e-6 || (q_delta.abs() <= 1e-6 && sel_avg_cost < ucb_avg_cost - 1e-4);
    (won, velocity_gain)
}

/// Live Experiment Arena operator selector: uses the evolved [`EngineSelectionExpr`] when it has
/// verified positive trials alongside UCB1 exploration, genuinely closing the engine-level recursive loop.
fn select_arena_operators_live(
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
    k: usize,
    generation: usize,
    budget_ms: f64,
    rng: &mut Rng,
) -> Vec<EvolutionaryOperatorProgram> {
    if op_lib.operators.is_empty() || k == 0 {
        return Vec::new();
    }
    let best_pol = expr_archive.best_selection_policy();
    let use_evolved = best_pol.trials > 0 && best_pol.deployment_confidence() > 0.0;
    if !use_evolved {
        return op_lib.select_candidates_ucb1(k, budget_ms, rng);
    }

    let tot = op_lib.total_trials();
    let mut raw_evolved: Vec<f64> = Vec::with_capacity(op_lib.operators.len());
    let mut min_e = f64::INFINITY;
    let mut max_e = f64::NEG_INFINITY;
    for op in &op_lib.operators {
        let cost_ratio = (op.avg_cost_ms / budget_ms.max(1.0)).clamp(0.0, 4.0);
        let recency = if generation == 0 {
            1.0
        } else {
            (op.generation_created as f64 / generation as f64).clamp(0.0, 1.0)
        };
        let sc = best_pol.score_candidate(
            op.trials,
            op.verified_wins,
            op.cumulative_val_gain,
            tot,
            cost_ratio,
            recency,
        );
        let finite_sc = if sc.is_finite() { sc } else { 0.0 };
        if finite_sc < min_e {
            min_e = finite_sc;
        }
        if finite_sc > max_e {
            max_e = finite_sc;
        }
        raw_evolved.push(finite_sc);
    }

    let span = max_e - min_e;
    if !span.is_finite() || span < 1e-9 {
        return op_lib.select_candidates_ucb1(k, budget_ms, rng);
    }

    let mut scored: Vec<(usize, f64)> = op_lib
        .operators
        .iter()
        .enumerate()
        .map(|(i, op)| {
            let norm_evolved = ((raw_evolved[i] - min_e) / span) * 2.5;
            let ucb = op.ucb1_pareto_score(tot, budget_ms);
            let combined = 0.65 * norm_evolved + 0.35 * ucb + rng.uniform(0.0, 1e-4);
            (i, combined)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(k.min(op_lib.operators.len()))
        .map(|(i, _)| op_lib.operators[i].clone())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_production_markdown_report(
    mainnet: &MainnetVectorReport,
    recovery: &RecoveryReport,
    resumed_from: usize,
    start_gen: usize,
    end_gen: usize,
    curriculum: &[ProceduralProblem],
    ledger: &V2Ledger,
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
    macro_lib: &MacroPrimitiveLibrary,
    best_loss_expr: &EvolvedLossExpr,
    map_elites_occupied: usize,
    map_elites_total_cells: usize,
    module_registry: &SynthesizedModuleRegistry,
    newly_synthesized_modules: &[SynthesizedModuleRecord],
    compiled_kernel_parity: Option<(f64, f64, f64)>,
    vcs_commits: &[EngineVcsCommit],
    vcs_chain_verified: bool,
    curriculum_escalations: usize,
    curriculum_max_era: usize,
    resource_opt: &ResourceOptimizer,
    general_continual: &GeneralContinualReport,
    six_domain_continual: &SixDomainContinualReport,
    compute_matched_blind: &ComputeMatchedBlindReport,
    large_24task_blind: Option<&LargeBlindUnseenReport>,
    blind: &BlindTransferReport,
    btc: &BtcMiningShootoutReport,
    live_mainnet: &LiveMainnetMiningReport,
    full_segwit_block: Option<&AssembledFullBlock>,
    protocol_loopback: Option<&ProtocolLoopbackReport>,
    total_elapsed_ms: f64,
) -> String {
    let mut md = String::with_capacity(24_576);
    md.push_str("# Swarm Sort v4.0.0 — Hierarchical Primitive Discovery, Sustained Evolution & Live Mainnet Pool Report\n\n");
    md.push_str(&format!(
        "- **Generations Executed**: `{start_gen}..={end_gen}` (resumed from Gen `{resumed_from}`)\n"
    ));
    md.push_str(&format!("- **Master Seed**: `{}`\n", ledger.seed));
    md.push_str(&format!(
        "- **Total Runtime**: `{:.2} s` (`{:.1} ms`)\n",
        total_elapsed_ms / 1000.0,
        total_elapsed_ms
    ));
    md.push_str(&format!(
        "- **Bitcoin Mainnet 4-Block Verification (`#0, #170, #210k, #840k`)**: `{}` (`{}/{}`)\n",
        if mainnet.all_verified { "PASS" } else { "FAIL" },
        mainnet.verified_count,
        mainnet.total_count
    ));
    md.push_str(&format!(
        "- **Startup Chaos Recovery**: `{}` — {}\n",
        if recovery.recovered { "RECOVERED" } else { "CLEAN" },
        recovery.summary
    ));
    md.push_str(&format!(
        "- **Curriculum Tasks (Zero-Hardcoding, Escalations=`{}`, MaxEra=`{}`)**: `{}` ({})\n",
        curriculum_escalations,
        curriculum_max_era,
        curriculum.len(),
        curriculum
            .iter()
            .map(|t| format!("{}[{}D->{}C]", t.spec.id, t.spec.input_dim, t.spec.num_classes))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- **Resource & OS Telemetry**: estimated FLOPs=`{:.3e}`, peak_params=`{}`, step_scale=`{:.3}`, arena_width=`{}`, peak_RSS=`{} KiB` (`{:.2} MiB`), MAP-Elites=`{}/{}`\n\n",
        resource_opt.total_flops_estimated as f64,
        resource_opt.peak_params_observed,
        resource_opt.current_train_steps_scale,
        resource_opt.current_arena_width,
        ledger.peak_rss_kib,
        ledger.peak_rss_kib as f64 / 1024.0,
        map_elites_occupied,
        map_elites_total_cells,
    ));

    // Section 1: Cross-Generation Progression
    md.push_str("## 1. Cross-Generation Progression (Strict Zero-Leakage Read-Only Unseen Holdouts)\n\n");
    md.push_str("| Gen | InnerVal | UnseenAcc | UnseenLoss | BTC_R4_Unseen | NEAT_Unseen | Shinka | AvForg | AlgosDisc | OpsCreated | Promos |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for c in &ledger.checkpoint_history {
        md.push_str(&format!(
            "| {} | {:.1}% | {:.1}% | {:.4} | {:.1}% | {:.1}% | {:.2}x | {:.1}% | {} | {} | {} |\n",
            c.generation,
            c.mean_inner_val_acc * 100.0,
            c.mean_unseen_acc * 100.0,
            c.mean_unseen_loss,
            c.btc_r4_unseen_acc * 100.0,
            c.btc_neat_unseen_acc * 100.0,
            c.shinka_unseen_enrich,
            c.avalanche_forgetting * 100.0,
            c.algos_discovered,
            c.ops_created,
            c.total_promotions
        ));
    }
    md.push('\n');

    // Section 2: Open-Ended Symbolic Expression-VM, Hierarchical Macro Primitives & Evolved Loss
    let best_rule = expr_archive.best_update_rule();
    let best_act = expr_archive.best_activation();
    let best_pol = expr_archive.best_selection_policy();
    md.push_str("## 2. Engine-Level Open-Ended `ExprProgram`, Hierarchical Macro-Primitives & Evolved Loss\n\n");
    md.push_str(&format!(
        "- **Archive Counts**: `{}` optimizer equations (`+{}` invented), `{}` differentiable activations (`+{}` invented), `{}` engine selection policies (`+{}` evolved, dead-register sanitized)\n",
        expr_archive.update_rules.len(),
        expr_archive.total_rules_invented,
        expr_archive.activations.len(),
        expr_archive.total_acts_invented,
        expr_archive.selection_policies.len(),
        expr_archive.total_policies_invented,
    ));
    md.push_str(&format!(
        "- **Hierarchical Macro-Primitive Library**: active=`{}`, discovered=`{}`, higher-order composed=`{}`, max_depth=`{}`\n",
        macro_lib.macros.len(),
        macro_lib.total_discovered,
        macro_lib.total_composed,
        macro_lib.max_depth()
    ));
    md.push_str(&format!(
        "- **Best Invented Optimizer Equation (`{}`)**: `delta_w = {}` (trials=`{}`, wins_vs_adam=`{}`, conf=`{:.4}`)\n",
        best_rule.name,
        best_rule.formula(),
        best_rule.trials,
        best_rule.wins_vs_adam,
        best_rule.deployment_confidence()
    ));
    md.push_str(&format!(
        "- **Best Invented Differentiable Activation (`{}`)**: `f(x) = {}` (trials=`{}`, wins_vs_tanh=`{}`, conf=`{:.4}`)\n",
        best_act.name,
        best_act.formula(),
        best_act.trials,
        best_act.wins,
        best_act.deployment_confidence()
    ));
    md.push_str(&format!(
        "- **Best Evolved Engine Selection Policy (`{}`)**: `priority = {}` (trials=`{}`, wins_vs_ucb1=`{}`, conf=`{:.4}`)\n",
        best_pol.name,
        best_pol.formula(),
        best_pol.trials,
        best_pol.wins,
        best_pol.deployment_confidence()
    ));
    md.push_str(&format!(
        "- **Best Evolved Loss Gradient (`{}`)**: `dL/dz = {}` (discovered=`{}`, trials=`{}`, wins_vs_ce=`{}`)\n\n",
        best_loss_expr.name,
        best_loss_expr.formula(),
        ledger.total_loss_exprs_discovered,
        best_loss_expr.trials,
        best_loss_expr.wins
    ));

    // Section 3: Sandboxed `rustc` Self-Modification, Live CompiledKernelRunner & EnginePatchVcs
    md.push_str("## 3. Sandboxed `rustc` Compilation, Live Native Kernel Execution & Version-Controlled Rollback\n\n");
    md.push_str(&format!(
        "- **Registry Totals**: attempted=`{}`, promoted=`{}`, rolled_back=`{}`, security_rejections=`{}`\n",
        module_registry.total_attempted,
        module_registry.total_promoted,
        module_registry.total_rolled_back,
        module_registry.total_security_rejections
    ));
    if let Some((max_diff, native_ms, vm_ms)) = compiled_kernel_parity {
        md.push_str(&format!(
            "- **Live `CompiledKernelRunner` (256-row binary batch)**: `max_abs_diff={:.2e}`, `native_ms={:.3}ms`, `vm_ms={:.3}ms`\n",
            max_diff, native_ms, vm_ms
        ));
    }
    if !vcs_commits.is_empty() {
        md.push_str(&format!(
            "- **Version-Controlled `EnginePatchVcs`**: promotions=`{}`, rollbacks=`{}`, SHA-256 chain integrity=`{}`\n",
            ledger.total_vcs_promotions,
            ledger.total_vcs_rollbacks,
            if vcs_chain_verified { "VERIFIED" } else { "UNVERIFIED" }
        ));
        for c in vcs_commits {
            md.push_str(&format!(
                "  - Commit `#{}` (`{}` / `{}`): **{}** (base={:.4}, cand={:.4}, gates=[sec:{}, comp:{}, par:{}, reg:{}], sha256=`{}..`)\n",
                c.commit_id,
                c.patch_kind,
                c.patch_name,
                c.status,
                c.baseline_score,
                c.candidate_score,
                c.security_gate_ok,
                c.compile_gate_ok,
                c.parity_gate_ok,
                c.regression_gate_ok,
                &c.commit_sha256[..c.commit_sha256.len().min(12)]
            ));
        }
    }
    md.push('\n');
    let mods_to_show = if !newly_synthesized_modules.is_empty() {
        newly_synthesized_modules
    } else {
        module_registry.records.as_slice()
    };
    if mods_to_show.is_empty() {
        md.push_str("_Sandboxed `rustc` compilation was disabled (`--no-self-modify`) for this run._\n\n");
    } else {
        md.push_str("| ID | Kind | Name | SecAudit | Compiled | BitExact | `max_abs_diff` | Compiled (`ns`) | VM (`ns`) | Speedup | Status | SHA-256 |\n");
        md.push_str("|---:|---|---|:---:|:---:|:---:|---:|---:|---:|---:|:---:|---|\n");
        for m in mods_to_show {
            let status = if m.promoted {
                "PROMOTED"
            } else if m.rolled_back {
                "ROLLED_BACK"
            } else {
                "REJECTED"
            };
            let hash_short = &m.source_sha256[..m.source_sha256.len().min(16)];
            md.push_str(&format!(
                "| {} | `{}` | `{}` | {} | {} | {} | {:.2e} | {:.2} | {:.2} | {:.2}x | **{}** | `{}..` |\n",
                m.id,
                m.kind,
                m.name,
                if m.security_passed { "PASS" } else { "FAIL" },
                if m.compiled_ok { "PASS" } else { "FAIL" },
                if m.bit_exact_parity { "EXACT" } else { "DRIFT" },
                m.max_abs_diff,
                m.compiled_ns_per_eval,
                m.vm_ns_per_eval,
                m.compiled_speedup_x,
                status,
                hash_short
            ));
        }
        md.push('\n');
    }

    // Section 4: Discovered Learning Algorithms & Created Evolutionary Operators
    md.push_str("## 4. Symbolic Learning Algorithms & Evolutionary Operators\n\n");
    md.push_str(&format!(
        "Algorithms discovered: `{}` (active: `{}`, pruned: `{}`). Operators created: `{}` (active: `{}`, pruned: `{}`).\n\n",
        algo_lib.total_discovered,
        algo_lib.algorithms.len(),
        algo_lib.total_pruned,
        op_lib.total_created,
        op_lib.operators.len(),
        op_lib.total_pruned
    ));
    md.push_str("| ID | Algorithm | Gen | Trials | Wins | MeanValGain | Formula |\n");
    md.push_str("|---:|---|---:|---:|---:|---:|---|\n");
    let mut sorted_algos = algo_lib.algorithms.clone();
    sorted_algos.sort_by(|a, b| {
        b.ucb1_score(algo_lib.total_trials())
            .partial_cmp(&a.ucb1_score(algo_lib.total_trials()))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for a in sorted_algos.iter().take(6) {
        let mean_gain = if a.trials > 0 {
            a.cumulative_val_gain / a.trials as f64
        } else {
            0.0
        };
        md.push_str(&format!(
            "| {} | `{}` | {} | {} | {} | {:+.4} | `{}` |\n",
            a.id,
            a.name,
            a.generation_discovered,
            a.trials,
            a.wins_vs_adam,
            mean_gain,
            a.formula_spec()
        ));
    }
    md.push('\n');

    md.push_str("| ID | Operator | Gen | Trials | Wins | AvgMs | Pipeline |\n");
    md.push_str("|---:|---|---:|---:|---:|---:|---|\n");
    let mut sorted_ops = op_lib.operators.clone();
    sorted_ops.sort_by(|a, b| {
        b.ucb1_pareto_score(op_lib.total_trials(), resource_opt.budget_ms_per_gen)
            .partial_cmp(&a.ucb1_pareto_score(op_lib.total_trials(), resource_opt.budget_ms_per_gen))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for o in sorted_ops.iter().take(6) {
        md.push_str(&format!(
            "| {} | `{}` | {} | {} | {} | {:.2} | `{}` |\n",
            o.id,
            o.name,
            o.generation_created,
            o.trials,
            o.verified_wins,
            o.avg_cost_ms,
            o.pipeline_spec()
        ));
    }
    md.push('\n');

    // Section 5: 4-Domain & 6-Domain Unfamiliar Cross-Domain Continual Learning
    md.push_str("## 5. 4-Domain Unfamiliar Cross-Domain Continual Learning (`Graph -> Chaos -> Temporal -> Radial`) & 6-Domain Scaling\n\n");
    md.push_str(&format!(
        "- **4-Domain EWC Lambda**: `{:.3}` | **Anchor Fisher Traces**: `{}`\n",
        general_continual.ewc_lambda,
        general_continual
            .anchor_fisher_traces
            .iter()
            .map(|t| format!("{t:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str("| Suite / Method | Final Avg Unseen Acc | Avg Forgetting | Backward Transfer (BWT) |\n");
    md.push_str("|---|---:|---:|---:|\n");
    md.push_str(&format!(
        "| 4-Domain Naive Continual | {:.2}% | {:.2}% | {:+.2}% |\n",
        general_continual.naive_avg_acc * 100.0,
        general_continual.naive_forgetting * 100.0,
        general_continual.naive_bwt * 100.0
    ));
    md.push_str(&format!(
        "| 4-Domain Universal EWC + Replay | {:.2}% | {:.2}% | {:+.2}% |\n",
        general_continual.ewc_replay_avg_acc * 100.0,
        general_continual.ewc_replay_forgetting * 100.0,
        general_continual.ewc_replay_bwt * 100.0
    ));
    md.push_str(&format!(
        "| 6-Domain Naive Continual ({}) | {:.2}% | {:.2}% | {:+.2}% |\n",
        six_domain_continual.experience_names.join("->"),
        six_domain_continual.naive_avg_acc * 100.0,
        six_domain_continual.naive_forgetting * 100.0,
        six_domain_continual.naive_bwt * 100.0
    ));
    md.push_str(&format!(
        "| **6-Domain Universal EWC + Replay** | **{:.2}%** ({:+.2}%) | **{:.2}%** (-{:.2}% forg) | **{:+.2}%** |\n\n",
        six_domain_continual.ewc_replay_avg_acc * 100.0,
        six_domain_continual.avg_acc_gain * 100.0,
        six_domain_continual.ewc_replay_forgetting * 100.0,
        six_domain_continual.forgetting_reduction * 100.0,
        six_domain_continual.ewc_replay_bwt * 100.0
    ));

    // Section 6: Strict Compute-Matched 8-Task & Statistically Powered 24-Task Blind Unseen Transfer Suites
    let cmb = compute_matched_blind;
    md.push_str("## 6. Strict Compute-Matched 8-Task Blind Unseen Transfer Suite & 24-Task Statistically Powered Unseen Suite\n\n");
    md.push_str(&format!(
        "- **8-Task Exact Step Parity**: `ComputeMatched Best-of-5` (`{}` total steps) == `Evolved v4.0` (`{}` total steps); `SingleShotStatic` (`{}` steps)\n",
        cmb.compute_matched_total_steps, cmb.evolved_total_steps, cmb.single_shot_total_steps
    ));
    md.push_str(&format!(
        "- **8-Task Mean Unseen Accuracy**: SingleShot `{:.2}%` | ComputeMatched Best-of-5 `{:.2}%` | **Evolved `{:.2}%`** (vs Matched `t={:+.3}`, `p={:.5}`, `W/T/L={}/{}/{}`)\n",
        cmb.single_shot_mean_acc * 100.0,
        cmb.compute_matched_mean_acc * 100.0,
        cmb.evolved_mean_acc * 100.0,
        cmb.stats_vs_compute_matched.t_stat,
        cmb.stats_vs_compute_matched.p_value_two_tailed,
        cmb.stats_vs_compute_matched.wins,
        cmb.stats_vs_compute_matched.ties,
        cmb.stats_vs_compute_matched.losses
    ));
    if let Some(l24) = large_24task_blind {
        md.push_str(&format!(
            "- **24-Task Statistically Powered Suite (Exact Step Parity `{}=={}`)**: SingleShot `{:.2}%` | ComputeMatched `{:.2}%` | **Evolved `{:.2}%`**\n",
            l24.compute_matched_total_steps,
            l24.evolved_total_steps,
            l24.single_shot_mean_acc * 100.0,
            l24.compute_matched_mean_acc * 100.0,
            l24.evolved_mean_acc * 100.0
        ));
        md.push_str(&format!(
            "  - vs SingleShot: `delta={:+.2}%`, `t={:+.3}`, `p={:.5}`, `Wilcoxon p={:.5}`, `Cohen's d={:+.3}`, `95% CI=[{:+.2}%, {:+.2}%]`\n",
            l24.stats_vs_single_shot.paired.mean_delta * 100.0,
            l24.stats_vs_single_shot.paired.t_stat,
            l24.stats_vs_single_shot.paired.p_value_two_tailed,
            l24.stats_vs_single_shot.wilcoxon_p_two_tailed,
            l24.stats_vs_single_shot.cohens_d,
            l24.stats_vs_single_shot.bootstrap_ci95_low * 100.0,
            l24.stats_vs_single_shot.bootstrap_ci95_high * 100.0
        ));
        md.push_str(&format!(
            "  - vs ComputeMatched: `delta={:+.2}%`, `t={:+.3}`, `p={:.5}`, `Wilcoxon p={:.5}`, `Cohen's d={:+.3}`, `95% CI=[{:+.2}%, {:+.2}%]`\n",
            l24.stats_vs_compute_matched.paired.mean_delta * 100.0,
            l24.stats_vs_compute_matched.paired.t_stat,
            l24.stats_vs_compute_matched.paired.p_value_two_tailed,
            l24.stats_vs_compute_matched.wilcoxon_p_two_tailed,
            l24.stats_vs_compute_matched.cohens_d,
            l24.stats_vs_compute_matched.bootstrap_ci95_low * 100.0,
            l24.stats_vs_compute_matched.bootstrap_ci95_high * 100.0
        ));
        md.push_str(&format!(
            "  - **4-Env Closed-Loop Dynamical Control Rollouts**: Evolved reward=`{:.2}` (stab=`{:.1}%`) vs Matched=`{:.2}` (stab=`{:.1}%`) vs Random=`{:.2}` (stab=`{:.1}%`) vs Oracle=`{:.2}`\n",
            l24.control_suite.evolved_mean_reward,
            l24.control_suite.evolved_mean_stabilization_rate * 100.0,
            l24.control_suite.compute_matched_mean_reward,
            l24.control_suite.compute_matched_mean_stabilization_rate * 100.0,
            l24.control_suite.random_policy_mean_reward,
            l24.control_suite.random_policy_stabilization_rate * 100.0,
            l24.control_suite.oracle_mean_reward
        ));
        md.push_str(&format!(
            "  - **6-System Continuous ODE Regression (`{}=={}` steps)**: Baseline RMSE=`{:.4}` (`R²={:.4}`) vs Evolved RMSE=`{:.4}` (`R²={:.4}`)\n",
            l24.regression_benchmark.baseline_total_steps,
            l24.regression_benchmark.evolved_total_steps,
            l24.regression_benchmark.baseline_mean_rmse,
            l24.regression_benchmark.baseline_mean_r2,
            l24.regression_benchmark.evolved_mean_rmse,
            l24.regression_benchmark.evolved_mean_r2
        ));
    }
    md.push_str(&format!(
        "- **Legacy {}-Task Transfer (`blind_transfer_report.json`)**: Baseline `{:.1}%` vs Evolved `{:.1}%` (`{:+.1}%`, `{}W-{}T-{}L`)\n\n",
        blind.tasks.len(),
        blind.baseline_mean_unseen_acc * 100.0,
        blind.evolved_mean_unseen_acc * 100.0,
        blind.mean_acc_delta * 100.0,
        blind.evolved_wins,
        blind.ties,
        blind.baseline_wins
    ));
    md.push_str("| Task | Shape | Steps (M==E) | SingleShot | ComputeMatched | Evolved v4.0 | Δ vs Matched | Selected Source |\n");
    md.push_str("|---|---|---:|---:|---:|---:|---:|---|\n");
    for t in &cmb.tasks {
        md.push_str(&format!(
            "| `{}` | `{}D->{}C` | {}=={} | {:.1}% | {:.1}% | {:.1}% | {:+.1}% | `{}` |\n",
            t.task_id,
            t.input_dim,
            t.num_classes,
            t.compute_matched_steps,
            t.evolved_steps,
            t.single_shot_unseen_acc * 100.0,
            t.compute_matched_unseen_acc * 100.0,
            t.evolved_unseen_acc * 100.0,
            t.delta_vs_compute_matched * 100.0,
            t.evolved_selected_source
        ));
    }
    md.push('\n');

    // Section 7: Live Bitcoin Mainnet Mining, Real BIP-141 SegWit Assembly & Protocol Loopback
    md.push_str("## 7. Live Bitcoin Mainnet Mining, Real BIP-141 SegWit Assembly & Protocol Loopback\n\n");
    md.push_str(&format!(
        "- **Live Candidate Block**: `#{}` via `{}` (live_fetched=`{}`, subsidy=`{:.8} BTC`, mempool_txids=`{}`, `nBits=0x{:08x}`, diff=`{:.2}`)\n",
        live_mainnet.template.height,
        live_mainnet.template.source,
        live_mainnet.template.fetched_live,
        live_mainnet.template.coinbase_value_sats as f64 / 1e8,
        live_mainnet.template.mempool_txids_included,
        live_mainnet.template.bits,
        live_mainnet.template.mainnet_difficulty
    ));
    md.push_str(&format!(
        "- **Payout Wallet & `scriptPubKey`**: `{}` ({}/{}) -> `{}`{}\n",
        live_mainnet.template.wallet.address,
        live_mainnet.template.wallet.kind,
        live_mainnet.template.wallet.network,
        live_mainnet.template.wallet.script_pubkey_hex(),
        if live_mainnet.is_default_benchmark_wallet {
            " *(default canonical benchmark wallet)*"
        } else {
            ""
        }
    ));
    md.push_str(&format!(
        "- **Live Session Throughput & Telemetry**: `{}` real full 64-round `SHA-256d` hashes -> **{}** (`{:.2} ns/H`, unverified TDP model `{:.2} nJ/H`, `{:.4} J/MH`, `{:.2} kH/J` via `{}`)\n",
        live_mainnet.live_hashes_executed,
        live_mainnet.live_formatted_hashrate,
        live_mainnet.live_ns_per_hash,
        live_mainnet.live_energy.nanojoules_per_hash,
        live_mainnet.live_energy.joules_per_mh,
        live_mainnet.live_energy.kh_per_joule,
        live_mainnet.live_energy.energy_source
    ));
    md.push_str(&format!(
        "- **Best Live Mainnet Hash**: `{}` (`{}` leading zero bits, `nonce={}`, `extraNonce2={}`, `version=0x{:08x}`, meets_mainnet_target=`{}`)\n",
        live_mainnet.best_live_hash.hash_hex,
        live_mainnet.best_live_hash.leading_zero_bits,
        live_mainnet.best_live_hash.nonce,
        live_mainnet.best_live_hash.extra_nonce2,
        live_mainnet.best_live_hash.version,
        live_mainnet.best_live_hash.meets_mainnet_target
    ));
    md.push_str(&format!(
        "- **8-Engine Micro-Arch Shootout (`btc_mining_shootout.json`, incl. 16-lane BIP-320)**: winner `{}` at **{:.2} MH/s** (`{:.2}x` vs naive `{:.2} MH/s`, `{}` regtest blocks verified @ `{}`-bit, bit-exact=`{}`)\n",
        btc.winner.config.name,
        btc.winner.hashrate_hps / 1_000_000.0,
        btc.winner.speedup_vs_naive,
        btc.naive_baseline.hashrate_hps / 1_000_000.0,
        btc.mined_blocks.len(),
        btc.config.difficulty_bits,
        btc.all_engines_bit_exact
    ));
    if let Some(blk) = full_segwit_block {
        md.push_str(&format!(
            "- **Real BIP-141 Live Mempool SegWit Block (`btc_full_segwit_block.json`)**: height=`#{}`, txs=`{}` (`{}` SegWit), fees=`{} sats`, payout=`{} sats`, weight=`{} WU`, size=`{} bytes`, witness_root=`{}..`\n",
            blk.height,
            blk.tx_count,
            blk.segwit_tx_count,
            blk.total_fees_sats,
            blk.total_payout_sats,
            blk.total_weight_wu,
            blk.total_size_bytes,
            &blk.witness_merkle_root_hex[..blk.witness_merkle_root_hex.len().min(16)]
        ));
    }
    if let Some(lb) = protocol_loopback {
        md.push_str(&format!(
            "- **End-to-End Loopback Protocol Verification (`is_live_mainnet_pool=false`)**: all_passed=`{}`, server_verified_shares=`{}`, stale_swap=`{}`, rpc_auth=`{}`, tip_stale_detect=`{}`, submitblock=`{}`\n",
            lb.all_protocol_checks_passed,
            lb.stratum_server_verified_shares,
            lb.stratum_stale_swap_verified,
            lb.rpc_auth_verified,
            lb.rpc_advanced_tip_detected_stale,
            lb.rpc_submitblock_status
        ));
    }
    md.push('\n');

    md.push_str("### Observed vs. Theoretical Share Buckets (`N * 2^-k`)\n\n");
    md.push_str("| Leading Zeros (`k`) | Observed | Expected (`N * 2^-k`) | Obs / Exp | `z`-score |\n");
    md.push_str("|---:|---:|---:|---:|---:|\n");
    for sb in &live_mainnet.share_buckets {
        md.push_str(&format!(
            "| `>= {}` | {} | {:.2} | {:.4} | {:+.3} |\n",
            sb.leading_zero_bits, sb.observed_count, sb.expected_count, sb.ratio_obs_to_exp, sb.z_score
        ));
    }
    md.push('\n');

    md.push_str("### 6-Strategy Statistical Hypothesis Test vs. Sequential Brute-Force\n\n");
    md.push_str("| Strategy | Hashes | `>=8b` Shares | Rate | `z`-stat | Two-Tailed `p` | Chi² (`df`) | Chi² `p` | Beats BF? | Hashrate | AI Overhead |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|\n");
    for st in &live_mainnet.strategy_tests {
        md.push_str(&format!(
            "| {} | {} | {} | {:.6} | {:+.3} | {:.4} | {:.2} ({}) | {:.4} | {} | {} | {:.1}% |\n",
            st.name,
            st.hashes_tested,
            st.shares_8bit,
            st.share_rate_8bit,
            st.z_statistic,
            st.p_value_two_tailed,
            st.chi_squared_stat,
            st.chi_squared_df,
            st.chi_squared_p_value,
            if st.statistically_significant_improvement { "YES" } else { "NO" },
            st.formatted_hashrate,
            st.ai_overhead_pct
        ));
    }
    md.push('\n');

    md.push_str("### Measured Local CPU vs. Published CPU / GPU / ASIC Reference Baselines\n\n");
    md.push_str("| Engine / Hardware | Origin | Hashrate | `ns/H` | `nJ/H` | `kH/J` | AI Overhead | Solo Block ETA (yrs) |\n");
    md.push_str("|---|---|---:|---:|---:|---:|---:|---:|\n");
    for r in &live_mainnet.hardware_comparison {
        let origin = if r.is_measured_local { "Measured (VM)" } else { "Published Ref" };
        let ns_str = if r.ns_per_hash > 0.0 && r.ns_per_hash < 0.01 {
            format!("{:.2e}", r.ns_per_hash)
        } else {
            format!("{:.2}", r.ns_per_hash)
        };
        md.push_str(&format!(
            "| {} | {} | {} | {} | {:.3} | {:.2} | {:.1}% | {:.3e} |\n",
            r.label,
            origin,
            r.formatted_hashrate,
            ns_str,
            r.nanojoules_per_hash,
            r.kh_per_joule,
            r.ai_overhead_pct,
            r.expected_mainnet_block_eta_years
        ));
    }
    md.push('\n');

    // Section 8: Verified v4.0.0 Achievements
    md.push_str("## 8. Verified v4.0.0 Achievements\n\n");
    md.push_str("- **Hierarchical Macro-Primitive Discovery, DCE & Evolved Loss**: Extracts recurring sub-DAG macros, composes depth >= 2 higher-order primitives, applies dead-code elimination & dead-register selection policy sanitization, and evolves differentiable loss gradients (`EvolvedLossExpr`).\n");
    md.push_str("- **Live Compiled-Kernel Execution & Version-Controlled Rollback (`EnginePatchVcs`)**: Compiles evolved `ExprProgram` kernels via `rustc -O -D warnings`, runs real 256-row native binary batches with `< 1e-9` parity, and records cryptographic SHA-256 commit chains with verified automatic rollback on regression.\n");
    md.push_str("- **6-Domain Continual Learning & 24-Task Statistically Powered Blind Unseen Suite**: Evaluates across Graph, Chaos, Cellular Automaton, Dynamical Control, Protocol Anomaly, and Procedural OOD with Student-t, Wilcoxon signed-rank, Cohen's d, 95% bootstrap CI, 4 closed-loop control rollouts, and 6 continuous ODE regressions.\n");
    md.push_str("- **16-Lane Safe-Rust BIP-320 Mining, Real BIP-141 SegWit Assembly & Loopback Verification**: Integrates 16-lane `SHA-256d` into the 8-engine shootout, builds real multi-tx BIP-141 SegWit mainnet blocks from live mempool raw transactions, and verifies Stratum v1 + Bitcoin Core RPC end-to-end on local loopback (explicitly segregated from live mainnet).\n\n");

    // Section 9: Explicit Unresolved Scientific, Cryptographic & Hardware Limitations
    md.push_str("## 9. Explicit Unresolved Scientific, Cryptographic & Hardware Limitations\n\n");
    md.push_str(&format!("- **Live Bitcoin Mainnet Statistical Verdict**: {}\n", live_mainnet.scientific_verdict));
    md.push_str(&format!("- **SHA-256d Cryptographic Preimage Wall**: {}\n", btc.cryptographic_limitations));
    md.push_str("- **Honest Hardware Power Sensor Audit**: Inside cloud VMs/containers where Linux Intel RAPL (`intel-rapl`), `hwmon`, and `power_supply` hardware sensors are unexposed, exact hardware Joules/Watts are reported as unavailable (`None`); any Joule/hash figure labeled `vm_cpu_time_proxy` is strictly an unverified nominal TDP model, never a physical wattmeter reading.\n");
    md.push_str("- **CPU-Only Hardware Gap vs. Dedicated ASICs**: Even with multi-threaded 8-lane/16-lane pure-Rust `SHA-256d` acceleration, general-purpose CPU execution sits ~7–8 orders of magnitude behind modern SHA-256 ASICs (~200–400 TH/s at ~15–20 J/TH); solo mainnet block discovery on CPU remains astronomically improbable.\n");
    md.push_str("- **Bounded Acyclic `ExprProgram` Scope**: Synthesized kernels remain bounded acyclic SSA DAGs (`<= 24` ops) inside an `env_clear()` `#![forbid(unsafe_code)]` sandbox to guarantee deterministic termination and zero untrusted code execution.\n");
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn fresh_temp_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "swarm_v2_auto_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn v2_ledger_json_roundtrip_and_truncation_rejection() {
        let mut ledger = V2Ledger::new(1337);
        ledger.current_generation = 42;
        ledger.total_experiments = 150;
        ledger.total_promotions = 27;
        ledger.total_rejections = 123;
        ledger.total_algorithms_discovered = 8;
        ledger.total_operators_created = 11;
        ledger.total_expr_rules_discovered = 5;
        ledger.total_expr_activations_discovered = 4;
        ledger.total_engine_policies_evolved = 3;
        ledger.total_rustc_modules_promoted = 6;
        ledger.total_rustc_modules_rolled_back = 1;
        ledger.total_macros_discovered = 9;
        ledger.total_macros_composed = 3;
        ledger.max_macro_depth = 2;
        ledger.total_loss_exprs_discovered = 4;
        ledger.total_curriculum_escalations = 2;
        ledger.total_vcs_promotions = 5;
        ledger.total_vcs_rollbacks = 1;
        ledger.peak_rss_kib = 32_768;
        ledger.best_btc_r4_inner_acc = 0.875;
        ledger.best_btc_r4_inner_loss = 0.312;
        ledger.best_btc_neat_inner_acc = 0.8125;
        ledger.best_btc_neat_inner_loss = 0.425;
        ledger.best_shinka_inner_enrich = 1.62;
        ledger.adaptive_ewc_lambda = 0.55;
        ledger.best_btc_hashrate_hps = 9_123_456.75;
        ledger.best_btc_arch_name = "baseline_mt2_simd_lane16_bip320".to_string();
        ledger.push_recovery_incident("incident_0: verified recovery".to_string());
        ledger.push_lesson("Gen 12: discovered lion+lookahead".to_string());
        ledger.task_best_inner_val.push(("curr_0".to_string(), 0.91, 0.24));
        ledger.push_checkpoint_record(V2CheckpointRecord {
            generation: 40,
            mean_inner_val_acc: 0.88,
            mean_unseen_acc: 0.85,
            mean_unseen_loss: 0.36,
            btc_r4_unseen_acc: 0.84,
            btc_neat_unseen_acc: 0.79,
            shinka_unseen_enrich: 1.55,
            avalanche_forgetting: 0.03,
            algos_discovered: 7,
            ops_created: 10,
            total_promotions: 25,
            cumulative_wall_ms: 1420.5,
        });

        let json = ledger.to_json();
        let parsed = V2Ledger::from_json(&json).expect("v4 ledger round-trip must pass");
        assert_eq!(parsed.version, "4.0.0");
        assert_eq!(parsed.seed, 1337);
        assert_eq!(parsed.current_generation, 42);
        assert_eq!(parsed.total_experiments, 150);
        assert_eq!(parsed.total_promotions, 27);
        assert_eq!(parsed.total_algorithms_discovered, 8);
        assert_eq!(parsed.total_operators_created, 11);
        assert_eq!(parsed.total_expr_rules_discovered, 5);
        assert_eq!(parsed.total_expr_activations_discovered, 4);
        assert_eq!(parsed.total_engine_policies_evolved, 3);
        assert_eq!(parsed.total_rustc_modules_promoted, 6);
        assert_eq!(parsed.total_rustc_modules_rolled_back, 1);
        assert_eq!(parsed.total_macros_discovered, 9);
        assert_eq!(parsed.total_macros_composed, 3);
        assert_eq!(parsed.max_macro_depth, 2);
        assert_eq!(parsed.total_loss_exprs_discovered, 4);
        assert_eq!(parsed.total_curriculum_escalations, 2);
        assert_eq!(parsed.total_vcs_promotions, 5);
        assert_eq!(parsed.total_vcs_rollbacks, 1);
        assert_eq!(parsed.peak_rss_kib, 32_768);
        assert_eq!(parsed.recovery_incidents.len(), 1);
        assert_eq!(parsed.lessons_learned.len(), 1);
        assert_eq!(parsed.task_best_inner_val.len(), 1);
        assert_eq!(parsed.checkpoint_history.len(), 1);
        assert_eq!(parsed.best_btc_arch_name, "baseline_mt2_simd_lane16_bip320");

        // Backwards compatibility: legacy v2.0.0 & v3.0.0 ledgers without v4.0 counter keys MUST still parse cleanly!
        let legacy_v2_json = r#"{
  "version": "2.0.0",
  "seed": 99,
  "current_generation": 10,
  "total_experiments": 40,
  "total_promotions": 9,
  "total_rejections": 31,
  "total_algorithms_discovered": 2,
  "total_operators_created": 3,
  "best_btc_r4_inner_acc": 0.75,
  "best_btc_r4_inner_loss": 0.50,
  "best_btc_neat_inner_acc": 0.70,
  "best_btc_neat_inner_loss": 0.55,
  "best_shinka_inner_enrich": 1.25,
  "adaptive_ewc_lambda": 0.40,
  "best_btc_hashrate_hps": 1000000.0,
  "best_btc_arch_name": "legacy_arch",
  "recovery_incidents": [],
  "lessons_learned": [],
  "research_memory": [],
  "task_best_inner_val": [],
  "checkpoint_history": []
}"#;
        let parsed_legacy =
            V2Ledger::from_json(legacy_v2_json).expect("legacy v2.0.0 ledger must parse");
        assert_eq!(parsed_legacy.version, "2.0.0");
        assert_eq!(parsed_legacy.current_generation, 10);
        assert_eq!(parsed_legacy.total_expr_rules_discovered, 0);
        assert_eq!(parsed_legacy.total_rustc_modules_promoted, 0);
        assert_eq!(parsed_legacy.total_macros_discovered, 0);
        assert_eq!(parsed_legacy.total_vcs_promotions, 0);
        assert_eq!(parsed_legacy.peak_rss_kib, 0);

        let legacy_v3_json = legacy_v2_json.replace("\"2.0.0\"", "\"3.0.0\"");
        let parsed_v3 = V2Ledger::from_json(&legacy_v3_json).expect("legacy v3.0.0 ledger must parse");
        assert_eq!(parsed_v3.version, "3.0.0");
        assert_eq!(parsed_v3.total_macros_composed, 0);

        // A1-MAJOR-7: Mentioning optional key names inside string literals (e.g. lessons_learned)
        // must NOT trigger false field presence or parse failure!
        let legacy_with_key_in_lesson = legacy_v2_json.replace(
            "\"lessons_learned\": []",
            "\"lessons_learned\": [\"note mentioning \\\"peak_rss_kib\\\": 999 and \\\"total_macros_discovered\\\": bad\"]",
        );
        let parsed_lesson_safe = V2Ledger::from_json(&legacy_with_key_in_lesson)
            .expect("depth-1 key scanning must ignore key names inside string values");
        assert_eq!(parsed_lesson_safe.peak_rss_kib, 0);
        assert_eq!(parsed_lesson_safe.total_macros_discovered, 0);

        // A1-MAJOR-7: Strict delimiter check must reject trailing garbage after whitespace!
        let trailing_garbage = legacy_v2_json.replace("\"seed\": 99,", "\"seed\": 99 garbage,");
        assert!(
            V2Ledger::from_json(&trailing_garbage).is_err(),
            "trailing non-delimiter token after whitespace must be rejected"
        );
        let whitespace_before_comma = legacy_v2_json.replace("\"seed\": 99,", "\"seed\": 99   ,");
        assert_eq!(
            V2Ledger::from_json(&whitespace_before_comma)
                .expect("whitespace before comma is valid JSON")
                .seed,
            99
        );

        // Truncated ledger MUST be rejected.
        let truncated = &json[..json.len().min(48)];
        assert!(V2Ledger::from_json(truncated).is_err());
    }

    #[test]
    fn v2_sustained_50_gens_resume_and_chaos_recovery() {
        let dir = fresh_temp_dir("sustained_50_chaos");
        let pool = ProviderPool::from_env(false, Some(0), 5);

        // Phase A: Run Generations 1..=30 cleanly.
        let cfg1 = AutonomousV2Config {
            generations: 30,
            state_dir: dir.clone(),
            custom_csv: None,
            budget_ms_per_gen: 50.0,
            checkpoint_interval: 10,
            difficulty_bits: 10,
            blocks_per_audit: 1,
            btc_bench_hashes: 2_048,
            blind_transfer_tasks: 4,
            live_research: false,
            seed: 42,
            verbose: false,
            enable_rustc_self_modify: false,
            enable_large_24task_blind_suite: false,
            live_mainnet_hashes: 10_000,
            mainnet_stat_hashes: 4_096,
            mainnet_online: false,
            ..AutonomousV2Config::default()
        };
        let rep1 = run_autonomous_v2(&cfg1, &pool).expect("Gen 1..=30 must succeed");
        assert!(rep1.mainnet_verification.all_verified);
        assert_eq!(rep1.mainnet_verification.verified_count, 4);
        assert!(!rep1.recovery_report.recovered);
        assert_eq!(rep1.resumed_from_generation, 0);
        assert_eq!(rep1.start_generation, 1);
        assert_eq!(rep1.end_generation, 30);
        assert_eq!(rep1.ledger.current_generation, 30);
        assert!(dir.join("active_manifest.json").exists());
        assert!(dir.join("checkpoints/gen_000030/manifest.json").exists());
        assert!(dir.join("expr_engine_archive.json").exists());
        assert!(dir.join("synthesized_modules_registry.json").exists());
        assert!(dir.join("generation_trajectory.csv").exists());
        assert!(dir.join("general_continual_report.json").exists());
        assert!(dir.join("compute_matched_blind_report.json").exists());
        assert!(dir.join("blind_transfer_report.json").exists());
        assert!(dir.join("btc_mining_shootout.json").exists());
        assert!(dir.join("btc_live_mainnet_report.json").exists());
        assert!(dir.join("btc_live_mainnet_report.md").exists());
        assert!(dir.join("production_benchmark_report.md").exists());

        // Phase B: INJECT CHAOS CORRUPTION!
        // Truncate v2_ledger.json AND poison task_0_champion.json AND expr_engine_archive.json.
        let ledger_path = dir.join("v2_ledger.json");
        let raw_ledger = fs::read(&ledger_path).unwrap();
        fs::write(&ledger_path, &raw_ledger[..raw_ledger.len().min(36)]).unwrap();
        fs::write(
            dir.join("task_0_champion.json"),
            b"<<<POISONED_GARBAGE_BYTES_CHAOS_TEST>>>",
        )
        .unwrap();
        fs::write(
            dir.join("expr_engine_archive.json"),
            b"<<<CORRUPT_EXPR_ARCHIVE_CHAOS>>>",
        )
        .unwrap();

        // Phase C: Resume for 20 more generations (Gen 31..=50) on the SAME state_dir!
        let cfg2 = AutonomousV2Config {
            generations: 20,
            ..cfg1
        };
        let rep2 = run_autonomous_v2(&cfg2, &pool).expect("Chaos recovery + Gen 31..=50 must succeed");
        assert!(
            rep2.recovery_report.recovered,
            "startup must detect corruption and recover from SHA-256 checkpoint"
        );
        assert_eq!(rep2.recovery_report.restored_generation, 30);
        assert!(rep2.recovery_report.issues_detected.len() >= 3);
        assert!(rep2.recovery_report.quarantine_dir.is_some());
        assert!(!rep2.ledger.recovery_incidents.is_empty());
        assert_eq!(rep2.resumed_from_generation, 30);
        assert_eq!(rep2.start_generation, 31);
        assert_eq!(rep2.end_generation, 50);
        assert_eq!(rep2.ledger.current_generation, 50);
        assert!(
            rep2.algo_library.total_discovered > 0,
            "must discover and admit novel learning algorithms across 50 gens"
        );
        assert!(
            rep2.op_library.total_created > 0,
            "must create and admit novel evolutionary operators across 50 gens"
        );
        assert!(rep2.mainnet_verification.all_verified);
        assert_eq!(rep2.mainnet_verification.verified_count, 4);
        assert_eq!(rep2.blind_transfer.tasks.len(), 4);
        assert_eq!(rep2.compute_matched_blind.tasks.len(), 8);
        assert!(rep2.btc_shootout.all_engines_bit_exact);
        assert!(!rep2.btc_shootout.mined_blocks.is_empty());
        assert!(dir.join("recovery_journal.log").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_unseen_holdouts_are_strictly_read_only() {
        let dir_clean = fresh_temp_dir("zero_leak_clean");
        let dir_flipped = fresh_temp_dir("zero_leak_flipped");
        let pool = ProviderPool::from_env(false, Some(0), 5);

        let base_cfg = AutonomousV2Config {
            generations: 12,
            state_dir: dir_clean.clone(),
            custom_csv: None,
            budget_ms_per_gen: 100.0,
            checkpoint_interval: 6,
            difficulty_bits: 10,
            blocks_per_audit: 1,
            btc_bench_hashes: 1_024,
            blind_transfer_tasks: 2,
            live_research: false,
            seed: 777,
            verbose: false,
            enable_rustc_self_modify: false,
            live_mainnet_hashes: 10_000,
            mainnet_stat_hashes: 4_096,
            mainnet_online: false,
            ..AutonomousV2Config::default()
        };
        let cfg_flipped = AutonomousV2Config {
            state_dir: dir_flipped.clone(),
            ..base_cfg.clone()
        };

        let rep_clean = run_autonomous_v2_inner(
            &base_cfg,
            &pool,
            InternalTestOverrides {
                flip_unseen_labels: false,
                fixed_eval_ms: Some(12.0),
                skip_btc_shootout_mine: true,
            },
        )
        .expect("clean run must succeed");

        let rep_flipped = run_autonomous_v2_inner(
            &cfg_flipped,
            &pool,
            InternalTestOverrides {
                flip_unseen_labels: true,
                fixed_eval_ms: Some(12.0),
                skip_btc_shootout_mine: true,
            },
        )
        .expect("flipped unseen holdout run must succeed");

        // 1. Every evolved model, library, ExprEngineArchive, promotion counter, and inner_val score
        //    MUST be 100% bit-for-bit identical even when every unseen_holdout label is adversarially flipped!
        assert_eq!(rep_clean.task_champions.len(), rep_flipped.task_champions.len());
        for (m_a, m_b) in rep_clean
            .task_champions
            .iter()
            .zip(rep_flipped.task_champions.iter())
        {
            assert_eq!(
                m_a.flatten_params(),
                m_b.flatten_params(),
                "zero-leakage violation: task champion weights differed when unseen labels flipped"
            );
        }
        assert_eq!(
            rep_clean.btc_champion.flatten_params(),
            rep_flipped.btc_champion.flatten_params(),
            "zero-leakage violation: btc champion differed when unseen labels flipped"
        );
        assert_eq!(
            rep_clean.neat_champion.to_json(),
            rep_flipped.neat_champion.to_json(),
            "zero-leakage violation: NEAT champion differed when unseen labels flipped"
        );
        assert_eq!(
            rep_clean.algo_library.to_json(),
            rep_flipped.algo_library.to_json(),
            "zero-leakage violation: AlgorithmLibrary UCB1 state depended on unseen labels"
        );
        assert_eq!(
            rep_clean.op_library.to_json(),
            rep_flipped.op_library.to_json(),
            "zero-leakage violation: OperatorLibrary UCB1 state depended on unseen labels"
        );
        assert_eq!(
            rep_clean.expr_archive.to_json(),
            rep_flipped.expr_archive.to_json(),
            "zero-leakage violation: ExprEngineArchive state depended on unseen labels"
        );
        assert_eq!(
            rep_clean.macro_library.to_json(),
            rep_flipped.macro_library.to_json(),
            "zero-leakage violation: MacroPrimitiveLibrary state depended on unseen labels"
        );
        assert_eq!(
            rep_clean.shinka_archive.to_json(),
            rep_flipped.shinka_archive.to_json(),
            "zero-leakage violation: ShinkaArchive state depended on unseen labels"
        );
        assert_eq!(
            rep_clean.resource_optimizer.to_json(),
            rep_flipped.resource_optimizer.to_json(),
            "zero-leakage violation: ResourceOptimizer state depended on unseen labels"
        );
        assert_eq!(
            rep_clean.ledger.research_memory.len(),
            rep_flipped.ledger.research_memory.len(),
            "zero-leakage violation: research_memory differed when unseen labels flipped"
        );
        assert_eq!(
            rep_clean.ledger.total_experiments,
            rep_flipped.ledger.total_experiments
        );
        assert_eq!(
            rep_clean.ledger.total_promotions,
            rep_flipped.ledger.total_promotions
        );
        assert_eq!(
            rep_clean.ledger.total_rejections,
            rep_flipped.ledger.total_rejections
        );
        assert_eq!(
            rep_clean.ledger.total_expr_rules_discovered,
            rep_flipped.ledger.total_expr_rules_discovered
        );
        assert_eq!(
            rep_clean.ledger.total_expr_activations_discovered,
            rep_flipped.ledger.total_expr_activations_discovered
        );
        assert_eq!(
            rep_clean.ledger.total_engine_policies_evolved,
            rep_flipped.ledger.total_engine_policies_evolved
        );
        assert_eq!(
            rep_clean.ledger.task_best_inner_val,
            rep_flipped.ledger.task_best_inner_val
        );
        assert_eq!(
            rep_clean.ledger.adaptive_ewc_lambda,
            rep_flipped.ledger.adaptive_ewc_lambda
        );

        // 2. Confirm the flipped unseen holdouts WERE actually evaluated read-only
        //    (so their reported read-only unseen scores genuinely differ!).
        let last_clean = rep_clean.ledger.checkpoint_history.last().unwrap();
        let last_flipped = rep_flipped.ledger.checkpoint_history.last().unwrap();
        assert!(
            (last_clean.mean_unseen_acc - last_flipped.mean_unseen_acc).abs() > 0.05
                || (last_clean.btc_r4_unseen_acc - last_flipped.btc_r4_unseen_acc).abs() > 0.05,
            "read-only unseen evaluation must reflect flipped unseen holdout labels"
        );

        let _ = fs::remove_dir_all(&dir_clean);
        let _ = fs::remove_dir_all(&dir_flipped);
    }

    #[test]
    fn v3_full_pipeline_expr_rustc_continual_blind_and_mainnet() {
        let dir = fresh_temp_dir("v3_full_pipeline");
        let pool = ProviderPool::from_env(false, Some(0), 5);

        let cfg = AutonomousV2Config {
            generations: 21,
            state_dir: dir.clone(),
            custom_csv: None,
            budget_ms_per_gen: 60.0,
            checkpoint_interval: 10,
            difficulty_bits: 10,
            blocks_per_audit: 1,
            btc_bench_hashes: 2_048,
            blind_transfer_tasks: 4,
            live_research: false,
            seed: 2026,
            verbose: false,
            enable_rustc_self_modify: true,
            btc_wallet: DEFAULT_BENCHMARK_WALLET.to_string(),
            live_mainnet_hashes: 16_384,
            mainnet_stat_hashes: 8_192,
            mainnet_online: false,
            ..AutonomousV2Config::default()
        };

        let rep = run_autonomous_v2(&cfg, &pool).expect("v3 full pipeline run must succeed");

        // 1. Open-Ended ExprProgram archive exercised & persisted
        assert!(
            rep.expr_archive.update_rules.iter().any(|r| r.trials > 0),
            "ExprProgram update rules must accumulate empirical inner_val trials"
        );
        assert!(
            rep.expr_archive.activations.iter().any(|a| a.trials > 0),
            "ExprProgram activations must accumulate empirical inner_val trials"
        );
        assert!(
            rep.expr_archive.selection_policies.iter().any(|p| p.trials > 0),
            "EngineSelectionExpr policies must accumulate empirical inner_val trials"
        );
        let arch_raw = fs::read_to_string(dir.join("expr_engine_archive.json")).unwrap();
        let reloaded_arch = ExprEngineArchive::from_json(&arch_raw).unwrap();
        assert_eq!(reloaded_arch.update_rules.len(), rep.expr_archive.update_rules.len());

        // 2. Sandboxed rustc self-modification compiled, audited, verified bit-exact & promoted all 3 modules
        assert_eq!(rep.newly_synthesized_modules.len(), 3);
        assert_eq!(rep.module_registry.total_promoted, 3);
        assert_eq!(rep.module_registry.total_security_rejections, 0);
        assert_eq!(rep.ledger.total_rustc_modules_promoted, 3);
        for rec in &rep.newly_synthesized_modules {
            assert!(rec.security_passed, "module '{}' failed security audit", rec.name);
            assert!(rec.compiled_ok, "module '{}' failed rustc compilation: {}", rec.name, rec.reason);
            assert!(rec.bit_exact_parity && rec.max_abs_diff < 1e-7);
            assert!(rec.promoted);
            let p = rec.module_path.as_ref().expect("promoted module path");
            assert!(Path::new(p).exists(), "promoted module file missing: {p}");
        }
        let reg_raw = fs::read_to_string(dir.join("synthesized_modules_registry.json")).unwrap();
        let reloaded_reg = SynthesizedModuleRegistry::from_json(&reg_raw).unwrap();
        assert_eq!(reloaded_reg.total_promoted, 3);

        // 3. 4-Domain Unfamiliar Continual Learning reduced forgetting
        assert_eq!(rep.general_continual.experience_names.len(), 4);
        assert!(rep.general_continual.ewc_replay_forgetting < rep.general_continual.naive_forgetting);
        assert!(dir.join("general_continual_report.json").exists());

        // 4. Strict Compute-Matched 8-Task Blind Unseen Suite enforced exact step parity
        assert_eq!(rep.compute_matched_blind.tasks.len(), 8);
        assert_eq!(
            rep.compute_matched_blind.compute_matched_total_steps,
            rep.compute_matched_blind.evolved_total_steps
        );
        assert!(dir.join("compute_matched_blind_report.json").exists());

        // 5. Live Bitcoin Mainnet Mining & Statistical Hypothesis Test exported cleanly
        assert!(rep.live_mainnet_report.historical_verification.all_verified);
        assert!(rep.live_mainnet_report.live_hashes_executed >= 16_384);
        assert_eq!(rep.live_mainnet_report.strategy_tests.len(), 6);
        assert_eq!(
            rep.live_mainnet_report.template.wallet.script_pubkey_hex(),
            "0014751e76e8199196d454941c45d1b3a323f1433bd6"
        );
        assert!(dir.join("btc_live_mainnet_report.json").exists());
        assert!(dir.join("btc_live_mainnet_report.md").exists());

        // 6. Production Markdown report & v4.0.0 artifacts verified cleanly!
        let md = fs::read_to_string(dir.join("production_benchmark_report.md")).unwrap();
        assert!(md.contains("v4.0.0"));
        assert!(md.contains("ExprProgram"));
        assert!(md.contains("Sandboxed `rustc`"));
        assert!(md.contains("4-Domain Unfamiliar Cross-Domain Continual Learning"));
        assert!(md.contains("Compute-Matched 8-Task Blind Unseen Transfer"));
        assert!(md.contains("Live Bitcoin Mainnet Mining"));
        assert!(md.contains("Explicit Unresolved Scientific, Cryptographic & Hardware Limitations"));

        // 6b. v4.0.0 Macro-Primitive Discovery, CompiledKernelRunner, EnginePatchVcs, 6-Domain CL, 24-Task Blind & Loopback
        assert!(rep.macro_library.total_discovered > 0);
        assert!(dir.join("macro_primitives_library.json").exists());
        assert!(dir.join("curriculum_escalation_report.json").exists());
        assert!(dir.join("six_domain_continual_report.json").exists());
        assert!(dir.join("large_24task_blind_report.json").exists());
        assert!(dir.join("btc_protocol_loopback_report.json").exists());
        assert_eq!(rep.six_domain_continual.experience_names.len(), 6);
        assert!(rep.six_domain_continual.ewc_replay_forgetting < rep.six_domain_continual.naive_forgetting);
        let l24 = rep.large_24task_blind.as_ref().expect("24-task blind suite must run");
        assert_eq!(l24.tasks.len(), 24);
        assert_eq!(l24.compute_matched_total_steps, l24.evolved_total_steps);
        let (k_diff, _, _) = rep.compiled_kernel_parity.expect("CompiledKernelRunner parity must succeed");
        assert!(k_diff < 1e-9);
        assert!(rep.vcs_chain_verified);
        assert!(rep.ledger.total_vcs_promotions >= 1);
        assert!(rep.ledger.total_vcs_rollbacks >= 1);
        assert!(rep.vcs_commits.iter().any(|c| c.status == "PROMOTED"));
        assert!(rep.vcs_commits.iter().any(|c| c.status == "ROLLED_BACK"));
        let lb = rep.protocol_loopback.as_ref().expect("protocol loopback must run");
        assert!(lb.all_protocol_checks_passed);
        assert!(!lb.is_live_mainnet_pool);

        // 7. Corrupting synthesized_modules_registry.json triggers clean SHA-256 chaos rollback on resume!
        fs::write(
            dir.join("synthesized_modules_registry.json"),
            b"<<<CORRUPT_REGISTRY>>>",
        )
        .unwrap();
        let cfg_resume = AutonomousV2Config {
            generations: 2,
            enable_rustc_self_modify: false,
            enable_large_24task_blind_suite: false,
            ..cfg
        };
        let rep_resume = run_autonomous_v2(&cfg_resume, &pool).expect("resume after registry corruption");
        assert!(rep_resume.recovery_report.recovered);
        assert_eq!(rep_resume.recovery_report.restored_generation, 21);
        assert_eq!(rep_resume.module_registry.total_promoted, 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v4_curriculum_escalation_macro_depth_and_resume_verified() {
        // 1. Verify scalable checkpoint cadence across 1..100k generations
        let def = AutonomousV2Config::default();
        assert_eq!(def.effective_checkpoint_interval(10), 2);
        assert_eq!(def.effective_checkpoint_interval(100), 10);
        assert_eq!(def.effective_checkpoint_interval(2_000), 50);
        assert_eq!(def.effective_checkpoint_interval(10_000), 250);
        assert_eq!(def.effective_checkpoint_interval(100_000), 1_000);

        // 2. Run 105 generations so open-ended curriculum escalation, higher-order macros,
        //    evolved losses, MAP-Elites, and post-escalation resume are empirically verified!
        let dir = fresh_temp_dir("v4_escalation_105");
        let pool = ProviderPool::from_env(false, Some(0), 5);
        let cfg = AutonomousV2Config {
            generations: 105,
            state_dir: dir.clone(),
            budget_ms_per_gen: 20.0,
            checkpoint_interval: 50,
            difficulty_bits: 8,
            blocks_per_audit: 1,
            btc_bench_hashes: 1_024,
            blind_transfer_tasks: 2,
            seed: 4040,
            verbose: false,
            enable_rustc_self_modify: false,
            enable_large_24task_blind_suite: false,
            enable_curriculum_escalation: true,
            enable_live_mempool_assembly: false,
            mainnet_online: false,
            ..AutonomousV2Config::default()
        };
        let rep = run_autonomous_v2_inner(
            &cfg,
            &pool,
            InternalTestOverrides {
                flip_unseen_labels: false,
                fixed_eval_ms: None,
                skip_btc_shootout_mine: true,
            },
        )
        .expect("105-gen v4 escalation run must succeed");

        assert_eq!(rep.end_generation, 105);
        assert!(rep.macro_library.total_discovered > 0);
        assert!(rep.macro_library.max_depth() >= 2, "must compose depth >= 2 macro");
        assert!(rep.ledger.total_loss_exprs_discovered >= 3);
        assert!(rep.map_elites_occupied >= 2);
        assert!(rep.ledger.peak_rss_kib > 0);
        assert!(dir.join("macro_primitives_library.json").exists());
        assert!(dir.join("curriculum_escalation_report.json").exists());
        assert!(dir.join("curriculum_state.json").exists());
        assert!(dir.join("loss_expr_pool.json").exists());
        let saved_loss_pool = deserialize_loss_expr_pool(
            &fs::read_to_string(dir.join("loss_expr_pool.json")).unwrap(),
        )
        .expect("loss_expr_pool.json must round-trip cleanly");
        assert!(
            saved_loss_pool.iter().any(|l| l.trials >= 2),
            "multi-trial loss_expr_pool re-validation must accumulate >= 2 trials"
        );

        // 3. Resume 5 more generations cleanly even if escalated eras changed champion dimensions!
        let cfg_resume = AutonomousV2Config {
            generations: 5,
            checkpoint_interval: 5,
            ..cfg
        };
        let rep2 = run_autonomous_v2_inner(
            &cfg_resume,
            &pool,
            InternalTestOverrides {
                flip_unseen_labels: false,
                fixed_eval_ms: None,
                skip_btc_shootout_mine: true,
            },
        )
        .expect("post-escalation resume must succeed cleanly");
        assert_eq!(rep2.resumed_from_generation, 105);
        assert_eq!(rep2.end_generation, 110);
        assert!(
            rep2.ledger.recovery_incidents.is_empty(),
            "exact post-escalation resume must produce zero recovery incidents, got: {:?}",
            rep2.ledger.recovery_incidents
        );
        assert!(
            rep2.curriculum_max_era >= rep.curriculum_max_era,
            "resumed curriculum_max_era ({}) must be >= pre-resume ({})",
            rep2.curriculum_max_era,
            rep.curriculum_max_era
        );
        assert!(
            rep2.ledger.total_curriculum_escalations >= rep.ledger.total_curriculum_escalations,
            "resumed total_curriculum_escalations ({}) must be >= pre-resume ({})",
            rep2.ledger.total_curriculum_escalations,
            rep.ledger.total_curriculum_escalations
        );
        assert!(rep2.macro_library.total_discovered >= rep.macro_library.total_discovered);

        let _ = fs::remove_dir_all(&dir);
    }
}
