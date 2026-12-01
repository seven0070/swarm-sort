//! Persistent Cross-Generation Knowledge Ledger & Recursive `MetaEvolutionPolicy` (`v1.0.0`).
//!
//! Persists the complete autonomous evolutionary state across generations AND across
//! separate CLI invocations (`--state-dir`) in 100% pure zero-dependency `std` Rust:
//! - `knowledge_ledger.json`: generation history, best unseen scores, lessons learned,
//!   research memory, and recursive `MetaEvolutionPolicy` (UCB1 operator stats + adaptive
//!   hyperparameters).
//! - Champion artifacts: `manifold_champion.json`, `bitlogic_champion.json`,
//!   `waveforms_champion.json`, `btc_champion_model.json`, `neat_champion_genome.json`,
//!   and `shinka_archive.json`.
//! - Per-generation immutable snapshots: `gen_NNNN/generation_report.json`.
//! - Executive cross-generation Markdown summary: `unseen_benchmark_report.md`.

use std::fs;
use std::path::Path;

use crate::model::{
    extract_json_bracket_section, extract_json_string_array, split_top_level_objects, ModelFamily,
    NeuralModel,
};
use crate::neat::NeatGenome;
use crate::providers::{
    extract_json_bool_for_key, extract_json_number_for_key, extract_json_string_for_key,
    json_escape,
};
use crate::self_research::{LimitationDiagnosis, LimitationKind, ResearchMemoryEntry};
use crate::shinka_evolve::{SearchPolicyProgram, ShinkaArchive};
use crate::unseen_bench::UnseenSuiteScores;

/// Canonical set of 7 autonomous self-improvement operators tracked by UCB1.
pub const CORE_OPERATORS: [&str; 7] = [
    "gromo_svd_growth",
    "arch_mutate_moe",
    "arch_mutate_conv1d",
    "arch_mutate_residual_mlp",
    "neat_topology_continuation",
    "avalanche_ewc_replay",
    "shinka_policy_continuation",
];

/// Empirical performance statistics for one autonomous evolution operator.
#[derive(Clone, Debug)]
pub struct OperatorStat {
    pub name: String,
    pub attempts: usize,
    pub verified_wins: usize,
    pub total_unseen_gain: f64,
}

impl OperatorStat {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            attempts: 0,
            verified_wins: 0,
            total_unseen_gain: 0.0,
        }
    }

    pub fn win_rate(&self) -> f64 {
        if self.attempts == 0 {
            0.0
        } else {
            self.verified_wins as f64 / self.attempts as f64
        }
    }

    /// Upper Confidence Bound (UCB1) balancing verified unseen win rate + gain against exploration.
    pub fn ucb1_score(&self, total_trials: usize) -> f64 {
        if self.attempts == 0 {
            return 2.0;
        }
        let n = self.attempts as f64;
        let win_rate = self.verified_wins as f64 / n;
        let avg_gain = (self.total_unseen_gain / n).clamp(-0.5, 1.0);
        let exploit = 0.60 * win_rate + 0.40 * (0.5 + avg_gain).clamp(0.0, 1.0);
        let explore = 0.70 * ((((total_trials.max(1) as f64).ln() + 1.0) / n).max(0.0)).sqrt();
        let sc = exploit + explore;
        if sc.is_finite() { sc } else { 0.5 }
    }
}

/// Recursive meta-learning policy that adapts operator selection & search hyperparameters
/// across generations from verified independent unseen outcomes.
#[derive(Clone, Debug)]
pub struct MetaEvolutionPolicy {
    pub operator_stats: Vec<OperatorStat>,
    pub gromo_add_neurons: usize,
    pub ewc_lambda: f64,
    pub neat_gens_per_cycle: usize,
    pub shinka_iters_per_cycle: usize,
    pub swarm_passes: usize,
    pub preferred_general_family: ModelFamily,
}

impl Default for MetaEvolutionPolicy {
    fn default() -> Self {
        Self::default_policy()
    }
}

impl MetaEvolutionPolicy {
    pub fn default_policy() -> Self {
        Self {
            operator_stats: CORE_OPERATORS
                .iter()
                .map(|&name| OperatorStat::new(name))
                .collect(),
            gromo_add_neurons: 4,
            ewc_lambda: 0.35,
            neat_gens_per_cycle: 5,
            shinka_iters_per_cycle: 5,
            swarm_passes: 3,
            preferred_general_family: ModelFamily::Moe,
        }
    }

    pub fn clamp_bounds(&mut self) {
        self.gromo_add_neurons = self.gromo_add_neurons.clamp(2, 8);
        self.ewc_lambda = if self.ewc_lambda.is_finite() {
            self.ewc_lambda.clamp(0.15, 1.20)
        } else {
            0.35
        };
        self.neat_gens_per_cycle = self.neat_gens_per_cycle.clamp(4, 10);
        self.shinka_iters_per_cycle = self.shinka_iters_per_cycle.clamp(4, 10);
        self.swarm_passes = self.swarm_passes.clamp(2, 5);
        // Ensure all 7 core operators exist.
        for &op in &CORE_OPERATORS {
            if !self.operator_stats.iter().any(|s| s.name == op) {
                self.operator_stats.push(OperatorStat::new(op));
            }
        }
    }

    pub fn total_trials(&self) -> usize {
        self.operator_stats
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.attempts))
    }

    pub fn operator_ucb1(&self, name: &str) -> f64 {
        let total = self.total_trials();
        self.operator_stats
            .iter()
            .find(|s| s.name == name)
            .map_or(1.0, |s| s.ucb1_score(total))
    }

    /// Records the empirical result of testing `operator` on the inner-validation split.
    pub fn record_experiment_outcome(&mut self, operator: &str, promoted: bool, val_delta: f64) {
        let delta = if val_delta.is_finite() {
            val_delta
        } else {
            0.0
        };
        if let Some(stat) = self.operator_stats.iter_mut().find(|s| s.name == operator) {
            stat.attempts = stat.attempts.saturating_add(1);
            if promoted {
                stat.verified_wins = stat.verified_wins.saturating_add(1).min(stat.attempts);
            }
            stat.total_unseen_gain += delta;
        } else {
            self.operator_stats.push(OperatorStat {
                name: operator.to_string(),
                attempts: 1,
                verified_wins: usize::from(promoted),
                total_unseen_gain: delta,
            });
        }
    }

    /// Recursively adapts meta-hyperparameters after a completed generation based on
    /// diagnosed limitations and verified unseen promotion outcomes.
    pub fn adapt_after_generation(
        &mut self,
        diagnoses: &[LimitationDiagnosis],
        promoted_count: usize,
    ) {
        // 1. Adapt Avalanche EWC lambda when catastrophic forgetting is diagnosed.
        if let Some(f_diag) = diagnoses
            .iter()
            .find(|d| d.kind == LimitationKind::CatastrophicForgetting)
        {
            if f_diag.severity >= 0.18 {
                self.ewc_lambda = (self.ewc_lambda + 0.14).clamp(0.15, 1.20);
            } else {
                self.ewc_lambda = (self.ewc_lambda + 0.06).clamp(0.15, 1.20);
            }
        } else {
            // Gently relax penalty if forgetting is already near zero so plasticity remains high.
            self.ewc_lambda = (self.ewc_lambda - 0.03).clamp(0.15, 1.20);
        }

        // 2. Adapt GroMo growth step width based on empirical GroMo promotion rate.
        if let Some(gromo_stat) = self
            .operator_stats
            .iter()
            .find(|s| s.name == "gromo_svd_growth")
        {
            if gromo_stat.attempts >= 2 {
                if gromo_stat.win_rate() >= 0.50 {
                    self.gromo_add_neurons = (self.gromo_add_neurons + 1).clamp(2, 6);
                } else {
                    self.gromo_add_neurons = self.gromo_add_neurons.saturating_sub(1).clamp(2, 6);
                }
            }
        }

        // 3. Adapt NEAT & ShinkaEvolve compute budgets toward persistent bottlenecks.
        if diagnoses
            .iter()
            .any(|d| d.kind == LimitationKind::BtcReducedRoundCeiling && d.severity >= 0.20)
        {
            self.neat_gens_per_cycle = (self.neat_gens_per_cycle + 1).clamp(4, 8);
        }
        if diagnoses
            .iter()
            .any(|d| d.kind == LimitationKind::SearchPolicySelectivityGap && d.severity >= 0.18)
        {
            self.shinka_iters_per_cycle = (self.shinka_iters_per_cycle + 1).clamp(4, 8);
        }

        // 4. Invest deeper Swarm Sort passes if a generation hits a plateau (0 promotions).
        if promoted_count == 0 {
            self.swarm_passes = (self.swarm_passes + 1).clamp(2, 5);
        } else if promoted_count >= 3 && self.swarm_passes > 3 {
            self.swarm_passes -= 1;
        }

        // 5. Update preferred general architecture family from UCB1 comparison.
        let moe_score = self.operator_ucb1("arch_mutate_moe");
        let mlp_score = self.operator_ucb1("arch_mutate_residual_mlp");
        self.preferred_general_family = if moe_score >= mlp_score {
            ModelFamily::Moe
        } else {
            ModelFamily::Mlp
        };

        self.clamp_bounds();
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\n");
        out.push_str(&format!(
            "    \"gromo_add_neurons\": {},\n",
            self.gromo_add_neurons
        ));
        out.push_str(&format!("    \"ewc_lambda\": {:.6},\n", self.ewc_lambda));
        out.push_str(&format!(
            "    \"neat_gens_per_cycle\": {},\n",
            self.neat_gens_per_cycle
        ));
        out.push_str(&format!(
            "    \"shinka_iters_per_cycle\": {},\n",
            self.shinka_iters_per_cycle
        ));
        out.push_str(&format!("    \"swarm_passes\": {},\n", self.swarm_passes));
        out.push_str(&format!(
            "    \"preferred_general_family\": \"{}\",\n",
            self.preferred_general_family.name()
        ));
        out.push_str("    \"operator_stats\": [\n");
        for (idx, st) in self.operator_stats.iter().enumerate() {
            let comma = if idx + 1 < self.operator_stats.len() { "," } else { "" };
            out.push_str(&format!(
                "      {{\"name\": \"{}\", \"attempts\": {}, \"verified_wins\": {}, \"total_unseen_gain\": {:.6}}}{comma}\n",
                json_escape(&st.name),
                st.attempts,
                st.verified_wins,
                st.total_unseen_gain
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  }");
        out
    }

    pub fn from_json(obj: &str) -> Result<Self, String> {
        let parse_bounded = |src: &str, key: &str, max_v: f64, default: usize| -> Result<usize, String> {
            match extract_json_number_for_key(src, key) {
                Some(v) if v.is_finite() && (0.0..=max_v).contains(&v) => Ok(v.round() as usize),
                Some(v) => Err(format!("meta_policy JSON field '{key}' out of bounds: {v}")),
                None => Ok(default),
            }
        };

        let mut policy = Self::default_policy();
        policy.gromo_add_neurons = parse_bounded(obj, "gromo_add_neurons", 64.0, policy.gromo_add_neurons)?;
        if let Some(v) = extract_json_number_for_key(obj, "ewc_lambda") {
            if !v.is_finite() || v < 0.0 || v > 100.0 {
                return Err(format!("meta_policy JSON 'ewc_lambda' out of bounds: {v}"));
            }
            policy.ewc_lambda = v;
        }
        policy.neat_gens_per_cycle =
            parse_bounded(obj, "neat_gens_per_cycle", 1000.0, policy.neat_gens_per_cycle)?;
        policy.shinka_iters_per_cycle =
            parse_bounded(obj, "shinka_iters_per_cycle", 1000.0, policy.shinka_iters_per_cycle)?;
        policy.swarm_passes = parse_bounded(obj, "swarm_passes", 100.0, policy.swarm_passes)?;
        if let Some(fam_s) = extract_json_string_for_key(obj, "preferred_general_family") {
            if let Ok(f) = ModelFamily::from_str(&fam_s) {
                policy.preferred_general_family = f;
            }
        }
        if let Some(stats_sec) = extract_json_bracket_section(obj, "\"operator_stats\"", '[', ']') {
            let mut loaded = Vec::new();
            for s_obj in split_top_level_objects(stats_sec) {
                if let Some(name) = extract_json_string_for_key(s_obj, "name") {
                    let attempts = parse_bounded(s_obj, "attempts", 1_000_000_000.0, 0)?;
                    let raw_wins = parse_bounded(s_obj, "verified_wins", 1_000_000_000.0, 0)?;
                    let verified_wins = raw_wins.min(attempts);
                    let total_unseen_gain = extract_json_number_for_key(s_obj, "total_unseen_gain")
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.0)
                        .clamp(-1e6, 1e6);
                    loaded.push(OperatorStat {
                        name,
                        attempts,
                        verified_wins,
                        total_unseen_gain,
                    });
                }
            }
            if !loaded.is_empty() {
                policy.operator_stats = loaded;
            }
        }
        policy.clamp_bounds();
        Ok(policy)
    }
}

/// Complete serializable telemetry for a single completed generation.
#[derive(Clone, Debug)]
pub struct GenerationRecord {
    pub generation: usize,
    pub timestamp_label: String,
    pub unseen_scores: UnseenSuiteScores,
    pub novel_unseen_acc: f64,
    pub diagnoses_summary: Vec<String>,
    pub research_queries: Vec<String>,
    pub experiments_tested: usize,
    pub promotions_accepted: usize,
    pub rejections_logged: usize,
    pub manifold_arch: String,
    pub bitlogic_arch: String,
    pub waveforms_arch: String,
    pub btc_arch: String,
    pub shinka_champion_name: String,
    pub btc_blocks_verified: usize,
    pub btc_avg_attempts: f64,
    pub bf_avg_attempts: f64,
    pub elapsed_ms: f64,
}

impl GenerationRecord {
    pub fn to_json(&self) -> String {
        let s = &self.unseen_scores;
        let mut out = String::with_capacity(2048);
        out.push_str("{\n");
        out.push_str(&format!("  \"generation\": {},\n", self.generation));
        out.push_str(&format!(
            "  \"timestamp_label\": \"{}\",\n",
            json_escape(&self.timestamp_label)
        ));
        out.push_str(&format!(
            "  \"novel_unseen_acc\": {:.6},\n",
            self.novel_unseen_acc
        ));
        out.push_str(&format!(
            "  \"experiments_tested\": {},\n",
            self.experiments_tested
        ));
        out.push_str(&format!(
            "  \"promotions_accepted\": {},\n",
            self.promotions_accepted
        ));
        out.push_str(&format!(
            "  \"rejections_logged\": {},\n",
            self.rejections_logged
        ));
        out.push_str(&format!(
            "  \"manifold_arch\": \"{}\",\n",
            json_escape(&self.manifold_arch)
        ));
        out.push_str(&format!(
            "  \"bitlogic_arch\": \"{}\",\n",
            json_escape(&self.bitlogic_arch)
        ));
        out.push_str(&format!(
            "  \"waveforms_arch\": \"{}\",\n",
            json_escape(&self.waveforms_arch)
        ));
        out.push_str(&format!(
            "  \"btc_arch\": \"{}\",\n",
            json_escape(&self.btc_arch)
        ));
        out.push_str(&format!(
            "  \"shinka_champion_name\": \"{}\",\n",
            json_escape(&self.shinka_champion_name)
        ));
        out.push_str(&format!(
            "  \"btc_blocks_verified\": {},\n",
            self.btc_blocks_verified
        ));
        out.push_str(&format!(
            "  \"btc_avg_attempts\": {:.2},\n",
            self.btc_avg_attempts
        ));
        out.push_str(&format!(
            "  \"bf_avg_attempts\": {:.2},\n",
            self.bf_avg_attempts
        ));
        out.push_str(&format!("  \"elapsed_ms\": {:.3},\n", self.elapsed_ms));
        out.push_str(&format!(
            "  \"diagnoses_summary\": {},\n",
            fmt_string_array_json(&self.diagnoses_summary)
        ));
        out.push_str(&format!(
            "  \"research_queries\": {},\n",
            fmt_string_array_json(&self.research_queries)
        ));
        out.push_str("  \"unseen_scores\": {\n");
        out.push_str(&format!(
            "    \"manifold_unseen_acc\": {:.6},\n",
            s.manifold_unseen_acc
        ));
        out.push_str(&format!(
            "    \"manifold_unseen_loss\": {:.6},\n",
            s.manifold_unseen_loss
        ));
        out.push_str(&format!(
            "    \"bitlogic_unseen_acc\": {:.6},\n",
            s.bitlogic_unseen_acc
        ));
        out.push_str(&format!(
            "    \"bitlogic_unseen_loss\": {:.6},\n",
            s.bitlogic_unseen_loss
        ));
        out.push_str(&format!(
            "    \"waveforms_unseen_acc\": {:.6},\n",
            s.waveforms_unseen_acc
        ));
        out.push_str(&format!(
            "    \"waveforms_unseen_loss\": {:.6},\n",
            s.waveforms_unseen_loss
        ));
        out.push_str(&format!(
            "    \"btc_r4_neural_unseen_acc\": {:.6},\n",
            s.btc_r4_neural_unseen_acc
        ));
        out.push_str(&format!(
            "    \"btc_r4_neural_unseen_loss\": {:.6},\n",
            s.btc_r4_neural_unseen_loss
        ));
        out.push_str(&format!(
            "    \"btc_r4_neat_unseen_acc\": {:.6},\n",
            s.btc_r4_neat_unseen_acc
        ));
        out.push_str(&format!(
            "    \"btc_r4_neat_unseen_loss\": {:.6},\n",
            s.btc_r4_neat_unseen_loss
        ));
        out.push_str(&format!(
            "    \"shinka_unseen_hit_rate\": {:.6},\n",
            s.shinka_unseen_hit_rate
        ));
        out.push_str(&format!(
            "    \"shinka_unseen_enrichment\": {:.6},\n",
            s.shinka_unseen_enrichment
        ));
        out.push_str(&format!(
            "    \"avalanche_avg_accuracy\": {:.6},\n",
            s.avalanche_avg_accuracy
        ));
        out.push_str(&format!(
            "    \"avalanche_avg_forgetting\": {:.6},\n",
            s.avalanche_avg_forgetting
        ));
        out.push_str(&format!(
            "    \"avalanche_forgetting_reduction\": {:.6},\n",
            s.avalanche_forgetting_reduction
        ));
        out.push_str(&format!(
            "    \"avalanche_bwt\": {:.6},\n",
            s.avalanche_bwt
        ));
        out.push_str(&format!(
            "    \"full64_blocks_verified\": {},\n",
            s.full64_blocks_verified
        ));
        out.push_str(&format!(
            "    \"full64_avg_attempts\": {:.2},\n",
            s.full64_avg_attempts
        ));
        out.push_str(&format!(
            "    \"full64_bf_avg_attempts\": {:.2},\n",
            s.full64_bf_avg_attempts
        ));
        out.push_str(&format!(
            "    \"full64_hashes_per_sec\": {:.2},\n",
            s.full64_hashes_per_sec
        ));
        out.push_str(&format!(
            "    \"full64_bf_hashes_per_sec\": {:.2},\n",
            s.full64_bf_hashes_per_sec
        ));
        out.push_str(&format!(
            "    \"composite_unseen_score\": {:.6}\n",
            s.composite_unseen_score
        ));
        out.push_str("  }\n");
        out.push_str("}");
        out
    }

    pub fn from_json(obj: &str) -> Result<Self, String> {
        let generation = extract_json_number_for_key(obj, "generation")
            .ok_or_else(|| "generation record missing 'generation'".to_string())?
            .max(0.0)
            .round() as usize;
        let timestamp_label = extract_json_string_for_key(obj, "timestamp_label")
            .unwrap_or_else(|| format!("gen-{generation:04}"));
        let novel_unseen_acc = extract_json_number_for_key(obj, "novel_unseen_acc").unwrap_or(0.0);
        let experiments_tested = extract_json_number_for_key(obj, "experiments_tested")
            .unwrap_or(0.0)
            .max(0.0)
            .round() as usize;
        let promotions_accepted = extract_json_number_for_key(obj, "promotions_accepted")
            .unwrap_or(0.0)
            .max(0.0)
            .round() as usize;
        let rejections_logged = extract_json_number_for_key(obj, "rejections_logged")
            .unwrap_or(0.0)
            .max(0.0)
            .round() as usize;
        let manifold_arch =
            extract_json_string_for_key(obj, "manifold_arch").unwrap_or_default();
        let bitlogic_arch =
            extract_json_string_for_key(obj, "bitlogic_arch").unwrap_or_default();
        let waveforms_arch =
            extract_json_string_for_key(obj, "waveforms_arch").unwrap_or_default();
        let btc_arch = extract_json_string_for_key(obj, "btc_arch").unwrap_or_default();
        let shinka_champion_name =
            extract_json_string_for_key(obj, "shinka_champion_name").unwrap_or_default();
        let btc_blocks_verified = extract_json_number_for_key(obj, "btc_blocks_verified")
            .unwrap_or(0.0)
            .max(0.0)
            .round() as usize;
        let btc_avg_attempts =
            extract_json_number_for_key(obj, "btc_avg_attempts").unwrap_or(0.0);
        let bf_avg_attempts = extract_json_number_for_key(obj, "bf_avg_attempts").unwrap_or(0.0);
        let elapsed_ms = extract_json_number_for_key(obj, "elapsed_ms").unwrap_or(0.0);
        let diagnoses_summary =
            extract_json_string_array(obj, "\"diagnoses_summary\"").unwrap_or_default();
        let research_queries =
            extract_json_string_array(obj, "\"research_queries\"").unwrap_or_default();

        let sc_obj = extract_json_bracket_section(obj, "\"unseen_scores\"", '{', '}')
            .ok_or_else(|| "generation record missing 'unseen_scores'".to_string())?;
        let mut unseen_scores = UnseenSuiteScores {
            manifold_unseen_acc: extract_json_number_for_key(sc_obj, "manifold_unseen_acc")
                .unwrap_or(0.0),
            manifold_unseen_loss: extract_json_number_for_key(sc_obj, "manifold_unseen_loss")
                .unwrap_or(1.0),
            bitlogic_unseen_acc: extract_json_number_for_key(sc_obj, "bitlogic_unseen_acc")
                .unwrap_or(0.0),
            bitlogic_unseen_loss: extract_json_number_for_key(sc_obj, "bitlogic_unseen_loss")
                .unwrap_or(1.0),
            waveforms_unseen_acc: extract_json_number_for_key(sc_obj, "waveforms_unseen_acc")
                .unwrap_or(0.0),
            waveforms_unseen_loss: extract_json_number_for_key(sc_obj, "waveforms_unseen_loss")
                .unwrap_or(1.0),
            btc_r4_neural_unseen_acc: extract_json_number_for_key(
                sc_obj,
                "btc_r4_neural_unseen_acc",
            )
            .unwrap_or(0.0),
            btc_r4_neural_unseen_loss: extract_json_number_for_key(
                sc_obj,
                "btc_r4_neural_unseen_loss",
            )
            .unwrap_or(1.0),
            btc_r4_neat_unseen_acc: extract_json_number_for_key(sc_obj, "btc_r4_neat_unseen_acc")
                .unwrap_or(0.0),
            btc_r4_neat_unseen_loss: extract_json_number_for_key(
                sc_obj,
                "btc_r4_neat_unseen_loss",
            )
            .unwrap_or(1.0),
            shinka_unseen_hit_rate: extract_json_number_for_key(sc_obj, "shinka_unseen_hit_rate")
                .unwrap_or(0.5),
            shinka_unseen_enrichment: extract_json_number_for_key(
                sc_obj,
                "shinka_unseen_enrichment",
            )
            .unwrap_or(1.0),
            avalanche_avg_accuracy: extract_json_number_for_key(sc_obj, "avalanche_avg_accuracy")
                .unwrap_or(0.0),
            avalanche_avg_forgetting: extract_json_number_for_key(
                sc_obj,
                "avalanche_avg_forgetting",
            )
            .unwrap_or(0.0),
            avalanche_forgetting_reduction: extract_json_number_for_key(
                sc_obj,
                "avalanche_forgetting_reduction",
            )
            .unwrap_or(0.0),
            avalanche_bwt: extract_json_number_for_key(sc_obj, "avalanche_bwt").unwrap_or(0.0),
            full64_blocks_verified: extract_json_number_for_key(sc_obj, "full64_blocks_verified")
                .unwrap_or(0.0)
                .max(0.0)
                .round() as usize,
            full64_avg_attempts: extract_json_number_for_key(sc_obj, "full64_avg_attempts")
                .unwrap_or(0.0),
            full64_bf_avg_attempts: extract_json_number_for_key(sc_obj, "full64_bf_avg_attempts")
                .unwrap_or(0.0),
            full64_hashes_per_sec: extract_json_number_for_key(sc_obj, "full64_hashes_per_sec")
                .unwrap_or(0.0),
            full64_bf_hashes_per_sec: extract_json_number_for_key(
                sc_obj,
                "full64_bf_hashes_per_sec",
            )
            .unwrap_or(0.0),
            composite_unseen_score: extract_json_number_for_key(sc_obj, "composite_unseen_score")
                .unwrap_or(0.0),
        };
        if unseen_scores.composite_unseen_score <= 0.0 {
            unseen_scores.composite_unseen_score = unseen_scores.compute_composite();
        }

        Ok(Self {
            generation,
            timestamp_label,
            unseen_scores,
            novel_unseen_acc,
            diagnoses_summary,
            research_queries,
            experiments_tested,
            promotions_accepted,
            rejections_logged,
            manifold_arch,
            bitlogic_arch,
            waveforms_arch,
            btc_arch,
            shinka_champion_name,
            btc_blocks_verified,
            btc_avg_attempts,
            bf_avg_attempts,
            elapsed_ms,
        })
    }
}

/// Bundle of all persisted Generation Champions reloaded across processes.
#[derive(Clone, Debug)]
pub struct PersistedChampions {
    pub manifold_model: NeuralModel,
    pub bitlogic_model: NeuralModel,
    pub waveforms_model: NeuralModel,
    pub btc_model: NeuralModel,
    pub neat_champion: NeatGenome,
    pub shinka_archive: ShinkaArchive,
    pub shinka_champion: SearchPolicyProgram,
}

/// Persistent cross-generation knowledge ledger storing all evolutionary state.
///
/// Promotion ratcheting strictly reads `best_inner_*` (inner-validation metrics), while
/// `best_*_unseen_*` and `best_composite_unseen_score` are recorded strictly as read-only
/// independent holdout telemetry.
#[derive(Clone, Debug)]
pub struct KnowledgeLedger {
    pub version: String,
    pub seed: u64,
    pub current_generation: usize,
    // Strictly inner-validation ratcheting benchmarks (zero leakage from unseen holdouts!)
    pub best_inner_manifold_acc: f64,
    pub best_inner_manifold_loss: f64,
    pub best_inner_bitlogic_acc: f64,
    pub best_inner_bitlogic_loss: f64,
    pub best_inner_waveforms_acc: f64,
    pub best_inner_waveforms_loss: f64,
    pub best_inner_btc_neural_acc: f64,
    pub best_inner_btc_neural_loss: f64,
    pub best_inner_btc_neat_acc: f64,
    pub best_inner_btc_neat_loss: f64,
    pub best_inner_shinka_enrichment: f64,
    // Purely read-only independent unseen holdout report metrics
    pub best_composite_unseen_score: f64,
    pub best_manifold_unseen_acc: f64,
    pub best_manifold_unseen_loss: f64,
    pub best_bitlogic_unseen_acc: f64,
    pub best_bitlogic_unseen_loss: f64,
    pub best_waveforms_unseen_acc: f64,
    pub best_waveforms_unseen_loss: f64,
    pub best_btc_neural_unseen_acc: f64,
    pub best_btc_neural_unseen_loss: f64,
    pub best_btc_neat_unseen_acc: f64,
    pub best_btc_neat_unseen_loss: f64,
    pub best_shinka_unseen_enrichment: f64,
    pub best_shinka_champion_id: Option<usize>,
    pub meta_policy: MetaEvolutionPolicy,
    pub research_memory: Vec<ResearchMemoryEntry>,
    pub lessons_learned: Vec<String>,
    pub generation_history: Vec<GenerationRecord>,
}

impl Default for KnowledgeLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl KnowledgeLedger {
    pub fn new() -> Self {
        Self {
            version: "1.0.0".to_string(),
            seed: 42,
            current_generation: 0,
            best_inner_manifold_acc: 0.0,
            best_inner_manifold_loss: f64::INFINITY,
            best_inner_bitlogic_acc: 0.0,
            best_inner_bitlogic_loss: f64::INFINITY,
            best_inner_waveforms_acc: 0.0,
            best_inner_waveforms_loss: f64::INFINITY,
            best_inner_btc_neural_acc: 0.0,
            best_inner_btc_neural_loss: f64::INFINITY,
            best_inner_btc_neat_acc: 0.0,
            best_inner_btc_neat_loss: f64::INFINITY,
            best_inner_shinka_enrichment: 0.0,
            best_composite_unseen_score: 0.0,
            best_manifold_unseen_acc: 0.0,
            best_manifold_unseen_loss: f64::INFINITY,
            best_bitlogic_unseen_acc: 0.0,
            best_bitlogic_unseen_loss: f64::INFINITY,
            best_waveforms_unseen_acc: 0.0,
            best_waveforms_unseen_loss: f64::INFINITY,
            best_btc_neural_unseen_acc: 0.0,
            best_btc_neural_unseen_loss: f64::INFINITY,
            best_btc_neat_unseen_acc: 0.0,
            best_btc_neat_unseen_loss: f64::INFINITY,
            best_shinka_unseen_enrichment: 0.0,
            best_shinka_champion_id: None,
            meta_policy: MetaEvolutionPolicy::default_policy(),
            research_memory: Vec::new(),
            lessons_learned: Vec::new(),
            generation_history: Vec::new(),
        }
    }

    pub fn add_lesson(&mut self, lesson: String) {
        if !lesson.trim().is_empty() {
            self.lessons_learned.push(lesson);
            // Keep ledger compact while retaining latest 80 high-signal lessons.
            if self.lessons_learned.len() > 80 {
                let drop_n = self.lessons_learned.len() - 80;
                self.lessons_learned.drain(0..drop_n);
            }
        }
    }

    pub fn to_json(&self) -> String {
        let safe_loss = |v: f64| if v.is_finite() { v } else { 99.0 };
        let mut out = String::with_capacity(8192);
        out.push_str("{\n");
        out.push_str(&format!("  \"version\": \"{}\",\n", json_escape(&self.version)));
        out.push_str(&format!("  \"seed\": {},\n", self.seed));
        out.push_str(&format!(
            "  \"current_generation\": {},\n",
            self.current_generation
        ));
        out.push_str("  \"best_inner_val_scores\": {\n");
        out.push_str(&format!(
            "    \"manifold_acc\": {:.6},\n",
            self.best_inner_manifold_acc
        ));
        out.push_str(&format!(
            "    \"manifold_loss\": {:.6},\n",
            safe_loss(self.best_inner_manifold_loss)
        ));
        out.push_str(&format!(
            "    \"bitlogic_acc\": {:.6},\n",
            self.best_inner_bitlogic_acc
        ));
        out.push_str(&format!(
            "    \"bitlogic_loss\": {:.6},\n",
            safe_loss(self.best_inner_bitlogic_loss)
        ));
        out.push_str(&format!(
            "    \"waveforms_acc\": {:.6},\n",
            self.best_inner_waveforms_acc
        ));
        out.push_str(&format!(
            "    \"waveforms_loss\": {:.6},\n",
            safe_loss(self.best_inner_waveforms_loss)
        ));
        out.push_str(&format!(
            "    \"btc_neural_acc\": {:.6},\n",
            self.best_inner_btc_neural_acc
        ));
        out.push_str(&format!(
            "    \"btc_neural_loss\": {:.6},\n",
            safe_loss(self.best_inner_btc_neural_loss)
        ));
        out.push_str(&format!(
            "    \"btc_neat_acc\": {:.6},\n",
            self.best_inner_btc_neat_acc
        ));
        out.push_str(&format!(
            "    \"btc_neat_loss\": {:.6},\n",
            safe_loss(self.best_inner_btc_neat_loss)
        ));
        out.push_str(&format!(
            "    \"shinka_enrichment\": {:.6}\n",
            self.best_inner_shinka_enrichment
        ));
        out.push_str("  },\n");
        out.push_str(&format!(
            "  \"best_composite_unseen_score\": {:.6},\n",
            self.best_composite_unseen_score.clamp(0.0, 1.0)
        ));
        out.push_str(&format!(
            "  \"best_manifold_unseen_acc\": {:.6},\n",
            self.best_manifold_unseen_acc
        ));
        out.push_str(&format!(
            "  \"best_manifold_unseen_loss\": {:.6},\n",
            safe_loss(self.best_manifold_unseen_loss)
        ));
        out.push_str(&format!(
            "  \"best_bitlogic_unseen_acc\": {:.6},\n",
            self.best_bitlogic_unseen_acc
        ));
        out.push_str(&format!(
            "  \"best_bitlogic_unseen_loss\": {:.6},\n",
            safe_loss(self.best_bitlogic_unseen_loss)
        ));
        out.push_str(&format!(
            "  \"best_waveforms_unseen_acc\": {:.6},\n",
            self.best_waveforms_unseen_acc
        ));
        out.push_str(&format!(
            "  \"best_waveforms_unseen_loss\": {:.6},\n",
            safe_loss(self.best_waveforms_unseen_loss)
        ));
        out.push_str(&format!(
            "  \"best_btc_neural_unseen_acc\": {:.6},\n",
            self.best_btc_neural_unseen_acc
        ));
        out.push_str(&format!(
            "  \"best_btc_neural_unseen_loss\": {:.6},\n",
            safe_loss(self.best_btc_neural_unseen_loss)
        ));
        out.push_str(&format!(
            "  \"best_btc_neat_unseen_acc\": {:.6},\n",
            self.best_btc_neat_unseen_acc
        ));
        out.push_str(&format!(
            "  \"best_btc_neat_unseen_loss\": {:.6},\n",
            safe_loss(self.best_btc_neat_unseen_loss)
        ));
        out.push_str(&format!(
            "  \"best_shinka_unseen_enrichment\": {:.6},\n",
            self.best_shinka_unseen_enrichment
        ));
        match self.best_shinka_champion_id {
            Some(cid) => out.push_str(&format!("  \"best_shinka_champion_id\": {cid},\n")),
            None => out.push_str("  \"best_shinka_champion_id\": null,\n"),
        }

        out.push_str(&format!("  \"meta_policy\": {},\n", self.meta_policy.to_json()));

        out.push_str("  \"research_memory\": [\n");
        for (idx, m) in self.research_memory.iter().enumerate() {
            let comma = if idx + 1 < self.research_memory.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"generation\": {}, \"domain\": \"{}\", \"operator\": \"{}\", \"query\": \"{}\", \"limitation\": \"{}\", \"source_summary\": \"{}\", \"hypothesis\": \"{}\", \"promoted\": {}, \"unseen_delta\": {:.6}}}{comma}\n",
                m.generation,
                json_escape(&m.domain),
                json_escape(&m.operator),
                json_escape(&m.query),
                json_escape(&m.limitation),
                json_escape(&m.source_summary),
                json_escape(&m.hypothesis),
                m.promoted,
                m.unseen_delta
            ));
        }
        out.push_str("  ],\n");

        out.push_str(&format!(
            "  \"lessons_learned\": {},\n",
            fmt_string_array_json(&self.lessons_learned)
        ));

        out.push_str("  \"generation_history\": [\n");
        for (idx, rec) in self.generation_history.iter().enumerate() {
            let comma = if idx + 1 < self.generation_history.len() { "," } else { "" };
            out.push_str("    ");
            out.push_str(&rec.to_json().replace('\n', "\n    "));
            out.push_str(&format!("{comma}\n"));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let mut ledger = Self::new();
        if let Some(v) = extract_json_string_for_key(json, "version") {
            ledger.version = v;
        }
        if let Some(s) = extract_json_number_for_key(json, "seed") {
            if !s.is_finite() || s < 0.0 || s > 9_007_199_254_740_991.0 {
                return Err(format!("knowledge ledger JSON 'seed' out of bounds: {s}"));
            }
            ledger.seed = s.round() as u64;
        }
        let cg = extract_json_number_for_key(json, "current_generation")
            .ok_or_else(|| "knowledge ledger JSON missing 'current_generation'".to_string())?;
        if !cg.is_finite() || !(0.0..=1_000_000.0).contains(&cg) {
            return Err(format!(
                "knowledge ledger JSON 'current_generation' out of bounds: {cg}"
            ));
        }
        ledger.current_generation = cg.round() as usize;

        if let Some(iv_sec) =
            extract_json_bracket_section(json, "\"best_inner_val_scores\"", '{', '}')
        {
            ledger.best_inner_manifold_acc =
                extract_json_number_for_key(iv_sec, "manifold_acc").unwrap_or(0.0).clamp(0.0, 1.0);
            ledger.best_inner_manifold_loss =
                extract_json_number_for_key(iv_sec, "manifold_loss").unwrap_or(99.0);
            ledger.best_inner_bitlogic_acc =
                extract_json_number_for_key(iv_sec, "bitlogic_acc").unwrap_or(0.0).clamp(0.0, 1.0);
            ledger.best_inner_bitlogic_loss =
                extract_json_number_for_key(iv_sec, "bitlogic_loss").unwrap_or(99.0);
            ledger.best_inner_waveforms_acc =
                extract_json_number_for_key(iv_sec, "waveforms_acc").unwrap_or(0.0).clamp(0.0, 1.0);
            ledger.best_inner_waveforms_loss =
                extract_json_number_for_key(iv_sec, "waveforms_loss").unwrap_or(99.0);
            ledger.best_inner_btc_neural_acc =
                extract_json_number_for_key(iv_sec, "btc_neural_acc").unwrap_or(0.0).clamp(0.0, 1.0);
            ledger.best_inner_btc_neural_loss =
                extract_json_number_for_key(iv_sec, "btc_neural_loss").unwrap_or(99.0);
            ledger.best_inner_btc_neat_acc =
                extract_json_number_for_key(iv_sec, "btc_neat_acc").unwrap_or(0.0).clamp(0.0, 1.0);
            ledger.best_inner_btc_neat_loss =
                extract_json_number_for_key(iv_sec, "btc_neat_loss").unwrap_or(99.0);
            ledger.best_inner_shinka_enrichment =
                extract_json_number_for_key(iv_sec, "shinka_enrichment").unwrap_or(0.0).clamp(0.0, 2.5);
        }

        ledger.best_composite_unseen_score =
            extract_json_number_for_key(json, "best_composite_unseen_score")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
        ledger.best_manifold_unseen_acc =
            extract_json_number_for_key(json, "best_manifold_unseen_acc").unwrap_or(0.0).clamp(0.0, 1.0);
        ledger.best_manifold_unseen_loss =
            extract_json_number_for_key(json, "best_manifold_unseen_loss").unwrap_or(99.0);
        ledger.best_bitlogic_unseen_acc =
            extract_json_number_for_key(json, "best_bitlogic_unseen_acc").unwrap_or(0.0).clamp(0.0, 1.0);
        ledger.best_bitlogic_unseen_loss =
            extract_json_number_for_key(json, "best_bitlogic_unseen_loss").unwrap_or(99.0);
        ledger.best_waveforms_unseen_acc =
            extract_json_number_for_key(json, "best_waveforms_unseen_acc").unwrap_or(0.0).clamp(0.0, 1.0);
        ledger.best_waveforms_unseen_loss =
            extract_json_number_for_key(json, "best_waveforms_unseen_loss").unwrap_or(99.0);
        ledger.best_btc_neural_unseen_acc =
            extract_json_number_for_key(json, "best_btc_neural_unseen_acc").unwrap_or(0.0).clamp(0.0, 1.0);
        ledger.best_btc_neural_unseen_loss =
            extract_json_number_for_key(json, "best_btc_neural_unseen_loss").unwrap_or(99.0);
        ledger.best_btc_neat_unseen_acc =
            extract_json_number_for_key(json, "best_btc_neat_unseen_acc").unwrap_or(0.0).clamp(0.0, 1.0);
        ledger.best_btc_neat_unseen_loss =
            extract_json_number_for_key(json, "best_btc_neat_unseen_loss").unwrap_or(99.0);
        ledger.best_shinka_unseen_enrichment =
            extract_json_number_for_key(json, "best_shinka_unseen_enrichment").unwrap_or(0.0).clamp(0.0, 2.5);
        ledger.best_shinka_champion_id = match extract_json_number_for_key(json, "best_shinka_champion_id") {
            Some(v) if v.is_finite() && (0.0..=1_000_000_000.0).contains(&v) => {
                Some(v.round() as usize)
            }
            Some(v) => {
                return Err(format!(
                    "knowledge ledger JSON 'best_shinka_champion_id' out of bounds: {v}"
                ));
            }
            None => None,
        };

        if let Some(mp_sec) = extract_json_bracket_section(json, "\"meta_policy\"", '{', '}') {
            ledger.meta_policy = MetaEvolutionPolicy::from_json(mp_sec)?;
        }

        if let Some(rm_sec) = extract_json_bracket_section(json, "\"research_memory\"", '[', ']') {
            for obj in split_top_level_objects(rm_sec) {
                let gen_f = extract_json_number_for_key(obj, "generation").unwrap_or(0.0);
                if !gen_f.is_finite() || !(0.0..=1_000_000.0).contains(&gen_f) {
                    return Err(format!("research_memory 'generation' out of bounds: {gen_f}"));
                }
                let generation = gen_f.round() as usize;
                let domain = extract_json_string_for_key(obj, "domain").unwrap_or_default();
                let operator = extract_json_string_for_key(obj, "operator").unwrap_or_default();
                let query = extract_json_string_for_key(obj, "query").unwrap_or_default();
                let limitation = extract_json_string_for_key(obj, "limitation").unwrap_or_default();
                let source_summary =
                    extract_json_string_for_key(obj, "source_summary").unwrap_or_default();
                let hypothesis = extract_json_string_for_key(obj, "hypothesis").unwrap_or_default();
                let promoted = extract_json_bool_for_key(obj, "promoted").unwrap_or(false);
                let unseen_delta = extract_json_number_for_key(obj, "unseen_delta")
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                ledger.research_memory.push(ResearchMemoryEntry {
                    generation,
                    domain,
                    operator,
                    query,
                    limitation,
                    source_summary,
                    hypothesis,
                    promoted,
                    unseen_delta,
                });
            }
        }

        if let Some(lessons) = extract_json_string_array(json, "\"lessons_learned\"") {
            ledger.lessons_learned = lessons;
        }

        if let Some(gh_sec) = extract_json_bracket_section(json, "\"generation_history\"", '[', ']')
        {
            let mut prev_gen = 0usize;
            for obj in split_top_level_objects(gh_sec) {
                let rec = GenerationRecord::from_json(obj)?;
                if rec.generation == 0 || rec.generation <= prev_gen || rec.generation > 1_000_000 {
                    return Err(format!(
                        "knowledge ledger generation_history is non-monotonic or invalid: gen {} after {}",
                        rec.generation, prev_gen
                    ));
                }
                prev_gen = rec.generation;
                ledger.generation_history.push(rec);
            }
            if let Some(last) = ledger.generation_history.last() {
                if last.generation > ledger.current_generation {
                    return Err(format!(
                        "knowledge ledger generation_history max ({}) exceeds current_generation ({})",
                        last.generation, ledger.current_generation
                    ));
                }
            }
        }

        Ok(ledger)
    }

    /// Loads persisted [`KnowledgeLedger`] and all champion artifacts from `state_dir` if
    /// present, validating expected domain `(input_dim, num_classes)` shapes cleanly, or
    /// initializes a fresh Generation 0 ledger if `state_dir` has no prior state.
    pub fn load_or_init(state_dir: &Path) -> Result<(Self, Option<PersistedChampions>), String> {
        let ledger_path = state_dir.join("knowledge_ledger.json");
        if !ledger_path.exists() {
            return Ok((Self::new(), None));
        }
        let raw_ledger = fs::read_to_string(&ledger_path)
            .map_err(|e| format!("failed to read '{}': {e}", ledger_path.display()))?;
        let ledger = Self::from_json(&raw_ledger)?;

        if ledger.current_generation == 0 {
            return Ok((ledger, None));
        }

        let load_model = |filename: &str, exp_in: usize, exp_out: usize| -> Result<NeuralModel, String> {
            let p = state_dir.join(filename);
            let txt = fs::read_to_string(&p)
                .map_err(|e| format!("failed to read champion '{}': {e}", p.display()))?;
            let model = NeuralModel::from_json(&txt)
                .map_err(|e| format!("failed to parse champion '{}': {e}", p.display()))?;
            if model.input_dim != exp_in || model.num_classes != exp_out {
                return Err(format!(
                    "champion '{}' dimension mismatch: got ({}->{}) expected ({exp_in}->{exp_out})",
                    p.display(),
                    model.input_dim,
                    model.num_classes
                ));
            }
            Ok(model)
        };

        let manifold_model = load_model("manifold_champion.json", 2, 3)?;
        let bitlogic_model = load_model("bitlogic_champion.json", 5, 4)?;
        let waveforms_model = load_model("waveforms_champion.json", 16, 4)?;
        let btc_model = load_model("btc_champion_model.json", crate::btc_pow::BTC_POW_FEATURE_DIM, 2)?;

        let neat_path = state_dir.join("neat_champion_genome.json");
        let neat_txt = fs::read_to_string(&neat_path)
            .map_err(|e| format!("failed to read '{}': {e}", neat_path.display()))?;
        let neat_champion = NeatGenome::from_json(&neat_txt)
            .map_err(|e| format!("failed to parse '{}': {e}", neat_path.display()))?;
        if neat_champion.input_dim != crate::btc_pow::BTC_POW_FEATURE_DIM
            || neat_champion.output_dim != 1
        {
            return Err(format!(
                "champion '{}' dimension mismatch: got ({}->{}) expected ({}->1)",
                neat_path.display(),
                neat_champion.input_dim,
                neat_champion.output_dim,
                crate::btc_pow::BTC_POW_FEATURE_DIM
            ));
        }

        let shinka_path = state_dir.join("shinka_archive.json");
        let shinka_txt = fs::read_to_string(&shinka_path)
            .map_err(|e| format!("failed to read '{}': {e}", shinka_path.display()))?;
        let shinka_archive = ShinkaArchive::from_json(&shinka_txt)
            .map_err(|e| format!("failed to parse '{}': {e}", shinka_path.display()))?;

        // Restore the exact inner-val-ratcheted ShinkaEvolve champion by ID if present in archive.
        let shinka_champion = ledger
            .best_shinka_champion_id
            .and_then(|cid| {
                shinka_archive
                    .islands
                    .iter()
                    .flat_map(|isl| isl.iter())
                    .find(|p| p.id == cid)
                    .cloned()
            })
            .or_else(|| shinka_archive.champion().cloned())
            .ok_or_else(|| "persisted shinka_archive.json contains no policies".to_string())?;

        Ok((
            ledger,
            Some(PersistedChampions {
                manifold_model,
                bitlogic_model,
                waveforms_model,
                btc_model,
                neat_champion,
                shinka_archive,
                shinka_champion,
            }),
        ))
    }

    /// Persists all champion models/genomes/archives and reports atomically via `.tmp` + rename
    /// FIRST, and commits `knowledge_ledger.json` atomically LAST so crash-recovery never leaves
    /// an advanced ledger referencing stale champion files.
    pub fn save_all(
        &self,
        state_dir: &Path,
        champions: &PersistedChampions,
        latest_gen_report_json: &str,
    ) -> Result<(), String> {
        fs::create_dir_all(state_dir)
            .map_err(|e| format!("failed to create state dir '{}': {e}", state_dir.display()))?;
        let gen_dir = state_dir.join(format!("gen_{:04}", self.current_generation));
        fs::create_dir_all(&gen_dir)
            .map_err(|e| format!("failed to create gen dir '{}': {e}", gen_dir.display()))?;

        let atomic_write = |path: &Path, content: &str| -> Result<(), String> {
            let mut tmp_name = path
                .file_name()
                .map(|s| s.to_os_string())
                .unwrap_or_default();
            tmp_name.push(".tmp");
            let tmp_path = path.with_file_name(tmp_name);
            fs::write(&tmp_path, content)
                .map_err(|e| format!("failed to write tmp '{}': {e}", tmp_path.display()))?;
            fs::rename(&tmp_path, path)
                .map_err(|e| format!("failed to rename '{}' -> '{}': {e}", tmp_path.display(), path.display()))
        };

        // 1. Commit all champion artifacts, snapshot, and markdown report FIRST.
        atomic_write(
            &state_dir.join("manifold_champion.json"),
            &champions.manifold_model.to_json(),
        )?;
        atomic_write(
            &state_dir.join("bitlogic_champion.json"),
            &champions.bitlogic_model.to_json(),
        )?;
        atomic_write(
            &state_dir.join("waveforms_champion.json"),
            &champions.waveforms_model.to_json(),
        )?;
        atomic_write(
            &state_dir.join("btc_champion_model.json"),
            &champions.btc_model.to_json(),
        )?;
        atomic_write(
            &state_dir.join("neat_champion_genome.json"),
            &champions.neat_champion.to_json(),
        )?;
        atomic_write(
            &state_dir.join("shinka_archive.json"),
            &champions.shinka_archive.to_json(),
        )?;
        atomic_write(
            &gen_dir.join("generation_report.json"),
            latest_gen_report_json,
        )?;
        atomic_write(
            &state_dir.join("unseen_benchmark_report.md"),
            &self.render_markdown_report(champions),
        )?;

        // 2. Commit `knowledge_ledger.json` LAST as the atomic generation commit point.
        atomic_write(&state_dir.join("knowledge_ledger.json"), &self.to_json())?;
        Ok(())
    }

    /// Renders a clean Markdown report covering all generations `1..=current_generation`,
    /// champion architectures, recursive MetaEvolutionPolicy UCB1 scores, and lessons learned.
    pub fn render_markdown_report(&self, champions: &PersistedChampions) -> String {
        let mut md = String::with_capacity(4096);
        md.push_str("# `swarm-sort v1.0.0` — Autonomous Cross-Generation Unseen Benchmark Report\n\n");
        md.push_str(&format!(
            "- **Current Generation:** `{}`\n",
            self.current_generation
        ));
        md.push_str(&format!(
            "- **Best Composite Unseen Score:** `{:.4}`\n",
            self.best_composite_unseen_score
        ));
        md.push_str("- **Zero-Leakage Guarantee:** All unseen benchmarks use disjoint seeds; Bitcoin `R=4` training/evolution uses `(nonce & 0x8000_0000) == 0` while Independent Unseen Validation uses `(nonce & 0x8000_0000) != 0`.\n\n");

        md.push_str("## Cross-Generation Unseen Progression\n\n");
        md.push_str("| Gen | Manifold | BitLogic | Waveforms | BTC R=4 NN | BTC NEAT | Shinka Unseen | Aval Forg | Novel Unseen | Composite | Promoted | BTC 64r Blocks |\n");
        md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for rec in &self.generation_history {
            let s = &rec.unseen_scores;
            md.push_str(&format!(
                "| {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.2}x | {:.1}% | {:.1}% | **{:.4}** | {}/{} | {} |\n",
                rec.generation,
                s.manifold_unseen_acc * 100.0,
                s.bitlogic_unseen_acc * 100.0,
                s.waveforms_unseen_acc * 100.0,
                s.btc_r4_neural_unseen_acc * 100.0,
                s.btc_r4_neat_unseen_acc * 100.0,
                s.shinka_unseen_enrichment,
                s.avalanche_avg_forgetting * 100.0,
                rec.novel_unseen_acc * 100.0,
                s.composite_unseen_score,
                rec.promotions_accepted,
                rec.experiments_tested,
                rec.btc_blocks_verified
            ));
        }

        md.push_str("\n## Persisted Generation Champions\n\n");
        md.push_str(&format!(
            "- **Manifold (`Spirals`):** `{}` ({} params) — Unseen `{:.1}%`\n",
            champions.manifold_model.architecture_summary(),
            champions.manifold_model.param_count(),
            self.best_manifold_unseen_acc * 100.0
        ));
        md.push_str(&format!(
            "- **BitLogic (`5-bit`):** `{}` ({} params) — Unseen `{:.1}%`\n",
            champions.bitlogic_model.architecture_summary(),
            champions.bitlogic_model.param_count(),
            self.best_bitlogic_unseen_acc * 100.0
        ));
        md.push_str(&format!(
            "- **Waveforms (`16-step`):** `{}` ({} params) — Unseen `{:.1}%`\n",
            champions.waveforms_model.architecture_summary(),
            champions.waveforms_model.param_count(),
            self.best_waveforms_unseen_acc * 100.0
        ));
        md.push_str(&format!(
            "- **Bitcoin `R=4` Neural Core:** `{}` ({} params) — Unseen `{:.1}%`\n",
            champions.btc_model.architecture_summary(),
            champions.btc_model.param_count(),
            self.best_btc_neural_unseen_acc * 100.0
        ));
        md.push_str(&format!(
            "- **Bitcoin `R=4` NEAT Genome:** `{} hidden nodes, {} enabled conns` — Unseen `{:.1}%`\n",
            champions.neat_champion.hidden_node_count(),
            champions.neat_champion.enabled_connection_count(),
            self.best_btc_neat_unseen_acc * 100.0
        ));
        md.push_str(&format!(
            "- **ShinkaEvolve Policy:** `{}` (`{}`) — Unseen `{:.2}x` enrichment\n\n",
            champions.shinka_champion.name,
            champions.shinka_champion.code_spec(),
            self.best_shinka_unseen_enrichment
        ));

        md.push_str("## Recursive `MetaEvolutionPolicy` (UCB1 Operator Ledger)\n\n");
        md.push_str(&format!(
            "- `gromo_add_neurons={}` | `ewc_lambda={:.2}` | `neat_gens_per_cycle={}` | `shinka_iters_per_cycle={}` | `swarm_passes={}` | `preferred_family={}`\n\n",
            self.meta_policy.gromo_add_neurons,
            self.meta_policy.ewc_lambda,
            self.meta_policy.neat_gens_per_cycle,
            self.meta_policy.shinka_iters_per_cycle,
            self.meta_policy.swarm_passes,
            self.meta_policy.preferred_general_family.name()
        ));
        md.push_str("| Operator | Attempts | Verified Wins | Win Rate | Cumulative Unseen Gain | UCB1 Score |\n");
        md.push_str("|:---|---:|---:|---:|---:|---:|\n");
        let total_trials = self.meta_policy.total_trials();
        for st in &self.meta_policy.operator_stats {
            md.push_str(&format!(
                "| `{}` | {} | {} | {:.1}% | {:+.4} | {:.4} |\n",
                st.name,
                st.attempts,
                st.verified_wins,
                st.win_rate() * 100.0,
                st.total_unseen_gain,
                st.ucb1_score(total_trials)
            ));
        }

        if !self.lessons_learned.is_empty() {
            md.push_str("\n## Persistent Lessons Learned (Recent)\n\n");
            for lesson in self.lessons_learned.iter().rev().take(12) {
                md.push_str(&format!("- {lesson}\n"));
            }
        }
        md
    }
}

fn fmt_string_array_json(items: &[String]) -> String {
    let mut out = String::from("[");
    for (idx, s) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push('"');
        out.push_str(&json_escape(s));
        out.push('"');
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::BTC_POW_FEATURE_DIM;
    use crate::model::{Activation, HyperParams};
    use crate::neat::{InnovationTracker, NeatGenome};
    use crate::rng::Rng;
    use crate::shinka_evolve::StrideMode;

    #[test]
    fn knowledge_ledger_save_all_and_load_or_init_full_round_trip() {
        let dir = std::env::temp_dir().join("swarm_sort_v1_knowledge_store_test");
        let _ = fs::remove_dir_all(&dir);

        let mut rng = Rng::new(123);
        let m_man = NeuralModel::new_seed(0, 2, 6, 3, Activation::Tanh, HyperParams::default(), &mut rng);
        let m_bit = NeuralModel::new_seed(1, 5, 6, 4, Activation::Gelu, HyperParams::default(), &mut rng);
        let m_wav = NeuralModel::new_seed_for_family(
            2,
            ModelFamily::Conv1d,
            16,
            6,
            4,
            vec!["a".into(), "b".into(), "c".into(), "d".into()],
            vec![0.0; 16],
            vec![1.0; 16],
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let m_btc = NeuralModel::new_seed(
            3,
            BTC_POW_FEATURE_DIM,
            6,
            2,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let mut tracker = InnovationTracker::new(BTC_POW_FEATURE_DIM + 1);
        let neat = NeatGenome::new_minimal(0, BTC_POW_FEATURE_DIM, 1, 0.35, &mut tracker, &mut rng);

        let mut archive = ShinkaArchive::new(2, 0.14);
        let p1 = SearchPolicyProgram {
            id: archive.allocate_id(),
            island_id: 0,
            generation: 1,
            parent_id: None,
            name: "ratcheted_unseen_champ".to_string(),
            w_gromo: 1.1,
            w_neat: 0.9,
            w_bit_balance: 0.05,
            exploration_eps: 0.04,
            stride_mode: StrideMode::GoldenRatioStride,
            batch_size: 32,
            rescore_top_k: 4,
            notes: "best unseen".to_string(),
            proposed_by: "test".to_string(),
            r4_hit_rate: 0.88,
            r4_enrichment: 1.76,
            full64_hashes_per_sec: 80_000.0,
            full64_blocks_verified: 1,
            combined_score: 1.50,
            behavior_signature: vec![0.1, 0.2, 0.3],
            novelty_distance: 1.0,
            children_spawned: 2,
        };
        archive.try_admit(p1.clone(), None);

        let champs = PersistedChampions {
            manifold_model: m_man,
            bitlogic_model: m_bit,
            waveforms_model: m_wav,
            btc_model: m_btc,
            neat_champion: neat,
            shinka_archive: archive,
            shinka_champion: p1.clone(),
        };

        let mut ledger = KnowledgeLedger::new();
        ledger.seed = 99;
        ledger.current_generation = 2;
        ledger.best_inner_manifold_acc = 0.90;
        ledger.best_inner_manifold_loss = 0.25;
        ledger.best_inner_shinka_enrichment = 1.72;
        ledger.best_composite_unseen_score = 0.8765;
        ledger.best_manifold_unseen_acc = 0.91;
        ledger.best_manifold_unseen_loss = 0.24;
        ledger.best_waveforms_unseen_acc = 0.96;
        ledger.best_shinka_unseen_enrichment = 1.76;
        ledger.best_shinka_champion_id = Some(p1.id);
        ledger
            .meta_policy
            .record_experiment_outcome("arch_mutate_conv1d", true, 0.28);
        ledger.meta_policy.ewc_lambda = 0.52;
        ledger.research_memory.push(ResearchMemoryEntry {
            generation: 2,
            domain: "waveforms".to_string(),
            operator: "arch_mutate_conv1d".to_string(),
            query: "1D CNN shift invariant waveforms".to_string(),
            limitation: "WaveformTemporalGap".to_string(),
            source_summary: "Local KB".to_string(),
            hypothesis: "Conv1d beats flat MLP".to_string(),
            promoted: true,
            unseen_delta: 0.28,
        });
        ledger.add_lesson("Gen 2: Conv1d lifted inner-val waveforms by +28.0%".to_string());

        let mut scores = UnseenSuiteScores {
            manifold_unseen_acc: 0.91,
            manifold_unseen_loss: 0.24,
            bitlogic_unseen_acc: 0.94,
            bitlogic_unseen_loss: 0.18,
            waveforms_unseen_acc: 0.96,
            waveforms_unseen_loss: 0.15,
            btc_r4_neural_unseen_acc: 0.90,
            btc_r4_neural_unseen_loss: 0.26,
            btc_r4_neat_unseen_acc: 0.82,
            btc_r4_neat_unseen_loss: 0.42,
            shinka_unseen_hit_rate: 0.88,
            shinka_unseen_enrichment: 1.76,
            avalanche_avg_accuracy: 0.78,
            avalanche_avg_forgetting: 0.03,
            avalanche_forgetting_reduction: 0.14,
            avalanche_bwt: -0.02,
            full64_blocks_verified: 2,
            full64_avg_attempts: 4000.0,
            full64_bf_avg_attempts: 4100.0,
            full64_hashes_per_sec: 100_000.0,
            full64_bf_hashes_per_sec: 300_000.0,
            composite_unseen_score: 0.0,
        };
        scores.composite_unseen_score = scores.compute_composite();
        let rec = GenerationRecord {
            generation: 2,
            timestamp_label: "gen-0002".to_string(),
            unseen_scores: scores,
            novel_unseen_acc: 0.89,
            diagnoses_summary: vec!["WaveformTemporalGap".to_string()],
            research_queries: vec!["1D CNN".to_string()],
            experiments_tested: 8,
            promotions_accepted: 4,
            rejections_logged: 4,
            manifold_arch: champs.manifold_model.architecture_summary(),
            bitlogic_arch: champs.bitlogic_model.architecture_summary(),
            waveforms_arch: champs.waveforms_model.architecture_summary(),
            btc_arch: champs.btc_model.architecture_summary(),
            shinka_champion_name: p1.name.clone(),
            btc_blocks_verified: 2,
            btc_avg_attempts: 4000.0,
            bf_avg_attempts: 4100.0,
            elapsed_ms: 1234.5,
        };
        let gen_json = rec.to_json();
        ledger.generation_history.push(rec);

        ledger.save_all(&dir, &champs, &gen_json).expect("save_all");
        assert!(dir.join("unseen_benchmark_report.md").exists());
        assert!(dir.join("gen_0002/generation_report.json").exists());

        let (reloaded_ledger, maybe_champs) =
            KnowledgeLedger::load_or_init(&dir).expect("load_or_init");
        let reloaded_champs = maybe_champs.expect("persisted champions present");

        assert_eq!(reloaded_ledger.seed, 99);
        assert_eq!(reloaded_ledger.current_generation, 2);
        assert!((reloaded_ledger.best_inner_manifold_acc - 0.90).abs() < 1e-5);
        assert!((reloaded_ledger.best_inner_shinka_enrichment - 1.72).abs() < 1e-5);
        assert!((reloaded_ledger.best_composite_unseen_score - 0.8765).abs() < 1e-5);
        assert!((reloaded_ledger.meta_policy.ewc_lambda - 0.52).abs() < 1e-5);
        assert_eq!(reloaded_ledger.research_memory.len(), 1);
        assert_eq!(reloaded_ledger.research_memory[0].domain, "waveforms");
        assert_eq!(reloaded_ledger.research_memory[0].operator, "arch_mutate_conv1d");
        assert!(reloaded_ledger.research_memory[0].promoted);
        assert_eq!(reloaded_ledger.lessons_learned.len(), 1);
        assert_eq!(reloaded_ledger.generation_history.len(), 1);
        assert_eq!(reloaded_champs.waveforms_model.family, ModelFamily::Conv1d);
        assert_eq!(reloaded_champs.shinka_champion.name, "ratcheted_unseen_champ");
        assert_eq!(
            reloaded_champs.neat_champion.connections.len(),
            champs.neat_champion.connections.len()
        );

        // Fix B2: corrupted / dimension-mismatched champion JSON MUST fail load_or_init cleanly.
        let wrong_dim_model = NeuralModel::new_seed(
            9,
            7,
            4,
            3,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        fs::write(dir.join("manifold_champion.json"), wrong_dim_model.to_json()).unwrap();
        assert!(
            KnowledgeLedger::load_or_init(&dir).is_err(),
            "load_or_init must reject dimension-mismatched champion"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ledger_and_meta_policy_reject_overflowing_counters_and_clamp_invariants() {
        // Fix B3: reject 1e30 attempts & clamp verified_wins <= attempts.
        let bad_policy = r#"{"operator_stats":[{"name":"gromo_svd_growth","attempts":1e30,"verified_wins":10,"total_unseen_gain":0.1}]}"#;
        assert!(MetaEvolutionPolicy::from_json(bad_policy).is_err());

        let wins_gt_attempts = r#"{"operator_stats":[{"name":"gromo_svd_growth","attempts":3,"verified_wins":99,"total_unseen_gain":0.2}]}"#;
        let p = MetaEvolutionPolicy::from_json(wins_gt_attempts).expect("valid bounded policy");
        let st = p.operator_stats.iter().find(|s| s.name == "gromo_svd_growth").unwrap();
        assert_eq!(st.attempts, 3);
        assert_eq!(st.verified_wins, 3, "verified_wins must be clamped <= attempts");

        // Reject overflowing current_generation (1e30).
        let huge_gen = r#"{"current_generation": 1e30}"#;
        assert!(KnowledgeLedger::from_json(huge_gen).is_err());

        // Clamp best_composite_unseen_score into [0.0, 1.0].
        let over_comp = r#"{"current_generation": 1, "best_composite_unseen_score": 42.5}"#;
        let l = KnowledgeLedger::from_json(over_comp).expect("valid ledger");
        assert!((l.best_composite_unseen_score - 1.0).abs() < 1e-12);

        // Reject non-monotonic generation_history.
        let non_mono = r#"{
            "current_generation": 2,
            "generation_history": [
                {"generation": 2, "unseen_scores": {"composite_unseen_score": 0.5}},
                {"generation": 1, "unseen_scores": {"composite_unseen_score": 0.6}}
            ]
        }"#;
        assert!(KnowledgeLedger::from_json(non_mono).is_err());
    }
}
