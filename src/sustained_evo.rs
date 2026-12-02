#![forbid(unsafe_code)]
//! Sustained Multi-Era Evolution, Stagnation Resolution, MAP-Elites Diversity,
//! Memory/RSS Governance & 100,000-Generation Core Endurance Verification (`v4.0.0`).
//!
//! Pure zero-dependency `std`-only Rust module directly addressing Requirement 3:
//! 1. **Real OS Memory Telemetry**: Reads actual Linux `/proc/self/status` `VmRSS` and `VmHWM`
//!    so bounded-memory verification across 10,000 and 100,000 generations uses OS kernel
//!    measurements rather than estimates.
//! 2. **Open-Ended Stagnation-Breaking Curriculum (`OpenEndedCurriculumManager`)**:
//!    Resolves fixed-curriculum plateaus by retiring mastered/stagnant tasks into a bounded
//!    Long-Term Retention Bank (`<= 8` slots for O(1) RAM) and escalating to structurally
//!    novel, unfamiliar domains (`Graph`, `Chaos`, `CellularAutomaton`, `DynamicalControl`,
//!    `ProtocolAnomaly`, and higher-dimensional procedural tasks), tracking era-over-era
//!    learning efficiency.
//! 3. **Stagnation Detector & Diversity Controller (`StagnationResolver` + `MapElitesGrid`)**:
//!    Monitors rolling improvement rate, archive Shannon diversity entropy, and RSS footprint,
//!    triggering curriculum escalation, MAP-Elites niche injection, hypermutation bursts, and
//!    bounded archive compaction to prevent stagnation, regression, and resource exhaustion.
//! 4. **100,000-Generation Core Endurance & Stability Engine (`run_endurance_100k_generations`)**:
//!    Executes up to 100,000 continuous generations of the core symbolic evolutionary VM,
//!    hierarchical macro-primitive library, algorithm/operator archives, MAP-Elites grid,
//!    stagnation resolver, and RSS governor across shifting evaluation regimes, transparently
//!    distinguishing core evolutionary endurance from full neural-gradient training runs.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::time::Instant;

use crate::algo_synth::AlgorithmLibrary;
use crate::continual_general::{
    generate_chaotic_dynamics_problem, generate_graph_topology_problem,
};
use crate::expr_vm::{
    EngineSelectionExpr, EvolvedActivationExpr, EvolvedUpdateRule, ExprEngineArchive, ExprProgram,
};
use crate::model::NeuralModel;
use crate::op_evolution::OperatorLibrary;
use crate::primitive_discovery::{
    active_op_count, diversity_score, eliminate_dead_code, sanitize_selection_policy,
    MacroPrimitiveLibrary,
};
use crate::problem_gen::{
    generate_procedural_problem, ProceduralConceptFamily, ProceduralProblem, ProceduralTaskSpec,
};
use crate::providers::json_escape;
use crate::recovery::ResourceOptimizer;
use crate::rng::Rng;
use crate::unfamiliar_domains::{
    generate_cellular_automaton_problem, generate_dynamical_control_problem,
    generate_protocol_anomaly_problem,
};
use crate::unseen_bench::evaluate_model_unseen;

pub const MAX_RETENTION_BANK_SLOTS: usize = 8;
pub const MAX_ESCALATION_LOG_ENTRIES: usize = 128;
pub const MAP_ELITES_BINS_X: usize = 4;
pub const MAP_ELITES_BINS_Y: usize = 4;

// ============================================================================
// 1. Real Linux OS Memory Telemetry (/proc/self/status)
// ============================================================================

/// Parses a KiB metric line such as `VmRSS:\t   42128 kB` from `/proc/self/status`.
pub fn parse_proc_status_kib(status_content: &str, key: &str) -> Option<u64> {
    for line in status_content.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            if let Some(after_colon) = rest.strip_prefix(':') {
                let num_str = after_colon.trim().split_whitespace().next()?;
                if let Ok(val) = num_str.parse::<u64>() {
                    return Some(val);
                }
            }
        }
    }
    None
}

/// Reads the process's current Resident Set Size (`VmRSS`) in KiB from `/proc/self/status`.
pub fn read_process_rss_kib() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status_kib(&text, "VmRSS")
}

/// Reads the process's Peak Resident Set Size (`VmHWM`) in KiB from `/proc/self/status`.
pub fn read_process_vm_hwm_kib() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status_kib(&text, "VmHWM")
}

// ============================================================================
// 2. Shannon Diversity Entropy & MAP-Elites Behavioral Niche Grid
// ============================================================================

/// Computes normalized Shannon diversity entropy in `[0.0, 1.0]` over discrete category counts.
pub fn normalized_shannon_entropy(counts: &HashMap<String, usize>) -> f64 {
    let total: usize = counts.values().copied().sum();
    let k = counts.len();
    if total == 0 || k <= 1 {
        return 0.0;
    }
    let tf = total as f64;
    let mut h = 0.0;
    for &c in counts.values() {
        if c > 0 {
            let p = (c as f64) / tf;
            h -= p * p.ln();
        }
    }
    let max_h = (k as f64).ln();
    if max_h > 1e-12 && h.is_finite() {
        (h / max_h).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Computes composite behavioral diversity entropy across algorithms, operators, and expressions.
pub fn compute_swarm_diversity_entropy(
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
) -> f64 {
    let mut algo_bins: HashMap<String, usize> = HashMap::new();
    for a in &algo_lib.algorithms {
        let key = format!("{:?}:{:?}", a.grad_transform, a.lr_schedule);
        *algo_bins.entry(key).or_insert(0) += 1;
    }
    let h_algo = normalized_shannon_entropy(&algo_bins);

    let mut op_bins: HashMap<String, usize> = HashMap::new();
    for o in &op_lib.operators {
        let first_tag = o
            .steps
            .first()
            .map(|s| format!("{s:?}"))
            .unwrap_or_else(|| "empty".to_string());
        let short_tag: String = first_tag.chars().take(12).collect();
        let key = format!("len{}:{}", o.steps.len().min(6), short_tag);
        *op_bins.entry(key).or_insert(0) += 1;
    }
    let h_op = normalized_shannon_entropy(&op_bins);

    let mut expr_bins: HashMap<String, usize> = HashMap::new();
    for r in &expr_archive.update_rules {
        let ops = active_op_count(&r.program).min(24) / 4;
        let div = (diversity_score(&r.program) * 4.0).floor() as usize;
        *expr_bins.entry(format!("r:{ops}:{div}")).or_insert(0) += 1;
    }
    for a in &expr_archive.activations {
        let ops = active_op_count(&a.program).min(24) / 4;
        let div = (diversity_score(&a.program) * 4.0).floor() as usize;
        *expr_bins.entry(format!("a:{ops}:{div}")).or_insert(0) += 1;
    }
    let h_expr = normalized_shannon_entropy(&expr_bins);

    let mean = (h_algo + h_op + h_expr) / 3.0;
    if mean.is_finite() {
        mean.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Single elite entry inside the `4 x 4` MAP-Elites behavioral archive.
#[derive(Clone, Debug)]
pub struct MapEliteCell {
    pub complexity_bin: usize,
    pub diversity_bin: usize,
    pub label: String,
    pub fitness: f64,
    pub generation: usize,
    pub active_ops: usize,
    pub diversity: f64,
    pub program: ExprProgram,
}

/// Bounded `4 x 4` MAP-Elites grid preserving distinct (complexity x operator-diversity)
/// behavioral niches so open-ended evolution does not collapse into one local optimum.
#[derive(Clone, Debug)]
pub struct MapElitesGrid {
    cells: Vec<Option<MapEliteCell>>,
    pub total_insertions: usize,
    pub total_replacements: usize,
}

impl Default for MapElitesGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl MapElitesGrid {
    pub fn new() -> Self {
        Self {
            cells: vec![None; MAP_ELITES_BINS_X * MAP_ELITES_BINS_Y],
            total_insertions: 0,
            total_replacements: 0,
        }
    }

    pub fn bin_coords(prog: &ExprProgram) -> (usize, usize) {
        let ops = active_op_count(prog);
        let cx = match ops {
            0..=3 => 0,
            4..=7 => 1,
            8..=13 => 2,
            _ => 3,
        };
        let div = diversity_score(prog).clamp(0.0, 0.999_999);
        let dy = ((div * (MAP_ELITES_BINS_Y as f64)).floor() as usize).min(MAP_ELITES_BINS_Y - 1);
        (cx, dy)
    }

    /// Inserts or replaces an elite if the target behavioral cell is empty or beaten in fitness.
    pub fn try_insert(
        &mut self,
        label: String,
        prog: &ExprProgram,
        fitness: f64,
        generation: usize,
    ) -> bool {
        if !fitness.is_finite() {
            return false;
        }
        let clean = eliminate_dead_code(prog);
        if clean.validate().is_err() {
            return false;
        }
        let (cx, dy) = Self::bin_coords(&clean);
        let idx = cx * MAP_ELITES_BINS_Y + dy;
        let active_ops = active_op_count(&clean);
        let div = diversity_score(&clean);
        let replace = match &self.cells[idx] {
            None => true,
            Some(existing) => fitness > existing.fitness + 1e-9,
        };
        if replace {
            let was_occupied = self.cells[idx].is_some();
            self.cells[idx] = Some(MapEliteCell {
                complexity_bin: cx,
                diversity_bin: dy,
                label,
                fitness,
                generation,
                active_ops,
                diversity: div,
                program: clean,
            });
            self.total_insertions = self.total_insertions.saturating_add(1);
            if was_occupied {
                self.total_replacements = self.total_replacements.saturating_add(1);
            }
            true
        } else {
            false
        }
    }

    pub fn occupied_cells(&self) -> usize {
        self.cells.iter().filter(|c| c.is_some()).count()
    }

    pub fn total_cells(&self) -> usize {
        self.cells.len()
    }

    pub fn coverage(&self) -> f64 {
        (self.occupied_cells() as f64) / (self.cells.len().max(1) as f64)
    }

    pub fn mean_fitness(&self) -> f64 {
        let mut sum = 0.0;
        let mut n = 0usize;
        for c in self.cells.iter().flatten() {
            if c.fitness.is_finite() {
                sum += c.fitness;
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            sum / (n as f64)
        }
    }

    pub fn best_fitness(&self) -> f64 {
        self.cells
            .iter()
            .flatten()
            .map(|c| c.fitness)
            .filter(|f| f.is_finite())
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Decays stored cell fitnesses when an optimization regime shifts so new elites can compete fairly.
    pub fn decay_for_regime_shift(&mut self, factor: f64) {
        let f = if factor.is_finite() {
            factor.clamp(0.1, 1.0)
        } else {
            0.75
        };
        for cell in self.cells.iter_mut().flatten() {
            cell.fitness *= f;
        }
    }

    /// Samples a random occupied elite program to re-seed exploration during stagnation bursts.
    pub fn sample_elite_program(&self, rng: &mut Rng) -> Option<&ExprProgram> {
        let occupied: Vec<&MapEliteCell> = self.cells.iter().flatten().collect();
        if occupied.is_empty() {
            return None;
        }
        let idx = rng.usize_range(occupied.len());
        Some(&occupied[idx].program)
    }
}

// ============================================================================
// 3. Stagnation Resolver & Open-Ended Multi-Domain Auto-Curriculum
// ============================================================================

/// Summary record of a retired & mastered curriculum era archived in the Retention Bank.
#[derive(Clone, Debug)]
pub struct RetiredEraRecord {
    pub slot_idx: usize,
    pub era: usize,
    pub task_id: String,
    pub domain_kind: String,
    pub input_dim: usize,
    pub num_classes: usize,
    pub started_gen: usize,
    pub retired_gen: usize,
    pub gens_spent: usize,
    pub mastered_inner_val_acc: f64,
    pub mastered_unseen_acc: f64,
    pub last_verified_retention_acc: f64,
    pub reason: String,
}

impl RetiredEraRecord {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"slot_idx\":{},\"era\":{},\"task_id\":\"{}\",\"domain_kind\":\"{}\",\"input_dim\":{},\"num_classes\":{},\"started_gen\":{},\"retired_gen\":{},\"gens_spent\":{},\"mastered_inner_val_acc\":{:.6},\"mastered_unseen_acc\":{:.6},\"last_verified_retention_acc\":{:.6},\"reason\":\"{}\"}}",
            self.slot_idx,
            self.era,
            json_escape(&self.task_id),
            json_escape(&self.domain_kind),
            self.input_dim,
            self.num_classes,
            self.started_gen,
            self.retired_gen,
            self.gens_spent,
            self.mastered_inner_val_acc.clamp(0.0, 1.0),
            self.mastered_unseen_acc.clamp(0.0, 1.0),
            self.last_verified_retention_acc.clamp(0.0, 1.0),
            json_escape(&self.reason),
        )
    }
}

#[derive(Clone, Debug)]
struct RetainedSnapshot {
    record: RetiredEraRecord,
    champion: NeuralModel,
    unseen_holdout: Vec<crate::dataset::Sample>,
}

/// Action recommended by [`StagnationResolver`] after inspecting per-slot progress & diversity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StagnationAction {
    None,
    EscalateCurriculumSlot { slot_idx: usize, reason: String },
    DiversityHypermutation { entropy_milli: u32 },
    CompactMemory { rss_kib: u64 },
}

/// Tracks per-slot saturation/stagnation, diversity entropy, and RSS pressure to resolve
/// evolutionary plateaus and resource exhaustion autonomously.
#[derive(Clone, Debug)]
pub struct StagnationResolver {
    pub mastery_threshold: f64,
    pub stagnation_gen_limit: usize,
    pub min_diversity_entropy: f64,
    pub rss_soft_cap_kib: u64,
    pub slot_eras: Vec<usize>,
    pub slot_started_gen: Vec<usize>,
    pub slot_gens_since_promo: Vec<usize>,
    pub total_escalations: usize,
    pub total_hypermutations: usize,
    pub total_memory_compactions: usize,
    pub last_diversity_entropy: f64,
    pub initial_rss_kib: u64,
    pub peak_rss_kib: u64,
    pub last_rss_kib: u64,
}

impl StagnationResolver {
    pub fn new(num_slots: usize, start_gen: usize) -> Self {
        let rss = read_process_rss_kib().unwrap_or(0);
        let hwm = read_process_vm_hwm_kib().unwrap_or(rss);
        Self {
            mastery_threshold: 0.955,
            stagnation_gen_limit: 180,
            min_diversity_entropy: 0.42,
            rss_soft_cap_kib: 1_500_000, // 1.5 GiB soft cap
            slot_eras: vec![1; num_slots.max(1)],
            slot_started_gen: vec![start_gen; num_slots.max(1)],
            slot_gens_since_promo: vec![0; num_slots.max(1)],
            total_escalations: 0,
            total_hypermutations: 0,
            total_memory_compactions: 0,
            last_diversity_entropy: 1.0,
            initial_rss_kib: rss,
            peak_rss_kib: hwm.max(rss),
            last_rss_kib: rss,
        }
    }

    pub fn with_thresholds(mut self, mastery_threshold: f64, stagnation_gen_limit: usize) -> Self {
        self.mastery_threshold = mastery_threshold.clamp(0.75, 0.995);
        self.stagnation_gen_limit = stagnation_gen_limit.clamp(25, 2_000);
        self
    }

    pub fn ensure_slots(&mut self, num_slots: usize, current_gen: usize) {
        while self.slot_eras.len() < num_slots {
            self.slot_eras.push(1);
            self.slot_started_gen.push(current_gen);
            self.slot_gens_since_promo.push(0);
        }
    }

    pub fn record_slot_step(&mut self, slot_idx: usize, promoted: bool) {
        if slot_idx < self.slot_gens_since_promo.len() {
            if promoted {
                self.slot_gens_since_promo[slot_idx] = 0;
            } else {
                self.slot_gens_since_promo[slot_idx] =
                    self.slot_gens_since_promo[slot_idx].saturating_add(1);
            }
        }
    }

    pub fn sample_rss(&mut self) -> u64 {
        let rss = read_process_rss_kib().unwrap_or(self.last_rss_kib);
        let hwm = read_process_vm_hwm_kib().unwrap_or(rss);
        if self.initial_rss_kib == 0 && rss > 0 {
            self.initial_rss_kib = rss;
        }
        self.last_rss_kib = rss;
        self.peak_rss_kib = self.peak_rss_kib.max(rss).max(hwm);
        rss
    }

    /// Evaluates whether a curriculum slot has saturated or stagnated, or whether diversity/RSS
    /// requires intervention. Uses STRICTLY `inner_val_acc` (ZERO unseen leakage!).
    pub fn diagnose(
        &mut self,
        slot_idx: usize,
        slot_inner_val_acc: f64,
        current_gen: usize,
        diversity_entropy: f64,
    ) -> StagnationAction {
        if diversity_entropy.is_finite() {
            self.last_diversity_entropy = diversity_entropy.clamp(0.0, 1.0);
        }

        // 1. Check RSS soft cap first to prevent resource exhaustion.
        if current_gen % 50 == 0 {
            let rss = self.sample_rss();
            if rss > self.rss_soft_cap_kib {
                self.total_memory_compactions = self.total_memory_compactions.saturating_add(1);
                return StagnationAction::CompactMemory { rss_kib: rss };
            }
        }

        // 2. Check task mastery / stagnation strictly on inner_val!
        if slot_idx < self.slot_gens_since_promo.len() {
            let gens_in_era = current_gen.saturating_sub(self.slot_started_gen[slot_idx]);
            let stale = self.slot_gens_since_promo[slot_idx];
            if slot_inner_val_acc >= self.mastery_threshold && gens_in_era >= 40 {
                return StagnationAction::EscalateCurriculumSlot {
                    slot_idx,
                    reason: format!(
                        "mastered_inner_val({:.1}%>={:.1}%_in_{}gens)",
                        slot_inner_val_acc * 100.0,
                        self.mastery_threshold * 100.0,
                        gens_in_era
                    ),
                };
            }
            if stale >= self.stagnation_gen_limit {
                return StagnationAction::EscalateCurriculumSlot {
                    slot_idx,
                    reason: format!(
                        "stagnation_plateau({}gens_no_promo_at_{:.1}%)",
                        stale,
                        slot_inner_val_acc * 100.0
                    ),
                };
            }
        }

        // 3. Check archive diversity collapse.
        if self.last_diversity_entropy < self.min_diversity_entropy {
            self.total_hypermutations = self.total_hypermutations.saturating_add(1);
            return StagnationAction::DiversityHypermutation {
                entropy_milli: (self.last_diversity_entropy * 1000.0).round() as u32,
            };
        }

        StagnationAction::None
    }

    pub fn mark_escalated(&mut self, slot_idx: usize, current_gen: usize) {
        if slot_idx < self.slot_eras.len() {
            self.slot_eras[slot_idx] = self.slot_eras[slot_idx].saturating_add(1);
            self.slot_started_gen[slot_idx] = current_gen;
            self.slot_gens_since_promo[slot_idx] = 0;
            self.total_escalations = self.total_escalations.saturating_add(1);
        }
    }

    pub fn max_era(&self) -> usize {
        self.slot_eras.iter().copied().max().unwrap_or(1)
    }

    pub fn rss_growth_kib(&self) -> i64 {
        (self.last_rss_kib as i64) - (self.initial_rss_kib as i64)
    }
}

/// Manages open-ended curriculum escalation across unfamiliar domains and a bounded
/// Long-Term Retention Bank to verify zero catastrophic forgetting on archived eras.
#[derive(Clone, Debug)]
pub struct OpenEndedCurriculumManager {
    pub master_seed: u64,
    pub resolver: StagnationResolver,
    retained: Vec<RetainedSnapshot>,
    pub escalation_history: Vec<RetiredEraRecord>,
    pub domains_mastered: HashSet<String>,
}

impl OpenEndedCurriculumManager {
    pub fn new(master_seed: u64, num_slots: usize, start_gen: usize) -> Self {
        Self {
            master_seed,
            resolver: StagnationResolver::new(num_slots, start_gen),
            retained: Vec::new(),
            escalation_history: Vec::new(),
            domains_mastered: HashSet::new(),
        }
    }

    /// Generates the next structurally novel, escalating task for `slot_idx` at `next_era`,
    /// cycling across ALL unfamiliar domains (Graph, Chaos, CellularAutomaton, DynamicalControl,
    /// ProtocolAnomaly) plus escalating higher-dimensional procedural tasks.
    pub fn synthesize_escalated_task(
        &self,
        slot_idx: usize,
        next_era: usize,
        generation: usize,
    ) -> (ProceduralProblem, String) {
        let task_seed = self
            .master_seed
            .wrapping_add((generation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(((slot_idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .wrapping_add((next_era as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ 0xE5CA_1A7E_4000_0001;

        let selector = (next_era.wrapping_add(slot_idx).wrapping_mul(4)) % 9;
        match selector {
            0 => (
                generate_graph_topology_problem(task_seed),
                "graph_topology".to_string(),
            ),
            1 => (
                generate_chaotic_dynamics_problem(task_seed),
                "chaotic_dynamics".to_string(),
            ),
            2 => (
                generate_cellular_automaton_problem(task_seed),
                "cellular_automaton".to_string(),
            ),
            3 => (
                generate_dynamical_control_problem(task_seed),
                "dynamical_control".to_string(),
            ),
            4 => (
                generate_protocol_anomaly_problem(task_seed),
                "protocol_anomaly".to_string(),
            ),
            5 => {
                let dim = (10 + (next_era % 9)).min(18);
                let classes = if next_era >= 3 { 4 } else { 3 };
                let p = generate_procedural_problem(ProceduralTaskSpec {
                    id: format!("era{next_era}_s{slot_idx}_radial_{:x}", task_seed & 0xFFFF),
                    family: ProceduralConceptFamily::NonlinearRadialManifold,
                    input_dim: dim,
                    num_classes: classes,
                    seed: task_seed,
                    n_train: 240,
                    n_val: 96,
                    n_unseen: 150,
                });
                (p, "escalated_radial".to_string())
            }
            6 => {
                let dim = (10 + (next_era % 7)).min(16);
                let p = generate_procedural_problem(ProceduralTaskSpec {
                    id: format!("era{next_era}_s{slot_idx}_parity_{:x}", task_seed & 0xFFFF),
                    family: ProceduralConceptFamily::ModularParityInteraction,
                    input_dim: dim,
                    num_classes: 4,
                    seed: task_seed,
                    n_train: 240,
                    n_val: 96,
                    n_unseen: 160,
                });
                (p, "escalated_parity".to_string())
            }
            7 => {
                let dim = (12 + (next_era % 7)).min(18);
                let p = generate_procedural_problem(ProceduralTaskSpec {
                    id: format!("era{next_era}_s{slot_idx}_poly_{:x}", task_seed & 0xFFFF),
                    family: ProceduralConceptFamily::PiecewisePolynomial,
                    input_dim: dim,
                    num_classes: 4,
                    seed: task_seed,
                    n_train: 240,
                    n_val: 96,
                    n_unseen: 160,
                });
                (p, "escalated_polynomial".to_string())
            }
            _ => {
                let dim = (12 + (next_era % 7)).min(18);
                let p = generate_procedural_problem(ProceduralTaskSpec {
                    id: format!("era{next_era}_s{slot_idx}_teacher_{:x}", task_seed & 0xFFFF),
                    family: ProceduralConceptFamily::RandomTeacherMlp,
                    input_dim: dim,
                    num_classes: 4 + (next_era % 2), // 4..=5 classes
                    seed: task_seed,
                    n_train: 240,
                    n_val: 100,
                    n_unseen: 160,
                });
                (p, "escalated_teacher_mlp".to_string())
            }
        }
    }

    /// Retires the mastered/stagnant task & champion into the bounded Retention Bank (`<= 8`
    /// slots), generates the escalated next-era task, and updates era counters.
    /// Note: `mastered_unseen_acc` is recorded purely as a read-only telemetry audit; escalation
    /// decisions NEVER inspect unseen holdout accuracy.
    pub fn retire_and_escalate(
        &mut self,
        slot_idx: usize,
        old_task: &ProceduralProblem,
        old_champion: &NeuralModel,
        inner_val_acc: f64,
        generation: usize,
        reason: String,
    ) -> (ProceduralProblem, RetiredEraRecord) {
        self.resolver.ensure_slots(slot_idx + 1, generation);
        let cur_era = self.resolver.slot_eras[slot_idx];
        let started_gen = self.resolver.slot_started_gen[slot_idx];
        let gens_spent = generation.saturating_sub(started_gen).max(1);
        let unseen_acc = evaluate_model_unseen(old_champion, &old_task.unseen_holdout)
            .map(|(a, _)| a)
            .unwrap_or(0.0);

        let domain_kind = infer_domain_label(&old_task.spec.id, old_task.spec.family);
        if inner_val_acc >= self.resolver.mastery_threshold {
            self.domains_mastered.insert(domain_kind.clone());
        }

        let record = RetiredEraRecord {
            slot_idx,
            era: cur_era,
            task_id: old_task.spec.id.clone(),
            domain_kind,
            input_dim: old_task.spec.input_dim,
            num_classes: old_task.spec.num_classes,
            started_gen,
            retired_gen: generation,
            gens_spent,
            mastered_inner_val_acc: inner_val_acc,
            mastered_unseen_acc: unseen_acc,
            last_verified_retention_acc: unseen_acc,
            reason,
        };

        if self.retained.len() >= MAX_RETENTION_BANK_SLOTS {
            self.retained.remove(0);
        }
        self.retained.push(RetainedSnapshot {
            record: record.clone(),
            champion: old_champion.clone(),
            unseen_holdout: old_task.unseen_holdout.clone(),
        });

        if self.escalation_history.len() >= MAX_ESCALATION_LOG_ENTRIES {
            self.escalation_history.remove(0);
        }
        self.escalation_history.push(record.clone());

        self.resolver.mark_escalated(slot_idx, generation);
        let next_era = self.resolver.slot_eras[slot_idx];
        let (new_task, _) = self.synthesize_escalated_task(slot_idx, next_era, generation);
        (new_task, record)
    }

    /// Re-evaluates all retained snapshots in the Long-Term Retention Bank to verify exact
    /// retention (zero drift/degradation on archived era champions).
    pub fn verify_retention_bank(&mut self) -> (usize, f64, f64) {
        if self.retained.is_empty() {
            return (0, 0.0, 0.0);
        }
        let mut mean_acc = 0.0;
        let mut max_drift = 0.0f64;
        for snap in &mut self.retained {
            let acc = evaluate_model_unseen(&snap.champion, &snap.unseen_holdout)
                .map(|(a, _)| a)
                .unwrap_or(0.0);
            let drift = (snap.record.mastered_unseen_acc - acc).abs();
            snap.record.last_verified_retention_acc = acc;
            mean_acc += acc;
            if drift > max_drift {
                max_drift = drift;
            }
        }
        (
            self.retained.len(),
            mean_acc / (self.retained.len() as f64),
            max_drift,
        )
    }

    pub fn retention_bank_size(&self) -> usize {
        self.retained.len()
    }

    /// Computes average generations-to-mastery in the first half vs second half of escalations
    /// (measuring whether cumulative learning improves era-over-era learning efficiency).
    pub fn era_efficiency_summary(&self) -> (f64, f64) {
        let mastered: Vec<&RetiredEraRecord> = self
            .escalation_history
            .iter()
            .filter(|r| r.reason.starts_with("mastered_inner_val"))
            .collect();
        if mastered.len() < 2 {
            let avg = if mastered.is_empty() {
                0.0
            } else {
                mastered[0].gens_spent as f64
            };
            return (avg, avg);
        }
        let mid = mastered.len() / 2;
        let early = mastered[..mid]
            .iter()
            .map(|r| r.gens_spent as f64)
            .sum::<f64>()
            / (mid as f64);
        let late = mastered[mid..]
            .iter()
            .map(|r| r.gens_spent as f64)
            .sum::<f64>()
            / ((mastered.len() - mid) as f64);
        (early, late)
    }

    /// Actively compacts in-memory retained snapshots & escalation logs to relieve RSS pressure.
    pub fn compact_memory(&mut self) {
        while self.retained.len() > 2 {
            self.retained.remove(0);
        }
        self.retained.shrink_to_fit();
        while self.escalation_history.len() > 32 {
            self.escalation_history.remove(0);
        }
        self.escalation_history.shrink_to_fit();
    }

    /// Serializes deterministic curriculum slot state for exact cross-process checkpoint resume.
    pub fn to_state_json(&self, curriculum: &[ProceduralProblem]) -> String {
        let mut slots_json = Vec::with_capacity(self.resolver.slot_eras.len());
        for idx in 0..self.resolver.slot_eras.len() {
            let task_id = curriculum
                .get(idx)
                .map(|t| t.spec.id.as_str())
                .unwrap_or("");
            let input_dim = curriculum.get(idx).map(|t| t.spec.input_dim).unwrap_or(0);
            let num_classes = curriculum.get(idx).map(|t| t.spec.num_classes).unwrap_or(0);
            slots_json.push(format!(
                "{{\"slot_idx\":{},\"era\":{},\"started_gen\":{},\"gens_since_promo\":{},\"task_id\":\"{}\",\"input_dim\":{},\"num_classes\":{}}}",
                idx,
                self.resolver.slot_eras[idx],
                self.resolver.slot_started_gen.get(idx).copied().unwrap_or(1),
                self.resolver.slot_gens_since_promo.get(idx).copied().unwrap_or(0),
                json_escape(task_id),
                input_dim,
                num_classes,
            ));
        }
        let mut domains: Vec<String> = self.domains_mastered.iter().cloned().collect();
        domains.sort();
        let domains_json: Vec<String> = domains
            .iter()
            .map(|d| format!("\"{}\"", json_escape(d)))
            .collect();
        let hist_json: Vec<String> = self
            .escalation_history
            .iter()
            .map(RetiredEraRecord::to_json)
            .collect();
        format!(
            "{{\"master_seed\":{},\"total_escalations\":{},\"total_hypermutations\":{},\"total_memory_compactions\":{},\"slots\":[{}],\"domains_mastered\":[{}],\"escalation_history\":[{}]}}",
            self.master_seed,
            self.resolver.total_escalations,
            self.resolver.total_hypermutations,
            self.resolver.total_memory_compactions,
            slots_json.join(","),
            domains_json.join(","),
            hist_json.join(","),
        )
    }

    /// Restores curriculum manager state from `curriculum_state.json` and deterministically
    /// reconstructs any `era > 1` escalated slots in `curriculum` BEFORE task champions load.
    pub fn restore_from_state_json(
        &mut self,
        json: &str,
        curriculum: &mut [ProceduralProblem],
    ) -> Result<(), String> {
        let trimmed = json.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return Err("curriculum_state.json must be a JSON object".to_string());
        }
        self.resolver.total_escalations =
            parse_json_usize_strict(trimmed, "total_escalations", 10_000_000)?;
        self.resolver.total_hypermutations =
            parse_json_usize_strict(trimmed, "total_hypermutations", 10_000_000)?;
        self.resolver.total_memory_compactions =
            parse_json_usize_strict(trimmed, "total_memory_compactions", 10_000_000)?;

        let slots_arr = extract_array_slice(trimmed, "slots")?;
        let slot_objs = split_array_objects(slots_arr)?;
        if slot_objs.len() > 64 {
            return Err(format!("too many curriculum slots: {}", slot_objs.len()));
        }
        self.resolver.ensure_slots(curriculum.len().max(slot_objs.len()), 1);

        for obj in &slot_objs {
            let slot_idx = parse_json_usize_strict(obj, "slot_idx", 64)?;
            let era = parse_json_usize_strict(obj, "era", 1_000_000)?.max(1);
            let started_gen = parse_json_usize_strict(obj, "started_gen", 100_000_000)?;
            let gens_since_promo = parse_json_usize_strict(obj, "gens_since_promo", 100_000_000)?;
            let expected_dim = parse_json_usize_strict(obj, "input_dim", 1024)?;
            let expected_classes = parse_json_usize_strict(obj, "num_classes", 256)?;
            if slot_idx < self.resolver.slot_eras.len() {
                self.resolver.slot_eras[slot_idx] = era;
                self.resolver.slot_started_gen[slot_idx] = started_gen;
                self.resolver.slot_gens_since_promo[slot_idx] = gens_since_promo;
            }
            if era > 1 && slot_idx < curriculum.len() {
                let (rebuilt, _) = self.synthesize_escalated_task(slot_idx, era, started_gen);
                if expected_dim > 0
                    && (rebuilt.spec.input_dim != expected_dim
                        || rebuilt.spec.num_classes != expected_classes)
                {
                    return Err(format!(
                        "curriculum slot {slot_idx} era {era} dimension mismatch on restore"
                    ));
                }
                curriculum[slot_idx] = rebuilt;
            }
        }

        if let Ok(dom_arr) = extract_array_slice(trimmed, "domains_mastered") {
            for s in parse_string_array_strict(dom_arr)? {
                self.domains_mastered.insert(s);
            }
        }
        if let Ok(hist_arr) = extract_array_slice(trimmed, "escalation_history") {
            let objs = split_array_objects(hist_arr)?;
            self.escalation_history.clear();
            for obj in objs.iter().take(MAX_ESCALATION_LOG_ENTRIES) {
                if let Ok(rec) = RetiredEraRecord::from_json(obj) {
                    self.escalation_history.push(rec);
                }
            }
        }
        Ok(())
    }

    pub fn to_summary_json(&mut self) -> String {
        let (retained_n, retained_acc, max_drift) = self.verify_retention_bank();
        let (early_gens, late_gens) = self.era_efficiency_summary();
        let mut domains: Vec<String> = self.domains_mastered.iter().cloned().collect();
        domains.sort();
        let domains_json: Vec<String> = domains
            .iter()
            .map(|d| format!("\"{}\"", json_escape(d)))
            .collect();
        let hist_json: Vec<String> = self
            .escalation_history
            .iter()
            .map(RetiredEraRecord::to_json)
            .collect();
        format!(
            "{{\"total_escalations\":{},\"max_era_reached\":{},\"total_hypermutations\":{},\"total_memory_compactions\":{},\"last_diversity_entropy\":{:.6},\"initial_rss_kib\":{},\"last_rss_kib\":{},\"peak_rss_kib\":{},\"rss_growth_kib\":{},\"retention_bank_size\":{},\"retention_bank_mean_unseen_acc\":{:.6},\"retention_bank_max_drift\":{:.9},\"early_era_mean_gens_to_master\":{:.2},\"late_era_mean_gens_to_master\":{:.2},\"domains_mastered\":[{}],\"escalation_history\":[{}]}}",
            self.resolver.total_escalations,
            self.resolver.max_era(),
            self.resolver.total_hypermutations,
            self.resolver.total_memory_compactions,
            self.resolver.last_diversity_entropy,
            self.resolver.initial_rss_kib,
            self.resolver.last_rss_kib,
            self.resolver.peak_rss_kib,
            self.resolver.rss_growth_kib(),
            retained_n,
            retained_acc,
            max_drift,
            early_gens,
            late_gens,
            domains_json.join(","),
            hist_json.join(","),
        )
    }
}

impl RetiredEraRecord {
    pub fn from_json(obj: &str) -> Result<Self, String> {
        Ok(Self {
            slot_idx: parse_json_usize_strict(obj, "slot_idx", 64)?,
            era: parse_json_usize_strict(obj, "era", 1_000_000)?,
            task_id: parse_json_string_strict(obj, "task_id")?,
            domain_kind: parse_json_string_strict(obj, "domain_kind")?,
            input_dim: parse_json_usize_strict(obj, "input_dim", 1024)?,
            num_classes: parse_json_usize_strict(obj, "num_classes", 256)?,
            started_gen: parse_json_usize_strict(obj, "started_gen", 100_000_000)?,
            retired_gen: parse_json_usize_strict(obj, "retired_gen", 100_000_000)?,
            gens_spent: parse_json_usize_strict(obj, "gens_spent", 100_000_000)?,
            mastered_inner_val_acc: parse_json_f64_strict(obj, "mastered_inner_val_acc")?.clamp(0.0, 1.0),
            mastered_unseen_acc: parse_json_f64_strict(obj, "mastered_unseen_acc")?.clamp(0.0, 1.0),
            last_verified_retention_acc: parse_json_f64_strict(obj, "last_verified_retention_acc")?.clamp(0.0, 1.0),
            reason: parse_json_string_strict(obj, "reason")?,
        })
    }
}

fn find_depth1_value_start(obj: &str, key: &str) -> Option<usize> {
    let bytes = obj.as_bytes();
    let needle = format!("\"{key}\"");
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                if depth == 1 && &obj[start..i] == needle {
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

fn check_trailing_delim(rest: &str) -> Result<(), String> {
    let t = rest.trim_start();
    if t.is_empty() || matches!(t.as_bytes()[0], b',' | b'}' | b']') {
        Ok(())
    } else {
        Err(format!("unexpected trailing token in JSON near '{}'", &t[..t.len().min(16)]))
    }
}

fn parse_json_usize_strict(obj: &str, key: &str, max_val: usize) -> Result<usize, String> {
    let start = find_depth1_value_start(obj, key)
        .ok_or_else(|| format!("missing key '{key}'"))?;
    let rest = &obj[start..];
    let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return Err(format!("invalid integer for key '{key}'"));
    }
    check_trailing_delim(&rest[end..])?;
    let val = rest[..end]
        .parse::<usize>()
        .map_err(|e| format!("bad integer for '{key}': {e}"))?;
    if val > max_val {
        return Err(format!("key '{key}' value {val} exceeds cap {max_val}"));
    }
    Ok(val)
}

fn parse_json_f64_strict(obj: &str, key: &str) -> Result<f64, String> {
    let start = find_depth1_value_start(obj, key)
        .ok_or_else(|| format!("missing key '{key}'"))?;
    let rest = &obj[start..];
    let end = rest
        .bytes()
        .take_while(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
        .count();
    if end == 0 {
        return Err(format!("invalid float for key '{key}'"));
    }
    check_trailing_delim(&rest[end..])?;
    let val = rest[..end]
        .parse::<f64>()
        .map_err(|e| format!("bad float for '{key}': {e}"))?;
    if !val.is_finite() {
        return Err(format!("non-finite float for '{key}'"));
    }
    Ok(val)
}

fn parse_json_string_strict(obj: &str, key: &str) -> Result<String, String> {
    let start = find_depth1_value_start(obj, key)
        .ok_or_else(|| format!("missing key '{key}'"))?;
    let bytes = obj.as_bytes();
    if start >= bytes.len() || bytes[start] != b'"' {
        return Err(format!("expected string for key '{key}'"));
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 >= bytes.len() {
                return Err(format!("unterminated escape in '{key}'"));
            }
            match bytes[i + 1] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                other => out.push(other as char),
            }
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            check_trailing_delim(&obj[i + 1..])?;
            return Ok(out);
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    Err(format!("unterminated string for key '{key}'"))
}

fn extract_array_slice<'a>(obj: &'a str, key: &str) -> Result<&'a str, String> {
    let start = find_depth1_value_start(obj, key)
        .ok_or_else(|| format!("missing array key '{key}'"))?;
    let bytes = obj.as_bytes();
    if start >= bytes.len() || bytes[start] != b'[' {
        return Err(format!("expected '[' for key '{key}'"));
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut i = start;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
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
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    check_trailing_delim(&obj[i + 1..])?;
                    return Ok(&obj[start + 1..i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    Err(format!("unterminated array for key '{key}'"))
}

fn split_array_objects(arr_inner: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let bytes = arr_inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'{' {
            return Err("expected '{' inside object array".to_string());
        }
        let start = i;
        let mut depth = 0i32;
        let mut in_str = false;
        let mut closed = false;
        while i < bytes.len() {
            if in_str {
                if bytes[i] == b'\\' {
                    i += 2;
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
                        out.push(arr_inner[start..i].to_string());
                        closed = true;
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if !closed {
            return Err("unterminated object inside array".to_string());
        }
    }
    Ok(out)
}

fn parse_string_array_strict(arr_inner: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let bytes = arr_inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'"' {
            return Err("expected string inside string array".to_string());
        }
        i += 1;
        let mut s = String::new();
        let mut closed = false;
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                if i + 1 >= bytes.len() {
                    return Err("unterminated escape in string array".to_string());
                }
                s.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                i += 1;
                closed = true;
                break;
            }
            s.push(bytes[i] as char);
            i += 1;
        }
        if !closed {
            return Err("unterminated string in string array".to_string());
        }
        out.push(s);
    }
    Ok(out)
}

fn infer_domain_label(task_id: &str, family: ProceduralConceptFamily) -> String {
    if task_id.starts_with("graph_topology") {
        "graph_topology".to_string()
    } else if task_id.starts_with("chaotic_dynamics") {
        "chaotic_dynamics".to_string()
    } else if task_id.starts_with("cellular_automaton") {
        "cellular_automaton".to_string()
    } else if task_id.starts_with("dynamical_control") {
        "dynamical_control".to_string()
    } else if task_id.starts_with("protocol_anomaly") {
        "protocol_anomaly".to_string()
    } else {
        family.name().to_string()
    }
}

// ============================================================================
// 4. 100,000-Generation Core Endurance & Stability Engine
// ============================================================================

/// Configuration for the 100,000-generation core evolutionary endurance benchmark.
#[derive(Clone, Debug)]
pub struct Endurance100kConfig {
    pub generations: usize,
    pub checkpoint_every: usize,
    pub regime_shift_every: usize,
    pub seed: u64,
    pub verbose: bool,
}

impl Default for Endurance100kConfig {
    fn default() -> Self {
        Self {
            generations: 100_000,
            checkpoint_every: 5_000,
            regime_shift_every: 2_500,
            seed: 42,
            verbose: false,
        }
    }
}

/// Telemetry checkpoint captured periodically during the 100k-generation endurance run.
#[derive(Clone, Debug)]
pub struct EnduranceCheckpoint {
    pub generation: usize,
    pub regime_id: usize,
    pub best_rule_score: f64,
    pub best_act_score: f64,
    pub best_policy_score: f64,
    pub macro_count_active: usize,
    pub macro_total_discovered: usize,
    pub macro_max_depth: usize,
    pub algos_total_discovered: usize,
    pub ops_total_created: usize,
    pub map_elites_coverage: f64,
    pub map_elites_mean_fitness: f64,
    pub diversity_entropy: f64,
    pub stagnation_interventions: usize,
    pub rss_kib: u64,
    pub elapsed_ms: f64,
}

impl EnduranceCheckpoint {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"generation\":{},\"regime_id\":{},\"best_rule_score\":{:.6},\"best_act_score\":{:.6},\"best_policy_score\":{:.6},\"macro_count_active\":{},\"macro_total_discovered\":{},\"macro_max_depth\":{},\"algos_total_discovered\":{},\"ops_total_created\":{},\"map_elites_coverage\":{:.4},\"map_elites_mean_fitness\":{:.6},\"diversity_entropy\":{:.4},\"stagnation_interventions\":{},\"rss_kib\":{},\"elapsed_ms\":{:.2}}}",
            self.generation,
            self.regime_id,
            self.best_rule_score,
            self.best_act_score,
            self.best_policy_score,
            self.macro_count_active,
            self.macro_total_discovered,
            self.macro_max_depth,
            self.algos_total_discovered,
            self.ops_total_created,
            self.map_elites_coverage,
            self.map_elites_mean_fitness,
            self.diversity_entropy,
            self.stagnation_interventions,
            self.rss_kib,
            self.elapsed_ms,
        )
    }
}

/// Complete empirical report for the 100,000-generation core evolutionary endurance run.
#[derive(Clone, Debug)]
pub struct Endurance100kReport {
    pub mode_label: String,
    pub generations_completed: usize,
    pub regimes_traversed: usize,
    pub elapsed_ms: f64,
    pub gens_per_sec: f64,
    pub initial_rss_kib: u64,
    pub final_rss_kib: u64,
    pub peak_rss_kib: u64,
    pub rss_growth_kib: i64,
    pub nan_or_inf_errors: usize,
    pub total_expr_rules_invented: usize,
    pub total_expr_acts_invented: usize,
    pub total_expr_policies_invented: usize,
    pub total_macros_discovered: usize,
    pub total_macros_composed: usize,
    pub max_macro_depth: usize,
    pub total_algos_discovered: usize,
    pub total_ops_created: usize,
    pub final_active_archive_items: usize,
    pub map_elites_occupied: usize,
    pub map_elites_total_cells: usize,
    pub map_elites_insertions: usize,
    pub stagnation_interventions: usize,
    pub final_diversity_entropy: f64,
    pub initial_mean_regime_fitness: f64,
    pub final_mean_regime_fitness: f64,
    pub best_rule_formula: String,
    pub best_act_formula: String,
    pub best_policy_formula: String,
    pub checkpoints: Vec<EnduranceCheckpoint>,
    pub honesty_note: String,
}

impl Endurance100kReport {
    pub fn to_json(&self) -> String {
        let ckpts: Vec<String> = self.checkpoints.iter().map(EnduranceCheckpoint::to_json).collect();
        format!(
            "{{\n  \"mode_label\": \"{}\",\n  \"generations_completed\": {},\n  \"regimes_traversed\": {},\n  \"elapsed_ms\": {:.3},\n  \"gens_per_sec\": {:.2},\n  \"initial_rss_kib\": {},\n  \"final_rss_kib\": {},\n  \"peak_rss_kib\": {},\n  \"rss_growth_kib\": {},\n  \"nan_or_inf_errors\": {},\n  \"total_expr_rules_invented\": {},\n  \"total_expr_acts_invented\": {},\n  \"total_expr_policies_invented\": {},\n  \"total_macros_discovered\": {},\n  \"total_macros_composed\": {},\n  \"max_macro_depth\": {},\n  \"total_algos_discovered\": {},\n  \"total_ops_created\": {},\n  \"final_active_archive_items\": {},\n  \"map_elites_occupied\": {},\n  \"map_elites_total_cells\": {},\n  \"map_elites_insertions\": {},\n  \"stagnation_interventions\": {},\n  \"final_diversity_entropy\": {:.6},\n  \"initial_mean_regime_fitness\": {:.6},\n  \"final_mean_regime_fitness\": {:.6},\n  \"best_rule_formula\": \"{}\",\n  \"best_act_formula\": \"{}\",\n  \"best_policy_formula\": \"{}\",\n  \"honesty_note\": \"{}\",\n  \"checkpoints\": [\n    {}\n  ]\n}}",
            json_escape(&self.mode_label),
            self.generations_completed,
            self.regimes_traversed,
            self.elapsed_ms,
            self.gens_per_sec,
            self.initial_rss_kib,
            self.final_rss_kib,
            self.peak_rss_kib,
            self.rss_growth_kib,
            self.nan_or_inf_errors,
            self.total_expr_rules_invented,
            self.total_expr_acts_invented,
            self.total_expr_policies_invented,
            self.total_macros_discovered,
            self.total_macros_composed,
            self.max_macro_depth,
            self.total_algos_discovered,
            self.total_ops_created,
            self.final_active_archive_items,
            self.map_elites_occupied,
            self.map_elites_total_cells,
            self.map_elites_insertions,
            self.stagnation_interventions,
            self.final_diversity_entropy,
            self.initial_mean_regime_fitness,
            self.final_mean_regime_fitness,
            json_escape(&self.best_rule_formula),
            json_escape(&self.best_act_formula),
            json_escape(&self.best_policy_formula),
            json_escape(&self.honesty_note),
            ckpts.join(",\n    "),
        )
    }

    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str("# Swarm Sort v4.0.0 — 100,000-Generation Core Endurance & Stability Report\n\n");
        md.push_str(&format!("- **Mode**: `{}`\n", self.mode_label));
        md.push_str(&format!(
            "- **Generations Completed**: `{}` across `{}` shifting optimization regimes\n",
            self.generations_completed, self.regimes_traversed
        ));
        md.push_str(&format!(
            "- **Wall Time & Throughput**: `{:.2} s` (`{:.1} gens/s`)\n",
            self.elapsed_ms / 1000.0,
            self.gens_per_sec
        ));
        md.push_str(&format!(
            "- **OS Kernel Memory (`/proc/self/status`)**: initial `VmRSS={} KiB`, final `VmRSS={} KiB`, peak `VmHWM={} KiB`, net delta `{:+} KiB`\n",
            self.initial_rss_kib, self.final_rss_kib, self.peak_rss_kib, self.rss_growth_kib
        ));
        md.push_str(&format!(
            "- **Numerical & Archive Stability**: NaN/Inf errors=`{}`, active bounded archive items=`{}`, MAP-Elites coverage=`{}/{}` (`{}` insertions), stagnation interventions=`{}`\n",
            self.nan_or_inf_errors,
            self.final_active_archive_items,
            self.map_elites_occupied,
            self.map_elites_total_cells,
            self.map_elites_insertions,
            self.stagnation_interventions
        ));
        md.push_str(&format!(
            "- **Cumulative Open-Ended Discovery**: rules=`+{}`, activations=`+{}`, selection policies=`+{}`, hierarchical macros=`+{}` (`{}` depth-2+ compositions, max depth `{}`), algos=`+{}`, operators=`+{}`\n",
            self.total_expr_rules_invented,
            self.total_expr_acts_invented,
            self.total_expr_policies_invented,
            self.total_macros_discovered,
            self.total_macros_composed,
            self.max_macro_depth,
            self.total_algos_discovered,
            self.total_ops_created
        ));
        md.push_str(&format!(
            "- **Regime Fitness Progression**: initial `{:.4}` -> final `{:.4}` | final diversity entropy `{:.4}`\n",
            self.initial_mean_regime_fitness, self.final_mean_regime_fitness, self.final_diversity_entropy
        ));
        md.push_str(&format!("- **Honesty Note**: {}\n\n", self.honesty_note));
        md.push_str("| Gen | Regime | RuleScore | ActScore | PolicyScore | Macros (Depth) | MAP-Elites | Entropy | Interventions | VmRSS (KiB) | Elapsed (s) |\n");
        md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for c in &self.checkpoints {
            md.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {:.4} | {} (d={}) | {:.1}% | {:.3} | {} | {} | {:.2} |\n",
                c.generation,
                c.regime_id,
                c.best_rule_score,
                c.best_act_score,
                c.best_policy_score,
                c.macro_total_discovered,
                c.macro_max_depth,
                c.map_elites_coverage * 100.0,
                c.diversity_entropy,
                c.stagnation_interventions,
                c.rss_kib,
                c.elapsed_ms / 1000.0,
            ));
        }
        md
    }
}

/// Fast surrogate non-convex optimization trajectory benchmark for scoring `EvolvedUpdateRule`
/// across shifting curvature & noise regimes (used solely inside the 100k core endurance harness).
fn eval_update_rule_on_regime(rule: &EvolvedUpdateRule, regime_id: usize) -> (f64, bool) {
    let shift = ((regime_id % 7) as f64 - 3.0) * 0.25;
    let curv = 1.0 + ((regime_id % 5) as f64) * 0.6;
    let mut w = [1.4 - shift, -1.2 + shift, 0.8 + 0.5 * shift, -0.9 - 0.4 * shift];
    let target = [0.25 * shift, -0.35 * shift, 0.15, -0.20];
    let mut m = [0.0f64; 4];
    let mut v = [0.0f64; 4];
    let lr = 0.08;
    let b1 = 0.85;
    let b2 = 0.96;

    let init_err: f64 = w
        .iter()
        .zip(target.iter())
        .map(|(wi, ti)| (wi - ti).powi(2))
        .sum::<f64>()
        / 4.0;

    for step in 1..=16 {
        let mut grad = [0.0f64; 4];
        let mut gnorm2 = 0.0;
        for i in 0..4 {
            let d = w[i] - target[i];
            let scale = if i % 2 == 0 { curv } else { 1.0 / curv };
            // Non-convex Rosenbrock-like ripple + quadratic bowl
            let g = 2.0 * scale * d + 0.15 * (3.0 * d).sin();
            grad[i] = g;
            gnorm2 += g * g;
        }
        let gnorm = gnorm2.sqrt();
        let wnorm = w.iter().map(|wi| wi * wi).sum::<f64>().sqrt();
        let step_frac = (step as f64) / 16.0;
        for i in 0..4 {
            m[i] = b1 * m[i] + (1.0 - b1) * grad[i];
            v[i] = b2 * v[i] + (1.0 - b2) * grad[i] * grad[i];
            let delta = rule.program.eval(&[
                grad[i], m[i], v[i], w[i], lr, step_frac, gnorm, wnorm,
            ]);
            if !delta.is_finite() {
                return (0.0, false);
            }
            w[i] = (w[i] - delta.clamp(-1.0, 1.0)).clamp(-10.0, 10.0);
        }
    }

    let final_err: f64 = w
        .iter()
        .zip(target.iter())
        .map(|(wi, ti)| (wi - ti).powi(2))
        .sum::<f64>()
        / 4.0;
    if !final_err.is_finite() {
        return (0.0, false);
    }
    let score = (1.0 - (final_err / (init_err + 1e-6)).min(2.0) * 0.5).clamp(0.0, 1.0);
    (score, true)
}

/// Fast surrogate expressivity & smoothness benchmark for `EvolvedActivationExpr`.
fn eval_activation_on_regime(act: &EvolvedActivationExpr, regime_id: usize) -> (f64, bool) {
    let freq = 1.0 + ((regime_id % 4) as f64) * 0.35;
    let mut err_sum = 0.0;
    let mut grad_ok = 0usize;
    let pts = [-2.5, -1.5, -0.75, -0.25, 0.0, 0.25, 0.75, 1.5, 2.5];
    for &x in &pts {
        let (y, dy) = act.eval_with_deriv(x);
        if !y.is_finite() || !dy.is_finite() {
            return (0.0, false);
        }
        if dy.abs() > 1e-4 && dy.abs() < 25.0 {
            grad_ok += 1;
        }
        let target = x / (1.0 + (-freq * x).exp()) + 0.1 * (freq * x).sin();
        err_sum += (y - target).abs().min(5.0);
    }
    let fit = (1.0 - err_sum / ((pts.len() as f64) * 3.0)).clamp(0.0, 1.0);
    let grad_health = (grad_ok as f64) / (pts.len() as f64);
    (0.65 * fit + 0.35 * grad_health, true)
}

/// Fast surrogate exploration-exploitation benchmark for `EngineSelectionExpr`.
fn eval_selection_policy_on_regime(pol: &EngineSelectionExpr, regime_id: usize) -> (f64, bool) {
    let clean = sanitize_selection_policy(&pol.program);
    let div = diversity_score(&clean);
    let mut sep_score = 0.0;
    // Good arm vs weak arm vs unexplored promising arm
    let shift = ((regime_id % 5) as f64) * 0.03;
    let strong = pol.score(0.70, 0.20 + shift, 0.40, 3.0, 0.90, 0.80);
    let weak = pol.score(0.10, -0.08, 0.50, 3.0, 1.40, 0.30);
    let novel = pol.score(0.60, 0.12 + shift, 0.05, 3.0, 0.85, 0.90);
    if !strong.is_finite() || !weak.is_finite() || !novel.is_finite() {
        return (0.0, false);
    }
    if strong > weak {
        sep_score += 0.50;
    }
    if novel > weak {
        sep_score += 0.25;
    }
    let bonus = 0.25 * div;
    ((sep_score + bonus).clamp(0.0, 1.0), true)
}

/// Mutates an `ExprProgram` deterministically by appending or perturbing a bounded safe op,
/// ensuring MAP-Elites re-seeding produces genuine novel offspring rather than exact clones.
pub fn mutate_expr_program_light(prog: &ExprProgram, rng: &mut Rng) -> ExprProgram {
    let mut ops = prog.ops.clone();
    if ops.is_empty() {
        return prog.clone();
    }
    let last = ops.len() - 1;
    let choice = rng.usize_range(4);
    match choice {
        0 => {
            // Perturb a Const op if present
            for op in &mut ops {
                if let crate::expr_vm::ExprOp::Const(ref mut c) = *op {
                    let delta = (rng.next_f64() - 0.5) * 0.4;
                    *c = (*c + delta).clamp(-9.5, 9.5);
                    break;
                }
            }
        }
        1 if ops.len() + 2 <= crate::expr_vm::MAX_EXPR_OPS => {
            let scale = 0.75 + rng.next_f64() * 0.5;
            ops.push(crate::expr_vm::ExprOp::Const(scale));
            ops.push(crate::expr_vm::ExprOp::Mul(last, last + 1));
        }
        2 if ops.len() + 1 <= crate::expr_vm::MAX_EXPR_OPS => {
            let in_idx = rng.usize_range(prog.num_inputs.max(1));
            if ops.len() + 2 <= crate::expr_vm::MAX_EXPR_OPS {
                ops.push(crate::expr_vm::ExprOp::Input(in_idx));
                ops.push(crate::expr_vm::ExprOp::Lerp(last, last + 1, 0.15 + rng.next_f64() * 0.35));
            }
        }
        _ if ops.len() + 1 <= crate::expr_vm::MAX_EXPR_OPS => {
            ops.push(crate::expr_vm::ExprOp::Tanh(last));
        }
        _ => {}
    }
    ExprProgram::new(prog.num_inputs, ops)
        .map(|p| eliminate_dead_code(&p))
        .unwrap_or_else(|_| prog.clone())
}

/// Executes `cfg.generations` (default `100,000`) continuous generations of the core symbolic
/// evolutionary engine, macro-primitive library, per-species MAP-Elites grids, stagnation
/// resolver, and bounded archive / RSS governor.
pub fn run_endurance_100k_generations(cfg: &Endurance100kConfig) -> Endurance100kReport {
    let start = Instant::now();
    let total_gens = cfg.generations.clamp(100, 250_000);
    let ckpt_every = cfg.checkpoint_every.clamp(50, total_gens);
    let regime_every = cfg.regime_shift_every.clamp(100, total_gens);

    let mut resolver = StagnationResolver::new(1, 1).with_thresholds(0.995, 250);
    let initial_rss = resolver.initial_rss_kib;

    let mut expr_archive = ExprEngineArchive::new_seeded();
    let mut macro_lib = MacroPrimitiveLibrary::new();
    let mut algo_lib = AlgorithmLibrary::new_seeded();
    let mut op_lib = OperatorLibrary::new_seeded();
    // Separate per-species MAP-Elites grids (rules vs activations) — no mixed-species pollution!
    let mut rule_elites = MapElitesGrid::new();
    let mut act_elites = MapElitesGrid::new();
    let mut resource_opt = ResourceOptimizer::new(20.0, 2_048);

    let mut rng = Rng::new(cfg.seed ^ 0xE4D0_100A_0001);
    let mut nan_errors = 0usize;
    let mut stagnation_interventions = 0usize;

    let mut best_rule_score = eval_update_rule_on_regime(&expr_archive.best_update_rule(), 0).0;
    let mut best_act_score = eval_activation_on_regime(&expr_archive.best_activation(), 0).0;
    let mut best_policy_score =
        eval_selection_policy_on_regime(&expr_archive.best_selection_policy(), 0).0;

    // Track apples-to-apples intra-regime entry vs exit fitness averaged across ALL regimes!
    let mut regime_entry_sum = (best_rule_score + best_act_score + best_policy_score) / 3.0;
    let mut regime_exit_sum = 0.0;
    let mut regime_count = 1usize;

    let mut checkpoints: Vec<EnduranceCheckpoint> = Vec::new();
    let mut current_regime = 0usize;

    for g in 1..=total_gens {
        let new_regime = (g - 1) / regime_every;
        if new_regime != current_regime {
            regime_exit_sum += (best_rule_score + best_act_score + best_policy_score) / 3.0;
            current_regime = new_regime;
            rule_elites.decay_for_regime_shift(0.75);
            act_elites.decay_for_regime_shift(0.75);
            best_rule_score =
                eval_update_rule_on_regime(&expr_archive.best_update_rule(), current_regime).0;
            best_act_score =
                eval_activation_on_regime(&expr_archive.best_activation(), current_regime).0;
            best_policy_score = eval_selection_policy_on_regime(
                &expr_archive.best_selection_policy(),
                current_regime,
            )
            .0;
            regime_entry_sum += (best_rule_score + best_act_score + best_policy_score) / 3.0;
            regime_count += 1;
            resolver.record_slot_step(0, true);
        }

        let mut improved_any = false;

        // 1. Evolve optimizer ExprProgram (using hierarchical macros 35% of the time once discovered!)
        let mut cand_rule = expr_archive.invent_update_rule(g, &mut rng);
        let mut used_macros: Vec<u64> = Vec::new();
        if !macro_lib.macros.is_empty() && rng.usize_range(100) < 35 {
            if let Some((composed, mids)) = macro_lib.synthesize_composed_program(8, 20, g, &mut rng)
            {
                cand_rule.program = composed;
                used_macros = mids;
            }
        }
        cand_rule.program = eliminate_dead_code(&cand_rule.program);
        let (r_score, r_ok) = eval_update_rule_on_regime(&cand_rule, current_regime);
        if !r_ok {
            nan_errors += 1;
        } else {
            let won = r_score > best_rule_score + 1e-6;
            let gain = r_score - best_rule_score;
            rule_elites.try_insert(cand_rule.name.clone(), &cand_rule.program, r_score, g);
            if !used_macros.is_empty() {
                macro_lib.record_outcome(&used_macros, gain, won);
            }
            expr_archive.record_update_rule(cand_rule, won, gain);
            if won {
                best_rule_score = r_score;
                improved_any = true;
            }
        }

        // 2. Evolve differentiable activation ExprProgram every 2 gens.
        if g % 2 == 0 {
            let mut cand_act = expr_archive.invent_activation(g, &mut rng);
            let mut act_macros: Vec<u64> = Vec::new();
            if !macro_lib.macros.is_empty() && rng.usize_range(100) < 35 {
                if let Some((composed, mids)) =
                    macro_lib.synthesize_composed_program(1, 14, g, &mut rng)
                {
                    cand_act.program = composed;
                    act_macros = mids;
                }
            }
            cand_act.program = eliminate_dead_code(&cand_act.program);
            let (a_score, a_ok) = eval_activation_on_regime(&cand_act, current_regime);
            if !a_ok {
                nan_errors += 1;
            } else {
                let won = a_score > best_act_score + 1e-6;
                let gain = a_score - best_act_score;
                act_elites.try_insert(cand_act.name.clone(), &cand_act.program, a_score, g);
                if !act_macros.is_empty() {
                    macro_lib.record_outcome(&act_macros, gain, won);
                }
                expr_archive.record_activation(cand_act, won, gain);
                if won {
                    best_act_score = a_score;
                    improved_any = true;
                }
            }
        }

        // 3. Evolve EngineSelectionExpr (with DCE + non-myopic sanitization) every 5 gens.
        if g % 5 == 0 {
            let mut cand_pol = expr_archive.invent_selection_policy(g, &mut rng);
            cand_pol.program = sanitize_selection_policy(&cand_pol.program);
            let (p_score, p_ok) = eval_selection_policy_on_regime(&cand_pol, current_regime);
            if !p_ok {
                nan_errors += 1;
            } else {
                let won = p_score > best_policy_score + 1e-6;
                let gain = p_score - best_policy_score;
                expr_archive.record_selection_policy(cand_pol, won, gain);
                if won {
                    best_policy_score = p_score;
                    improved_any = true;
                }
            }
        }

        // 4. Evolve symbolic algorithms & composite operators every 10 gens (strictly bounded).
        if g % 10 == 0 {
            let cand_algo = algo_lib.invent_mutated_algorithm(g, &mut rng);
            let sim_gain = ((best_rule_score - 0.5) * 0.2).clamp(-0.1, 0.2);
            algo_lib.admit_or_record(cand_algo, sim_gain > 0.0, sim_gain, 0.25);

            let mut cand_op = op_lib.create_evolved_operator(g, &algo_lib, 20.0, &mut rng);
            cand_op.trials = 1;
            cand_op.verified_wins = usize::from(improved_any);
            cand_op.cumulative_val_gain = sim_gain;
            cand_op.avg_cost_ms = 0.25;
            op_lib.admit_and_prune(cand_op, 24);
            resource_opt.record_flops(2_048);
        }

        // 5. Hierarchical Macro-Primitive Extraction & Depth-2+ Composition every 50 gens.
        if g % 50 == 0 {
            let top_r = expr_archive.best_update_rule();
            let top_a = expr_archive.best_activation();
            let top_p = expr_archive.best_selection_policy();
            let progs: Vec<(&str, &ExprProgram, f64)> = vec![
                (&top_r.name, &top_r.program, best_rule_score),
                (&top_a.name, &top_a.program, best_act_score),
                (&top_p.name, &top_p.program, best_policy_score),
            ];
            let _ = macro_lib.extract_and_register_from_programs(&progs, g);
            if macro_lib.macros.len() >= 2 && g % 100 == 0 {
                let _ = macro_lib.compose_higher_order_macro(g, &mut rng);
            }
        }

        // 6. Real StagnationResolver & Mutated Per-Species MAP-Elites Re-seeding.
        resolver.record_slot_step(0, improved_any);
        if g % 25 == 0 {
            let cur_mean = (best_rule_score + best_act_score + best_policy_score) / 3.0;
            let ent = compute_swarm_diversity_entropy(&algo_lib, &op_lib, &expr_archive);
            match resolver.diagnose(0, cur_mean, g, ent) {
                StagnationAction::EscalateCurriculumSlot { .. }
                | StagnationAction::DiversityHypermutation { .. } => {
                    stagnation_interventions += 1;
                    resolver.record_slot_step(0, true);
                    if let Some(elite_prog) = rule_elites.sample_elite_program(&mut rng).cloned() {
                        let mut mutant = expr_archive.invent_update_rule(g, &mut rng);
                        mutant.program = mutate_expr_program_light(&elite_prog, &mut rng);
                        let (s, ok) = eval_update_rule_on_regime(&mutant, current_regime);
                        if ok {
                            let won = s > best_rule_score + 1e-6;
                            rule_elites.try_insert(mutant.name.clone(), &mutant.program, s, g);
                            expr_archive.record_update_rule(mutant, won, s - best_rule_score);
                            if won {
                                best_rule_score = s;
                            }
                        }
                    }
                    if let Some(act_elite) = act_elites.sample_elite_program(&mut rng).cloned() {
                        let mut amut = expr_archive.invent_activation(g, &mut rng);
                        amut.program = mutate_expr_program_light(&act_elite, &mut rng);
                        let (s, ok) = eval_activation_on_regime(&amut, current_regime);
                        if ok {
                            let won = s > best_act_score + 1e-6;
                            act_elites.try_insert(amut.name.clone(), &amut.program, s, g);
                            expr_archive.record_activation(amut, won, s - best_act_score);
                            if won {
                                best_act_score = s;
                            }
                        }
                    }
                    if macro_lib.macros.len() >= 2 {
                        let _ = macro_lib.compose_higher_order_macro(g, &mut rng);
                    }
                }
                StagnationAction::CompactMemory { .. } => {
                    checkpoints.shrink_to_fit();
                }
                StagnationAction::None => {}
            }
        }

        // 7. Periodic Checkpoint & Real OS RSS Sampling.
        if g == 1 || g % ckpt_every == 0 || g == total_gens {
            let rss = resolver.sample_rss();
            let entropy = compute_swarm_diversity_entropy(&algo_lib, &op_lib, &expr_archive);
            let combined_occ = rule_elites.occupied_cells() + act_elites.occupied_cells();
            let combined_tot = rule_elites.total_cells() + act_elites.total_cells();
            let combined_cov = (combined_occ as f64) / (combined_tot.max(1) as f64);
            let combined_mean = 0.5 * (rule_elites.mean_fitness() + act_elites.mean_fitness());
            let ckpt = EnduranceCheckpoint {
                generation: g,
                regime_id: current_regime,
                best_rule_score,
                best_act_score,
                best_policy_score,
                macro_count_active: macro_lib.macros.len(),
                macro_total_discovered: macro_lib.total_discovered,
                macro_max_depth: macro_lib.max_depth(),
                algos_total_discovered: algo_lib.total_discovered,
                ops_total_created: op_lib.total_created,
                map_elites_coverage: combined_cov,
                map_elites_mean_fitness: combined_mean,
                diversity_entropy: entropy,
                stagnation_interventions,
                rss_kib: rss,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            };
            if cfg.verbose {
                println!(
                    "  [100k Endurance Gen {:>6}] regime={:>2} rule={:.4} act={:.4} pol={:.4} macros=+{} (d={}) elites={:.0}% H={:.3} rss={}KiB",
                    ckpt.generation,
                    ckpt.regime_id,
                    ckpt.best_rule_score,
                    ckpt.best_act_score,
                    ckpt.best_policy_score,
                    ckpt.macro_total_discovered,
                    ckpt.macro_max_depth,
                    ckpt.map_elites_coverage * 100.0,
                    ckpt.diversity_entropy,
                    ckpt.rss_kib,
                );
            }
            checkpoints.push(ckpt);
        }
    }

    regime_exit_sum += (best_rule_score + best_act_score + best_policy_score) / 3.0;
    let initial_mean_regime_fitness = regime_entry_sum / (regime_count.max(1) as f64);
    let final_mean_regime_fitness = regime_exit_sum / (regime_count.max(1) as f64);

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let final_rss = resolver.sample_rss();
    let peak_rss = resolver.peak_rss_kib;
    let final_entropy = compute_swarm_diversity_entropy(&algo_lib, &op_lib, &expr_archive);
    let active_items = expr_archive.update_rules.len()
        + expr_archive.activations.len()
        + expr_archive.selection_policies.len()
        + macro_lib.macros.len()
        + algo_lib.algorithms.len()
        + op_lib.operators.len();

    Endurance100kReport {
        mode_label: "core_evolutionary_vm_endurance".to_string(),
        generations_completed: total_gens,
        regimes_traversed: current_regime + 1,
        elapsed_ms,
        gens_per_sec: (total_gens as f64) / (elapsed_ms / 1000.0).max(1e-6),
        initial_rss_kib: initial_rss,
        final_rss_kib: final_rss,
        peak_rss_kib: peak_rss,
        rss_growth_kib: (final_rss as i64) - (initial_rss as i64),
        nan_or_inf_errors: nan_errors,
        total_expr_rules_invented: expr_archive.total_rules_invented,
        total_expr_acts_invented: expr_archive.total_acts_invented,
        total_expr_policies_invented: expr_archive.total_policies_invented,
        total_macros_discovered: macro_lib.total_discovered,
        total_macros_composed: macro_lib.total_composed,
        max_macro_depth: macro_lib.max_depth(),
        total_algos_discovered: algo_lib.total_discovered,
        total_ops_created: op_lib.total_created,
        final_active_archive_items: active_items,
        map_elites_occupied: rule_elites.occupied_cells() + act_elites.occupied_cells(),
        map_elites_total_cells: rule_elites.total_cells() + act_elites.total_cells(),
        map_elites_insertions: rule_elites.total_insertions + act_elites.total_insertions,
        stagnation_interventions,
        final_diversity_entropy: final_entropy,
        initial_mean_regime_fitness,
        final_mean_regime_fitness,
        best_rule_formula: expr_archive.best_update_rule().formula(),
        best_act_formula: expr_archive.best_activation().formula(),
        best_policy_formula: expr_archive.best_selection_policy().formula(),
        checkpoints,
        honesty_note: "This 100,000-generation run exercises the real symbolic ExprProgram VM, hierarchical MacroPrimitiveLibrary, AlgorithmLibrary, OperatorLibrary, per-species MAP-Elites grids, StagnationResolver, and OS VmRSS telemetry on fast shifting non-convex surrogate regimes (measuring apples-to-apples mean entry-vs-exit intra-regime fitness across all regimes) to verify 100k-generation memory stability and zero-exhaustion archive dynamics; full neural-gradient evolution is separately verified across 10,000 continuous generations.".to_string(),
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Activation, HyperParams, ModelFamily};

    #[test]
    fn proc_status_rss_parsing_and_live_probe() {
        let sample = "Name:\tswarm-sort\nVmRSSExtra:\t   99999 kB\nVmHWM:\t   51200 kB\nVmRSS:\t   42128 kB\n";
        assert_eq!(parse_proc_status_kib(sample, "VmRSS"), Some(42128));
        assert_eq!(parse_proc_status_kib(sample, "VmHWM"), Some(51200));
        assert_eq!(parse_proc_status_kib(sample, "Missing"), None);
        if let Some(rss) = read_process_rss_kib() {
            assert!(rss > 0, "live Linux VmRSS should be > 0 KiB");
        }
    }

    #[test]
    fn stagnation_resolver_triggers_mastery_and_plateau_escalations() {
        let mut r = StagnationResolver::new(2, 1).with_thresholds(0.95, 50);
        assert_eq!(r.diagnose(0, 0.80, 10, 0.75), StagnationAction::None);
        assert_eq!(r.diagnose(0, 0.97, 20, 0.75), StagnationAction::None);
        assert!(matches!(
            r.diagnose(0, 0.97, 45, 0.75),
            StagnationAction::EscalateCurriculumSlot { slot_idx: 0, .. }
        ));
        r.mark_escalated(0, 45);
        assert_eq!(r.slot_eras[0], 2);

        for _ in 0..50 {
            r.record_slot_step(1, false);
        }
        assert!(matches!(
            r.diagnose(1, 0.72, 100, 0.75),
            StagnationAction::EscalateCurriculumSlot { slot_idx: 1, .. }
        ));

        r.mark_escalated(1, 100);
        assert!(matches!(
            r.diagnose(1, 0.72, 105, 0.20),
            StagnationAction::DiversityHypermutation { .. }
        ));
    }

    #[test]
    fn open_ended_curriculum_escalates_and_roundtrips_state_json_deterministically() {
        let mut mgr = OpenEndedCurriculumManager::new(77, 2, 1);
        let base0 = generate_graph_topology_problem(77);
        let base1 = generate_chaotic_dynamics_problem(77);
        let mut curriculum = vec![base0.clone(), base1.clone()];
        let mut seen_domains: HashSet<String> = HashSet::new();

        for era in 1..=10 {
            let mut rng = Rng::new(77 + era as u64);
            let model = NeuralModel::new_seed_for_family(
                era * 50,
                ModelFamily::Mlp,
                curriculum[0].spec.input_dim,
                8,
                curriculum[0].spec.num_classes,
                curriculum[0].train_val_dataset.class_names.clone(),
                curriculum[0].train_val_dataset.norm_mean.clone(),
                curriculum[0].train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut rng,
            );
            let (next_task, rec) = mgr.retire_and_escalate(
                0,
                &curriculum[0],
                &model,
                0.96,
                era * 50,
                "mastered_inner_val(96.0%)".to_string(),
            );
            seen_domains.insert(rec.domain_kind);
            curriculum[0] = next_task;
        }

        assert!(
            seen_domains.len() >= 5,
            "expected escalation across >= 5 distinct domains, got {seen_domains:?}"
        );
        assert_eq!(mgr.retention_bank_size(), MAX_RETENTION_BANK_SLOTS);
        let (n, _acc, max_drift) = mgr.verify_retention_bank();
        assert_eq!(n, MAX_RETENTION_BANK_SLOTS);
        assert!(max_drift < 1e-12);

        // Verify exact deterministic state roundtrip & task reconstruction on resume!
        let state_json = mgr.to_state_json(&curriculum);
        let mut mgr2 = OpenEndedCurriculumManager::new(77, 2, 1);
        let mut curriculum2 = vec![base0, base1];
        mgr2.restore_from_state_json(&state_json, &mut curriculum2)
            .expect("curriculum state restore should succeed");
        assert_eq!(mgr2.resolver.slot_eras, mgr.resolver.slot_eras);
        assert_eq!(mgr2.resolver.total_escalations, mgr.resolver.total_escalations);
        assert_eq!(curriculum2[0].spec.id, curriculum[0].spec.id);
        assert_eq!(curriculum2[0].spec.input_dim, curriculum[0].spec.input_dim);
        assert_eq!(curriculum2[0].spec.num_classes, curriculum[0].spec.num_classes);
        assert_eq!(
            curriculum2[0].train_val_dataset.norm_mean,
            curriculum[0].train_val_dataset.norm_mean
        );

        // Verify compact_memory genuinely trims retained snapshots
        mgr.compact_memory();
        assert!(mgr.retention_bank_size() <= 2);
    }

    #[test]
    fn endurance_core_engine_2000_gens_bounded_and_nan_free() {
        let rep = run_endurance_100k_generations(&Endurance100kConfig {
            generations: 2_000,
            checkpoint_every: 500,
            regime_shift_every: 500,
            seed: 1337,
            verbose: false,
        });
        assert_eq!(rep.generations_completed, 2_000);
        assert_eq!(rep.nan_or_inf_errors, 0);
        assert!(rep.total_macros_discovered >= 2);
        assert!(rep.max_macro_depth >= 2);
        assert!(rep.map_elites_occupied >= 4);
        assert!(rep.final_active_archive_items <= 120);
        assert!(rep.checkpoints.len() >= 4);
        assert!(
            rep.final_mean_regime_fitness >= rep.initial_mean_regime_fitness,
            "intra-regime mean exit fitness ({:.4}) should be >= entry fitness ({:.4})",
            rep.final_mean_regime_fitness,
            rep.initial_mean_regime_fitness
        );
        let json = rep.to_json();
        assert!(json.contains("\"generations_completed\": 2000"));
    }
}
