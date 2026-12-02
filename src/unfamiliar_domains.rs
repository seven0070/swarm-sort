//! Unfamiliar Non-Classification & Real-World Domains, 6-Domain Cross-Domain Continual
//! Learning, Continuous Nonlinear System Identification, Closed-Loop Control Rollouts &
//! Statistically Powered 24-Task Blind Unseen Generalization Suite (`v4.0.0`).
//!
//! Eliminates narrow benchmark saturation with zero external dependencies and zero
//! task-specific hardcoding:
//! 1. **CellularAutomatonReasoning (`16D -> 4C`)**: exact discrete simulation of elementary
//!    1D cellular automata (Rules `30, 54, 90, 110, 150, 184`) on 16-bit cyclic tapes for
//!    `t in 2..=3` steps with strictly disjoint tape partitions across train/val/unseen.
//! 2. **DynamicalControlPolicy (`16D -> 4C`) + Closed-Loop Physics Simulator (`ControlEnvironment`)**:
//!    2D damped inverted-pendulum / cart-stabilizer & target-tracking physics with RK2
//!    integration, wind gusts, quadratic energy/cross-coupling observations, and real
//!    closed-loop rollout evaluation (`evaluate_closed_loop_control`) against random, static,
//!    and nonlinear LQR reference policies.
//! 3. **Continuous Nonlinear Regression / System Identification (`12D -> R`)**: coupled
//!    nonlinear ODE systems (`LotkaVolterra`, `DampedDuffing`, `VanDerPol`, `ChemicalKinetics`)
//!    integrated via RK4, evaluated with unseen RMSE, MAE, and R^2 at exact compute-matched
//!    gradient-step parity between static Adam and Swarm Sort's evolved `EvolvedUpdateRule` +
//!    `EvolvedActivationExpr`.
//! 4. **ProtocolAnomalyStream (`16D -> 4C`)**: operational simulated packet/telemetry stream
//!    anomaly classification (`normal_burst`, `replay_loop_storm`, `entropy_exfiltration`,
//!    `framing_timing_drift`).
//! 5. **6-Domain Cross-Domain Continual Learning (`run_six_domain_continual_benchmark`)**:
//!    `Graph -> Chaos -> CellularAutomaton -> DynamicalControl -> ProtocolAnomaly -> RadialManifold`
//!    (`16D -> 4C`), comparing Naive Continual vs. Universal Empirical-Fisher EWC + Balanced
//!    Multi-Class Replay.
//! 6. **Statistically Powered 24-Task Blind Unseen Suite (`run_large_blind_unseen_suite`)**:
//!    3-way evaluation (`SingleShotStatic`, `ComputeMatchedBestOfK`, `EvolvedSwarmSort`) with
//!    exact per-task and aggregate gradient-step parity, loss-explosion-guarded validation
//!    selection, paired Student-t, paired Cohen's d, Wilcoxon signed-rank test, and
//!    deterministic 95% percentile bootstrap CIs.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::f64::consts::PI;
use std::time::Instant;

use crate::algo_synth::{AlgorithmLibrary, LearningAlgorithmProgram};
use crate::avalanche_cl::EwcAnchor;
use crate::continual_general::{
    generate_chaotic_dynamics_problem, generate_graph_topology_problem,
    train_evolved_act_net_counted, train_model_with_algorithm_counted,
    train_model_with_expr_rule_counted, MultiClassReplayBuffer, PairedStats,
    student_t_two_tailed_p,
};
use crate::dataset::{Dataset, Sample};
use crate::expr_vm::{
    EvolvedActivationExpr, EvolvedActivationNet, EvolvedUpdateRule, ExprEngineArchive,
};
use crate::model::{argmax, Activation, HyperParams, Layer, ModelFamily, NeuralModel};
use crate::op_evolution::{execute_operator, OperatorLibrary};
use crate::problem_gen::{
    generate_procedural_problem, DatasetProfile, ProceduralConceptFamily, ProceduralProblem,
    ProceduralTaskSpec,
};
use crate::providers::json_escape;
use crate::rng::Rng;
use crate::unseen_bench::evaluate_model_unseen;

const CA_CONFIG_SALT: u64 = 0xCA1D_0000_C00F;
const CA_CAL_SALT: u64 = 0xCA1D_0000_CA1B;
const CA_TRAIN_SALT: u64 = 0xCA1D_0001_A110;
const CA_VAL_SALT: u64 = 0xCA1D_0002_B220;
const CA_UNSEEN_SALT: u64 = 0xCA1D_0003_D00D;

const CTRL_ENV_SALT: u64 = 0xC791_0000_E070;
const CTRL_CAL_SALT: u64 = 0xC791_0000_CA1B;
const CTRL_TRAIN_SALT: u64 = 0xC791_0001_A110;
const CTRL_VAL_SALT: u64 = 0xC791_0002_B220;
const CTRL_UNSEEN_SALT: u64 = 0xC791_0003_D00D;
const CTRL_ROLLOUT_SALT: u64 = 0xC791_0004_9011;

const REG_PARAM_SALT: u64 = 0x9E60_0000_9A9A;
const REG_TRAIN_SALT: u64 = 0x9E60_0001_A110;
const REG_VAL_SALT: u64 = 0x9E60_0002_B220;
const REG_UNSEEN_SALT: u64 = 0x9E60_0003_D00D;

const PROTO_PARAM_SALT: u64 = 0x9907_0000_9A9A;
const PROTO_TRAIN_SALT: u64 = 0x9907_0001_A110;
const PROTO_VAL_SALT: u64 = 0x9907_0002_B220;
const PROTO_UNSEEN_SALT: u64 = 0x9907_0003_D00D;

const LARGE_SUITE_SALT: u64 = 0x4000_B11D_247A_5EED;
const VAL_LOSS_EXPLOSION_GUARD: f64 = 1.5;

const CA_RULES: [u8; 6] = [30, 54, 90, 110, 150, 184];

// ============================================================================
// Domain (A): CellularAutomatonReasoning (16D -> 4C)
// ============================================================================

#[inline]
fn step_elementary_ca_16(state: u16, rule: u8) -> u16 {
    let mut next = 0u16;
    for i in 0..16u32 {
        let left = (state >> ((i + 15) & 15)) & 1;
        let center = (state >> i) & 1;
        let right = (state >> ((i + 1) & 15)) & 1;
        let pattern = ((left << 2) | (center << 1) | right) as u8;
        if ((rule >> pattern) & 1) != 0 {
            next |= 1u16 << i;
        }
    }
    next
}

#[inline]
fn evolve_elementary_ca_16(initial_tape: u16, rule: u8, steps: usize) -> u16 {
    let mut state = initial_tape;
    for _ in 0..steps {
        state = step_elementary_ca_16(state, rule);
    }
    state
}

#[inline]
fn ca_active_edges_16(state: u16) -> u32 {
    (state ^ state.rotate_left(1)).count_ones()
}

/// Deterministic split bucket (`0 = train`, `1 = val`, `2 = unseen`) over 16-bit cyclic tapes,
/// guaranteeing mathematical disjointness across splits with zero tape overlap.
#[inline]
fn ca_tape_split_bucket(tape: u16, seed: u64) -> u64 {
    let mut x = (tape as u64).wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) % 3
}

fn sample_structured_ca_tape(rng: &mut Rng) -> u16 {
    let mut tape = 0u16;
    match rng.usize_range(4) {
        // 0: Contiguous domain block with 0..=1 localized defect flip
        0 => {
            let len = 2 + rng.usize_range(13); // 2..=14
            for b in 0..len {
                tape |= 1u16 << b;
            }
            if rng.next_f64() < 0.45 {
                let flip = rng.usize_range(16) as u32;
                tape ^= 1u16 << flip;
            }
        }
        // 1: Periodic stripe/wave segment (period 2..=4) over an active arc
        1 => {
            let period = 2 + rng.usize_range(3);
            let arc = 5 + rng.usize_range(12); // 5..=16
            let invert = rng.next_u64() % 2 == 1;
            for b in 0..arc {
                let on = (b % period) == 0;
                if on ^ invert {
                    tape |= 1u16 << b;
                }
            }
            if rng.next_f64() < 0.35 {
                tape ^= 1u16 << (rng.usize_range(16) as u32);
            }
        }
        // 2: Two interacting domain pulses separated around the cyclic ring
        2 => {
            let l1 = 1 + rng.usize_range(6);
            let gap = 2 + rng.usize_range(5);
            let l2 = 1 + rng.usize_range(6);
            for b in 0..l1 {
                tape |= 1u16 << (b % 16);
            }
            for b in 0..l2 {
                tape |= 1u16 << ((l1 + gap + b) % 16);
            }
            if rng.next_f64() < 0.30 {
                tape ^= 1u16 << (rng.usize_range(16) as u32);
            }
        }
        // 3: Coherent high-stickiness or alternating Markov soup
        _ => {
            let target_density = rng.uniform(0.18, 0.82);
            let stay_prob = if rng.next_u64() % 2 == 0 {
                rng.uniform(0.68, 0.92)
            } else {
                rng.uniform(0.08, 0.30)
            };
            let mut cur = u8::from(rng.next_f64() < target_density);
            for bit in 0..16u32 {
                if bit > 0 && rng.next_f64() >= stay_prob {
                    cur = if rng.next_f64() < target_density { 1 } else { 0 };
                }
                if cur != 0 {
                    tape |= 1u16 << bit;
                }
            }
        }
    }
    // Apply random cyclic rotation so absolute cell index cannot leak.
    tape.rotate_left(rng.usize_range(16) as u32)
}

fn encode_ca_tape_features(tape: u16, rng: &mut Rng) -> Vec<f64> {
    let mut feats = Vec::with_capacity(16);
    for i in 0..16u32 {
        let bit_sign = |idx: u32| -> f64 {
            if ((tape >> (idx & 15)) & 1) != 0 {
                1.0
            } else {
                -1.0
            }
        };
        let b = bit_sign(i);
        let b_l = bit_sign(i + 15);
        let b_r = bit_sign(i + 1);
        let b_l2 = bit_sign(i + 14);
        let b_r2 = bit_sign(i + 2);
        // Primary {-1, +1} cell state + subtle 1-hop & 2-hop cyclic-neighborhood context
        // computed strictly from the initial tape (zero target leakage).
        let local_xor_ctx = b_l * b_r;
        let local_slope = 0.5 * (b_l + b_r);
        let two_hop_ctx = b_l2 * b_r2;
        let val = b + 0.16 * local_xor_ctx + 0.10 * local_slope + 0.06 * two_hop_ctx
            + rng.normal() * 0.02;
        feats.push(val);
    }
    feats
}

#[derive(Clone, Copy, Debug)]
struct CaTaskConfig {
    rule: u8,
    steps: usize,
    pop_threshold: u32,
    edge_threshold: u32,
}

fn calibrate_ca_config(seed: u64) -> CaTaskConfig {
    let mut cfg_rng = Rng::new(seed ^ CA_CONFIG_SALT);
    let rule = CA_RULES[cfg_rng.usize_range(CA_RULES.len())];
    let steps = 2 + cfg_rng.usize_range(2); // 2..=3 discrete CA evolution steps

    let mut cal_rng = Rng::new(seed ^ CA_CAL_SALT);
    let mut stats: Vec<(u32, u32)> = Vec::with_capacity(512);
    for _ in 0..512 {
        let tape = sample_structured_ca_tape(&mut cal_rng);
        let evolved = evolve_elementary_ca_16(tape, rule, steps);
        stats.push((evolved.count_ones(), ca_active_edges_16(evolved)));
    }

    // Choose integer thresholds (pop_thr, edge_thr) strictly on the independent calibration draw
    // that maximize the minimum 4-quadrant support so no symbolic regime is degenerate.
    let mut best_min = 0usize;
    let mut best_pop_thr = 7u32;
    let mut best_edge_thr = 6u32;
    for pt in 5u32..=12u32 {
        for et in [4u32, 6, 8, 10, 12] {
            let mut counts = [0usize; 4];
            for &(p, e) in &stats {
                let c = usize::from(p >= pt) * 2 + usize::from(e >= et);
                counts[c] += 1;
            }
            let min_c = counts.iter().copied().min().unwrap_or(0);
            if min_c > best_min {
                best_min = min_c;
                best_pop_thr = pt;
                best_edge_thr = et;
            }
        }
    }

    CaTaskConfig {
        rule,
        steps,
        pop_threshold: best_pop_thr,
        edge_threshold: best_edge_thr,
    }
}

#[inline]
fn classify_evolved_ca_state(evolved: u16, cfg: CaTaskConfig) -> usize {
    let high_density = usize::from(evolved.count_ones() >= cfg.pop_threshold);
    let high_edges = usize::from(ca_active_edges_16(evolved) >= cfg.edge_threshold);
    high_density * 2 + high_edges
}

fn sample_ca_split(
    total: usize,
    split_bucket: u64,
    seed: u64,
    cfg: CaTaskConfig,
    rng: &mut Rng,
) -> Vec<Sample> {
    let quotas = balanced_quotas(total, 4);
    let mut buckets: [Vec<Sample>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut used_tapes: HashSet<u16> = HashSet::with_capacity(total * 2);
    let mut remaining = total;

    // Pass 1: randomized structured draws strictly inside `split_bucket`, preferring clear
    // non-boundary margin tapes on the first 1/3 of draws to eliminate integer median tie-noise
    // while leaving plenty of structured draws to fill every quadrant cleanly.
    let max_pass1 = total * 90 + 4096;
    let margin_cutoff = max_pass1 / 3;
    for draw in 0..max_pass1 {
        if remaining == 0 {
            break;
        }
        let tape = sample_structured_ca_tape(rng);
        if ca_tape_split_bucket(tape, seed) != split_bucket || used_tapes.contains(&tape) {
            continue;
        }
        let evolved = evolve_elementary_ca_16(tape, cfg.rule, cfg.steps);
        if draw < margin_cutoff {
            let pop = evolved.count_ones();
            let edges = ca_active_edges_16(evolved);
            if pop == cfg.pop_threshold || edges == cfg.edge_threshold {
                continue;
            }
        }
        let label = classify_evolved_ca_state(evolved, cfg);
        if buckets[label].len() < quotas[label] {
            used_tapes.insert(tape);
            buckets[label].push(Sample {
                features: encode_ca_tape_features(tape, rng),
                label,
            });
            remaining -= 1;
        }
    }

    // Pass 2: deterministic full-space sweep inside `split_bucket` if any rare quadrant remains.
    if remaining > 0 {
        let start = (rng.next_u64() & 0xffff) as u16;
        let stride: u16 = 257; // coprime to 65536
        for k in 0u32..65536u32 {
            if remaining == 0 {
                break;
            }
            let tape = start.wrapping_add((k as u16).wrapping_mul(stride));
            if ca_tape_split_bucket(tape, seed) != split_bucket || used_tapes.contains(&tape) {
                continue;
            }
            let evolved = evolve_elementary_ca_16(tape, cfg.rule, cfg.steps);
            let label = classify_evolved_ca_state(evolved, cfg);
            if buckets[label].len() < quotas[label] {
                used_tapes.insert(tape);
                buckets[label].push(Sample {
                    features: encode_ca_tape_features(tape, rng),
                    label,
                });
                remaining -= 1;
            }
        }
    }

    let mut all: Vec<Sample> = buckets.into_iter().flatten().collect();
    rng.shuffle(&mut all);
    all
}

/// Generates a zero-leakage symbolic/algorithmic elementary 1D cellular automaton reasoning
/// problem (`16D -> 4 classes`: `sparse_ordered`, `sparse_active`, `dense_ordered`, `dense_active`).
///
/// Samples a nontrivial rule from `{30, 54, 90, 110, 150, 184}` and horizon `t in 2..=3`,
/// evolves exact 16-bit cyclic tapes partitioned into mathematically disjoint `train=240`,
/// `val=120`, and `unseen=160` tape buckets, and fits z-score normalization strictly on `train`.
pub fn generate_cellular_automaton_problem(seed: u64) -> ProceduralProblem {
    let input_dim = 16usize;
    let num_classes = 4usize;
    let n_train = 240usize;
    let n_val = 120usize;
    let n_unseen = 160usize;

    let cfg = calibrate_ca_config(seed);

    let mut rng_train = Rng::new(seed ^ CA_TRAIN_SALT);
    let mut rng_val = Rng::new(seed ^ CA_VAL_SALT);
    let mut rng_unseen = Rng::new(seed ^ CA_UNSEEN_SALT);

    let mut train = sample_ca_split(n_train, 0, seed, cfg, &mut rng_train);
    let mut inner_val = sample_ca_split(n_val, 1, seed, cfg, &mut rng_val);
    let mut unseen_holdout = sample_ca_split(n_unseen, 2, seed, cfg, &mut rng_unseen);

    let (norm_mean, norm_std) = fit_train_zscore(&train, input_dim);
    apply_zscore(&mut train, &norm_mean, &norm_std);
    apply_zscore(&mut inner_val, &norm_mean, &norm_std);
    apply_zscore(&mut unseen_holdout, &norm_mean, &norm_std);

    let profile = DatasetProfile::from_train_and_stds(&train, &norm_std, input_dim, num_classes);
    let class_names = vec![
        "sparse_ordered".to_string(),
        "sparse_active".to_string(),
        "dense_ordered".to_string(),
        "dense_active".to_string(),
    ];

    let spec = ProceduralTaskSpec {
        id: format!("cellular_automaton_r{}_t{}_{seed:x}", cfg.rule, cfg.steps),
        family: ProceduralConceptFamily::ModularParityInteraction,
        input_dim,
        num_classes,
        seed,
        n_train: train.len(),
        n_val: inner_val.len(),
        n_unseen: unseen_holdout.len(),
    };

    let train_val_dataset = Dataset {
        name: format!(
            "Unfamiliar[CellularAutomatonReasoning] (Rule {}, t={}, seed={seed:x}, 16D->4C)",
            cfg.rule, cfg.steps
        ),
        input_dim,
        num_classes,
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

// ============================================================================
// Domain (B): DynamicalControlPolicy + Real Closed-Loop Physics Simulator
// ============================================================================

/// Physical state & parameters of the 2D damped inverted-pendulum / cart-stabilizer and
/// target-tracking dynamical control environment.
#[derive(Clone, Debug)]
pub struct ControlEnvironment {
    pub seed: u64,
    // Physical parameters
    pub gravity: f64,
    pub cart_mass: f64,
    pub pole_mass: f64,
    pub half_length: f64,
    pub cart_damping: f64,
    pub pole_damping: f64,
    pub max_force: f64,
    pub dt: f64,
    pub hard_action_threshold: f64,
    // Disturbance parameters
    pub wind_amp: f64,
    pub wind_freq: f64,
    pub wind_phase: f64,
    // Dynamic state
    pub x: f64,
    pub v: f64,
    pub theta: f64,
    pub omega: f64,
    pub target_x: f64,
    pub wind_force: f64,
    pub step_idx: usize,
}

impl ControlEnvironment {
    pub const X_LIMIT: f64 = 2.4;
    pub const THETA_LIMIT: f64 = 0.48;
    pub const DEFAULT_HORIZON: usize = 30;

    /// Constructs a deterministic environment instance parameterized by `seed`.
    pub fn from_seed(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ CTRL_ENV_SALT);
        let gravity = rng.uniform(9.3, 10.3);
        let cart_mass = rng.uniform(0.92, 1.18);
        let pole_mass = rng.uniform(0.10, 0.16);
        let half_length = rng.uniform(0.46, 0.58);
        let cart_damping = rng.uniform(0.06, 0.14);
        let pole_damping = rng.uniform(0.04, 0.10);
        let max_force = rng.uniform(11.5, 14.0);
        let wind_amp = rng.uniform(0.45, 1.15);
        let wind_freq = rng.uniform(0.16, 0.34);
        let wind_phase = rng.uniform(0.0, 2.0 * PI);

        let mut env = Self {
            seed,
            gravity,
            cart_mass,
            pole_mass,
            half_length,
            cart_damping,
            pole_damping,
            max_force,
            dt: 0.04,
            hard_action_threshold: 0.50,
            wind_amp,
            wind_freq,
            wind_phase,
            x: 0.0,
            v: 0.0,
            theta: 0.0,
            omega: 0.0,
            target_x: 0.0,
            wind_force: 0.0,
            step_idx: 0,
        };
        env.hard_action_threshold = env.calibrate_hard_threshold();
        env
    }

    fn calibrate_hard_threshold(&self) -> f64 {
        let mut cal_rng = Rng::new(self.seed ^ CTRL_CAL_SALT);
        let mut probe = self.clone();
        let mut abs_norm_forces = Vec::with_capacity(512);
        for _ in 0..512 {
            probe.reset_random(&mut cal_rng);
            let u = probe.reference_continuous_force();
            abs_norm_forces.push((u / self.max_force).abs());
        }
        abs_norm_forces.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = abs_norm_forces[abs_norm_forces.len() / 2];
        if med.is_finite() {
            med.clamp(0.28, 0.78)
        } else {
            0.50
        }
    }

    /// Resets the cart-pole to a randomized disturbed initial state.
    pub fn reset_random(&mut self, rng: &mut Rng) {
        self.target_x = rng.uniform(-0.80, 0.80);
        self.x = (self.target_x + rng.uniform(-0.70, 0.70)).clamp(-1.4, 1.4);
        self.v = rng.uniform(-0.55, 0.55);
        self.theta = rng.uniform(-0.22, 0.22);
        self.omega = rng.uniform(-0.55, 0.55);
        self.step_idx = 0;
        self.wind_phase = rng.uniform(0.0, 2.0 * PI);
        self.wind_force = self.wind_amp * self.wind_phase.sin();
    }

    /// Returns the 16D observation vector including physical state, tracking error,
    /// external wind, and nonlinear quadratic energy / cross-coupling sensor readings.
    pub fn observe(&self) -> Vec<f64> {
        let e_x = self.x - self.target_x;
        let sin_t = self.theta.sin();
        let cos_t = self.theta.cos();
        vec![
            self.x,
            self.v,
            self.theta,
            self.omega,
            self.target_x,
            e_x,
            self.wind_force,
            sin_t,
            cos_t - 1.0,
            0.5 * self.v * self.v,
            0.5 * self.omega * self.omega,
            self.theta * self.omega,
            e_x * self.v,
            e_x * self.theta,
            self.v * self.omega,
            self.wind_force * cos_t,
        ]
    }

    /// Maps discrete control action `{0: HardLeft, 1: SoftLeft, 2: SoftRight, 3: HardRight}`
    /// to physical horizontal force in Newtons.
    #[inline]
    pub fn action_to_force(&self, action: usize) -> f64 {
        let frac = match action {
            0 => -1.0,
            1 => -0.32,
            2 => 0.32,
            _ => 1.0,
        };
        frac * self.max_force
    }

    /// Internal nonlinear energy-shaping + LQR reference controller (NOT visible to learner).
    fn reference_continuous_force(&self) -> f64 {
        let e_x = self.x - self.target_x;
        // Non-minimum-phase stabilizing LQR feedback + wind feedforward + cubic energy-shaping.
        let k_theta = 30.0 * (self.gravity / 9.81);
        let k_omega = 7.4 * (self.half_length / 0.5);
        let k_x = 2.4;
        let k_v = 3.2;
        let nl_energy = 7.5 * self.theta * self.theta * self.theta
            + 1.6 * self.theta * self.omega.abs()
            + 0.8 * e_x * self.theta.cos();
        let u = k_theta * self.theta + k_omega * self.omega + k_x * e_x + k_v * self.v
            - 0.95 * self.wind_force
            + nl_energy;
        if u.is_finite() {
            u.clamp(-2.0 * self.max_force, 2.0 * self.max_force)
        } else {
            0.0
        }
    }

    /// Optimal 4-way discrete control action from the reference controller.
    pub fn reference_action(&self) -> usize {
        let norm_u = self.reference_continuous_force() / self.max_force.max(1e-6);
        if norm_u < -self.hard_action_threshold {
            0
        } else if norm_u < 0.0 {
            1
        } else if norm_u < self.hard_action_threshold {
            2
        } else {
            3
        }
    }

    fn accelerations(&self, v: f64, theta: f64, omega: f64, force: f64) -> (f64, f64) {
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let total_m = self.cart_mass + self.pole_mass;
        let pml = self.pole_mass * self.half_length;
        let net_force = force + self.wind_force - self.cart_damping * v;
        let temp = (net_force + pml * omega * omega * sin_t) / total_m;
        let denom = self.half_length * (4.0 / 3.0 - (self.pole_mass * cos_t * cos_t) / total_m);
        let theta_acc =
            (self.gravity * sin_t - cos_t * temp - (self.pole_damping * omega) / pml.max(1e-6))
                / denom.max(1e-6);
        let x_acc = temp - (pml * theta_acc * cos_t) / total_m;
        (x_acc, theta_acc)
    }

    /// Advances the real closed-loop cart-pole physics by one RK2 midpoint step and returns
    /// `(step_reward, terminated)`.
    pub fn step(&mut self, action: usize) -> (f64, bool) {
        let force = self.action_to_force(action);
        let dt = self.dt;

        // RK2 midpoint integration for accurate nonlinear pendulum dynamics.
        let (ax1, at1) = self.accelerations(self.v, self.theta, self.omega, force);
        let v_mid = self.v + 0.5 * dt * ax1;
        let th_mid = self.theta + 0.5 * dt * self.omega;
        let om_mid = self.omega + 0.5 * dt * at1;
        let (ax2, at2) = self.accelerations(v_mid, th_mid, om_mid, force);

        self.x += dt * v_mid;
        self.v += dt * ax2;
        self.theta += dt * om_mid;
        self.omega += dt * at2;
        self.step_idx = self.step_idx.saturating_add(1);
        self.wind_force =
            self.wind_amp * (self.wind_freq * (self.step_idx as f64) + self.wind_phase).sin();

        let failed = !self.x.is_finite()
            || !self.theta.is_finite()
            || !self.v.is_finite()
            || !self.omega.is_finite()
            || self.x.abs() > Self::X_LIMIT
            || self.theta.abs() > Self::THETA_LIMIT;

        if failed {
            return (-2.0, true);
        }

        let e_x = self.x - self.target_x;
        let u_norm = force / self.max_force.max(1e-6);
        let reward = 1.0
            - 0.55 * (self.theta / Self::THETA_LIMIT).powi(2)
            - 0.25 * (e_x / Self::X_LIMIT).powi(2)
            - 0.05 * (self.omega / 3.0).powi(2)
            - 0.03 * u_norm * u_norm;
        (reward.clamp(-1.0, 1.0), false)
    }

    pub fn is_stabilized(&self) -> bool {
        self.x.is_finite()
            && self.theta.is_finite()
            && self.theta.abs() < 0.24
            && (self.x - self.target_x).abs() < 1.25
    }
}

/// Complete closed-loop physics rollout evaluation report comparing a trained policy against
/// random, static-hold, and reference-LQR policies on identical unseen initial conditions.
#[derive(Clone, Debug)]
pub struct ControlRolloutReport {
    pub seed: u64,
    pub episodes: usize,
    pub horizon_steps: usize,
    pub model_mean_reward: f64,
    pub model_mean_survival_steps: f64,
    pub model_mean_tracking_error: f64,
    pub model_stabilization_rate: f64,
    pub random_mean_reward: f64,
    pub random_mean_survival_steps: f64,
    pub random_mean_tracking_error: f64,
    pub random_stabilization_rate: f64,
    pub static_mean_reward: f64,
    pub static_mean_survival_steps: f64,
    pub static_mean_tracking_error: f64,
    pub static_stabilization_rate: f64,
    pub oracle_mean_reward: f64,
    pub oracle_stabilization_rate: f64,
    pub reward_gain_vs_random: f64,
    pub reward_gain_vs_static: f64,
}

impl ControlRolloutReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"seed\":{},\"episodes\":{},\"horizon_steps\":{},\"model_mean_reward\":{:.6},\"model_mean_survival_steps\":{:.4},\"model_mean_tracking_error\":{:.6},\"model_stabilization_rate\":{:.6},\"random_mean_reward\":{:.6},\"random_mean_survival_steps\":{:.4},\"random_stabilization_rate\":{:.6},\"static_mean_reward\":{:.6},\"static_mean_survival_steps\":{:.4},\"static_stabilization_rate\":{:.6},\"oracle_mean_reward\":{:.6},\"oracle_stabilization_rate\":{:.6},\"reward_gain_vs_random\":{:.6},\"reward_gain_vs_static\":{:.6}}}",
            self.seed,
            self.episodes,
            self.horizon_steps,
            self.model_mean_reward,
            self.model_mean_survival_steps,
            self.model_mean_tracking_error,
            self.model_stabilization_rate,
            self.random_mean_reward,
            self.random_mean_survival_steps,
            self.random_stabilization_rate,
            self.static_mean_reward,
            self.static_mean_survival_steps,
            self.static_stabilization_rate,
            self.oracle_mean_reward,
            self.oracle_stabilization_rate,
            self.reward_gain_vs_random,
            self.reward_gain_vs_static,
        )
    }
}

fn sample_control_split(total: usize, env_template: &ControlEnvironment, rng: &mut Rng) -> Vec<Sample> {
    let quotas = balanced_quotas(total, 4);
    let mut buckets: [Vec<Sample>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut remaining = total;
    let mut env = env_template.clone();

    for _ in 0..(total * 45 + 512) {
        if remaining == 0 {
            break;
        }
        env.reset_random(rng);
        // Simulate 0..=4 noisy physical rollout steps so states match real closed-loop trajectories.
        let rollout_pre = rng.usize_range(5);
        let mut alive = true;
        for _ in 0..rollout_pre {
            let act = if rng.next_f64() < 0.72 {
                env.reference_action()
            } else {
                rng.usize_range(4)
            };
            let (_, done) = env.step(act);
            if done {
                alive = false;
                break;
            }
        }
        if !alive {
            continue;
        }

        let label = env.reference_action();
        if buckets[label].len() < quotas[label] {
            let mut obs = env.observe();
            for v in &mut obs {
                *v += rng.normal() * 0.015;
            }
            buckets[label].push(Sample {
                features: obs,
                label,
            });
            remaining -= 1;
        }
    }

    // Bounded deterministic fallback guaranteeing exact class balance & authentic labels.
    for cls in 0..4usize {
        let mut attempts = 0usize;
        while buckets[cls].len() < quotas[cls] && attempts < 2048 {
            attempts += 1;
            env.reset_random(rng);
            match cls {
                0 => {
                    env.theta = rng.uniform(-0.34, -0.14);
                    env.omega = rng.uniform(-0.75, -0.15);
                }
                1 => {
                    env.x = env.target_x + rng.uniform(-0.18, 0.18);
                    env.v = rng.uniform(-0.18, 0.18);
                    env.wind_force *= 0.25;
                    env.theta = rng.uniform(-0.11, -0.015);
                    env.omega = rng.uniform(-0.16, 0.04);
                }
                2 => {
                    env.x = env.target_x + rng.uniform(-0.18, 0.18);
                    env.v = rng.uniform(-0.18, 0.18);
                    env.wind_force *= 0.25;
                    env.theta = rng.uniform(0.015, 0.11);
                    env.omega = rng.uniform(-0.04, 0.16);
                }
                _ => {
                    env.theta = rng.uniform(0.14, 0.34);
                    env.omega = rng.uniform(0.15, 0.75);
                }
            }
            if env.reference_action() == cls {
                let mut obs = env.observe();
                for v in &mut obs {
                    *v += rng.normal() * 0.015;
                }
                buckets[cls].push(Sample {
                    features: obs,
                    label: cls,
                });
            }
        }
        // Final deterministic anchor sweep in case extreme physical constants narrowed a band.
        while buckets[cls].len() < quotas[cls] {
            env.reset_random(rng);
            env.x = env.target_x;
            env.v = 0.0;
            env.omega = 0.0;
            env.wind_force = 0.0;
            env.theta = match cls {
                0 => -0.28 + rng.uniform(-0.03, 0.03),
                1 => -0.06 + rng.uniform(-0.015, 0.015),
                2 => 0.06 + rng.uniform(-0.015, 0.015),
                _ => 0.28 + rng.uniform(-0.03, 0.03),
            };
            let mut obs = env.observe();
            for v in &mut obs {
                *v += rng.normal() * 0.015;
            }
            buckets[cls].push(Sample {
                features: obs,
                label: cls,
            });
        }
    }

    let mut all: Vec<Sample> = buckets.into_iter().flatten().collect();
    rng.shuffle(&mut all);
    all
}

fn control_train_norm_stats(seed: u64) -> (Vec<f64>, Vec<f64>) {
    let env = ControlEnvironment::from_seed(seed);
    let mut rng_train = Rng::new(seed ^ CTRL_TRAIN_SALT);
    let train = sample_control_split(240, &env, &mut rng_train);
    fit_train_zscore(&train, 16)
}

/// Generates a zero-leakage sequential control policy imitation problem (`16D -> 4 discrete actions`:
/// `hard_left`, `soft_left`, `soft_right`, `hard_right`) from [`ControlEnvironment`].
///
/// Uses independent split RNGs (`train=240`, `val=120`, `unseen=160`) and train-only z-score
/// normalization stored in `train_val_dataset.{norm_mean, norm_std}` for closed-loop rollouts.
pub fn generate_dynamical_control_problem(seed: u64) -> ProceduralProblem {
    let input_dim = 16usize;
    let num_classes = 4usize;
    let n_train = 240usize;
    let n_val = 120usize;
    let n_unseen = 160usize;

    let env = ControlEnvironment::from_seed(seed);

    let mut rng_train = Rng::new(seed ^ CTRL_TRAIN_SALT);
    let mut rng_val = Rng::new(seed ^ CTRL_VAL_SALT);
    let mut rng_unseen = Rng::new(seed ^ CTRL_UNSEEN_SALT);

    let mut train = sample_control_split(n_train, &env, &mut rng_train);
    let mut inner_val = sample_control_split(n_val, &env, &mut rng_val);
    let mut unseen_holdout = sample_control_split(n_unseen, &env, &mut rng_unseen);

    let (norm_mean, norm_std) = fit_train_zscore(&train, input_dim);
    apply_zscore(&mut train, &norm_mean, &norm_std);
    apply_zscore(&mut inner_val, &norm_mean, &norm_std);
    apply_zscore(&mut unseen_holdout, &norm_mean, &norm_std);

    let profile = DatasetProfile::from_train_and_stds(&train, &norm_std, input_dim, num_classes);
    let class_names = vec![
        "hard_left".to_string(),
        "soft_left".to_string(),
        "soft_right".to_string(),
        "hard_right".to_string(),
    ];

    let spec = ProceduralTaskSpec {
        id: format!("dynamical_control_{seed:x}"),
        family: ProceduralConceptFamily::PiecewisePolynomial,
        input_dim,
        num_classes,
        seed,
        n_train,
        n_val,
        n_unseen,
    };

    let train_val_dataset = Dataset {
        name: format!("Unfamiliar[DynamicalControlPolicy] (seed={seed:x}, 16D->4C)"),
        input_dim,
        num_classes,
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

#[derive(Clone, Copy, Debug)]
struct PolicyRolloutStats {
    mean_reward: f64,
    mean_survival_steps: f64,
    mean_tracking_error: f64,
    stabilization_rate: f64,
}

fn rollout_policy_on_episodes<F>(
    initial_envs: &[ControlEnvironment],
    horizon: usize,
    mut choose_action: F,
) -> PolicyRolloutStats
where
    F: FnMut(&ControlEnvironment, &[f64]) -> usize,
{
    let n = initial_envs.len().max(1);
    let mut total_reward = 0.0;
    let mut total_steps = 0usize;
    let mut total_track_err = 0.0;
    let mut track_samples = 0usize;
    let mut stabilized = 0usize;

    for init_env in initial_envs {
        let mut env = init_env.clone();
        let mut ep_reward = 0.0;
        let mut survived = 0usize;
        let mut terminated = false;

        for _ in 0..horizon {
            let obs = env.observe();
            let act = choose_action(&env, &obs).min(3);
            let (r, done) = env.step(act);
            ep_reward += r;
            if done {
                terminated = true;
                break;
            }
            survived += 1;
            total_track_err += (env.x - env.target_x).abs();
            track_samples += 1;
        }
        total_reward += ep_reward;
        total_steps += survived;
        if !terminated && survived == horizon && env.is_stabilized() {
            stabilized += 1;
        }
    }

    let nf = n as f64;
    PolicyRolloutStats {
        mean_reward: total_reward / nf,
        mean_survival_steps: (total_steps as f64) / nf,
        mean_tracking_error: if track_samples > 0 {
            total_track_err / (track_samples as f64)
        } else {
            ControlEnvironment::X_LIMIT
        },
        stabilization_rate: (stabilized as f64) / nf,
    }
}

fn evaluate_closed_loop_with_policy_fn<F>(
    seed: u64,
    episodes: usize,
    policy_fn: F,
) -> ControlRolloutReport
where
    F: FnMut(&ControlEnvironment, &[f64]) -> usize,
{
    let n_ep = episodes.max(1);
    let horizon = ControlEnvironment::DEFAULT_HORIZON;
    let template = ControlEnvironment::from_seed(seed);
    let mut init_rng = Rng::new(seed ^ CTRL_ROLLOUT_SALT);

    let mut initial_envs = Vec::with_capacity(n_ep);
    for _ in 0..n_ep {
        let mut env = template.clone();
        env.reset_random(&mut init_rng);
        // Keep closed-loop initial angles within controllable unseen envelope.
        env.theta = init_rng.uniform(-0.18, 0.18);
        env.omega = init_rng.uniform(-0.38, 0.38);
        env.x = (env.target_x + init_rng.uniform(-0.55, 0.55)).clamp(-1.2, 1.2);
        env.v = init_rng.uniform(-0.35, 0.35);
        initial_envs.push(env);
    }

    let model_stats = rollout_policy_on_episodes(&initial_envs, horizon, policy_fn);

    let mut rand_rng = Rng::new(seed ^ 0xBA5E_9A9D_0001);
    let random_stats = rollout_policy_on_episodes(&initial_envs, horizon, |_, _| {
        rand_rng.usize_range(4)
    });

    // Static hold policy: always applies constant gentle action (SoftRight = 2).
    let static_stats = rollout_policy_on_episodes(&initial_envs, horizon, |_, _| 2);

    // Reference LQR ceiling (strictly telemetry).
    let oracle_stats =
        rollout_policy_on_episodes(&initial_envs, horizon, |env, _| env.reference_action());

    ControlRolloutReport {
        seed,
        episodes: n_ep,
        horizon_steps: horizon,
        model_mean_reward: model_stats.mean_reward,
        model_mean_survival_steps: model_stats.mean_survival_steps,
        model_mean_tracking_error: model_stats.mean_tracking_error,
        model_stabilization_rate: model_stats.stabilization_rate,
        random_mean_reward: random_stats.mean_reward,
        random_mean_survival_steps: random_stats.mean_survival_steps,
        random_mean_tracking_error: random_stats.mean_tracking_error,
        random_stabilization_rate: random_stats.stabilization_rate,
        static_mean_reward: static_stats.mean_reward,
        static_mean_survival_steps: static_stats.mean_survival_steps,
        static_mean_tracking_error: static_stats.mean_tracking_error,
        static_stabilization_rate: static_stats.stabilization_rate,
        oracle_mean_reward: oracle_stats.mean_reward,
        oracle_stabilization_rate: oracle_stats.stabilization_rate,
        reward_gain_vs_random: model_stats.mean_reward - random_stats.mean_reward,
        reward_gain_vs_static: model_stats.mean_reward - static_stats.mean_reward,
    }
}

/// Rolls out a trained [`NeuralModel`] inside the real closed-loop [`ControlEnvironment`]
/// physics simulator over `episodes` completely unseen initial states (`30` time steps each),
/// measuring actual survival/stability reward, tracking error, and stabilization rate against
/// random, static, and nonlinear-LQR reference policies.
pub fn evaluate_closed_loop_control(
    model: &NeuralModel,
    seed: u64,
    episodes: usize,
) -> ControlRolloutReport {
    let has_custom_norm = model.norm_mean.len() == 16
        && model.norm_std.len() == 16
        && (model.norm_mean.iter().any(|&v| v.abs() > 1e-12)
            || model.norm_std.iter().any(|&v| (v - 1.0).abs() > 1e-12));

    let (mean, std) = if has_custom_norm {
        (model.norm_mean.clone(), model.norm_std.clone())
    } else {
        control_train_norm_stats(seed)
    };

    evaluate_closed_loop_with_policy_fn(seed, episodes, |_, raw_obs| {
        let mut norm = Vec::with_capacity(16);
        for i in 0..16 {
            let sd = if std[i].abs() > 1e-9 { std[i] } else { 1.0 };
            let v = (raw_obs[i] - mean[i]) / sd;
            norm.push(if v.is_finite() { v.clamp(-20.0, 20.0) } else { 0.0 });
        }
        let logits = model.predict_logits(&norm);
        if logits.iter().all(|v| v.is_finite()) && !logits.is_empty() {
            argmax(&logits)
        } else {
            2
        }
    })
}

fn evaluate_closed_loop_evolved_act(
    net: &EvolvedActivationNet,
    norm_mean: &[f64],
    norm_std: &[f64],
    seed: u64,
    episodes: usize,
) -> ControlRolloutReport {
    evaluate_closed_loop_with_policy_fn(seed, episodes, |_, raw_obs| {
        let mut norm = Vec::with_capacity(16);
        for i in 0..16 {
            let m = norm_mean.get(i).copied().unwrap_or(0.0);
            let s = norm_std.get(i).copied().unwrap_or(1.0);
            let sd = if s.abs() > 1e-9 { s } else { 1.0 };
            let v = (raw_obs[i] - m) / sd;
            norm.push(if v.is_finite() { v.clamp(-20.0, 20.0) } else { 0.0 });
        }
        let logits = net.predict_logits(&norm);
        if logits.iter().all(|v| v.is_finite()) && !logits.is_empty() {
            argmax(&logits)
        } else {
            2
        }
    })
}

// ============================================================================
// Domain (C): Continuous Nonlinear Regression / System Identification (12D -> R)
// ============================================================================

/// Single continuous regression observation `(x in R^D, y in R)`.
#[derive(Clone, Debug)]
pub struct RegressionSample {
    pub features: Vec<f64>,
    pub target: f64,
}

/// Zero-leakage continuous regression dataset with train-only feature & target normalization.
#[derive(Clone, Debug)]
pub struct RegressionDataset {
    pub name: String,
    pub input_dim: usize,
    pub norm_mean: Vec<f64>,
    pub norm_std: Vec<f64>,
    pub target_mean: f64,
    pub target_std: f64,
    pub train: Vec<RegressionSample>,
    pub val: Vec<RegressionSample>,
    pub unseen: Vec<RegressionSample>,
}

/// Nonlinear coupled dynamical system family for continuous system identification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicalSystemKind {
    LotkaVolterra,
    DampedDuffing,
    VanDerPol,
    ChemicalKinetics,
}

impl DynamicalSystemKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::LotkaVolterra => "lotka_volterra",
            Self::DampedDuffing => "damped_duffing",
            Self::VanDerPol => "van_der_pol",
            Self::ChemicalKinetics => "chemical_kinetics",
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::LotkaVolterra,
            Self::DampedDuffing,
            Self::VanDerPol,
            Self::ChemicalKinetics,
        ]
    }
}

/// Self-contained continuous nonlinear system-identification task.
#[derive(Clone, Debug)]
pub struct RegressionTask {
    pub id: String,
    pub system_kind: DynamicalSystemKind,
    pub seed: u64,
    pub horizon_steps: usize,
    pub dataset: RegressionDataset,
}

#[derive(Clone, Copy, Debug)]
enum OdeParams {
    LotkaVolterra {
        alpha: f64,
        beta: f64,
        delta: f64,
        gamma: f64,
        carrying_k: f64,
        dt: f64,
    },
    DampedDuffing {
        delta: f64,
        alpha: f64,
        beta: f64,
        gamma: f64,
        omega: f64,
        dt: f64,
    },
    VanDerPol {
        mu: f64,
        omega0_sq: f64,
        dt: f64,
    },
    ChemicalKinetics {
        feed_a: f64,
        rate_b: f64,
        dt: f64,
    },
}

impl OdeParams {
    fn from_seed(kind: DynamicalSystemKind, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ REG_PARAM_SALT);
        match kind {
            DynamicalSystemKind::LotkaVolterra => Self::LotkaVolterra {
                alpha: rng.uniform(0.95, 1.35),
                beta: rng.uniform(0.60, 0.95),
                delta: rng.uniform(0.55, 0.88),
                gamma: rng.uniform(0.75, 1.15),
                carrying_k: rng.uniform(4.2, 6.2),
                dt: 0.08,
            },
            DynamicalSystemKind::DampedDuffing => Self::DampedDuffing {
                delta: rng.uniform(0.18, 0.36),
                alpha: rng.uniform(-0.65, 0.75),
                beta: rng.uniform(0.65, 1.35),
                gamma: rng.uniform(0.22, 0.55),
                omega: rng.uniform(0.90, 1.35),
                dt: 0.08,
            },
            DynamicalSystemKind::VanDerPol => Self::VanDerPol {
                mu: rng.uniform(0.65, 1.65),
                omega0_sq: rng.uniform(0.80, 1.45),
                dt: 0.08,
            },
            DynamicalSystemKind::ChemicalKinetics => Self::ChemicalKinetics {
                feed_a: rng.uniform(0.90, 1.25),
                rate_b: rng.uniform(1.55, 2.25),
                dt: 0.06,
            },
        }
    }

    #[inline]
    fn deriv(self, t: f64, u: f64, v: f64) -> (f64, f64) {
        match self {
            Self::LotkaVolterra {
                alpha,
                beta,
                delta,
                gamma,
                carrying_k,
                ..
            } => {
                let uc = u.clamp(0.02, 8.0);
                let vc = v.clamp(0.02, 8.0);
                let du = alpha * uc * (1.0 - uc / carrying_k) - beta * uc * vc;
                let dv = delta * uc * vc - gamma * vc;
                (du, dv)
            }
            Self::DampedDuffing {
                delta,
                alpha,
                beta,
                gamma,
                omega,
                ..
            } => {
                let xc = u.clamp(-4.0, 4.0);
                let vc = v.clamp(-6.0, 6.0);
                let dx = vc;
                let dv = -delta * vc - alpha * xc - beta * xc * xc * xc + gamma * (omega * t).cos();
                (dx, dv)
            }
            Self::VanDerPol { mu, omega0_sq, .. } => {
                let xc = u.clamp(-4.0, 4.0);
                let vc = v.clamp(-6.0, 6.0);
                let dx = vc;
                let dv = mu * (1.0 - xc * xc) * vc - omega0_sq * xc;
                (dx, dv)
            }
            Self::ChemicalKinetics { feed_a, rate_b, .. } => {
                let ac = u.clamp(0.02, 6.0);
                let bc = v.clamp(0.02, 6.0);
                let reaction = ac * ac * bc;
                let da = feed_a - (rate_b + 1.0) * ac + reaction;
                let db = rate_b * ac - reaction;
                (da, db)
            }
        }
    }

    #[inline]
    fn dt(self) -> f64 {
        match self {
            Self::LotkaVolterra { dt, .. }
            | Self::DampedDuffing { dt, .. }
            | Self::VanDerPol { dt, .. }
            | Self::ChemicalKinetics { dt, .. } => dt,
        }
    }

    fn rk4_step(self, t: f64, u: f64, v: f64) -> (f64, f64) {
        let h = self.dt();
        let (k1u, k1v) = self.deriv(t, u, v);
        let (k2u, k2v) = self.deriv(t + 0.5 * h, u + 0.5 * h * k1u, v + 0.5 * h * k1v);
        let (k3u, k3v) = self.deriv(t + 0.5 * h, u + 0.5 * h * k2u, v + 0.5 * h * k2v);
        let (k4u, k4v) = self.deriv(t + h, u + h * k3u, v + h * k3v);
        let mut nu = u + (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        let mut nv = v + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        match self {
            Self::LotkaVolterra { .. } | Self::ChemicalKinetics { .. } => {
                nu = if nu.is_finite() { nu.clamp(0.02, 7.5) } else { 1.0 };
                nv = if nv.is_finite() { nv.clamp(0.02, 7.5) } else { 1.0 };
            }
            Self::DampedDuffing { .. } | Self::VanDerPol { .. } => {
                nu = if nu.is_finite() { nu.clamp(-4.0, 4.0) } else { 0.0 };
                nv = if nv.is_finite() { nv.clamp(-6.0, 6.0) } else { 0.0 };
            }
        }
        (nu, nv)
    }

    fn random_init(self, rng: &mut Rng) -> (f64, f64, f64) {
        match self {
            Self::LotkaVolterra { .. } => (rng.uniform(0.35, 2.8), rng.uniform(0.35, 2.4), 0.0),
            Self::DampedDuffing { .. } => (
                rng.uniform(-1.5, 1.5),
                rng.uniform(-1.5, 1.5),
                rng.uniform(0.0, 2.0 * PI),
            ),
            Self::VanDerPol { .. } => (rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8), 0.0),
            Self::ChemicalKinetics { .. } => (rng.uniform(0.35, 2.4), rng.uniform(0.5, 2.8), 0.0),
        }
    }
}

fn sample_regression_split(
    total: usize,
    params: OdeParams,
    horizon_steps: usize,
    rng: &mut Rng,
) -> Vec<RegressionSample> {
    let lags = 6usize; // 6 lagged (u, v) pairs = 12D observation
    let mut out = Vec::with_capacity(total);
    let dt = params.dt();

    for _ in 0..total {
        let (mut u, mut v, mut t) = params.random_init(rng);
        let burn = 8 + rng.usize_range(20);
        for _ in 0..burn {
            let (nu, nv) = params.rk4_step(t, u, v);
            u = nu;
            v = nv;
            t += dt;
        }
        let mut features = Vec::with_capacity(12);
        for _ in 0..lags {
            features.push(u + rng.normal() * 0.045);
            features.push(v + rng.normal() * 0.045);
            let (nu, nv) = params.rk4_step(t, u, v);
            u = nu;
            v = nv;
            t += dt;
        }
        // Predict continuous multi-step future nonlinear observable `y in R`.
        for _ in 1..horizon_steps {
            let (nu, nv) = params.rk4_step(t, u, v);
            u = nu;
            v = nv;
            t += dt;
        }
        let target = u + 0.30 * v - 0.10 * u * v;
        out.push(RegressionSample { features, target });
    }
    out
}

fn fit_regression_train_norm(train: &[RegressionSample], input_dim: usize) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let mut mean = vec![0.0; input_dim];
    let mut std = vec![1.0; input_dim];
    if train.is_empty() || input_dim == 0 {
        return (mean, std, 0.0, 1.0);
    }
    let inv_n = 1.0 / (train.len() as f64);
    let mut y_mean = 0.0;
    for s in train {
        y_mean += s.target;
        for j in 0..input_dim.min(s.features.len()) {
            mean[j] += s.features[j];
        }
    }
    y_mean *= inv_n;
    for m in &mut mean {
        *m *= inv_n;
    }

    let mut var = vec![0.0; input_dim];
    let mut y_var = 0.0;
    for s in train {
        let dy = s.target - y_mean;
        y_var += dy * dy;
        for j in 0..input_dim.min(s.features.len()) {
            let d = s.features[j] - mean[j];
            var[j] += d * d;
        }
    }
    for j in 0..input_dim {
        let sd = (var[j] * inv_n).sqrt();
        std[j] = if sd.is_finite() && sd > 1e-6 { sd } else { 1.0 };
    }
    let y_sd_raw = (y_var * inv_n).sqrt();
    let y_std = if y_sd_raw.is_finite() && y_sd_raw > 1e-6 {
        y_sd_raw
    } else {
        1.0
    };
    (mean, std, y_mean, y_std)
}

fn apply_regression_norm(
    samples: &mut [RegressionSample],
    x_mean: &[f64],
    x_std: &[f64],
    y_mean: f64,
    y_std: f64,
) {
    let dim = x_mean.len().min(x_std.len());
    for s in samples {
        for j in 0..dim.min(s.features.len()) {
            let v = (s.features[j] - x_mean[j]) / x_std[j];
            s.features[j] = if v.is_finite() { v } else { 0.0 };
        }
        let yv = (s.target - y_mean) / y_std;
        s.target = if yv.is_finite() { yv } else { 0.0 };
    }
}

/// Generates a zero-leakage continuous nonlinear regression / system-identification task
/// (`12D lagged state -> continuous future state y in R`) from a seed-parameterized coupled
/// ODE system (`LotkaVolterra`, `DampedDuffing`, `VanDerPol`, or `ChemicalKinetics`).
pub fn generate_nonlinear_regression_task(seed: u64) -> RegressionTask {
    let kinds = DynamicalSystemKind::all();
    let mut kind_rng = Rng::new(seed ^ 0x9E60_F00D_1234);
    let system_kind = kinds[kind_rng.usize_range(kinds.len())];
    generate_nonlinear_regression_task_for_kind(seed, system_kind)
}

fn generate_nonlinear_regression_task_for_kind(
    seed: u64,
    system_kind: DynamicalSystemKind,
) -> RegressionTask {
    let input_dim = 12usize;
    let n_train = 240usize;
    let n_val = 120usize;
    let n_unseen = 160usize;
    let horizon_steps = 5 + ((seed as usize) % 2); // 5..=6 steps ahead

    let params = OdeParams::from_seed(system_kind, seed);
    let mut rng_train = Rng::new(seed ^ REG_TRAIN_SALT);
    let mut rng_val = Rng::new(seed ^ REG_VAL_SALT);
    let mut rng_unseen = Rng::new(seed ^ REG_UNSEEN_SALT);

    let mut train = sample_regression_split(n_train, params, horizon_steps, &mut rng_train);
    let mut val = sample_regression_split(n_val, params, horizon_steps, &mut rng_val);
    let mut unseen = sample_regression_split(n_unseen, params, horizon_steps, &mut rng_unseen);

    let (norm_mean, norm_std, target_mean, target_std) =
        fit_regression_train_norm(&train, input_dim);
    apply_regression_norm(&mut train, &norm_mean, &norm_std, target_mean, target_std);
    apply_regression_norm(&mut val, &norm_mean, &norm_std, target_mean, target_std);
    apply_regression_norm(&mut unseen, &norm_mean, &norm_std, target_mean, target_std);

    RegressionTask {
        id: format!("reg_{}_h{}_{seed:x}", system_kind.name(), horizon_steps),
        system_kind,
        seed,
        horizon_steps,
        dataset: RegressionDataset {
            name: format!(
                "UnfamiliarRegression[{}] (h={}, seed={seed:x}, 12D->R)",
                system_kind.name(),
                horizon_steps
            ),
            input_dim,
            norm_mean,
            norm_std,
            target_mean,
            target_std,
            train,
            val,
            unseen,
        },
    }
}

/// Hidden nonlinearity for [`RegressionModel`] supporting both fixed built-in activations and
/// Swarm Sort's open-ended [`EvolvedActivationExpr`].
#[derive(Clone, Debug)]
pub enum RegressionActivation {
    Builtin(Activation),
    Evolved(EvolvedActivationExpr),
}

impl RegressionActivation {
    #[inline]
    pub fn eval_with_deriv(&self, x: f64) -> (f64, f64) {
        match self {
            Self::Builtin(a) => (a.apply(x), a.deriv(x)),
            Self::Evolved(expr) => expr.eval_with_deriv(x),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Builtin(a) => a.name().to_string(),
            Self::Evolved(expr) => expr.name.clone(),
        }
    }
}

/// Continuous regression accuracy metrics strictly evaluated on unseen holdout samples.
#[derive(Clone, Copy, Debug)]
pub struct RegressionMetrics {
    pub mse: f64,
    pub rmse: f64,
    pub mae: f64,
    pub r2: f64,
}

/// Pure safe-Rust 2-layer continuous regression MLP (`input_dim -> hidden -> 1`) trained with
/// exact analytical MSE backpropagation under either static Adam or an open-ended
/// [`EvolvedUpdateRule`].
#[derive(Clone, Debug)]
pub struct RegressionModel {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
    pub activation: RegressionActivation,
}

impl RegressionModel {
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        activation: RegressionActivation,
        rng: &mut Rng,
    ) -> Self {
        let d = input_dim.max(1);
        let h = hidden_dim.clamp(4, 64);
        let s1 = (2.0 / (d + h) as f64).sqrt();
        let s2 = (2.0 / (h + 1) as f64).sqrt();
        let w1 = (0..h * d).map(|_| rng.normal() * s1).collect();
        let b1 = vec![0.0; h];
        let w2 = (0..h).map(|_| rng.normal() * s2).collect();
        Self {
            input_dim: d,
            hidden_dim: h,
            w1,
            b1,
            w2,
            b2: 0.0,
            activation,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    pub fn flatten_params(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.param_count());
        flat.extend_from_slice(&self.w1);
        flat.extend_from_slice(&self.b1);
        flat.extend_from_slice(&self.w2);
        flat.push(self.b2);
        flat
    }

    pub fn load_flat_params(&mut self, flat: &[f64]) -> Result<(), String> {
        if flat.len() != self.param_count() {
            return Err(format!(
                "RegressionModel param count mismatch: expected {}, got {}",
                self.param_count(),
                flat.len()
            ));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("RegressionModel cannot load non-finite params".to_string());
        }
        let n_w1 = self.w1.len();
        let n_b1 = self.b1.len();
        let n_w2 = self.w2.len();
        self.w1.copy_from_slice(&flat[0..n_w1]);
        self.b1.copy_from_slice(&flat[n_w1..n_w1 + n_b1]);
        self.w2
            .copy_from_slice(&flat[n_w1 + n_b1..n_w1 + n_b1 + n_w2]);
        self.b2 = flat[n_w1 + n_b1 + n_w2];
        Ok(())
    }

    /// Forward pass returning continuous scalar prediction `y_hat in R`.
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut y_hat = self.b2;
        for i in 0..self.hidden_dim {
            let row = i * self.input_dim;
            let mut z = self.b1[i];
            for j in 0..self.input_dim.min(features.len()) {
                z += self.w1[row + j] * features[j];
            }
            let (a, _) = self.activation.eval_with_deriv(z);
            y_hat += self.w2[i] * a;
        }
        if y_hat.is_finite() {
            y_hat.clamp(-1.0e4, 1.0e4)
        } else {
            0.0
        }
    }

    /// Computes unseen MSE, RMSE, MAE, and R^2 strictly read-only on `samples`.
    pub fn evaluate(&self, samples: &[RegressionSample]) -> RegressionMetrics {
        if samples.is_empty() {
            return RegressionMetrics {
                mse: 0.0,
                rmse: 0.0,
                mae: 0.0,
                r2: 0.0,
            };
        }
        let n = samples.len() as f64;
        let y_mean = samples.iter().map(|s| s.target).sum::<f64>() / n;
        let mut sse = 0.0;
        let mut sae = 0.0;
        let mut sst = 0.0;
        for s in samples {
            let pred = self.predict(&s.features);
            let err = pred - s.target;
            sse += err * err;
            sae += err.abs();
            let dy = s.target - y_mean;
            sst += dy * dy;
        }
        let mse = sse / n;
        let rmse = mse.max(0.0).sqrt();
        let mae = sae / n;
        let r2 = if sst > 1e-12 {
            1.0 - (sse / sst)
        } else if sse <= 1e-12 {
            1.0
        } else {
            0.0
        };
        RegressionMetrics { mse, rmse, mae, r2 }
    }

    fn compute_mse_and_grads(&self, samples: &[RegressionSample]) -> (f64, Vec<f64>, Vec<bool>) {
        let total = self.param_count();
        let mut is_weight = Vec::with_capacity(total);
        is_weight.extend(std::iter::repeat_n(true, self.w1.len()));
        is_weight.extend(std::iter::repeat_n(false, self.b1.len()));
        is_weight.extend(std::iter::repeat_n(true, self.w2.len()));
        is_weight.push(false);

        if samples.is_empty() {
            return (0.0, vec![0.0; total], is_weight);
        }

        let mut dw1 = vec![0.0; self.w1.len()];
        let mut db1 = vec![0.0; self.b1.len()];
        let mut dw2 = vec![0.0; self.w2.len()];
        let mut db2 = 0.0;

        let mut act = vec![0.0; self.hidden_dim];
        let mut d_act = vec![0.0; self.hidden_dim];
        let inv_n = 1.0 / (samples.len() as f64);
        let mut loss_sum = 0.0;

        for s in samples {
            let mut y_hat = self.b2;
            for i in 0..self.hidden_dim {
                let row = i * self.input_dim;
                let mut z = self.b1[i];
                for j in 0..self.input_dim.min(s.features.len()) {
                    z += self.w1[row + j] * s.features[j];
                }
                let (a, da) = self.activation.eval_with_deriv(z);
                act[i] = a;
                d_act[i] = da;
                y_hat += self.w2[i] * a;
            }
            let err = y_hat - s.target;
            loss_sum += 0.5 * err * err;

            let d_out = err * inv_n;
            db2 += d_out;
            for i in 0..self.hidden_dim {
                dw2[i] += d_out * act[i];
                let d_z = d_out * self.w2[i] * d_act[i];
                db1[i] += d_z;
                let row = i * self.input_dim;
                for j in 0..self.input_dim.min(s.features.len()) {
                    dw1[row + j] += d_z * s.features[j];
                }
            }
        }

        let mut grads = Vec::with_capacity(total);
        grads.extend_from_slice(&dw1);
        grads.extend_from_slice(&db1);
        grads.extend_from_slice(&dw2);
        grads.push(db2);
        (loss_sum * inv_n, grads, is_weight)
    }

    /// Trains with exact analytical MSE gradients + standard static Adam using the exact same
    /// cosine LR annealing schedule, decoupled weight decay, and `[-0.5, 0.5]` step clamp as
    /// [`Self::train_with_expr_rule`].
    pub fn train_adam(&mut self, samples: &[RegressionSample], steps: usize, lr: f64, l2: f64) -> f64 {
        self.train_adam_counted(samples, steps, lr, l2).0
    }

    /// Identical to [`Self::train_adam`], returning `(final_mse, actual_steps_executed)` so any
    /// early break on non-finite loss/gradients/weights is billed accurately.
    pub fn train_adam_counted(
        &mut self,
        samples: &[RegressionSample],
        steps: usize,
        lr: f64,
        l2: f64,
    ) -> (f64, usize) {
        if samples.is_empty() || steps == 0 {
            return (self.evaluate(samples).mse, 0);
        }
        let base_lr = if lr.is_finite() {
            lr.clamp(1e-4, 0.15)
        } else {
            0.025
        };
        let eff_wd = if l2.is_finite() {
            l2.clamp(0.0, 0.05)
        } else {
            1e-4
        };

        let mut theta = self.flatten_params();
        let n = theta.len();
        let init_mse = self.evaluate(samples).mse;
        let mut best_theta = theta.clone();
        let mut best_loss = if init_mse.is_finite() {
            0.5 * init_mse
        } else {
            f64::INFINITY
        };

        let mut m = vec![0.0; n];
        let mut v = vec![0.0; n];
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let mut steps_executed = 0usize;

        for step_idx in 0..steps {
            // Identical cosine LR annealing schedule to `train_with_expr_rule`.
            let step_frac = (step_idx as f64) / (steps.max(1) as f64);
            let cos_mult = 0.25 + 0.75 * 0.5 * (1.0 + (PI * step_frac).cos());
            let eff_lr = (base_lr * cos_mult).max(1e-5);

            let (loss, mut grads, is_weight) = self.compute_mse_and_grads(samples);
            steps_executed = steps_executed.saturating_add(1);
            if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
                let _ = self.load_flat_params(&best_theta);
                return (self.evaluate(samples).mse, steps_executed);
            }
            if loss < best_loss {
                best_loss = loss;
                best_theta.copy_from_slice(&theta);
            }

            let gnorm = grads.iter().map(|g| g * g).sum::<f64>().sqrt();
            if gnorm.is_finite() && gnorm > 5.0 {
                let s = 5.0 / gnorm;
                for g in &mut grads {
                    *g *= s;
                }
            }

            let t = (step_idx + 1) as f64;
            let bc1 = (1.0 - b1.powf(t)).max(1e-8);
            let bc2 = (1.0 - b2.powf(t)).max(1e-8);
            let keep = (1.0 - eff_lr * eff_wd).clamp(0.5, 1.0);

            let mut ok = true;
            for i in 0..n {
                let g = grads[i];
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                let step = (eff_lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps)).clamp(-0.5, 0.5);
                let base_w = if is_weight[i] && eff_wd > 0.0 {
                    theta[i] * keep
                } else {
                    theta[i]
                };
                let nw = base_w - step;
                if !nw.is_finite() || nw.abs() > 1.0e4 {
                    ok = false;
                    break;
                }
                theta[i] = nw;
            }
            if !ok || self.load_flat_params(&theta).is_err() {
                let _ = self.load_flat_params(&best_theta);
                return (self.evaluate(samples).mse, steps_executed);
            }
        }

        let final_mse = self.evaluate(samples).mse;
        let out_mse = if final_mse.is_finite() && 0.5 * final_mse <= best_loss {
            final_mse
        } else {
            let _ = self.load_flat_params(&best_theta);
            self.evaluate(samples).mse
        };
        (out_mse, steps_executed)
    }

    /// Trains with exact analytical MSE gradients + Swarm Sort's evolved [`EvolvedUpdateRule`].
    pub fn train_with_expr_rule(
        &mut self,
        samples: &[RegressionSample],
        steps: usize,
        rule: &EvolvedUpdateRule,
    ) -> f64 {
        self.train_with_expr_rule_counted(samples, steps, rule).0
    }

    /// Identical to [`Self::train_with_expr_rule`], returning `(final_mse, actual_steps_executed)`
    /// so any early break on non-finite loss/gradients/weights or invalid program is billed accurately.
    pub fn train_with_expr_rule_counted(
        &mut self,
        samples: &[RegressionSample],
        steps: usize,
        rule: &EvolvedUpdateRule,
    ) -> (f64, usize) {
        if samples.is_empty() || steps == 0 {
            return (self.evaluate(samples).mse, 0);
        }
        let mut clean_rule = rule.clone();
        clean_rule.clamp_bounds();
        if clean_rule.program.validate().is_err() {
            return (self.evaluate(samples).mse, 0);
        }

        let mut theta = self.flatten_params();
        let n = theta.len();
        let init_mse = self.evaluate(samples).mse;
        let mut best_theta = theta.clone();
        let mut best_loss = if init_mse.is_finite() {
            0.5 * init_mse
        } else {
            f64::INFINITY
        };

        let mut m = vec![0.0; n];
        let mut v = vec![0.0; n];
        let b1 = clean_rule.beta1;
        let b2 = clean_rule.beta2;
        let mut steps_executed = 0usize;

        for step_idx in 0..steps {
            let step_frac = (step_idx as f64) / (steps.max(1) as f64);
            let cos_mult = 0.25 + 0.75 * 0.5 * (1.0 + (PI * step_frac).cos());
            let eff_lr = (clean_rule.lr * cos_mult).max(1e-5);

            let (loss, mut grads, is_weight) = self.compute_mse_and_grads(samples);
            steps_executed = steps_executed.saturating_add(1);
            if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
                let _ = self.load_flat_params(&best_theta);
                return (self.evaluate(samples).mse, steps_executed);
            }
            if loss < best_loss {
                best_loss = loss;
                best_theta.copy_from_slice(&theta);
            }

            let gnorm_raw = grads.iter().map(|g| g * g).sum::<f64>().sqrt();
            if gnorm_raw.is_finite() && gnorm_raw > 5.0 {
                let s = 5.0 / gnorm_raw;
                for g in &mut grads {
                    *g *= s;
                }
            }
            let grad_norm = gnorm_raw.min(5.0);
            let param_norm = theta.iter().map(|w| w * w).sum::<f64>().sqrt().min(100.0);

            let t = (step_idx + 1) as f64;
            let bc1 = (1.0 - b1.powf(t)).max(1e-8);
            let bc2 = (1.0 - b2.powf(t)).max(1e-8);
            let keep = (1.0 - eff_lr * clean_rule.weight_decay).clamp(0.5, 1.0);

            let mut ok = true;
            for i in 0..n {
                let g = grads[i];
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                let inputs = [
                    g,
                    m[i] / bc1,
                    v[i] / bc2,
                    theta[i],
                    eff_lr,
                    step_frac,
                    grad_norm,
                    param_norm,
                ];
                let delta_w = clean_rule.program.eval(&inputs).clamp(-0.5, 0.5);
                let base_w = if is_weight[i] && clean_rule.weight_decay > 0.0 {
                    theta[i] * keep
                } else {
                    theta[i]
                };
                let nw = base_w - delta_w;
                if !nw.is_finite() || nw.abs() > 1.0e4 {
                    ok = false;
                    break;
                }
                theta[i] = nw;
            }
            if !ok || self.load_flat_params(&theta).is_err() {
                let _ = self.load_flat_params(&best_theta);
                return (self.evaluate(samples).mse, steps_executed);
            }
        }

        let final_mse = self.evaluate(samples).mse;
        let out_mse = if final_mse.is_finite() && 0.5 * final_mse <= best_loss {
            final_mse
        } else {
            let _ = self.load_flat_params(&best_theta);
            self.evaluate(samples).mse
        };
        (out_mse, steps_executed)
    }
}

/// Per-system unseen continuous regression result at exact gradient-step parity.
#[derive(Clone, Debug)]
pub struct RegressionTaskResult {
    pub task_id: String,
    pub system_kind: String,
    pub horizon_steps: usize,
    pub baseline_steps: usize,
    pub evolved_steps: usize,
    pub baseline_rmse: f64,
    pub baseline_mae: f64,
    pub baseline_r2: f64,
    pub evolved_rmse: f64,
    pub evolved_mae: f64,
    pub evolved_r2: f64,
    pub evolved_selected_source: String,
    pub r2_delta: f64,
    pub rmse_improvement: f64,
}

impl RegressionTaskResult {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"task_id\":\"{}\",\"system_kind\":\"{}\",\"horizon_steps\":{},\"baseline_steps\":{},\"evolved_steps\":{},\"baseline_rmse\":{:.6},\"baseline_mae\":{:.6},\"baseline_r2\":{:.6},\"evolved_rmse\":{:.6},\"evolved_mae\":{:.6},\"evolved_r2\":{:.6},\"evolved_selected_source\":\"{}\",\"r2_delta\":{:.6},\"rmse_improvement\":{:.6}}}",
            json_escape(&self.task_id),
            json_escape(&self.system_kind),
            self.horizon_steps,
            self.baseline_steps,
            self.evolved_steps,
            self.baseline_rmse,
            self.baseline_mae,
            self.baseline_r2,
            self.evolved_rmse,
            self.evolved_mae,
            self.evolved_r2,
            json_escape(&self.evolved_selected_source),
            self.r2_delta,
            self.rmse_improvement,
        )
    }
}

/// Aggregate unseen continuous nonlinear regression report across `N = 6` unseen dynamical systems.
#[derive(Clone, Debug)]
pub struct RegressionBenchmarkReport {
    pub tasks: Vec<RegressionTaskResult>,
    pub baseline_mean_rmse: f64,
    pub baseline_mean_mae: f64,
    pub baseline_mean_r2: f64,
    pub evolved_mean_rmse: f64,
    pub evolved_mean_mae: f64,
    pub evolved_mean_r2: f64,
    pub baseline_total_steps: usize,
    pub evolved_total_steps: usize,
    pub r2_paired_stats: PairedStats,
    pub rmse_improvement_stats: PairedStats,
    pub wall_ms: f64,
}

impl RegressionBenchmarkReport {
    pub fn to_json(&self) -> String {
        let rows: Vec<String> = self.tasks.iter().map(|t| t.to_json()).collect();
        format!(
            "{{\n  \"task_count\": {},\n  \"baseline_mean_rmse\": {:.6},\n  \"baseline_mean_mae\": {:.6},\n  \"baseline_mean_r2\": {:.6},\n  \"evolved_mean_rmse\": {:.6},\n  \"evolved_mean_mae\": {:.6},\n  \"evolved_mean_r2\": {:.6},\n  \"baseline_total_steps\": {},\n  \"evolved_total_steps\": {},\n  \"r2_paired_stats\": {},\n  \"rmse_improvement_stats\": {},\n  \"wall_ms\": {:.3},\n  \"tasks\": [\n    {}\n  ]\n}}",
            self.tasks.len(),
            self.baseline_mean_rmse,
            self.baseline_mean_mae,
            self.baseline_mean_r2,
            self.evolved_mean_rmse,
            self.evolved_mean_mae,
            self.evolved_mean_r2,
            self.baseline_total_steps,
            self.evolved_total_steps,
            self.r2_paired_stats.to_json(),
            self.rmse_improvement_stats.to_json(),
            self.wall_ms,
            rows.join(",\n    "),
        )
    }
}

/// Runs the unseen continuous nonlinear system-identification benchmark across `N = 6` completely
/// unseen coupled ODE systems, comparing compute-matched static Adam (`12 -> H -> 1`) against
/// Swarm Sort's evolved `EvolvedUpdateRule` + `EvolvedActivationExpr` at exact step parity.
pub fn run_unfamiliar_regression_benchmark(
    master_seed: u64,
    expr_archive: &ExprEngineArchive,
) -> Result<RegressionBenchmarkReport, String> {
    let t0 = Instant::now();
    let schedule = [
        DynamicalSystemKind::LotkaVolterra,
        DynamicalSystemKind::DampedDuffing,
        DynamicalSystemKind::VanDerPol,
        DynamicalSystemKind::ChemicalKinetics,
        DynamicalSystemKind::LotkaVolterra,
        DynamicalSystemKind::DampedDuffing,
    ];

    let best_rule = expr_archive.best_update_rule();
    let alt_rule = expr_archive
        .update_rules
        .iter()
        .find(|r| r.id != best_rule.id)
        .cloned()
        .unwrap_or_else(EvolvedUpdateRule::seed_trust_ratio_like);
    let best_act = expr_archive.best_activation();
    let alt_act = expr_archive
        .activations
        .iter()
        .find(|a| a.id != best_act.id)
        .cloned()
        .unwrap_or_else(EvolvedActivationExpr::seed_mish_like);

    let steps_per_cand = 80usize;
    let mut results = Vec::with_capacity(schedule.len());
    let mut r2_deltas = Vec::with_capacity(schedule.len());
    let mut rmse_imps = Vec::with_capacity(schedule.len());
    let mut base_rmse_sum = 0.0;
    let mut base_mae_sum = 0.0;
    let mut base_r2_sum = 0.0;
    let mut evo_rmse_sum = 0.0;
    let mut evo_mae_sum = 0.0;
    let mut evo_r2_sum = 0.0;
    let mut base_total_steps = 0usize;
    let mut evo_total_steps = 0usize;

    for (idx, &kind) in schedule.iter().enumerate() {
        let task_seed = master_seed
            ^ 0x9E60_B11D_0000
            ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let task = generate_nonlinear_regression_task_for_kind(task_seed, kind);
        let train = &task.dataset.train;
        let val = &task.dataset.val;
        let unseen = &task.dataset.unseen;

        // 1. EvolvedSwarmSort Regression: 3 candidates using frozen evolved rule + activation.
        let mut evo_rng = Rng::new(task_seed ^ 0xE704_9E60);
        let evo_specs: [(usize, RegressionActivation, &EvolvedUpdateRule, String); 3] = [
            (
                20,
                RegressionActivation::Evolved(best_act.clone()),
                &best_rule,
                format!("evolved_act({})+{}", best_act.name, best_rule.name),
            ),
            (
                20,
                RegressionActivation::Builtin(Activation::Silu),
                &best_rule,
                format!("silu+{}", best_rule.name),
            ),
            (
                24,
                RegressionActivation::Evolved(alt_act.clone()),
                &alt_rule,
                format!("evolved_act({})+{}", alt_act.name, alt_rule.name),
            ),
        ];

        let mut evolved_steps = 0usize;
        let mut best_evo_model: Option<RegressionModel> = None;
        let mut best_evo_val_rmse = f64::INFINITY;
        let mut best_evo_source = String::new();

        for (h, act, rule, label) in evo_specs {
            let mut m = RegressionModel::new(task.dataset.input_dim, h, act, &mut evo_rng);
            let (_, ran_steps) = m.train_with_expr_rule_counted(train, steps_per_cand, rule);
            evolved_steps = evolved_steps.saturating_add(ran_steps);
            let vm = m.evaluate(val);
            if vm.rmse.is_finite() && vm.rmse < best_evo_val_rmse {
                best_evo_val_rmse = vm.rmse;
                best_evo_model = Some(m);
                best_evo_source = label;
            }
        }
        let evo_winner = best_evo_model
            .ok_or_else(|| format!("evolved regression failed on task '{}'", task.id))?;
        let evo_unseen = evo_winner.evaluate(unseen);

        // 2. Compute-Matched Static Adam Regression: 3 candidates at EXACT same total steps!
        let mut base_rng = Rng::new(task_seed ^ 0xBA5E_9E60);
        let base_specs: [(usize, Activation, f64); 3] = [
            (20, Activation::Tanh, 0.025),
            (20, Activation::Silu, 0.020),
            (24, Activation::Gelu, 0.030),
        ];
        let mut baseline_steps = 0usize;
        let mut best_base_model: Option<RegressionModel> = None;
        let mut best_base_val_rmse = f64::INFINITY;

        for (c_idx, &(h, act, lr)) in base_specs.iter().enumerate() {
            let remaining_slots = base_specs.len() - c_idx;
            let remaining_budget = evolved_steps.saturating_sub(baseline_steps);
            if remaining_budget == 0 {
                break;
            }
            let c_steps = remaining_budget / remaining_slots
                + usize::from(remaining_budget % remaining_slots > 0);
            let mut m = RegressionModel::new(
                task.dataset.input_dim,
                h,
                RegressionActivation::Builtin(act),
                &mut base_rng,
            );
            let (_, ran_steps) = m.train_adam_counted(train, c_steps, lr, 2e-4);
            baseline_steps = baseline_steps.saturating_add(ran_steps);
            let vm = m.evaluate(val);
            if vm.rmse.is_finite() && vm.rmse < best_base_val_rmse {
                best_base_val_rmse = vm.rmse;
                best_base_model = Some(m);
            }
        }
        // Bounded top-up if any baseline candidate exited early before consuming its share.
        let mut topup = 0usize;
        while baseline_steps < evolved_steps && !train.is_empty() && topup < 4 {
            let need = evolved_steps - baseline_steps;
            let mut m = RegressionModel::new(
                task.dataset.input_dim,
                20,
                RegressionActivation::Builtin(Activation::Tanh),
                &mut base_rng,
            );
            let (_, ran_steps) = m.train_adam_counted(train, need, 0.01, 2e-4);
            if ran_steps == 0 {
                break;
            }
            baseline_steps = baseline_steps.saturating_add(ran_steps);
            let vm = m.evaluate(val);
            if vm.rmse.is_finite() && vm.rmse < best_base_val_rmse {
                best_base_val_rmse = vm.rmse;
                best_base_model = Some(m);
            }
            topup += 1;
        }
        if baseline_steps != evolved_steps {
            return Err(format!(
                "regression step parity violation on '{}': baseline={} vs evolved={}",
                task.id, baseline_steps, evolved_steps
            ));
        }
        let base_winner = best_base_model
            .ok_or_else(|| format!("baseline regression failed on task '{}'", task.id))?;
        let base_unseen = base_winner.evaluate(unseen);

        if !evo_unseen.rmse.is_finite()
            || !evo_unseen.r2.is_finite()
            || !base_unseen.rmse.is_finite()
            || !base_unseen.r2.is_finite()
        {
            return Err(format!("non-finite unseen regression metric on '{}'", task.id));
        }

        let r2_delta = evo_unseen.r2 - base_unseen.r2;
        let rmse_imp = base_unseen.rmse - evo_unseen.rmse;
        r2_deltas.push(r2_delta);
        rmse_imps.push(rmse_imp);

        base_rmse_sum += base_unseen.rmse;
        base_mae_sum += base_unseen.mae;
        base_r2_sum += base_unseen.r2;
        evo_rmse_sum += evo_unseen.rmse;
        evo_mae_sum += evo_unseen.mae;
        evo_r2_sum += evo_unseen.r2;
        base_total_steps = base_total_steps.saturating_add(baseline_steps);
        evo_total_steps = evo_total_steps.saturating_add(evolved_steps);

        results.push(RegressionTaskResult {
            task_id: task.id,
            system_kind: kind.name().to_string(),
            horizon_steps: task.horizon_steps,
            baseline_steps,
            evolved_steps,
            baseline_rmse: base_unseen.rmse,
            baseline_mae: base_unseen.mae,
            baseline_r2: base_unseen.r2,
            evolved_rmse: evo_unseen.rmse,
            evolved_mae: evo_unseen.mae,
            evolved_r2: evo_unseen.r2,
            evolved_selected_source: best_evo_source,
            r2_delta,
            rmse_improvement: rmse_imp,
        });
    }

    let nf = results.len().max(1) as f64;
    Ok(RegressionBenchmarkReport {
        tasks: results,
        baseline_mean_rmse: base_rmse_sum / nf,
        baseline_mean_mae: base_mae_sum / nf,
        baseline_mean_r2: base_r2_sum / nf,
        evolved_mean_rmse: evo_rmse_sum / nf,
        evolved_mean_mae: evo_mae_sum / nf,
        evolved_mean_r2: evo_r2_sum / nf,
        baseline_total_steps: base_total_steps,
        evolved_total_steps: evo_total_steps,
        r2_paired_stats: PairedStats::from_deltas(&r2_deltas),
        rmse_improvement_stats: PairedStats::from_deltas(&rmse_imps),
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// Domain (D): ProtocolAnomalyStream (16D -> 4C)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct ProtocolProfile {
    base_iat_ms: f64,
    base_payload_len: f64,
    jitter_scale: f64,
    noise_scale: f64,
}

impl ProtocolProfile {
    fn from_seed(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ PROTO_PARAM_SALT);
        Self {
            base_iat_ms: rng.uniform(8.0, 22.0),
            base_payload_len: rng.uniform(180.0, 420.0),
            jitter_scale: rng.uniform(0.24, 0.42),
            noise_scale: rng.uniform(0.14, 0.22),
        }
    }
}

fn simulate_protocol_window(class_id: usize, prof: ProtocolProfile, rng: &mut Rng) -> Sample {
    const WINDOW: usize = 24;
    let mut iats = [0.0f64; WINDOW];
    let mut lens = [0.0f64; WINDOW];
    let mut flags = [0u8; WINDOW];
    let mut seqs = [0u32; WINDOW];
    let mut byte_bins = [0usize; 8];
    let mut payload_hashes = [0u32; WINDOW];
    let mut misalign_cnt = 0usize;
    let mut reserved_cnt = 0usize;

    let burst_center = 4 + rng.usize_range(WINDOW - 8);
    let burst_intensity = rng.uniform(0.55, 1.45);
    // ~32% of normal bursts carry legitimate encrypted TLS payloads (realistic entropy overlap!).
    let normal_tls_encrypted = class_id == 0 && rng.next_f64() < 0.32;
    let normal_congested = class_id == 0 && rng.next_f64() < 0.25;
    let mut seq = (rng.next_u64() & 0xffff) as u32;
    let replay_period = 2 + rng.usize_range(3);
    let replay_rate = rng.uniform(0.24, 0.42);
    let mut replay_pool_seq = [0u32; 4];
    let mut replay_pool_hash = [0u32; 4];
    for k in 0..4 {
        replay_pool_seq[k] = seq.wrapping_add(k as u32);
        replay_pool_hash[k] = (rng.next_u64() & 0xffff) as u32;
    }

    let mut prev_flag = 1u8;
    for p in 0..WINDOW {
        let frac = (p as f64) / ((WINDOW - 1) as f64);
        let in_burst = p >= burst_center && p < burst_center + 5;

        // 1. Inter-arrival timing model with realistic jitter and congestion overlap
        let mut iat = prof.base_iat_ms * (1.0 + rng.normal() * prof.jitter_scale).max(0.15);
        if in_burst {
            iat *= (0.50 / burst_intensity).clamp(0.22, 0.88);
        }
        if normal_congested {
            iat *= 0.85 + 0.35 * frac;
        }
        match class_id {
            1 => {
                // Stealthy partial replay/loop storm
                if p % replay_period == 0 {
                    iat *= rng.uniform(0.45, 0.78);
                } else {
                    iat *= rng.uniform(0.75, 1.12);
                }
            }
            2 => {
                // Stealthy exfiltration timing close to normal traffic
                iat *= rng.uniform(0.82, 1.18);
            }
            3 => {
                // Subtle monotonic framing/clock drift + occasional stalls
                iat *= 0.78 + 0.62 * frac;
                if rng.next_f64() < 0.14 {
                    iat *= rng.uniform(1.35, 2.05);
                }
            }
            _ => {}
        }
        iats[p] = iat.max(0.2);

        // 2. Payload length & framing alignment
        let mut plen = prof.base_payload_len * (1.0 + rng.normal() * 0.28).max(0.25);
        if in_burst {
            plen *= rng.uniform(1.05, 1.40);
        }
        let aligned = match class_id {
            0 => rng.next_f64() > if normal_congested { 0.11 } else { 0.06 },
            1 => {
                if rng.next_f64() < replay_rate {
                    plen = prof.base_payload_len * (0.88 + 0.05 * ((p % replay_period) as f64))
                        + rng.normal() * 28.0;
                }
                rng.next_f64() > 0.08
            }
            2 => {
                // Slightly larger variable covert chunks
                plen *= rng.uniform(1.05, 1.55);
                rng.next_f64() > 0.10
            }
            _ => {
                // Elevated but noisy framing alignment errors
                if rng.next_f64() < 0.20 {
                    plen *= rng.uniform(0.48, 0.82);
                    false
                } else {
                    rng.next_f64() > 0.10
                }
            }
        };
        if !aligned {
            misalign_cnt += 1;
        }
        lens[p] = plen.max(16.0);

        // 3. Sequence IDs & payload signatures
        match class_id {
            0 => {
                let u = rng.next_f64();
                if u < 0.07 {
                    // Normal retransmission duplicate
                } else if normal_congested && u < 0.14 {
                    seq = seq.wrapping_add(2);
                } else {
                    seq = seq.wrapping_add(1);
                }
                seqs[p] = seq;
                payload_hashes[p] = (rng.next_u64() & 0xffff) as u32;
            }
            1 => {
                if rng.next_f64() < replay_rate {
                    let slot = p % replay_period;
                    seqs[p] = replay_pool_seq[slot];
                    payload_hashes[p] = replay_pool_hash[slot];
                } else {
                    seq = seq.wrapping_add(1);
                    seqs[p] = seq;
                    payload_hashes[p] = (rng.next_u64() & 0xffff) as u32;
                }
            }
            2 => {
                if rng.next_f64() < 0.05 {
                    // Rare benign duplicate
                } else {
                    seq = seq.wrapping_add(1);
                }
                seqs[p] = seq;
                payload_hashes[p] = (rng.next_u64() & 0xffff) as u32;
            }
            _ => {
                let step = if rng.next_f64() < 0.22 {
                    2 + rng.usize_range(4) as u32
                } else {
                    1
                };
                seq = seq.wrapping_add(step);
                seqs[p] = seq;
                payload_hashes[p] = (rng.next_u64() & 0xffff) as u32;
            }
        }

        // 4. Header-flag state machine (4 canonical states + reserved bit)
        let next_flag = match class_id {
            0 => {
                if rng.next_f64() < 0.04 {
                    reserved_cnt += 1;
                }
                if rng.next_f64() < 0.62 {
                    (prev_flag + 1) % 4
                } else if rng.next_f64() < 0.70 {
                    prev_flag
                } else {
                    rng.usize_range(4) as u8
                }
            }
            1 => {
                if rng.next_f64() < 0.05 {
                    reserved_cnt += 1;
                }
                if rng.next_f64() < 0.60 {
                    prev_flag
                } else {
                    (prev_flag + 1) % 4
                }
            }
            2 => {
                if rng.next_f64() < 0.16 {
                    reserved_cnt += 1;
                }
                if rng.next_f64() < 0.58 {
                    (prev_flag + 1) % 4
                } else {
                    rng.usize_range(4) as u8
                }
            }
            _ => {
                if rng.next_f64() < 0.10 {
                    reserved_cnt += 1;
                }
                if rng.next_f64() < 0.35 {
                    (prev_flag + 1) % 4
                } else {
                    rng.usize_range(4) as u8
                }
            }
        };
        flags[p] = next_flag;
        prev_flag = next_flag;

        // 5. Payload byte-histogram samples (8 bytes per packet -> 192 bytes per window)
        for _ in 0..8 {
            let bin = match class_id {
                0 if normal_tls_encrypted => {
                    // Normal encrypted TLS traffic shares high entropy with exfil!
                    if rng.next_f64() < 0.76 {
                        rng.usize_range(8)
                    } else {
                        1 + rng.usize_range(3)
                    }
                }
                0 | 3 => {
                    let u = rng.next_f64();
                    if u < 0.30 {
                        1
                    } else if u < 0.56 {
                        2
                    } else if u < 0.75 {
                        3
                    } else if u < 0.86 {
                        0
                    } else {
                        4 + rng.usize_range(4)
                    }
                }
                1 => {
                    let u = rng.next_f64();
                    if u < 0.38 {
                        1
                    } else if u < 0.68 {
                        2
                    } else {
                        rng.usize_range(8)
                    }
                }
                _ => {
                    // Covert entropy-spike exfiltration
                    if rng.next_f64() < 0.80 {
                        rng.usize_range(8)
                    } else {
                        1 + rng.usize_range(3)
                    }
                }
            };
            byte_bins[bin] += 1;
        }
    }

    // Extract 16D operational telemetry summary strictly from simulated packet window.
    let wf = WINDOW as f64;
    let mean_iat = iats.iter().sum::<f64>() / wf;
    let var_iat = iats
        .iter()
        .map(|&v| {
            let d = v - mean_iat;
            d * d
        })
        .sum::<f64>()
        / wf;
    let std_iat = var_iat.max(0.0).sqrt();
    let max_iat = iats.iter().copied().fold(0.0_f64, f64::max);
    let iat_burst_ratio = max_iat / mean_iat.max(1e-6);

    // Linear slope of inter-arrival time across window (detects timing drift).
    let mean_t = 0.5 * (WINDOW - 1) as f64;
    let mut cov_ti = 0.0;
    let mut var_t = 0.0;
    for (p, &v) in iats.iter().enumerate() {
        let dt = (p as f64) - mean_t;
        cov_ti += dt * (v - mean_iat);
        var_t += dt * dt;
    }
    let iat_drift_slope = (cov_ti / var_t.max(1e-6)) / mean_iat.max(1e-6);

    // Lag-1 autocorrelation of inter-arrival times.
    let mut ac_num = 0.0;
    let mut ac_den = 0.0;
    for p in 0..(WINDOW - 1) {
        let a = iats[p] - mean_iat;
        let b = iats[p + 1] - mean_iat;
        ac_num += a * b;
        ac_den += a * a;
    }
    let iat_lag1 = (ac_num / ac_den.max(1e-6)).clamp(-1.0, 1.0);

    let mean_len = lens.iter().sum::<f64>() / wf;
    let std_len = (lens
        .iter()
        .map(|&v| {
            let d = v - mean_len;
            d * d
        })
        .sum::<f64>()
        / wf)
        .max(0.0)
        .sqrt();
    let framing_misalign_rate = (misalign_cnt as f64) / wf;

    // Empirical Shannon entropy & uniformity chi-square over 8-bin byte histogram.
    let total_bytes = (WINDOW * 8) as f64;
    let expected = total_bytes / 8.0;
    let mut byte_entropy = 0.0;
    let mut byte_chi2 = 0.0;
    for &cnt in &byte_bins {
        let p = (cnt as f64) / total_bytes;
        if p > 1e-12 {
            byte_entropy -= p * p.log2();
        }
        let d = (cnt as f64) - expected;
        byte_chi2 += (d * d) / expected;
    }

    // Duplicate sequence, payload repetition, and sequence gap ratios.
    let mut seen_seq = HashSet::with_capacity(WINDOW);
    let mut seen_hash = HashSet::with_capacity(WINDOW);
    let mut dup_seq = 0usize;
    let mut dup_hash = 0usize;
    let mut gap_cnt = 0usize;
    for p in 0..WINDOW {
        if !seen_seq.insert(seqs[p]) {
            dup_seq += 1;
        }
        if !seen_hash.insert(payload_hashes[p]) {
            dup_hash += 1;
        }
        if p > 0 && seqs[p] != seqs[p - 1].wrapping_add(1) {
            gap_cnt += 1;
        }
    }
    let payload_repeat_ratio = (dup_hash as f64) / wf;
    let seq_duplicate_ratio = (dup_seq as f64) / wf;
    let seq_gap_ratio = (gap_cnt as f64) / ((WINDOW - 1) as f64);

    // Header-flag bigram transition entropy.
    let mut trans = [0usize; 16];
    for p in 0..(WINDOW - 1) {
        let idx = ((flags[p] as usize) & 3) * 4 + ((flags[p + 1] as usize) & 3);
        trans[idx] += 1;
    }
    let trans_tot = (WINDOW - 1) as f64;
    let mut flag_trans_entropy = 0.0;
    for &c in &trans {
        let p = (c as f64) / trans_tot;
        if p > 1e-12 {
            flag_trans_entropy -= p * p.log2();
        }
    }
    let flag_reserved_rate = (reserved_cnt as f64) / wf;

    // First-half vs second-half throughput volume skew.
    let half = WINDOW / 2;
    let vol_first: f64 = (0..half).map(|i| lens[i] / iats[i].max(0.5)).sum();
    let vol_second: f64 = (half..WINDOW).map(|i| lens[i] / iats[i].max(0.5)).sum();
    let window_energy_skew = (vol_second - vol_first) / (vol_first + vol_second + 1e-6);

    let mut features = vec![
        mean_iat / prof.base_iat_ms,
        std_iat / prof.base_iat_ms,
        iat_burst_ratio,
        iat_drift_slope,
        iat_lag1,
        mean_len / prof.base_payload_len,
        std_len / prof.base_payload_len,
        framing_misalign_rate,
        byte_entropy,
        byte_chi2 / 50.0,
        payload_repeat_ratio,
        seq_duplicate_ratio,
        seq_gap_ratio,
        flag_trans_entropy,
        flag_reserved_rate,
        window_energy_skew,
    ];
    for f in &mut features {
        *f += rng.normal() * prof.noise_scale;
    }

    Sample {
        features,
        label: class_id.min(3),
    }
}

fn sample_protocol_split(total: usize, prof: ProtocolProfile, rng: &mut Rng) -> Vec<Sample> {
    let quotas = balanced_quotas(total, 4);
    let mut out = Vec::with_capacity(total);
    for (cls, &q) in quotas.iter().enumerate() {
        for _ in 0..q {
            out.push(simulate_protocol_window(cls, prof, rng));
        }
    }
    rng.shuffle(&mut out);
    out
}

/// Generates a zero-leakage operational packet/telemetry stream anomaly classification problem
/// (`16D -> 4 classes`: `normal_burst`, `replay_loop_storm`, `entropy_exfiltration`,
/// `framing_timing_drift`), with `train=240`, `val=120`, `unseen=160` and train-only z-scoring.
pub fn generate_protocol_anomaly_problem(seed: u64) -> ProceduralProblem {
    let input_dim = 16usize;
    let num_classes = 4usize;
    let n_train = 240usize;
    let n_val = 120usize;
    let n_unseen = 160usize;

    let prof = ProtocolProfile::from_seed(seed);
    let mut rng_train = Rng::new(seed ^ PROTO_TRAIN_SALT);
    let mut rng_val = Rng::new(seed ^ PROTO_VAL_SALT);
    let mut rng_unseen = Rng::new(seed ^ PROTO_UNSEEN_SALT);

    let mut train = sample_protocol_split(n_train, prof, &mut rng_train);
    let mut inner_val = sample_protocol_split(n_val, prof, &mut rng_val);
    let mut unseen_holdout = sample_protocol_split(n_unseen, prof, &mut rng_unseen);

    let (norm_mean, norm_std) = fit_train_zscore(&train, input_dim);
    apply_zscore(&mut train, &norm_mean, &norm_std);
    apply_zscore(&mut inner_val, &norm_mean, &norm_std);
    apply_zscore(&mut unseen_holdout, &norm_mean, &norm_std);

    let profile = DatasetProfile::from_train_and_stds(&train, &norm_std, input_dim, num_classes);
    let class_names = vec![
        "normal_burst".to_string(),
        "replay_loop_storm".to_string(),
        "entropy_exfiltration".to_string(),
        "framing_timing_drift".to_string(),
    ];

    let spec = ProceduralTaskSpec {
        id: format!("protocol_anomaly_{seed:x}"),
        family: ProceduralConceptFamily::ShiftedTemporalSignal,
        input_dim,
        num_classes,
        seed,
        n_train,
        n_val,
        n_unseen,
    };

    let train_val_dataset = Dataset {
        name: format!("Unfamiliar[ProtocolAnomalyStream] (seed={seed:x}, 16D->4C)"),
        input_dim,
        num_classes,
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

// ============================================================================
// 6-Domain Cross-Domain Continual Learning Benchmark (`16D -> 4C`)
// ============================================================================

/// Complete 6-domain continual learning report (`Graph -> Chaos -> CellularAutomaton ->
/// DynamicalControl -> ProtocolAnomaly -> RadialManifold`, all `16D -> 4C`).
#[derive(Clone, Debug)]
pub struct SixDomainContinualReport {
    pub experience_names: Vec<String>,
    pub ewc_lambda: f64,
    pub naive_retention_matrix: Vec<Vec<f64>>,
    pub ewc_replay_retention_matrix: Vec<Vec<f64>>,
    /// Final-stage unseen accuracy per domain (`matrix[5][j]`).
    pub naive_per_domain_final_acc: Vec<f64>,
    pub ewc_replay_per_domain_final_acc: Vec<f64>,
    /// Per-domain retention ratio (`final_acc[j] / peak_prev_acc[j].max(1e-6)`).
    pub naive_per_domain_retention: Vec<f64>,
    pub ewc_replay_per_domain_retention: Vec<f64>,
    pub naive_avg_acc: f64,
    pub ewc_replay_avg_acc: f64,
    pub naive_forgetting: f64,
    pub ewc_replay_forgetting: f64,
    pub naive_bwt: f64,
    pub ewc_replay_bwt: f64,
    pub forgetting_reduction: f64,
    pub avg_acc_gain: f64,
    pub bwt_gain: f64,
    pub anchor_fisher_traces: Vec<f64>,
    pub wall_ms: f64,
}

impl SixDomainContinualReport {
    pub fn to_json(&self) -> String {
        let names: Vec<String> = self
            .experience_names
            .iter()
            .map(|n| format!("\"{}\"", json_escape(n)))
            .collect();
        let fmt_vec = |v: &[f64]| -> String {
            let items: Vec<String> = v.iter().map(|&x| format!("{x:.6}")).collect();
            format!("[{}]", items.join(", "))
        };
        let fmt_mat = |m: &[Vec<f64>]| -> String {
            let rows: Vec<String> = m.iter().map(|r| fmt_vec(r)).collect();
            format!("[{}]", rows.join(", "))
        };
        format!(
            "{{\n  \"experience_names\": [{}],\n  \"ewc_lambda\": {:.6},\n  \"naive_avg_acc\": {:.6},\n  \"ewc_replay_avg_acc\": {:.6},\n  \"avg_acc_gain\": {:.6},\n  \"naive_forgetting\": {:.6},\n  \"ewc_replay_forgetting\": {:.6},\n  \"forgetting_reduction\": {:.6},\n  \"naive_bwt\": {:.6},\n  \"ewc_replay_bwt\": {:.6},\n  \"bwt_gain\": {:.6},\n  \"naive_per_domain_final_acc\": {},\n  \"ewc_replay_per_domain_final_acc\": {},\n  \"naive_per_domain_retention\": {},\n  \"ewc_replay_per_domain_retention\": {},\n  \"anchor_fisher_traces\": {},\n  \"wall_ms\": {:.3},\n  \"naive_retention_matrix\": {},\n  \"ewc_replay_retention_matrix\": {}\n}}",
            names.join(", "),
            self.ewc_lambda,
            self.naive_avg_acc,
            self.ewc_replay_avg_acc,
            self.avg_acc_gain,
            self.naive_forgetting,
            self.ewc_replay_forgetting,
            self.forgetting_reduction,
            self.naive_bwt,
            self.ewc_replay_bwt,
            self.bwt_gain,
            fmt_vec(&self.naive_per_domain_final_acc),
            fmt_vec(&self.ewc_replay_per_domain_final_acc),
            fmt_vec(&self.naive_per_domain_retention),
            fmt_vec(&self.ewc_replay_per_domain_retention),
            fmt_vec(&self.anchor_fisher_traces),
            self.wall_ms,
            fmt_mat(&self.naive_retention_matrix),
            fmt_mat(&self.ewc_replay_retention_matrix),
        )
    }
}

/// Sequentially trains a unified `16 -> 24(silu) -> 18(gelu) -> 4` [`NeuralModel`] across
/// 6 genuinely distinct unfamiliar domains (`Graph -> Chaos -> CellularAutomaton ->
/// DynamicalControl -> ProtocolAnomaly -> RadialManifold`), comparing Naive Continual Adam
/// against Universal Empirical-Fisher EWC + Balanced Multi-Class Replay.
pub fn run_six_domain_continual_benchmark(seed: u64, ewc_lambda: f64) -> SixDomainContinualReport {
    let t0 = Instant::now();
    let lambda = if ewc_lambda.is_finite() && ewc_lambda >= 0.0 {
        ewc_lambda
    } else {
        0.45
    };

    let exp0 = generate_graph_topology_problem(seed ^ 0x1001_6A9F);
    let exp1 = generate_chaotic_dynamics_problem(seed ^ 0x2002_C4A0);
    let exp2 = generate_cellular_automaton_problem(seed ^ 0x3003_CA11);
    let exp3 = generate_dynamical_control_problem(seed ^ 0x4004_C791);
    let exp4 = generate_protocol_anomaly_problem(seed ^ 0x5005_9907);
    let exp5 = generate_procedural_problem(ProceduralTaskSpec {
        id: format!("cl6_radial_{seed:x}"),
        family: ProceduralConceptFamily::NonlinearRadialManifold,
        input_dim: 16,
        num_classes: 4,
        seed: seed ^ 0x6006_9AD1,
        n_train: 240,
        n_val: 120,
        n_unseen: 160,
    });

    let stream = [exp0, exp1, exp2, exp3, exp4, exp5];
    let experience_names = vec![
        "Exp0: GraphNeighborhoodTopology (16D->4C)".to_string(),
        "Exp1: ChaoticDynamicalSystem (16D->4C)".to_string(),
        "Exp2: CellularAutomatonReasoning (16D->4C)".to_string(),
        "Exp3: DynamicalControlPolicy (16D->4C)".to_string(),
        "Exp4: ProtocolAnomalyStream (16D->4C)".to_string(),
        "Exp5: NonlinearRadialManifold (16D->4C)".to_string(),
    ];

    let mut init_rng = Rng::new(seed ^ 0xC106_1624);
    let base_model = build_six_domain_cl_model(&mut init_rng);
    let steps_per_exp = 68usize;
    let n_exp = stream.len();

    // 1. Naive Continual Adam baseline.
    let mut naive_model = base_model.clone();
    let mut naive_matrix = vec![vec![0.0; n_exp]; n_exp];
    for (t, exp) in stream.iter().enumerate() {
        naive_model.train_adam(&exp.train_val_dataset.train, steps_per_exp, None);
        for (j, eval_exp) in stream.iter().enumerate() {
            naive_matrix[t][j] = evaluate_model_unseen(&naive_model, &eval_exp.unseen_holdout)
                .map(|(acc, _)| acc)
                .unwrap_or(0.0);
        }
    }

    // 2. Universal Empirical-Fisher EWC + Multi-Class Balanced Replay.
    let mut cl_model = base_model;
    let mut cl_rng = Rng::new(seed ^ 0xE7C6_9E91);
    let mut replay = MultiClassReplayBuffer::new(600, 4);
    let mut anchors: Vec<EwcAnchor> = Vec::with_capacity(n_exp);
    let mut cl_matrix = vec![vec![0.0; n_exp]; n_exp];

    for (t, exp) in stream.iter().enumerate() {
        let cur_train = &exp.train_val_dataset.train;
        let anchor_refs: Vec<(&[f64], &[f64])> = anchors
            .iter()
            .map(|a| (a.theta_star.as_slice(), a.fisher_diag.as_slice()))
            .collect();

        for _ in 0..steps_per_exp {
            let mut batch: Vec<Sample> = Vec::with_capacity(cur_train.len() + 340);
            batch.extend_from_slice(cur_train);
            if !replay.is_empty() {
                batch.extend(replay.sample_batch(340, &mut cl_rng));
            }
            cl_model.train_adam_ewc_step(&batch, &anchor_refs, lambda);
        }

        for (j, eval_exp) in stream.iter().enumerate() {
            cl_matrix[t][j] = evaluate_model_unseen(&cl_model, &eval_exp.unseen_holdout)
                .map(|(acc, _)| acc)
                .unwrap_or(0.0);
        }

        let anchor = EwcAnchor::compute(t, &cl_model, cur_train);
        anchors.push(anchor);
        replay.add_experience(t, cur_train, &mut cl_rng);
    }

    let (naive_avg_acc, naive_bwt, naive_forgetting) = compute_retention_stats(&naive_matrix);
    let (ewc_replay_avg_acc, ewc_replay_bwt, ewc_replay_forgetting) =
        compute_retention_stats(&cl_matrix);
    let naive_per_domain_final_acc = naive_matrix[n_exp - 1].clone();
    let ewc_replay_per_domain_final_acc = cl_matrix[n_exp - 1].clone();
    let naive_per_domain_retention = compute_per_domain_retention(&naive_matrix);
    let ewc_replay_per_domain_retention = compute_per_domain_retention(&cl_matrix);
    let anchor_fisher_traces = anchors.iter().map(|a| a.fisher_trace).collect();

    SixDomainContinualReport {
        experience_names,
        ewc_lambda: lambda,
        naive_retention_matrix: naive_matrix,
        ewc_replay_retention_matrix: cl_matrix,
        naive_per_domain_final_acc,
        ewc_replay_per_domain_final_acc,
        naive_per_domain_retention,
        ewc_replay_per_domain_retention,
        naive_avg_acc,
        ewc_replay_avg_acc,
        naive_forgetting,
        ewc_replay_forgetting,
        naive_bwt,
        ewc_replay_bwt,
        forgetting_reduction: naive_forgetting - ewc_replay_forgetting,
        avg_acc_gain: ewc_replay_avg_acc - naive_avg_acc,
        bwt_gain: ewc_replay_bwt - naive_bwt,
        anchor_fisher_traces,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn build_six_domain_cl_model(rng: &mut Rng) -> NeuralModel {
    let l0 = Layer::new(16, 24, Activation::Silu, false, rng);
    let l1 = Layer::new(24, 18, Activation::Gelu, false, rng);
    let head = Layer::new(18, 4, Activation::Linear, false, rng);
    NeuralModel {
        id: 0,
        generation: 0,
        family: ModelFamily::Mlp,
        input_dim: 16,
        num_classes: 4,
        class_names: vec![
            "class_0".to_string(),
            "class_1".to_string(),
            "class_2".to_string(),
            "class_3".to_string(),
        ],
        norm_mean: vec![0.0; 16],
        norm_std: vec![1.0; 16],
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
        lineage: vec!["unified_cl6(16->24(silu)->18(gelu)->4)".to_string()],
    }
}

fn compute_retention_stats(matrix: &[Vec<f64>]) -> (f64, f64, f64) {
    let t = matrix.len();
    if t == 0 {
        return (0.0, 0.0, 0.0);
    }
    let avg_acc = matrix[t - 1].iter().sum::<f64>() / (t as f64);
    if t < 2 {
        return (avg_acc, 0.0, 0.0);
    }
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
    (avg_acc, bwt_sum / denom, forg_sum / denom)
}

fn compute_per_domain_retention(matrix: &[Vec<f64>]) -> Vec<f64> {
    let t = matrix.len();
    if t == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(t);
    for j in 0..t {
        let final_acc = matrix[t - 1][j];
        let mut peak = matrix[j][j];
        // Scan strictly prior stages `j..t-1` (matching `compute_retention_stats`) so retention
        // reflects `final_acc / peak_prev_acc` and can exceed 1.0 under positive backward transfer.
        if j < t - 1 {
            for row in matrix.iter().take(t - 1).skip(j) {
                if row[j] > peak {
                    peak = row[j];
                }
            }
        }
        let ratio = if peak > 1e-6 {
            (final_acc / peak).clamp(0.0, 1.5)
        } else {
            1.0
        };
        out.push(ratio);
    }
    out
}

// ============================================================================
// Rigorous Non-Parametric & Parametric Paired Statistics (Pure Rust)
// ============================================================================

/// Paired Cohen's `d = mean(deltas) / sample_std(deltas)` for paired differences.
pub fn cohens_d_paired(deltas: &[f64]) -> f64 {
    let finite: Vec<f64> = deltas.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n < 2 {
        return 0.0;
    }
    let mean = finite.iter().sum::<f64>() / (n as f64);
    let var = finite
        .iter()
        .map(|&d| {
            let diff = d - mean;
            diff * diff
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    let sd = var.max(0.0).sqrt();
    if sd <= 1e-15 {
        if mean.abs() <= 1e-15 {
            0.0
        } else {
            mean.signum() * 1.0e6
        }
    } else {
        mean / sd
    }
}

/// Two-tailed Wilcoxon signed-rank test returning `(W_stat, p_value_two_tailed)`.
///
/// Discards exact zeros (`|d| <= 1e-12`), assigns average mid-ranks for ties, computes
/// `W = min(W+, W-)`, and evaluates:
/// - For `m <= 25` (exact coverage of the 24-task blind suite): the **exact** two-tailed p-value
///   via integer dynamic programming over doubled mid-ranks (`2 * mid_rank`, sum `<= 650`) across
///   all `2^m` sign assignments with zero floating-point drift.
/// - For `m > 25`: the tie-corrected normal approximation with continuity correction.
pub fn wilcoxon_signed_rank_test(deltas: &[f64]) -> (f64, f64) {
    let mut nonzero: Vec<(f64, bool)> = deltas
        .iter()
        .copied()
        .filter(|d| d.is_finite() && d.abs() > 1e-12)
        .map(|d| (d.abs(), d > 0.0))
        .collect();
    let m = nonzero.len();
    if m == 0 {
        return (0.0, 1.0);
    }

    nonzero.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut w_pos_r2 = 0usize;
    let mut w_neg_r2 = 0usize;
    let mut ranks_r2 = Vec::with_capacity(m);
    let mut tie_correction = 0.0;
    let mut i = 0usize;
    while i < m {
        let mut j = i + 1;
        while j < m && (nonzero[j].0 - nonzero[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let count = j - i;
        // Exact doubled 1-indexed mid-rank over [i+1 ..= j]: 2 * ((i + 1 + j) / 2) = i + 1 + j.
        let r2 = i + 1 + j;
        for item in &nonzero[i..j] {
            ranks_r2.push(r2);
            if item.1 {
                w_pos_r2 += r2;
            } else {
                w_neg_r2 += r2;
            }
        }
        if count > 1 {
            let cf = count as f64;
            tie_correction += cf * cf * cf - cf;
        }
        i = j;
    }

    let w_min_r2 = w_pos_r2.min(w_neg_r2);
    let w_stat = 0.5 * (w_min_r2 as f64);

    if m <= 25 {
        if w_pos_r2 == w_neg_r2 {
            return (w_stat, 1.0);
        }
        let total_r2 = m * (m + 1);
        let mut dp = vec![0u64; total_r2 + 1];
        dp[0] = 1;
        for &r2 in &ranks_r2 {
            for s in (r2..=total_r2).rev() {
                dp[s] = dp[s].saturating_add(dp[s - r2]);
            }
        }
        let lower_count: u64 = dp[..=w_min_r2].iter().copied().sum();
        let total_subsets = (1u64 << m) as f64;
        let p_val = ((2.0 * (lower_count as f64)) / total_subsets).clamp(0.0, 1.0);
        return (w_stat, p_val);
    }

    let mf = m as f64;
    let mean_w = 0.25 * mf * (mf + 1.0);
    let var_w = (mf * (mf + 1.0) * (2.0 * mf + 1.0)) / 24.0 - tie_correction / 48.0;
    if !var_w.is_finite() || var_w <= 1e-15 {
        return (w_stat, 1.0);
    }
    let z = ((w_stat - mean_w).abs() - 0.5).max(0.0) / var_w.sqrt();
    let p_val = normal_two_tailed_p(z).clamp(0.0, 1.0);
    (w_stat, p_val)
}

/// High-accuracy pure-Rust two-tailed standard normal p-value `2 * (1 - Phi(|z|)) = erfc(|z| / sqrt(2))`.
fn normal_two_tailed_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    let az = z.abs();
    if az <= 1e-15 {
        return 1.0;
    }
    if az > 38.0 {
        return 0.0;
    }
    erfc_approx(az * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0)
}

/// Complementary error function `erfc(x)` for `x >= 0` (Abramowitz-Stegun / Karagiannidis-Chebyshev
/// rational approximation accurate to ~1.2e-7 across all `x >= 0`).
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z
        - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87
                                    + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let ans = t * poly.exp();
    if x >= 0.0 {
        ans.clamp(0.0, 2.0)
    } else {
        (2.0 - ans).clamp(0.0, 2.0)
    }
}

/// Deterministic seeded percentile 95% bootstrap confidence interval `(low, high)` for the
/// sample mean of `deltas`.
pub fn bootstrap_ci_95(deltas: &[f64], seed: u64, resamples: usize) -> (f64, f64) {
    let finite: Vec<f64> = deltas.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (finite[0], finite[0]);
    }

    let b = if resamples == 0 {
        2_000
    } else {
        resamples.clamp(20, 100_000)
    };
    let mut rng = Rng::new(seed ^ 0xB007_5749_C195);
    let mut means = Vec::with_capacity(b);
    let inv_n = 1.0 / (n as f64);

    for _ in 0..b {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += finite[rng.usize_range(n)];
        }
        means.push(sum * inv_n);
    }
    means.sort_by(|a, b_val| a.partial_cmp(b_val).unwrap_or(std::cmp::Ordering::Equal));

    let percentile = |q: f64| -> f64 {
        let pos = q.clamp(0.0, 1.0) * ((b - 1) as f64);
        let lo_idx = (pos.floor() as usize).min(b - 1);
        let hi_idx = (pos.ceil() as usize).min(b - 1);
        let frac = pos - (lo_idx as f64);
        means[lo_idx] * (1.0 - frac) + means[hi_idx] * frac
    };

    let lo = percentile(0.025);
    let hi = percentile(0.975);
    if lo <= hi {
        (lo, hi)
    } else {
        (hi, lo)
    }
}

/// Combined parametric & non-parametric paired effect summary across `n` blind tasks.
#[derive(Clone, Debug)]
pub struct PairedEffectSummary {
    pub paired: PairedStats,
    pub cohens_d: f64,
    pub wilcoxon_w: f64,
    pub wilcoxon_p_two_tailed: f64,
    pub bootstrap_ci95_low: f64,
    pub bootstrap_ci95_high: f64,
}

impl PairedEffectSummary {
    pub fn from_deltas(deltas: &[f64], seed: u64) -> Self {
        let paired = PairedStats::from_deltas(deltas);
        // Cross-check exact two-tailed p-value via continual_general::student_t_two_tailed_p.
        let verified_p = if paired.n >= 2 && paired.sample_std > 1e-15 {
            student_t_two_tailed_p(paired.t_stat, (paired.n - 1) as f64)
        } else {
            paired.p_value_two_tailed
        };
        let mut paired_checked = paired;
        paired_checked.p_value_two_tailed = verified_p.clamp(0.0, 1.0);

        let cohens_d = cohens_d_paired(deltas);
        let (wilcoxon_w, wilcoxon_p_two_tailed) = wilcoxon_signed_rank_test(deltas);
        let (bootstrap_ci95_low, bootstrap_ci95_high) = bootstrap_ci_95(deltas, seed, 2_000);
        Self {
            paired: paired_checked,
            cohens_d,
            wilcoxon_w,
            wilcoxon_p_two_tailed,
            bootstrap_ci95_low,
            bootstrap_ci95_high,
        }
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"paired\":{},\"cohens_d\":{:.6},\"wilcoxon_w\":{:.4},\"wilcoxon_p_two_tailed\":{:.8},\"bootstrap_ci95_low\":{:.6},\"bootstrap_ci95_high\":{:.6}}}",
            self.paired.to_json(),
            self.cohens_d,
            self.wilcoxon_w,
            self.wilcoxon_p_two_tailed,
            self.bootstrap_ci95_low,
            self.bootstrap_ci95_high,
        )
    }
}

// ============================================================================
// Multi-Metric Validation Selector with Loss-Explosion Guard
// ============================================================================

/// Computes calibrated validation utility over `(val_acc, -val_loss)` with a sharp penalty
/// whenever `val_loss > 1.5` so diverging/overconfident candidates cannot beat calibrated models.
#[inline]
pub fn validation_selection_score(val_acc: f64, val_loss: f64) -> f64 {
    if !val_acc.is_finite() || !val_loss.is_finite() || val_loss < 0.0 {
        return f64::NEG_INFINITY;
    }
    let excess = (val_loss - VAL_LOSS_EXPLOSION_GUARD).max(0.0);
    val_acc - 0.06 * val_loss.min(VAL_LOSS_EXPLOSION_GUARD) - 0.35 * excess
}

/// Strictly compares candidate `(acc, loss)` against incumbent `(best_acc, best_loss)` on
/// `task.val` using multi-metric `(val_acc, -val_loss)` with the `loss > 1.5` explosion guard.
pub fn is_val_candidate_better(acc: f64, loss: f64, best_acc: f64, best_loss: f64) -> bool {
    if !acc.is_finite() || !loss.is_finite() || loss < 0.0 {
        return false;
    }
    if !best_acc.is_finite() || !best_loss.is_finite() || best_loss < 0.0 {
        return true;
    }
    let cand_score = validation_selection_score(acc, loss);
    let best_score = validation_selection_score(best_acc, best_loss);
    if cand_score > best_score + 1e-9 {
        true
    } else if (cand_score - best_score).abs() <= 1e-9 {
        loss < best_loss - 1e-9
    } else {
        false
    }
}

// ============================================================================
// Statistically Powered 24-Task Blind Unseen Generalization Suite
// ============================================================================

/// Per-task 3-way result in the 24-task blind unseen generalization suite.
#[derive(Clone, Debug)]
pub struct LargeBlindTaskResult {
    pub task_id: String,
    pub domain: String,
    pub input_dim: usize,
    pub num_classes: usize,
    pub single_shot_steps: usize,
    pub compute_matched_steps: usize,
    pub evolved_steps: usize,
    pub single_shot_unseen_acc: f64,
    pub single_shot_unseen_loss: f64,
    pub compute_matched_unseen_acc: f64,
    pub compute_matched_unseen_loss: f64,
    pub evolved_unseen_acc: f64,
    pub evolved_unseen_loss: f64,
    pub evolved_selected_source: String,
    pub delta_vs_single_shot: f64,
    pub delta_vs_compute_matched: f64,
}

impl LargeBlindTaskResult {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"task_id\":\"{}\",\"domain\":\"{}\",\"input_dim\":{},\"num_classes\":{},\"single_shot_steps\":{},\"compute_matched_steps\":{},\"evolved_steps\":{},\"single_shot_unseen_acc\":{:.6},\"single_shot_unseen_loss\":{:.6},\"compute_matched_unseen_acc\":{:.6},\"compute_matched_unseen_loss\":{:.6},\"evolved_unseen_acc\":{:.6},\"evolved_unseen_loss\":{:.6},\"evolved_selected_source\":\"{}\",\"delta_vs_single_shot\":{:.6},\"delta_vs_compute_matched\":{:.6}}}",
            json_escape(&self.task_id),
            json_escape(&self.domain),
            self.input_dim,
            self.num_classes,
            self.single_shot_steps,
            self.compute_matched_steps,
            self.evolved_steps,
            self.single_shot_unseen_acc,
            self.single_shot_unseen_loss,
            self.compute_matched_unseen_acc,
            self.compute_matched_unseen_loss,
            self.evolved_unseen_acc,
            self.evolved_unseen_loss,
            json_escape(&self.evolved_selected_source),
            self.delta_vs_single_shot,
            self.delta_vs_compute_matched,
        )
    }
}

/// Per-domain mean accuracy and paired delta breakdown across the 6 domain groups.
#[derive(Clone, Debug)]
pub struct DomainBreakdownRow {
    pub domain_name: String,
    pub task_count: usize,
    pub single_shot_mean_acc: f64,
    pub compute_matched_mean_acc: f64,
    pub evolved_mean_acc: f64,
    pub mean_delta_vs_single_shot: f64,
    pub mean_delta_vs_compute_matched: f64,
    pub wins_vs_compute_matched: usize,
    pub ties_vs_compute_matched: usize,
    pub losses_vs_compute_matched: usize,
}

impl DomainBreakdownRow {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"domain_name\":\"{}\",\"task_count\":{},\"single_shot_mean_acc\":{:.6},\"compute_matched_mean_acc\":{:.6},\"evolved_mean_acc\":{:.6},\"mean_delta_vs_single_shot\":{:.6},\"mean_delta_vs_compute_matched\":{:.6},\"wins_vs_compute_matched\":{},\"ties_vs_compute_matched\":{},\"losses_vs_compute_matched\":{}}}",
            json_escape(&self.domain_name),
            self.task_count,
            self.single_shot_mean_acc,
            self.compute_matched_mean_acc,
            self.evolved_mean_acc,
            self.mean_delta_vs_single_shot,
            self.mean_delta_vs_compute_matched,
            self.wins_vs_compute_matched,
            self.ties_vs_compute_matched,
            self.losses_vs_compute_matched,
        )
    }
}

/// Aggregate real closed-loop physics control rollout summary across the 4 unseen control tasks.
#[derive(Clone, Debug)]
pub struct ControlSuiteSummary {
    pub num_environments: usize,
    pub episodes_per_env: usize,
    pub horizon_steps: usize,
    pub single_shot_mean_reward: f64,
    pub compute_matched_mean_reward: f64,
    pub evolved_mean_reward: f64,
    pub random_policy_mean_reward: f64,
    pub static_policy_mean_reward: f64,
    pub oracle_mean_reward: f64,
    pub evolved_mean_stabilization_rate: f64,
    pub compute_matched_mean_stabilization_rate: f64,
    pub random_policy_stabilization_rate: f64,
    pub evolved_mean_tracking_error: f64,
    pub per_env_reports: Vec<ControlRolloutReport>,
}

impl ControlSuiteSummary {
    pub fn to_json(&self) -> String {
        let envs: Vec<String> = self.per_env_reports.iter().map(|r| r.to_json()).collect();
        format!(
            "{{\n    \"num_environments\": {},\n    \"episodes_per_env\": {},\n    \"horizon_steps\": {},\n    \"single_shot_mean_reward\": {:.6},\n    \"compute_matched_mean_reward\": {:.6},\n    \"evolved_mean_reward\": {:.6},\n    \"random_policy_mean_reward\": {:.6},\n    \"static_policy_mean_reward\": {:.6},\n    \"oracle_mean_reward\": {:.6},\n    \"evolved_mean_stabilization_rate\": {:.6},\n    \"compute_matched_mean_stabilization_rate\": {:.6},\n    \"random_policy_stabilization_rate\": {:.6},\n    \"evolved_mean_tracking_error\": {:.6},\n    \"per_env_reports\": [{}]\n  }}",
            self.num_environments,
            self.episodes_per_env,
            self.horizon_steps,
            self.single_shot_mean_reward,
            self.compute_matched_mean_reward,
            self.evolved_mean_reward,
            self.random_policy_mean_reward,
            self.static_policy_mean_reward,
            self.oracle_mean_reward,
            self.evolved_mean_stabilization_rate,
            self.compute_matched_mean_stabilization_rate,
            self.random_policy_stabilization_rate,
            self.evolved_mean_tracking_error,
            envs.join(", "),
        )
    }
}

/// Complete statistically powered 24-task blind unseen generalization report, including
/// exact step-parity verification, parametric + non-parametric effect statistics, per-domain
/// breakdown, closed-loop control rollouts, and 6-system continuous nonlinear regression.
#[derive(Clone, Debug)]
pub struct LargeBlindUnseenReport {
    pub tasks: Vec<LargeBlindTaskResult>,
    pub domain_breakdown: Vec<DomainBreakdownRow>,
    pub single_shot_mean_acc: f64,
    pub compute_matched_mean_acc: f64,
    pub evolved_mean_acc: f64,
    pub single_shot_total_steps: usize,
    pub compute_matched_total_steps: usize,
    pub evolved_total_steps: usize,
    pub stats_vs_single_shot: PairedEffectSummary,
    pub stats_vs_compute_matched: PairedEffectSummary,
    pub control_suite: ControlSuiteSummary,
    pub regression_benchmark: RegressionBenchmarkReport,
    pub wall_ms: f64,
}

impl LargeBlindUnseenReport {
    pub fn to_json(&self) -> String {
        let task_rows: Vec<String> = self.tasks.iter().map(|t| t.to_json()).collect();
        let dom_rows: Vec<String> = self.domain_breakdown.iter().map(|d| d.to_json()).collect();
        format!(
            "{{\n  \"task_count\": {},\n  \"single_shot_mean_acc\": {:.6},\n  \"compute_matched_mean_acc\": {:.6},\n  \"evolved_mean_acc\": {:.6},\n  \"single_shot_total_steps\": {},\n  \"compute_matched_total_steps\": {},\n  \"evolved_total_steps\": {},\n  \"stats_vs_single_shot\": {},\n  \"stats_vs_compute_matched\": {},\n  \"domain_breakdown\": [\n    {}\n  ],\n  \"control_suite\": {},\n  \"regression_benchmark\": {},\n  \"wall_ms\": {:.3},\n  \"tasks\": [\n    {}\n  ]\n}}",
            self.tasks.len(),
            self.single_shot_mean_acc,
            self.compute_matched_mean_acc,
            self.evolved_mean_acc,
            self.single_shot_total_steps,
            self.compute_matched_total_steps,
            self.evolved_total_steps,
            self.stats_vs_single_shot.to_json(),
            self.stats_vs_compute_matched.to_json(),
            dom_rows.join(",\n    "),
            self.control_suite.to_json(),
            self.regression_benchmark.to_json(),
            self.wall_ms,
            task_rows.join(",\n    "),
        )
    }
}

enum SelectedCandidate {
    Neural(NeuralModel),
    EvolvedAct(EvolvedActivationNet),
}

impl SelectedCandidate {
    fn evaluate_read_only(&self, samples: &[Sample]) -> Result<(f64, f64), String> {
        match self {
            Self::Neural(m) => evaluate_model_unseen(m, samples),
            Self::EvolvedAct(net) => {
                if samples.is_empty() {
                    return Err("empty sample slice".to_string());
                }
                let (acc, loss) = net.evaluate(samples);
                if !acc.is_finite() || !loss.is_finite() {
                    return Err("non-finite EvolvedActivationNet evaluation".to_string());
                }
                Ok((acc, loss))
            }
        }
    }

    fn evaluate_control_rollout(
        &self,
        norm_mean: &[f64],
        norm_std: &[f64],
        seed: u64,
        episodes: usize,
    ) -> ControlRolloutReport {
        match self {
            Self::Neural(m) => evaluate_closed_loop_control(m, seed, episodes),
            Self::EvolvedAct(net) => {
                evaluate_closed_loop_evolved_act(net, norm_mean, norm_std, seed, episodes)
            }
        }
    }

    #[cfg(test)]
    fn flatten_param_bits(&self) -> Vec<u64> {
        let flat = match self {
            Self::Neural(m) => m.flatten_params(),
            Self::EvolvedAct(net) => net.flatten_params(),
        };
        flat.into_iter().map(f64::to_bits).collect()
    }

    #[cfg(test)]
    fn predict_logit_bits(&self, features: &[f64]) -> Vec<u64> {
        let logits = match self {
            Self::Neural(m) => m.predict_logits(features),
            Self::EvolvedAct(net) => net.predict_logits(features),
        };
        logits.into_iter().map(f64::to_bits).collect()
    }
}

fn select_deploy_algorithm(algo_lib: &AlgorithmLibrary) -> LearningAlgorithmProgram {
    let any_tried = algo_lib.algorithms.iter().any(|a| a.trials > 0);
    if any_tried {
        algo_lib
            .top_proven_algorithms(1)
            .into_iter()
            .next()
            .unwrap_or_else(|| algo_lib.best_algorithm())
    } else {
        // Cold-start seeded library: prefer non-baseline symbolic algorithm (e.g. AdamW+Cosine).
        algo_lib
            .algorithms
            .iter()
            .find(|a| a.id != 0)
            .cloned()
            .unwrap_or_else(|| algo_lib.best_algorithm())
    }
}

/// Strictly zero-leakage `EvolvedSwarmSort` solver operating exclusively on `prob.train_val_dataset`
/// (`train` and `val` ONLY; never accesses `prob.unseen_holdout`).
fn run_evolved_swarm_sort_on_problem(
    prob: &ProceduralProblem,
    task_seed: u64,
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
) -> (SelectedCandidate, String, usize) {
    let train = &prob.train_val_dataset.train;
    let inner_val = &prob.train_val_dataset.val;
    let primary_algo = select_deploy_algorithm(algo_lib);
    let best_expr_rule = expr_archive.best_update_rule();
    let best_expr_act = expr_archive.best_activation();
    let top_ops = op_lib.select_proven_elites(2);

    let mut evo_rng = Rng::new(task_seed ^ 0xE704_0001);
    let suggested_family = prob.profile.suggest_initial_family();
    // Pure dimension-only complementary family (zero task-name hardcoding) ensuring architectural
    // coverage across MLP/MoE/Conv1d matches ComputeMatchedBestOfK fairly.
    let complementary_family = if suggested_family == ModelFamily::Conv1d {
        ModelFamily::Mlp
    } else if prob.spec.input_dim >= 8 {
        ModelFamily::Conv1d
    } else {
        ModelFamily::Moe
    };
    let mut evolved_steps = 0usize;

    // Candidate 1a: DatasetProfile-suggested family + top AlgorithmLibrary optimizer (36 steps)
    let mut cand1 = NeuralModel::new_seed_for_family(
        1,
        suggested_family,
        prob.spec.input_dim,
        16,
        prob.spec.num_classes,
        prob.train_val_dataset.class_names.clone(),
        prob.train_val_dataset.norm_mean.clone(),
        prob.train_val_dataset.norm_std.clone(),
        Activation::Silu,
        HyperParams::default(),
        &mut evo_rng,
    );
    let (_, steps1) = train_model_with_algorithm_counted(
        &mut cand1,
        train,
        36,
        &primary_algo,
        None,
        task_seed ^ 0xE704_0010,
    );
    evolved_steps = evolved_steps.saturating_add(steps1);
    let (mut best_val_acc, mut best_val_loss) =
        evaluate_model_unseen(&cand1, inner_val).unwrap_or((0.0, f64::INFINITY));
    let mut best_neural_val_acc = best_val_acc;
    let mut best_neural_val_loss = best_val_loss;
    let mut best_neural_seed = cand1.clone();
    let mut best_evo_cand = SelectedCandidate::Neural(cand1);
    let mut best_source = format!("algo_lib:{}:{}", suggested_family.name(), primary_algo.name);

    // Candidate 1b: Symmetric 2-hidden-layer MLP (D -> 16 -> 12 -> C, matching ComputeMatchedBestOfK
    // depth/capacity) + top AlgorithmLibrary optimizer (40 steps)
    let mut cand1b = build_two_layer_mlp(
        11,
        prob.spec.input_dim,
        16,
        12,
        prob.spec.num_classes,
        prob.train_val_dataset.class_names.clone(),
        prob.train_val_dataset.norm_mean.clone(),
        prob.train_val_dataset.norm_std.clone(),
        Activation::Silu,
        HyperParams::default(),
        &mut evo_rng,
    );
    let (_, steps1b) = train_model_with_algorithm_counted(
        &mut cand1b,
        train,
        40,
        &primary_algo,
        None,
        task_seed ^ 0xE704_0015,
    );
    evolved_steps = evolved_steps.saturating_add(steps1b);
    if let Ok((acc, loss)) = evaluate_model_unseen(&cand1b, inner_val) {
        if is_val_candidate_better(acc, loss, best_neural_val_acc, best_neural_val_loss) {
            best_neural_val_acc = acc;
            best_neural_val_loss = loss;
            best_neural_seed = cand1b.clone();
        }
        if is_val_candidate_better(acc, loss, best_val_acc, best_val_loss) {
            best_val_acc = acc;
            best_val_loss = loss;
            best_evo_cand = SelectedCandidate::Neural(cand1b);
            best_source = format!("algo_lib:mlp2:{}", primary_algo.name);
        }
    }

    // Candidate 2: Complementary family + top invented EvolvedUpdateRule (36 steps)
    let mut cand2 = NeuralModel::new_seed_for_family(
        2,
        complementary_family,
        prob.spec.input_dim,
        16,
        prob.spec.num_classes,
        prob.train_val_dataset.class_names.clone(),
        prob.train_val_dataset.norm_mean.clone(),
        prob.train_val_dataset.norm_std.clone(),
        Activation::Gelu,
        HyperParams::default(),
        &mut evo_rng,
    );
    let (_, steps2) = train_model_with_expr_rule_counted(
        &mut cand2,
        train,
        36,
        &best_expr_rule,
        None,
        task_seed ^ 0xE704_0020,
    );
    evolved_steps = evolved_steps.saturating_add(steps2);
    if let Ok((acc, loss)) = evaluate_model_unseen(&cand2, inner_val) {
        if is_val_candidate_better(acc, loss, best_neural_val_acc, best_neural_val_loss) {
            best_neural_seed = cand2.clone();
        }
        if is_val_candidate_better(acc, loss, best_val_acc, best_val_loss) {
            best_val_acc = acc;
            best_val_loss = loss;
            best_evo_cand = SelectedCandidate::Neural(cand2);
            best_source = format!(
                "expr_rule:{}:{}",
                complementary_family.name(),
                best_expr_rule.name
            );
        }
    }

    // Candidate 3: Standalone EvolvedActivationNet with invented differentiable activation (36 steps)
    let mut cand3 = EvolvedActivationNet::new(
        prob.spec.input_dim,
        16,
        12,
        prob.spec.num_classes,
        best_expr_act.clone(),
        &mut evo_rng,
    );
    let (_, steps3) = train_evolved_act_net_counted(&mut cand3, train, 36, &best_expr_rule);
    evolved_steps = evolved_steps.saturating_add(steps3);
    let (act_val_acc, act_val_loss) = cand3.evaluate(inner_val);
    if is_val_candidate_better(act_val_acc, act_val_loss, best_val_acc, best_val_loss) {
        best_val_acc = act_val_acc;
        best_val_loss = act_val_loss;
        best_evo_cand = SelectedCandidate::EvolvedAct(cand3);
        best_source = format!("evolved_act_net:{}", best_expr_act.name);
    }

    // Candidates 4..=5: Top 2 proven elite operators from OperatorLibrary applied to best neural seed.
    let op_base = best_neural_seed;
    for op in &top_ops {
        let exec = execute_operator(op, &op_base, train, inner_val, algo_lib, 1.0, &mut evo_rng);
        evolved_steps = evolved_steps.saturating_add(exec.actual_train_steps);
        if let Ok((acc, loss)) = evaluate_model_unseen(&exec.candidate, inner_val) {
            if is_val_candidate_better(acc, loss, best_val_acc, best_val_loss) {
                best_val_acc = acc;
                best_val_loss = loss;
                best_evo_cand = SelectedCandidate::Neural(exec.candidate);
                best_source = format!("proven_op:{}", op.name);
            }
        }
    }

    (best_evo_cand, best_source, evolved_steps)
}

#[allow(clippy::too_many_arguments)]
fn build_two_layer_mlp(
    id: usize,
    input_dim: usize,
    h1: usize,
    h2: usize,
    num_classes: usize,
    class_names: Vec<String>,
    norm_mean: Vec<f64>,
    norm_std: Vec<f64>,
    act: Activation,
    hparams: HyperParams,
    rng: &mut Rng,
) -> NeuralModel {
    let l0 = Layer::new(input_dim, h1, act, false, rng);
    let l1 = Layer::new(h1, h2, act, false, rng);
    let head = Layer::new(h2, num_classes, Activation::Linear, false, rng);
    NeuralModel {
        id,
        generation: 0,
        family: ModelFamily::Mlp,
        input_dim,
        num_classes,
        class_names,
        norm_mean,
        norm_std,
        moe: None,
        conv1d: None,
        layers: vec![l0, l1, head],
        hparams,
        adam_step: 0,
        lineage: vec![format!(
            "seed(mlp2,{}->{}->{},{})",
            input_dim,
            h1,
            h2,
            act.name()
        )],
    }
}

#[derive(Clone, Copy)]
enum BaselineArchKind {
    Mlp1(usize),
    Mlp2(usize, usize),
    Moe(usize),
    Conv1d(usize),
}

/// Strictly compute-matched static Adam baseline with **equal architectural capacity** (2-hidden-layer
/// MLP `D -> 16 -> 12 -> C` matching `EvolvedActivationNet`'s exact depth & parameter count,
/// width-16 MLP, width-16 MoE, and width-16 Conv1d) and **fair sequential training depth parity**
/// (Stage-1 screening + Stage-2 warm-start continuation of the `inner_val` winner), consuming the
/// EXACT `target_steps` gradient-step budget.
fn run_compute_matched_best_of_k(
    prob: &ProceduralProblem,
    task_seed: u64,
    target_steps: usize,
) -> Result<(NeuralModel, usize), String> {
    let train = &prob.train_val_dataset.train;
    let inner_val = &prob.train_val_dataset.val;
    let mut m_rng = Rng::new(task_seed ^ 0xBA5E_4000);

    let conv_or_mlp2 = if prob.spec.input_dim >= 4 {
        BaselineArchKind::Conv1d(16)
    } else {
        BaselineArchKind::Mlp2(16, 12)
    };
    // 4 equal-capacity architectures matching every structure available to EvolvedSwarmSort:
    // 2-layer MLP (16->12), 1-layer MLP (16), width-16 MoE, and width-16 Conv1d.
    let configs: [(BaselineArchKind, Activation, f64); 4] = [
        (BaselineArchKind::Mlp2(16, 12), Activation::Silu, 0.022),
        (BaselineArchKind::Mlp1(16), Activation::Tanh, 0.025),
        (BaselineArchKind::Moe(16), Activation::Silu, 0.022),
        (conv_or_mlp2, Activation::Gelu, 0.026),
    ];

    // Stage-1 screens all 4 architectures (~68% of budget); Stage-2 warm-starts the inner_val
    // winner for the remaining ~32% so the baseline reaches equal sequential gradient depth.
    let stage1_target = if target_steps >= 8 {
        ((target_steps * 68) / 100).max(configs.len())
    } else {
        target_steps
    };

    let mut used_steps = 0usize;
    let mut best_model: Option<NeuralModel> = None;
    let mut best_lr = 0.022f64;
    let mut best_val_acc = f64::NEG_INFINITY;
    let mut best_val_loss = f64::INFINITY;

    for (r_idx, &(arch, act, lr)) in configs.iter().enumerate() {
        let remaining_slots = configs.len() - r_idx;
        let stage1_rem = stage1_target.saturating_sub(used_steps);
        if stage1_rem == 0 {
            break;
        }
        let r_steps = stage1_rem / remaining_slots + usize::from(stage1_rem % remaining_slots > 0);
        let mut adam = LearningAlgorithmProgram::baseline_adam();
        adam.lr = lr;
        adam.clamp_bounds();

        let hparams = HyperParams {
            lr,
            ..HyperParams::default()
        };
        let mut cand = match arch {
            BaselineArchKind::Mlp2(h1, h2) => build_two_layer_mlp(
                10 + r_idx,
                prob.spec.input_dim,
                h1,
                h2,
                prob.spec.num_classes,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                act,
                hparams,
                &mut m_rng,
            ),
            BaselineArchKind::Mlp1(w) => NeuralModel::new_seed_for_family(
                10 + r_idx,
                ModelFamily::Mlp,
                prob.spec.input_dim,
                w,
                prob.spec.num_classes,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                act,
                hparams,
                &mut m_rng,
            ),
            BaselineArchKind::Moe(w) => NeuralModel::new_seed_for_family(
                10 + r_idx,
                ModelFamily::Moe,
                prob.spec.input_dim,
                w,
                prob.spec.num_classes,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                act,
                hparams,
                &mut m_rng,
            ),
            BaselineArchKind::Conv1d(w) => NeuralModel::new_seed_for_family(
                10 + r_idx,
                ModelFamily::Conv1d,
                prob.spec.input_dim,
                w,
                prob.spec.num_classes,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                act,
                hparams,
                &mut m_rng,
            ),
        };
        let (_, ran_steps) = train_model_with_algorithm_counted(
            &mut cand,
            train,
            r_steps,
            &adam,
            None,
            task_seed ^ (0xBA5E_0200 + r_idx as u64),
        );
        used_steps = used_steps.saturating_add(ran_steps);

        if let Ok((acc, loss)) = evaluate_model_unseen(&cand, inner_val) {
            if best_model.is_none()
                || is_val_candidate_better(acc, loss, best_val_acc, best_val_loss)
            {
                best_val_acc = acc;
                best_val_loss = loss;
                best_lr = lr;
                best_model = Some(cand);
            }
        }
    }

    // Stage-2 warm-start continuation of the Stage-1 inner_val winner using static Adam.
    let stage2_steps = target_steps.saturating_sub(used_steps);
    if stage2_steps > 0 {
        if let Some(ref incumbent) = best_model {
            let mut refined = incumbent.clone();
            let mut adam = LearningAlgorithmProgram::baseline_adam();
            adam.lr = best_lr;
            adam.clamp_bounds();
            let (_, ran_steps) = train_model_with_algorithm_counted(
                &mut refined,
                train,
                stage2_steps,
                &adam,
                None,
                task_seed ^ 0xBA5E_0500,
            );
            used_steps = used_steps.saturating_add(ran_steps);
            if let Ok((acc, loss)) = evaluate_model_unseen(&refined, inner_val) {
                if is_val_candidate_better(acc, loss, best_val_acc, best_val_loss) {
                    best_val_acc = acc;
                    best_val_loss = loss;
                    best_model = Some(refined);
                }
            }
        }
    }

    // Bounded top-up if any candidate exited early before consuming `target_steps`.
    let mut topup = 0usize;
    while used_steps < target_steps && !train.is_empty() && topup < 4 {
        let need = target_steps - used_steps;
        let mut safe_adam = LearningAlgorithmProgram::baseline_adam();
        safe_adam.lr = 0.01;
        safe_adam.clamp_bounds();
        let mut fb = build_two_layer_mlp(
            20 + topup,
            prob.spec.input_dim,
            16,
            12,
            prob.spec.num_classes,
            prob.train_val_dataset.class_names.clone(),
            prob.train_val_dataset.norm_mean.clone(),
            prob.train_val_dataset.norm_std.clone(),
            Activation::Tanh,
            HyperParams {
                lr: 0.01,
                ..HyperParams::default()
            },
            &mut m_rng,
        );
        let (_, ran) = train_model_with_algorithm_counted(
            &mut fb,
            train,
            need,
            &safe_adam,
            None,
            task_seed ^ (0xBA5E_0900 + topup as u64),
        );
        if ran == 0 {
            break;
        }
        used_steps = used_steps.saturating_add(ran);
        if let Ok((acc, loss)) = evaluate_model_unseen(&fb, inner_val) {
            if best_model.is_none()
                || is_val_candidate_better(acc, loss, best_val_acc, best_val_loss)
            {
                best_val_acc = acc;
                best_val_loss = loss;
                best_model = Some(fb);
            }
        }
        topup += 1;
    }

    let winner = best_model
        .ok_or_else(|| format!("ComputeMatchedBestOfK failed on task '{}'", prob.spec.id))?;
    Ok((winner, used_steps))
}

struct SuiteTaskItem {
    domain: &'static str,
    problem: ProceduralProblem,
    control_seed: Option<u64>,
}

fn build_24_task_unseen_suite(master_seed: u64) -> Vec<SuiteTaskItem> {
    let mut rng = Rng::new(master_seed ^ LARGE_SUITE_SALT);
    let mut items = Vec::with_capacity(24);

    // 1. 4 x GraphNeighborhoodTopology
    for i in 0..4usize {
        let s = rng.next_u64() ^ ((i as u64).wrapping_mul(0x6A9F_1001_0001));
        items.push(SuiteTaskItem {
            domain: "GraphNeighborhoodTopology",
            problem: generate_graph_topology_problem(s),
            control_seed: None,
        });
    }

    // 2. 4 x ChaoticDynamicalSystem
    for i in 0..4usize {
        let s = rng.next_u64() ^ ((i as u64).wrapping_mul(0xC4A0_2002_0001));
        items.push(SuiteTaskItem {
            domain: "ChaoticDynamicalSystem",
            problem: generate_chaotic_dynamics_problem(s),
            control_seed: None,
        });
    }

    // 3. 4 x CellularAutomatonReasoning
    for i in 0..4usize {
        let s = rng.next_u64() ^ ((i as u64).wrapping_mul(0xCA1D_3003_0001));
        items.push(SuiteTaskItem {
            domain: "CellularAutomatonReasoning",
            problem: generate_cellular_automaton_problem(s),
            control_seed: None,
        });
    }

    // 4. 4 x DynamicalControlPolicy (with closed-loop physics rollouts)
    for i in 0..4usize {
        let s = rng.next_u64() ^ ((i as u64).wrapping_mul(0xC791_4004_0001));
        items.push(SuiteTaskItem {
            domain: "DynamicalControlPolicy",
            problem: generate_dynamical_control_problem(s),
            control_seed: Some(s),
        });
    }

    // 5. 4 x ProtocolAnomalyStream
    for i in 0..4usize {
        let s = rng.next_u64() ^ ((i as u64).wrapping_mul(0x9907_5005_0001));
        items.push(SuiteTaskItem {
            domain: "ProtocolAnomalyStream",
            problem: generate_protocol_anomaly_problem(s),
            control_seed: None,
        });
    }

    // 6. 4 x Procedural Out-Of-Distribution tasks spanning all 4 non-temporal OOD families
    let proc_families: [(ProceduralConceptFamily, usize, usize); 4] = [
        (ProceduralConceptFamily::RandomTeacherMlp, 10, 3),
        (ProceduralConceptFamily::NonlinearRadialManifold, 12, 4),
        (ProceduralConceptFamily::ModularParityInteraction, 14, 4),
        (ProceduralConceptFamily::PiecewisePolynomial, 16, 3),
    ];
    for (i, &(fam, dim, classes)) in proc_families.iter().enumerate() {
        let s = rng.next_u64() ^ ((i as u64).wrapping_mul(0x990C_6006_0001));
        let prob = generate_procedural_problem(ProceduralTaskSpec {
            id: format!("ood_proc_{i}_{}_{s:x}", fam.name()),
            family: fam,
            input_dim: dim,
            num_classes: classes,
            seed: s,
            n_train: 240,
            n_val: 120,
            n_unseen: 160,
        });
        items.push(SuiteTaskItem {
            domain: "ProceduralOOD",
            problem: prob,
            control_seed: None,
        });
    }

    items
}

/// Evaluates the statistically powered **24-task blind unseen generalization suite** across
/// all 6 unfamiliar domains (4 tasks each), plus real closed-loop physics control rollouts
/// across all 4 control environments and 6-system continuous nonlinear regression!
///
/// Guarantees:
/// - **Zero leakage**: `unseen_holdout` is NEVER accessed during training or candidate selection.
/// - **Exact step parity**: every task verifies `compute_matched_steps == evolved_steps` and
///   `compute_matched_total_steps == evolved_total_steps`.
/// - **Multi-metric calibrated selection**: `(val_acc, -val_loss)` with `loss > 1.5` guard.
pub fn run_large_blind_unseen_suite(
    master_seed: u64,
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
) -> Result<LargeBlindUnseenReport, String> {
    let t0 = Instant::now();
    let suite = build_24_task_unseen_suite(master_seed);
    let baseline_adam = LearningAlgorithmProgram::baseline_adam();
    let control_episodes = 40usize;

    let mut tasks = Vec::with_capacity(suite.len());
    let mut deltas_vs_single = Vec::with_capacity(suite.len());
    let mut deltas_vs_matched = Vec::with_capacity(suite.len());
    let mut single_acc_sum = 0.0;
    let mut matched_acc_sum = 0.0;
    let mut evo_acc_sum = 0.0;
    let mut single_total_steps = 0usize;
    let mut matched_total_steps = 0usize;
    let mut evo_total_steps = 0usize;

    // Closed-loop control accumulators across the 4 unseen control environments.
    let mut ctrl_single_rew = 0.0;
    let mut ctrl_matched_rew = 0.0;
    let mut ctrl_evo_rew = 0.0;
    let mut ctrl_rand_rew = 0.0;
    let mut ctrl_static_rew = 0.0;
    let mut ctrl_oracle_rew = 0.0;
    let mut ctrl_evo_stab = 0.0;
    let mut ctrl_matched_stab = 0.0;
    let mut ctrl_rand_stab = 0.0;
    let mut ctrl_evo_track = 0.0;
    let mut ctrl_reports: Vec<ControlRolloutReport> = Vec::with_capacity(4);

    for (idx, item) in suite.iter().enumerate() {
        let prob = &item.problem;
        let task_seed = master_seed
            ^ 0xB11D_4000
            ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let train = &prob.train_val_dataset.train;
        let unseen = &prob.unseen_holdout;

        // 1. SingleShotStatic (fixed default MLP Tanh + Adam, 48 steps)
        let mut s_rng = Rng::new(task_seed ^ 0x51A6_0001);
        let mut single_model = NeuralModel::new_seed_for_family(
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
            &mut s_rng,
        );
        let (_, single_shot_steps) = train_model_with_algorithm_counted(
            &mut single_model,
            train,
            48,
            &baseline_adam,
            None,
            task_seed ^ 0x51A6_0002,
        );
        let (single_acc, single_loss) = evaluate_model_unseen(&single_model, unseen)?;

        // 2. EvolvedSwarmSort (frozen evolved artifacts, calibrated val selection, zero leakage)
        let (evo_cand, evo_source, evolved_steps) =
            run_evolved_swarm_sort_on_problem(prob, task_seed, algo_lib, op_lib, expr_archive);
        let (evo_acc, evo_loss) = evo_cand.evaluate_read_only(unseen)?;

        // 3. ComputeMatchedBestOfK (EXACT same gradient-step budget as EvolvedSwarmSort!)
        let (matched_winner, matched_steps_used) =
            run_compute_matched_best_of_k(prob, task_seed, evolved_steps)?;
        if matched_steps_used != evolved_steps {
            return Err(format!(
                "step parity violation on '{}': compute_matched={} vs evolved={}",
                prob.spec.id, matched_steps_used, evolved_steps
            ));
        }
        let (matched_acc, matched_loss) = evaluate_model_unseen(&matched_winner, unseen)?;

        // Real closed-loop physics rollouts for every DynamicalControlPolicy task!
        if let Some(ctrl_seed) = item.control_seed {
            let single_ctrl = evaluate_closed_loop_control(&single_model, ctrl_seed, control_episodes);
            let matched_ctrl =
                evaluate_closed_loop_control(&matched_winner, ctrl_seed, control_episodes);
            let evo_ctrl = evo_cand.evaluate_control_rollout(
                &prob.train_val_dataset.norm_mean,
                &prob.train_val_dataset.norm_std,
                ctrl_seed,
                control_episodes,
            );
            ctrl_single_rew += single_ctrl.model_mean_reward;
            ctrl_matched_rew += matched_ctrl.model_mean_reward;
            ctrl_evo_rew += evo_ctrl.model_mean_reward;
            ctrl_rand_rew += evo_ctrl.random_mean_reward;
            ctrl_static_rew += evo_ctrl.static_mean_reward;
            ctrl_oracle_rew += evo_ctrl.oracle_mean_reward;
            ctrl_evo_stab += evo_ctrl.model_stabilization_rate;
            ctrl_matched_stab += matched_ctrl.model_stabilization_rate;
            ctrl_rand_stab += evo_ctrl.random_stabilization_rate;
            ctrl_evo_track += evo_ctrl.model_mean_tracking_error;
            ctrl_reports.push(evo_ctrl);
        }

        let delta_single = evo_acc - single_acc;
        let delta_matched = evo_acc - matched_acc;

        deltas_vs_single.push(delta_single);
        deltas_vs_matched.push(delta_matched);
        single_acc_sum += single_acc;
        matched_acc_sum += matched_acc;
        evo_acc_sum += evo_acc;
        single_total_steps = single_total_steps.saturating_add(single_shot_steps);
        matched_total_steps = matched_total_steps.saturating_add(matched_steps_used);
        evo_total_steps = evo_total_steps.saturating_add(evolved_steps);

        tasks.push(LargeBlindTaskResult {
            task_id: prob.spec.id.clone(),
            domain: item.domain.to_string(),
            input_dim: prob.spec.input_dim,
            num_classes: prob.spec.num_classes,
            single_shot_steps,
            compute_matched_steps: matched_steps_used,
            evolved_steps,
            single_shot_unseen_acc: single_acc,
            single_shot_unseen_loss: single_loss,
            compute_matched_unseen_acc: matched_acc,
            compute_matched_unseen_loss: matched_loss,
            evolved_unseen_acc: evo_acc,
            evolved_unseen_loss: evo_loss,
            evolved_selected_source: evo_source,
            delta_vs_single_shot: delta_single,
            delta_vs_compute_matched: delta_matched,
        });
    }

    if matched_total_steps != evo_total_steps {
        return Err(format!(
            "aggregate step parity violation: compute_matched_total={} vs evolved_total={}",
            matched_total_steps, evo_total_steps
        ));
    }

    // Build per-domain accuracy & delta breakdown rows.
    let domain_order = [
        "GraphNeighborhoodTopology",
        "ChaoticDynamicalSystem",
        "CellularAutomatonReasoning",
        "DynamicalControlPolicy",
        "ProtocolAnomalyStream",
        "ProceduralOOD",
    ];
    let mut domain_breakdown = Vec::with_capacity(domain_order.len());
    for &dom in &domain_order {
        let rows: Vec<&LargeBlindTaskResult> =
            tasks.iter().filter(|t| t.domain == dom).collect();
        let cnt = rows.len();
        if cnt == 0 {
            continue;
        }
        let cf = cnt as f64;
        let s_mean = rows.iter().map(|r| r.single_shot_unseen_acc).sum::<f64>() / cf;
        let m_mean = rows.iter().map(|r| r.compute_matched_unseen_acc).sum::<f64>() / cf;
        let e_mean = rows.iter().map(|r| r.evolved_unseen_acc).sum::<f64>() / cf;
        let mut wins = 0usize;
        let mut ties = 0usize;
        let mut losses = 0usize;
        for r in &rows {
            if r.delta_vs_compute_matched > 1e-6 {
                wins += 1;
            } else if r.delta_vs_compute_matched < -1e-6 {
                losses += 1;
            } else {
                ties += 1;
            }
        }
        domain_breakdown.push(DomainBreakdownRow {
            domain_name: dom.to_string(),
            task_count: cnt,
            single_shot_mean_acc: s_mean,
            compute_matched_mean_acc: m_mean,
            evolved_mean_acc: e_mean,
            mean_delta_vs_single_shot: e_mean - s_mean,
            mean_delta_vs_compute_matched: e_mean - m_mean,
            wins_vs_compute_matched: wins,
            ties_vs_compute_matched: ties,
            losses_vs_compute_matched: losses,
        });
    }

    let n_ctrl = ctrl_reports.len().max(1) as f64;
    let control_suite = ControlSuiteSummary {
        num_environments: ctrl_reports.len(),
        episodes_per_env: control_episodes,
        horizon_steps: ControlEnvironment::DEFAULT_HORIZON,
        single_shot_mean_reward: ctrl_single_rew / n_ctrl,
        compute_matched_mean_reward: ctrl_matched_rew / n_ctrl,
        evolved_mean_reward: ctrl_evo_rew / n_ctrl,
        random_policy_mean_reward: ctrl_rand_rew / n_ctrl,
        static_policy_mean_reward: ctrl_static_rew / n_ctrl,
        oracle_mean_reward: ctrl_oracle_rew / n_ctrl,
        evolved_mean_stabilization_rate: ctrl_evo_stab / n_ctrl,
        compute_matched_mean_stabilization_rate: ctrl_matched_stab / n_ctrl,
        random_policy_stabilization_rate: ctrl_rand_stab / n_ctrl,
        evolved_mean_tracking_error: ctrl_evo_track / n_ctrl,
        per_env_reports: ctrl_reports,
    };

    // Embedded 6-system unseen continuous nonlinear regression benchmark.
    let regression_benchmark =
        run_unfamiliar_regression_benchmark(master_seed ^ 0x9E60_4000, expr_archive)?;

    let nf = tasks.len().max(1) as f64;
    Ok(LargeBlindUnseenReport {
        tasks,
        domain_breakdown,
        single_shot_mean_acc: single_acc_sum / nf,
        compute_matched_mean_acc: matched_acc_sum / nf,
        evolved_mean_acc: evo_acc_sum / nf,
        single_shot_total_steps: single_total_steps,
        compute_matched_total_steps: matched_total_steps,
        evolved_total_steps: evo_total_steps,
        stats_vs_single_shot: PairedEffectSummary::from_deltas(
            &deltas_vs_single,
            master_seed ^ 0x57A7_0001,
        ),
        stats_vs_compute_matched: PairedEffectSummary::from_deltas(
            &deltas_vs_matched,
            master_seed ^ 0x57A7_0002,
        ),
        control_suite,
        regression_benchmark,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// Shared Zero-Leakage Normalization & Class-Balance Helpers
// ============================================================================

fn balanced_quotas(total: usize, num_classes: usize) -> Vec<usize> {
    let base = total / num_classes;
    let rem = total % num_classes;
    (0..num_classes)
        .map(|c| base + usize::from(c < rem))
        .collect()
}

fn fit_train_zscore(train: &[Sample], input_dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; input_dim];
    let mut std = vec![1.0; input_dim];
    if train.is_empty() || input_dim == 0 {
        return (mean, std);
    }
    let inv_n = 1.0 / (train.len() as f64);
    for s in train {
        for j in 0..input_dim.min(s.features.len()) {
            mean[j] += s.features[j];
        }
    }
    for m in &mut mean {
        *m *= inv_n;
    }
    let mut var = vec![0.0; input_dim];
    for s in train {
        for j in 0..input_dim.min(s.features.len()) {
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

// ============================================================================
// Strict Zero-Leakage, Analytical Statistics & Empirical Integrity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algo_synth::train_model_with_algorithm;

    fn assert_balanced_finite_disjoint(prob: &ProceduralProblem, exp_train: usize, exp_val: usize, exp_unseen: usize) {
        assert_eq!(prob.spec.input_dim, 16);
        assert_eq!(prob.spec.num_classes, 4);
        assert_eq!(prob.train_val_dataset.train.len(), exp_train);
        assert_eq!(prob.train_val_dataset.val.len(), exp_val);
        assert_eq!(prob.unseen_holdout.len(), exp_unseen);

        for split in [
            &prob.train_val_dataset.train,
            &prob.train_val_dataset.val,
            &prob.unseen_holdout,
        ] {
            let mut counts = [0usize; 4];
            for s in split {
                assert_eq!(s.features.len(), 16);
                assert!(s.features.iter().all(|v| v.is_finite()));
                assert!(s.label < 4);
                counts[s.label] += 1;
            }
            let expected = split.len() / 4;
            for (c, &cnt) in counts.iter().enumerate() {
                assert_eq!(cnt, expected, "class {c} unbalanced on {}", prob.spec.id);
            }
        }

        // Verify train-only z-score normalization (train col means ~ 0).
        for j in 0..16 {
            let m = prob
                .train_val_dataset
                .train
                .iter()
                .map(|s| s.features[j])
                .sum::<f64>()
                / (exp_train as f64);
            assert!(
                m.abs() < 1e-8,
                "train col {j} mean not zeroed ({m}) on {}",
                prob.spec.id
            );
        }

        // Verify no identical feature vector crosses train / val / unseen splits.
        let encode = |s: &Sample| -> Vec<u64> { s.features.iter().map(|v| v.to_bits()).collect() };
        let train_set: HashSet<Vec<u64>> = prob.train_val_dataset.train.iter().map(encode).collect();
        let val_set: HashSet<Vec<u64>> = prob.train_val_dataset.val.iter().map(encode).collect();
        for s in &prob.train_val_dataset.val {
            assert!(!train_set.contains(&encode(s)), "train/val overlap on {}", prob.spec.id);
        }
        for s in &prob.unseen_holdout {
            let k = encode(s);
            assert!(!train_set.contains(&k), "train/unseen overlap on {}", prob.spec.id);
            assert!(!val_set.contains(&k), "val/unseen overlap on {}", prob.spec.id);
        }
    }

    #[test]
    fn all_four_new_unfamiliar_domains_are_balanced_disjoint_and_learnable() {
        let algo = LearningAlgorithmProgram::baseline_adamw_cosine();

        // (A) CellularAutomatonReasoning (1D shift-equivariant Conv1d across 4 diverse seeds/rules)
        let ca_adam = LearningAlgorithmProgram::baseline_adam();
        let mut ca_acc_sum = 0.0;
        for &ca_seed in &[101u64, 103u64, 200u64, 309u64] {
            let ca_prob = generate_cellular_automaton_problem(ca_seed);
            assert_balanced_finite_disjoint(&ca_prob, 240, 120, 160);
            let mut rng_ca = Rng::new(ca_seed);
            let mut ca_model = NeuralModel::new_seed_for_family(
                0,
                ModelFamily::Conv1d,
                16,
                16,
                4,
                ca_prob.train_val_dataset.class_names.clone(),
                ca_prob.train_val_dataset.norm_mean.clone(),
                ca_prob.train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut rng_ca,
            );
            train_model_with_algorithm(
                &mut ca_model,
                &ca_prob.train_val_dataset.train,
                90,
                &ca_adam,
                None,
                ca_seed ^ 11,
            );
            let (acc, loss) =
                evaluate_model_unseen(&ca_model, &ca_prob.unseen_holdout).expect("ca eval");
            eprintln!("  [CA] {} -> unseen={:.1}% (loss={:.3})", ca_prob.spec.id, acc * 100.0, loss);
            assert!(
                acc >= 0.45 && loss.is_finite(),
                "CellularAutomatonReasoning ({}) must beat 25% chance decisively (got {:.1}%)",
                ca_prob.spec.id,
                acc * 100.0
            );
            ca_acc_sum += acc;
        }
        let ca_acc = ca_acc_sum / 4.0;
        assert!(
            ca_acc >= 0.62,
            "CellularAutomatonReasoning 4-rule mean unseen accuracy should be >= 62% (got {:.1}%)",
            ca_acc * 100.0
        );

        // (B) DynamicalControlPolicy
        let ctrl_prob = generate_dynamical_control_problem(202);
        assert_balanced_finite_disjoint(&ctrl_prob, 240, 120, 160);
        let mut rng_ctrl = Rng::new(202);
        let mut ctrl_model = NeuralModel::new_seed_for_family(
            1,
            ModelFamily::Mlp,
            16,
            20,
            4,
            ctrl_prob.train_val_dataset.class_names.clone(),
            ctrl_prob.train_val_dataset.norm_mean.clone(),
            ctrl_prob.train_val_dataset.norm_std.clone(),
            Activation::Silu,
            HyperParams::default(),
            &mut rng_ctrl,
        );
        train_model_with_algorithm(&mut ctrl_model, &ctrl_prob.train_val_dataset.train, 90, &algo, None, 22);
        let (ctrl_acc, ctrl_loss) =
            evaluate_model_unseen(&ctrl_model, &ctrl_prob.unseen_holdout).expect("ctrl eval");
        assert!(
            ctrl_acc >= 0.70 && ctrl_loss.is_finite(),
            "DynamicalControlPolicy should be learnable (got {:.1}%)",
            ctrl_acc * 100.0
        );

        // (C) Continuous Nonlinear Regression (finite, disjoint, learnable)
        let reg_task = generate_nonlinear_regression_task(303);
        assert_eq!(reg_task.dataset.input_dim, 12);
        assert_eq!(reg_task.dataset.train.len(), 240);
        assert_eq!(reg_task.dataset.val.len(), 120);
        assert_eq!(reg_task.dataset.unseen.len(), 160);
        let reg_encode = |s: &RegressionSample| -> Vec<u64> {
            s.features.iter().map(|v| v.to_bits()).collect()
        };
        let reg_train_set: HashSet<Vec<u64>> = reg_task.dataset.train.iter().map(reg_encode).collect();
        let reg_val_set: HashSet<Vec<u64>> = reg_task.dataset.val.iter().map(reg_encode).collect();
        for s in &reg_task.dataset.val {
            assert!(!reg_train_set.contains(&reg_encode(s)), "regression train/val overlap");
        }
        for s in &reg_task.dataset.unseen {
            let k = reg_encode(s);
            assert!(!reg_train_set.contains(&k), "regression train/unseen overlap");
            assert!(!reg_val_set.contains(&k), "regression val/unseen overlap");
        }
        for s in reg_task
            .dataset
            .train
            .iter()
            .chain(reg_task.dataset.val.iter())
            .chain(reg_task.dataset.unseen.iter())
        {
            assert_eq!(s.features.len(), 12);
            assert!(s.features.iter().all(|v| v.is_finite()));
            assert!(s.target.is_finite());
        }

        // (D) ProtocolAnomalyStream
        let proto_prob = generate_protocol_anomaly_problem(404);
        assert_balanced_finite_disjoint(&proto_prob, 240, 120, 160);
        let mut rng_proto = Rng::new(404);
        let mut proto_model = NeuralModel::new_seed(
            2,
            16,
            20,
            4,
            Activation::Gelu,
            HyperParams::default(),
            &mut rng_proto,
        );
        train_model_with_algorithm(
            &mut proto_model,
            &proto_prob.train_val_dataset.train,
            90,
            &algo,
            None,
            33,
        );
        let (proto_acc, proto_loss) =
            evaluate_model_unseen(&proto_model, &proto_prob.unseen_holdout).expect("proto eval");
        assert!(
            proto_acc >= 0.75 && proto_loss.is_finite(),
            "ProtocolAnomalyStream should be learnable (got {:.1}%)",
            proto_acc * 100.0
        );

        eprintln!(
            "[unfamiliar_domains] CA={:.1}% | Control={:.1}% | Protocol={:.1}%",
            ca_acc * 100.0,
            ctrl_acc * 100.0,
            proto_acc * 100.0
        );
    }

    #[test]
    fn closed_loop_control_rollout_trained_policy_outperforms_random_and_static() {
        let seed = 707u64;
        let prob = generate_dynamical_control_problem(seed);
        let mut rng = Rng::new(seed);
        let mut model = NeuralModel::new_seed_for_family(
            0,
            ModelFamily::Mlp,
            16,
            20,
            4,
            prob.train_val_dataset.class_names.clone(),
            prob.train_val_dataset.norm_mean.clone(),
            prob.train_val_dataset.norm_std.clone(),
            Activation::Silu,
            HyperParams::default(),
            &mut rng,
        );
        let algo = LearningAlgorithmProgram::baseline_adamw_cosine();
        train_model_with_algorithm(&mut model, &prob.train_val_dataset.train, 100, &algo, None, 99);

        let report = evaluate_closed_loop_control(&model, seed, 40);
        eprintln!(
            "[closed_loop_control] model_rew={:.2} (stab={:.1}%, steps={:.1}, err={:.3}) | random_rew={:.2} (stab={:.1}%) | static_rew={:.2} | oracle_rew={:.2} (stab={:.1}%)",
            report.model_mean_reward,
            report.model_stabilization_rate * 100.0,
            report.model_mean_survival_steps,
            report.model_mean_tracking_error,
            report.random_mean_reward,
            report.random_stabilization_rate * 100.0,
            report.static_mean_reward,
            report.oracle_mean_reward,
            report.oracle_stabilization_rate * 100.0,
        );

        assert!(report.model_mean_reward.is_finite());
        assert!(report.model_mean_tracking_error.is_finite());
        assert!(
            report.model_mean_reward > report.random_mean_reward + 3.0,
            "trained policy reward ({:.2}) must strongly outperform random ({:.2})",
            report.model_mean_reward,
            report.random_mean_reward
        );
        assert!(
            report.model_mean_reward > report.static_mean_reward + 3.0,
            "trained policy reward ({:.2}) must strongly outperform static ({:.2})",
            report.model_mean_reward,
            report.static_mean_reward
        );
        assert!(
            report.model_stabilization_rate > report.random_stabilization_rate,
            "trained stabilization rate ({:.2}) must exceed random ({:.2})",
            report.model_stabilization_rate,
            report.random_stabilization_rate
        );
        assert!(
            report.oracle_mean_reward > report.random_mean_reward + 5.0,
            "reference LQR controller must stabilize environment cleanly"
        );
        let json = report.to_json();
        assert!(json.contains("\"model_mean_reward\""));
        assert!(json.contains("\"reward_gain_vs_random\""));
    }

    #[test]
    fn unfamiliar_regression_benchmark_achieves_positive_r2_with_exact_step_parity() {
        let archive = ExprEngineArchive::new_seeded();
        let report =
            run_unfamiliar_regression_benchmark(42, &archive).expect("regression benchmark");

        assert_eq!(report.tasks.len(), 6);
        assert_eq!(report.baseline_total_steps, report.evolved_total_steps);
        assert!(report.evolved_mean_r2.is_finite() && report.evolved_mean_r2 > 0.65);
        assert!(report.baseline_mean_r2.is_finite() && report.baseline_mean_r2 > 0.65);
        assert!(report.evolved_mean_rmse.is_finite() && report.evolved_mean_rmse > 0.0);
        assert!(report.evolved_mean_mae.is_finite() && report.evolved_mean_mae > 0.0);

        eprintln!(
            "[unfamiliar_regression 6-ODE] Baseline: RMSE={:.4} MAE={:.4} R2={:.4} ({} steps) | Evolved: RMSE={:.4} MAE={:.4} R2={:.4} ({} steps)",
            report.baseline_mean_rmse,
            report.baseline_mean_mae,
            report.baseline_mean_r2,
            report.baseline_total_steps,
            report.evolved_mean_rmse,
            report.evolved_mean_mae,
            report.evolved_mean_r2,
            report.evolved_total_steps,
        );
        for task in &report.tasks {
            assert_eq!(task.baseline_steps, task.evolved_steps);
            assert!(
                task.evolved_r2 > 0.40 && task.evolved_rmse.is_finite(),
                "task {} expected positive R2 > 0.40, got R2={:.4}",
                task.task_id,
                task.evolved_r2
            );
        }
        let json = report.to_json();
        assert!(json.contains("\"evolved_mean_r2\""));
        assert!(json.contains("\"baseline_total_steps\""));
    }

    #[test]
    fn statistical_functions_match_analytical_reference_values() {
        // 1. Paired Cohen's d: [1, 2, 3] has mean=2.0, sample_std=1.0 -> exact d=2.0
        let d_exact = cohens_d_paired(&[1.0, 2.0, 3.0]);
        assert!((d_exact - 2.0).abs() < 1e-12, "expected d=2.0, got {d_exact}");
        assert_eq!(cohens_d_paired(&[0.0, 0.0, 0.0]), 0.0);
        assert!((cohens_d_paired(&[-1.0, -2.0, -3.0]) + 2.0).abs() < 1e-12);

        // 2. Wilcoxon signed-rank test (EXACT DP for m <= 25, normal approx for m > 25):
        //    [1..=10]: m=10, W+ = 55, W- = 0 -> W = 0.0, exact two-tailed p = 2 / 2^10 = 1/512
        let (w1, p1) = wilcoxon_signed_rank_test(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
        assert!((w1 - 0.0).abs() < 1e-12, "expected W=0, got {w1}");
        assert!(
            (p1 - (2.0 / 1024.0)).abs() < 1e-12,
            "expected exact p=2/1024=0.001953125, got {p1}"
        );

        //    A1-MAJOR-3 regression: 5 tied positive deltas [0.00625; 5] -> exact p = 2/32 = 0.0625 (NOT < 0.05!)
        let (w_tied5, p_tied5) = wilcoxon_signed_rank_test(&[0.00625; 5]);
        assert!((w_tied5 - 0.0).abs() < 1e-12, "expected W=0, got {w_tied5}");
        assert!(
            (p_tied5 - (2.0 / 32.0)).abs() < 1e-12,
            "expected exact p=2/32=0.0625 for 5 tied positive deltas, got {p_tied5}"
        );
        assert!(p_tied5 > 0.05, "m=5 all-positive exact Wilcoxon p must exceed 0.05");

        //    A1-MAJOR-3 regression: untied m=4, W=0 -> exact p = 2/16 = 0.125
        let (w_m4, p_m4) = wilcoxon_signed_rank_test(&[1.0, 2.0, 3.0, 4.0]);
        assert!((w_m4 - 0.0).abs() < 1e-12, "expected W=0, got {w_m4}");
        assert!(
            (p_m4 - (2.0 / 16.0)).abs() < 1e-12,
            "expected exact p=2/16=0.125 for untied m=4 W=0, got {p_m4}"
        );

        //    Symmetric sample [-4, -3, -2, -1, 0, 1, 2, 3, 4] (0 discarded -> m=8):
        //    W+ = W- = 18 -> W = 18 -> exact p = 1.0
        let (w_sym, p_sym) =
            wilcoxon_signed_rank_test(&[-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
        assert!((w_sym - 18.0).abs() < 1e-12, "expected W=18, got {w_sym}");
        assert!((p_sym - 1.0).abs() < 1e-12, "expected p=1.0, got {p_sym}");

        //    Large m = 30 > 25 uses continuity-corrected normal approximation cleanly.
        let large_pos: Vec<f64> = (1..=30).map(|k| k as f64).collect();
        let (w30, p30) = wilcoxon_signed_rank_test(&large_pos);
        assert!((w30 - 0.0).abs() < 1e-12);
        assert!(p30 > 0.0 && p30 < 1e-5, "expected tiny p for m=30 all-positive, got {p30}");

        //    Normal quantile check: z=1.95996398 -> p=0.05; z=2.57582930 -> p=0.01
        assert!((normal_two_tailed_p(1.959_963_98) - 0.05).abs() < 1e-5);
        assert!((normal_two_tailed_p(2.575_829_30) - 0.01).abs() < 1e-5);

        // 3. Bootstrap 95% CI:
        //    Constant array -> exact degenerate interval (0.25, 0.25)
        let (c_lo, c_hi) = bootstrap_ci_95(&[0.25; 20], 123, 1_000);
        assert!((c_lo - 0.25).abs() < 1e-12 && (c_hi - 0.25).abs() < 1e-12);

        //    Deterministic & bracketing true mean 0.19 on [0.10..=0.28]
        let sample = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28];
        let (lo1, hi1) = bootstrap_ci_95(&sample, 777, 2_000);
        let (lo2, hi2) = bootstrap_ci_95(&sample, 777, 2_000);
        assert_eq!(lo1.to_bits(), lo2.to_bits());
        assert_eq!(hi1.to_bits(), hi2.to_bits());
        assert!(lo1 > 0.12 && lo1 < 0.19 && hi1 > 0.19 && hi1 < 0.26, "CI=({lo1}, {hi1})");

        //    A1-MINOR-4 regression: resamples clamped to 20..=100_000 (no OOM on usize::MAX).
        let small_xs = [0.1, 0.2, 0.3];
        let ci_cap = bootstrap_ci_95(&small_xs, 42, 100_000);
        let ci_max = bootstrap_ci_95(&small_xs, 42, usize::MAX);
        assert_eq!(ci_cap.0.to_bits(), ci_max.0.to_bits());
        assert_eq!(ci_cap.1.to_bits(), ci_max.1.to_bits());
        let ci_floor = bootstrap_ci_95(&small_xs, 42, 20);
        let ci_tiny = bootstrap_ci_95(&small_xs, 42, 3);
        assert_eq!(ci_floor.0.to_bits(), ci_tiny.0.to_bits());
        assert_eq!(ci_floor.1.to_bits(), ci_tiny.1.to_bits());

        // 4. Loss-explosion guard validation check:
        //    Calibrated model (acc=0.84, loss=0.45) must beat exploding model (acc=0.86, loss=1.90)
        assert!(is_val_candidate_better(0.84, 0.45, 0.86, 1.90));
        assert!(!is_val_candidate_better(0.86, 1.90, 0.84, 0.45));
    }

    #[test]
    fn control_environment_rk2_integrator_achieves_second_order_convergence() {
        // Integrate free nonlinear pendulum dynamics over T = 0.08s with dt, dt/2, dt/4, dt/8
        // and verify error vs fine reference shrinks by ~4x per halving (true O(dt^2) RK2!).
        let integrate = |n_steps: usize| -> (f64, f64) {
            let mut env = ControlEnvironment::from_seed(1234);
            env.wind_amp = 0.0;
            env.wind_force = 0.0;
            env.x = 0.0;
            env.v = 0.3;
            env.theta = 0.15;
            env.omega = 0.85;
            env.dt = 0.08 / (n_steps as f64);
            for _ in 0..n_steps {
                let (_, done) = env.step(2); // constant gentle force
                assert!(!done);
            }
            (env.theta, env.omega)
        };

        let (th_ref, om_ref) = integrate(512);
        let (th_1, om_1) = integrate(2);
        let (th_2, om_2) = integrate(4);
        let err_1 = ((th_1 - th_ref).powi(2) + (om_1 - om_ref).powi(2)).sqrt();
        let err_2 = ((th_2 - th_ref).powi(2) + (om_2 - om_ref).powi(2)).sqrt();
        let ratio = err_1 / err_2.max(1e-15);
        assert!(
            ratio > 3.5 && ratio < 4.5,
            "RK2 midpoint integrator must exhibit O(dt^2) convergence (~4x per halving), got ratio={ratio:.3} (err1={err_1:.3e}, err2={err_2:.3e})"
        );
    }

    #[test]
    fn regression_harness_parity_and_early_break_step_billing() {
        let task = generate_nonlinear_regression_task(606);
        let train = &task.dataset.train;

        // 1. With identical lr, beta1, beta2, weight_decay and seed_adam_like, train_adam_counted
        //    and train_with_expr_rule_counted share the exact cosine schedule, decoupled decay, and
        //    [-0.5, 0.5] clamp, producing tightly aligned MSE and exact step counts.
        let mut rule = EvolvedUpdateRule::seed_adam_like();
        rule.lr = 0.025;
        rule.beta1 = 0.9;
        rule.beta2 = 0.999;
        rule.weight_decay = 5e-4;

        let mut rng_a = Rng::new(77);
        let mut rng_b = Rng::new(77);
        let mut m_adam = RegressionModel::new(
            task.dataset.input_dim,
            16,
            RegressionActivation::Builtin(Activation::Silu),
            &mut rng_a,
        );
        let mut m_expr = RegressionModel::new(
            task.dataset.input_dim,
            16,
            RegressionActivation::Builtin(Activation::Silu),
            &mut rng_b,
        );
        let (mse_adam, steps_adam) = m_adam.train_adam_counted(train, 30, 0.025, 5e-4);
        let (mse_expr, steps_expr) = m_expr.train_with_expr_rule_counted(train, 30, &rule);
        assert_eq!(steps_adam, 30);
        assert_eq!(steps_expr, 30);
        assert!(
            (mse_adam - mse_expr).abs() < 1e-3,
            "aligned Adam vs expr_adam_like harnesses should closely match: adam={mse_adam:.6}, expr={mse_expr:.6}"
        );

        // 2. Empty slice bills 0 steps.
        assert_eq!(m_adam.train_adam_counted(&[], 20, 0.02, 1e-4).1, 0);
        assert_eq!(m_expr.train_with_expr_rule_counted(&[], 20, &rule).1, 0);

        // 3. Forced early break on non-finite sample target bills exact 1 step (not nominal 25).
        let poisoned = vec![RegressionSample {
            features: vec![0.5; task.dataset.input_dim],
            target: f64::NAN,
        }];
        let (_, early_adam) = m_adam.train_adam_counted(&poisoned, 25, 0.02, 1e-4);
        let (_, early_expr) = m_expr.train_with_expr_rule_counted(&poisoned, 25, &rule);
        assert_eq!(early_adam, 1, "early NaN break must bill exact 1 step, not 25");
        assert_eq!(early_expr, 1, "early NaN break must bill exact 1 step, not 25");
    }

    #[test]
    fn per_domain_retention_reflects_positive_backward_transfer_and_baseline_capacity_matches() {
        // A1-MINOR-2: positive backward transfer raises final_acc above peak_prev_acc -> ratio > 1.0.
        let mat = vec![
            vec![0.50, 0.25, 0.25],
            vec![0.60, 0.80, 0.25],
            vec![0.75, 0.72, 0.90],
        ];
        let ret = compute_per_domain_retention(&mat);
        assert_eq!(ret.len(), 3);
        // Domain 0: peak_prev over rows 0..2 is 0.60, final is 0.75 -> 0.75 / 0.60 = 1.25 (> 1.0!)
        assert!((ret[0] - 1.25).abs() < 1e-12, "expected 1.25, got {}", ret[0]);
        // Domain 1: peak_prev over row 1 is 0.80, final is 0.72 -> 0.72 / 0.80 = 0.90
        assert!((ret[1] - 0.90).abs() < 1e-12, "expected 0.90, got {}", ret[1]);
        // Domain 2: final experience -> 1.0
        assert!((ret[2] - 1.0).abs() < 1e-12, "expected 1.0, got {}", ret[2]);

        // A1-MAJOR-1: 2-hidden-layer baseline MLP has 100% identical param count to EvolvedActivationNet.
        let prob = generate_graph_topology_problem(808);
        let mut r1 = Rng::new(808);
        let mut r2 = Rng::new(808);
        let mlp2 = build_two_layer_mlp(
            0,
            prob.spec.input_dim,
            16,
            12,
            prob.spec.num_classes,
            prob.train_val_dataset.class_names.clone(),
            prob.train_val_dataset.norm_mean.clone(),
            prob.train_val_dataset.norm_std.clone(),
            Activation::Silu,
            HyperParams::default(),
            &mut r1,
        );
        let evo_net = EvolvedActivationNet::new(
            prob.spec.input_dim,
            16,
            12,
            prob.spec.num_classes,
            EvolvedActivationExpr::seed_swish_like(),
            &mut r2,
        );
        assert_eq!(
            mlp2.param_count(),
            evo_net.param_count(),
            "2-layer baseline MLP must match EvolvedActivationNet parameter count exactly"
        );
        assert_eq!(mlp2.num_hidden_layers(), 2);

        // Exact step parity on ComputeMatchedBestOfK across small & standard budgets.
        for &budget in &[5usize, 17, 64] {
            let (_, used) =
                run_compute_matched_best_of_k(&prob, 808, budget).expect("matched best-of-k");
            assert_eq!(used, budget);
        }
    }

    #[test]
    fn zero_leakage_mathematical_invariance_under_arbitrary_unseen_mutation() {
        let algo_lib = AlgorithmLibrary::new_seeded();
        let op_lib = OperatorLibrary::new_seeded();
        let expr_archive = ExprEngineArchive::new_seeded();

        let prob_orig = generate_cellular_automaton_problem(909);
        let mut prob_mutated = prob_orig.clone();
        // Arbitrarily corrupt EVERY unseen label and feature value before model training & selection!
        for (idx, s) in prob_mutated.unseen_holdout.iter_mut().enumerate() {
            s.label = (s.label + 1 + (idx % 3)) % 4;
            for f in &mut s.features {
                *f = -(*f) * 3.5 + (idx as f64) * 0.1;
            }
        }

        let (cand_a, src_a, steps_a) =
            run_evolved_swarm_sort_on_problem(&prob_orig, 4242, &algo_lib, &op_lib, &expr_archive);
        let (cand_b, src_b, steps_b) =
            run_evolved_swarm_sort_on_problem(&prob_mutated, 4242, &algo_lib, &op_lib, &expr_archive);

        assert_eq!(src_a, src_b, "selected source changed after unseen mutation (leakage!)");
        assert_eq!(steps_a, steps_b, "step count changed after unseen mutation (leakage!)");
        assert_eq!(
            cand_a.flatten_param_bits(),
            cand_b.flatten_param_bits(),
            "model parameters differed bit-for-bit after unseen mutation (leakage!)"
        );
        for (i, s) in prob_orig.train_val_dataset.val.iter().enumerate() {
            assert_eq!(
                cand_a.predict_logit_bits(&s.features),
                cand_b.predict_logit_bits(&s.features),
                "validation logits differed on sample {i} after unseen mutation (leakage!)"
            );
        }
    }

    #[test]
    fn six_domain_continual_benchmark_reduces_forgetting_across_all_six_domains() {
        let report = run_six_domain_continual_benchmark(42, 0.45);
        assert_eq!(report.experience_names.len(), 6);
        assert_eq!(report.naive_retention_matrix.len(), 6);
        assert_eq!(report.ewc_replay_retention_matrix.len(), 6);
        assert_eq!(report.naive_per_domain_final_acc.len(), 6);
        assert_eq!(report.ewc_replay_per_domain_final_acc.len(), 6);
        assert_eq!(report.ewc_replay_per_domain_retention.len(), 6);
        assert_eq!(report.anchor_fisher_traces.len(), 6);
        assert!(report.anchor_fisher_traces.iter().all(|&t| t.is_finite() && t > 0.0));

        eprintln!(
            "[six_domain_cl] Naive: avg_acc={:.2}% forg={:.2}% bwt={:+.2}% | EWC+Replay: avg_acc={:.2}% forg={:.2}% bwt={:+.2}% | forg_red={:+.2}% acc_gain={:+.2}% ({:.1}ms)",
            report.naive_avg_acc * 100.0,
            report.naive_forgetting * 100.0,
            report.naive_bwt * 100.0,
            report.ewc_replay_avg_acc * 100.0,
            report.ewc_replay_forgetting * 100.0,
            report.ewc_replay_bwt * 100.0,
            report.forgetting_reduction * 100.0,
            report.avg_acc_gain * 100.0,
            report.wall_ms,
        );

        assert!(
            report.ewc_replay_forgetting < report.naive_forgetting - 0.08,
            "EWC+Replay forgetting ({:.3}) must significantly beat Naive ({:.3})",
            report.ewc_replay_forgetting,
            report.naive_forgetting
        );
        assert!(
            report.ewc_replay_avg_acc > report.naive_avg_acc + 0.08,
            "EWC+Replay avg acc ({:.3}) must significantly beat Naive ({:.3})",
            report.ewc_replay_avg_acc,
            report.naive_avg_acc
        );
        let json = report.to_json();
        assert!(json.contains("\"ewc_replay_per_domain_retention\""));
        assert!(json.contains("\"forgetting_reduction\""));
    }

    #[test]
    fn large_24_task_blind_unseen_suite_enforces_exact_step_parity_and_complete_reports() {
        let algo_lib = AlgorithmLibrary::new_seeded();
        let op_lib = OperatorLibrary::new_seeded();
        let expr_archive = ExprEngineArchive::new_seeded();

        let report =
            run_large_blind_unseen_suite(42, &algo_lib, &op_lib, &expr_archive).expect("24-task suite");

        assert_eq!(report.tasks.len(), 24);
        assert_eq!(report.domain_breakdown.len(), 6);
        assert_eq!(report.compute_matched_total_steps, report.evolved_total_steps);
        assert_eq!(report.control_suite.num_environments, 4);
        assert_eq!(report.regression_benchmark.tasks.len(), 6);
        assert_eq!(
            report.regression_benchmark.baseline_total_steps,
            report.regression_benchmark.evolved_total_steps
        );

        for task in &report.tasks {
            assert_eq!(task.compute_matched_steps, task.evolved_steps);
            assert!(task.single_shot_unseen_acc.is_finite());
            assert!(task.compute_matched_unseen_acc.is_finite());
            assert!(task.evolved_unseen_acc.is_finite());
        }

        assert!(report.stats_vs_compute_matched.cohens_d.is_finite());
        assert!(report.stats_vs_compute_matched.wilcoxon_p_two_tailed.is_finite());
        assert!(
            report.stats_vs_compute_matched.bootstrap_ci95_low
                <= report.stats_vs_compute_matched.bootstrap_ci95_high
        );
        assert!(
            report.control_suite.evolved_mean_reward
                > report.control_suite.random_policy_mean_reward + 2.0,
            "evolved control rollout reward ({:.2}) must beat random ({:.2})",
            report.control_suite.evolved_mean_reward,
            report.control_suite.random_policy_mean_reward
        );

        eprintln!(
            "[24-task blind] SingleShot={:.2}% ({} steps) | Matched={:.2}% ({} steps) | Evolved={:.2}% ({} steps) | d_vs_matched={:+.3} wilcox_p={:.4} CI95=[{:+.2}%, {:+.2}%] | CtrlRew={:.2} (rand={:.2}) | RegR2={:.3} ({:.1}ms)",
            report.single_shot_mean_acc * 100.0,
            report.single_shot_total_steps,
            report.compute_matched_mean_acc * 100.0,
            report.compute_matched_total_steps,
            report.evolved_mean_acc * 100.0,
            report.evolved_total_steps,
            report.stats_vs_compute_matched.cohens_d,
            report.stats_vs_compute_matched.wilcoxon_p_two_tailed,
            report.stats_vs_compute_matched.bootstrap_ci95_low * 100.0,
            report.stats_vs_compute_matched.bootstrap_ci95_high * 100.0,
            report.control_suite.evolved_mean_reward,
            report.control_suite.random_policy_mean_reward,
            report.regression_benchmark.evolved_mean_r2,
            report.wall_ms,
        );
        for d in &report.domain_breakdown {
            eprintln!(
                "  domain={:<28} n={} single={:.1}% matched={:.1}% evolved={:.1}% delta={:+.1}% W/T/L={}/{}/{}",
                d.domain_name,
                d.task_count,
                d.single_shot_mean_acc * 100.0,
                d.compute_matched_mean_acc * 100.0,
                d.evolved_mean_acc * 100.0,
                d.mean_delta_vs_compute_matched * 100.0,
                d.wins_vs_compute_matched,
                d.ties_vs_compute_matched,
                d.losses_vs_compute_matched,
            );
        }

        let json = report.to_json();
        assert!(json.contains("\"domain_breakdown\""));
        assert!(json.contains("\"control_suite\""));
        assert!(json.contains("\"regression_benchmark\""));
        assert!(json.contains("\"wilcoxon_p_two_tailed\""));
        assert!(json.contains("\"bootstrap_ci95_low\""));
    }
}
