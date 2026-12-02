//! Unfamiliar Domains (Graph Topology & Chaotic Dynamics), Cross-Domain Continual Learning
//! & Strict Compute-Matched Blind Unseen Generalization Suite (`v3.0.0`).
//!
//! Eliminates narrow benchmark overfitting by introducing:
//! 1. **GraphNeighborhoodTopology (`16D -> 4C`)**: permutation-invariant classification of
//!    4x4 undirected weighted adjacency matrices (`star_hub`, `cycle_ring`, `bipartite_split`, `dense_clique`).
//! 2. **ChaoticDynamicalSystem (`16D -> 4C`)**: 16-step nonlinear dynamical trajectory
//!    classification (`logistic_periodic`, `logistic_chaotic`, `henon_attractor`, `damped_oscillator`).
//! 3. **Cross-Domain Continual Learning (`run_general_continual_benchmark`)**: 4 genuinely
//!    distinct unfamiliar domains (`Graph -> Chaos -> Temporal -> Radial`, all `16D -> 4C`)
//!    comparing Naive Continual vs. Universal Empirical-Fisher EWC + Multi-Class Balanced Replay.
//! 4. **Strict Compute-Matched Blind Unseen Suite (`run_compute_matched_blind_suite`)**:
//!    8 completely unseen tasks comparing `SingleShotStatic`, `ComputeMatchedBaseline` (Best-of-5
//!    at EXACT matched gradient-step parity), and `EvolvedV3System`, with exact paired Student-t
//!    two-tailed p-values.

use std::f64::consts::PI;
use std::time::Instant;

use crate::algo_synth::{
    train_model_with_algorithm, AlgorithmLibrary, LearningAlgorithmProgram,
};
use crate::avalanche_cl::EwcAnchor;
use crate::dataset::{Dataset, Sample};
use crate::expr_vm::{
    train_model_with_expr_rule, EvolvedActivationNet, EvolvedUpdateRule, ExprEngineArchive,
};
use crate::model::{Activation, HyperParams, Layer, ModelFamily, NeuralModel};
use crate::op_evolution::{
    execute_operator, OperatorLibrary,
};
use crate::problem_gen::{
    generate_blind_transfer_suite, generate_procedural_problem, DatasetProfile,
    ProceduralConceptFamily, ProceduralProblem, ProceduralTaskSpec,
};
use crate::providers::json_escape;
use crate::rng::Rng;
use crate::unseen_bench::evaluate_model_unseen;

const GRAPH_TRAIN_SALT: u64 = 0x6A9F_0001_A110;
const GRAPH_VAL_SALT: u64 = 0x6A9F_0002_B220;
const GRAPH_UNSEEN_SALT: u64 = 0x6A9F_0003_D00D;

const CHAOS_TRAIN_SALT: u64 = 0xC4A0_0001_A110;
const CHAOS_VAL_SALT: u64 = 0xC4A0_0002_B220;
const CHAOS_UNSEEN_SALT: u64 = 0xC4A0_0003_D00D;

// ============================================================================
// Domain 1: GraphNeighborhoodTopology (16D -> 4C)
// ============================================================================

/// Generates a zero-leakage permutation-invariant 4x4 undirected weighted graph topology
/// classification problem (`16D -> 4 classes`: `star_hub`, `cycle_ring`, `bipartite_split`, `dense_clique`).
///
/// Every sample undergoes a fresh random vertex permutation and symmetric edge noise, with
/// z-score normalization and [`DatasetProfile`] fitted strictly on the `train` split only.
pub fn generate_graph_topology_problem(seed: u64) -> ProceduralProblem {
    let input_dim = 16usize;
    let num_classes = 4usize;
    let n_train = 240usize;
    let n_val = 80usize;
    let n_unseen = 160usize;

    let mut rng_train = Rng::new(seed ^ GRAPH_TRAIN_SALT);
    let mut rng_val = Rng::new(seed ^ GRAPH_VAL_SALT);
    let mut rng_unseen = Rng::new(seed ^ GRAPH_UNSEEN_SALT);

    let mut train = sample_graph_split(n_train, &mut rng_train);
    let mut inner_val = sample_graph_split(n_val, &mut rng_val);
    let mut unseen_holdout = sample_graph_split(n_unseen, &mut rng_unseen);

    let (norm_mean, norm_std) = fit_train_zscore(&train, input_dim);
    apply_zscore(&mut train, &norm_mean, &norm_std);
    apply_zscore(&mut inner_val, &norm_mean, &norm_std);
    apply_zscore(&mut unseen_holdout, &norm_mean, &norm_std);

    let profile = DatasetProfile::from_train_and_stds(&train, &norm_std, input_dim, num_classes);
    let class_names = vec![
        "star_hub".to_string(),
        "cycle_ring".to_string(),
        "bipartite_split".to_string(),
        "dense_clique".to_string(),
    ];

    let spec = ProceduralTaskSpec {
        id: format!("graph_topology_{seed:x}"),
        family: ProceduralConceptFamily::NonlinearRadialManifold,
        input_dim,
        num_classes,
        seed,
        n_train,
        n_val,
        n_unseen,
    };

    let train_val_dataset = Dataset {
        name: format!("Unfamiliar[GraphNeighborhoodTopology] (seed={seed:x}, 16D->4C)"),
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

fn sample_graph_split(total: usize, rng: &mut Rng) -> Vec<Sample> {
    let mut out = Vec::with_capacity(total);
    let per_class = total / 4;
    let rem = total % 4;
    for cls in 0..4usize {
        let count = per_class + usize::from(cls < rem);
        for _ in 0..count {
            out.push(sample_single_graph(cls, rng));
        }
    }
    rng.shuffle(&mut out);
    out
}

fn sample_single_graph(class_id: usize, rng: &mut Rng) -> Sample {
    let mut perm = [0usize, 1, 2, 3];
    rng.shuffle(&mut perm);

    let mut adj = [0.0f64; 16];
    let scale = rng.uniform(0.85, 1.15);

    let mut set_edge = |u: usize, v: usize, w: f64| {
        let pu = perm[u];
        let pv = perm[v];
        adj[pu * 4 + pv] = w;
        adj[pv * 4 + pu] = w;
    };

    match class_id {
        // 0: star_hub (K_{1,3}): hub perm[0] connected to 3 leaves, degree profile (3,1,1,1)
        0 => {
            for leaf in 1..4 {
                set_edge(0, leaf, scale * rng.uniform(0.82, 1.08));
            }
        }
        // 1: cycle_ring (C_4): 4-cycle perm[0]-perm[1]-perm[2]-perm[3]-perm[0], degree (2,2,2,2)
        1 => {
            for &(u, v) in &[(0, 1), (1, 2), (2, 3), (3, 0)] {
                set_edge(u, v, scale * rng.uniform(0.80, 1.06));
            }
        }
        // 2: bipartite_split (2K_2 polarized split): 2 disjoint clusters {0,1} and {2,3}
        //    with positive intra-pair edges and weak repulsive cross-cluster weights
        2 => {
            set_edge(0, 1, scale * rng.uniform(0.85, 1.10));
            set_edge(2, 3, scale * rng.uniform(0.85, 1.10));
            for &(u, v) in &[(0, 2), (0, 3), (1, 2), (1, 3)] {
                set_edge(u, v, -scale * rng.uniform(0.18, 0.36));
            }
        }
        // 3: dense_clique (K_4): all 6 unordered edges present, degree profile (3,3,3,3)
        _ => {
            for u in 0..4 {
                for v in (u + 1)..4 {
                    set_edge(u, v, scale * rng.uniform(0.78, 1.05));
                }
            }
        }
    }

    // Add symmetric off-diagonal Gaussian edge noise and small diagonal jitter.
    for u in 0..4 {
        adj[u * 4 + u] = rng.normal() * 0.03;
        for v in (u + 1)..4 {
            let eps = rng.normal() * 0.08;
            adj[u * 4 + v] += eps;
            adj[v * 4 + u] += eps;
        }
    }

    Sample {
        features: adj.to_vec(),
        label: class_id.min(3),
    }
}

// ============================================================================
// Domain 2: ChaoticDynamicalSystem (16D -> 4C)
// ============================================================================

/// Generates a zero-leakage 16-step nonlinear dynamical trajectory classification problem
/// (`16D -> 4 classes`: `logistic_periodic`, `logistic_chaotic`, `henon_attractor`, `damped_oscillator`).
///
/// Uses independent split RNGs, randomized initial conditions & observation noise, and
/// train-only z-score normalization so `inner_val` and `unseen_holdout` can never leak.
pub fn generate_chaotic_dynamics_problem(seed: u64) -> ProceduralProblem {
    let input_dim = 16usize;
    let num_classes = 4usize;
    let n_train = 240usize;
    let n_val = 80usize;
    let n_unseen = 160usize;

    let mut rng_train = Rng::new(seed ^ CHAOS_TRAIN_SALT);
    let mut rng_val = Rng::new(seed ^ CHAOS_VAL_SALT);
    let mut rng_unseen = Rng::new(seed ^ CHAOS_UNSEEN_SALT);

    let mut train = sample_chaos_split(n_train, &mut rng_train);
    let mut inner_val = sample_chaos_split(n_val, &mut rng_val);
    let mut unseen_holdout = sample_chaos_split(n_unseen, &mut rng_unseen);

    let (norm_mean, norm_std) = fit_train_zscore(&train, input_dim);
    apply_zscore(&mut train, &norm_mean, &norm_std);
    apply_zscore(&mut inner_val, &norm_mean, &norm_std);
    apply_zscore(&mut unseen_holdout, &norm_mean, &norm_std);

    let profile = DatasetProfile::from_train_and_stds(&train, &norm_std, input_dim, num_classes);
    let class_names = vec![
        "logistic_periodic".to_string(),
        "logistic_chaotic".to_string(),
        "henon_attractor".to_string(),
        "damped_oscillator".to_string(),
    ];

    let spec = ProceduralTaskSpec {
        id: format!("chaotic_dynamics_{seed:x}"),
        family: ProceduralConceptFamily::ShiftedTemporalSignal,
        input_dim,
        num_classes,
        seed,
        n_train,
        n_val,
        n_unseen,
    };

    let train_val_dataset = Dataset {
        name: format!("Unfamiliar[ChaoticDynamicalSystem] (seed={seed:x}, 16D->4C)"),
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

fn sample_chaos_split(total: usize, rng: &mut Rng) -> Vec<Sample> {
    let mut out = Vec::with_capacity(total);
    let per_class = total / 4;
    let rem = total % 4;
    for cls in 0..4usize {
        let count = per_class + usize::from(cls < rem);
        for _ in 0..count {
            out.push(sample_single_trajectory(cls, rng));
        }
    }
    rng.shuffle(&mut out);
    out
}

fn sample_single_trajectory(class_id: usize, rng: &mut Rng) -> Sample {
    let mut traj = vec![0.0f64; 16];
    match class_id {
        // 0: logistic_periodic: x_{t+1} = r x_t (1 - x_t), r in [3.10, 3.40] (period-2 cycle)
        0 => {
            let r = rng.uniform(3.10, 3.40);
            let mut x = rng.uniform(0.15, 0.85);
            for _ in 0..40 {
                x = (r * x * (1.0 - x)).clamp(1e-6, 1.0 - 1e-6);
            }
            for slot in &mut traj {
                x = (r * x * (1.0 - x)).clamp(1e-6, 1.0 - 1e-6);
                *slot = (2.0 * x - 1.0) + rng.normal() * 0.04;
            }
        }
        // 1: logistic_chaotic: x_{t+1} = r x_t (1 - x_t), r in [3.82, 3.99] (positive Lyapunov)
        1 => {
            let r = rng.uniform(3.82, 3.99);
            let mut x = rng.uniform(0.15, 0.85);
            for _ in 0..40 {
                x = (r * x * (1.0 - x)).clamp(1e-6, 1.0 - 1e-6);
            }
            for slot in &mut traj {
                x = (r * x * (1.0 - x)).clamp(1e-6, 1.0 - 1e-6);
                *slot = (2.0 * x - 1.0) + rng.normal() * 0.04;
            }
        }
        // 2: henon_attractor: x_{t+1} = 1 - a x_t^2 + y_t, y_{t+1} = b x_t (a=1.4, b=0.3)
        2 => {
            let a = 1.4;
            let b = 0.3;
            let mut x = rng.uniform(-0.20, 0.20);
            let mut y = rng.uniform(-0.20, 0.20);
            for _ in 0..40 {
                let nx = 1.0 - a * x * x + y;
                let ny = b * x;
                if !nx.is_finite() || nx.abs() > 4.0 {
                    x = 0.05;
                    y = 0.05;
                } else {
                    x = nx;
                    y = ny;
                }
            }
            for slot in &mut traj {
                let nx = 1.0 - a * x * x + y;
                let ny = b * x;
                if !nx.is_finite() || nx.abs() > 4.0 {
                    x = 0.05;
                    y = 0.05;
                } else {
                    x = nx;
                    y = ny;
                }
                *slot = (0.75 * x).clamp(-2.0, 2.0) + rng.normal() * 0.04;
            }
        }
        // 3: damped_oscillator: x_t = A * exp(-gamma * t) * cos(omega * t + phi)
        _ => {
            let amp = rng.uniform(0.75, 1.15);
            let gamma = rng.uniform(0.06, 0.14);
            let omega = rng.uniform(0.55, 1.35);
            let phi = rng.uniform(0.0, 2.0 * PI);
            for (t, slot) in traj.iter_mut().enumerate() {
                let tf = t as f64;
                *slot = amp * (-gamma * tf).exp() * (omega * tf + phi).cos() + rng.normal() * 0.04;
            }
        }
    }

    Sample {
        features: traj,
        label: class_id.min(3),
    }
}

// ============================================================================
// Cross-Domain Continual Learning Benchmark (`16D -> 4C` across 4 domains)
// ============================================================================

/// Multi-class balanced experience replay buffer supporting arbitrary `num_classes >= 2`.
#[derive(Clone, Debug)]
pub struct MultiClassReplayBuffer {
    pub capacity: usize,
    pub num_classes: usize,
    per_exp: Vec<(usize, Vec<Sample>)>,
}

impl MultiClassReplayBuffer {
    pub fn new(capacity: usize, num_classes: usize) -> Self {
        Self {
            capacity: capacity.max(16),
            num_classes: num_classes.max(2),
            per_exp: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.per_exp.iter().all(|(_, v)| v.is_empty())
    }

    pub fn add_experience(&mut self, exp_id: usize, samples: &[Sample], rng: &mut Rng) {
        if samples.is_empty() {
            return;
        }
        let n_exps = self.per_exp.len() + 1;
        let quota = (self.capacity / n_exps).max(self.num_classes * 2);

        for (_, bucket) in &mut self.per_exp {
            if bucket.len() > quota {
                bucket.truncate(quota);
            }
        }

        let mut by_class: Vec<Vec<Sample>> = vec![Vec::new(); self.num_classes];
        for s in samples {
            if s.label < self.num_classes {
                by_class[s.label].push(s.clone());
            }
        }
        for cls_vec in &mut by_class {
            rng.shuffle(cls_vec);
        }

        let per_cls = quota / self.num_classes;
        let rem = quota % self.num_classes;
        let mut chosen = Vec::with_capacity(quota);
        for (c, cls_vec) in by_class.into_iter().enumerate() {
            let take_n = per_cls + usize::from(c < rem);
            chosen.extend(cls_vec.into_iter().take(take_n));
        }
        rng.shuffle(&mut chosen);
        self.per_exp.push((exp_id, chosen));
    }

    pub fn sample_batch(&self, batch_size: usize, rng: &mut Rng) -> Vec<Sample> {
        if self.is_empty() || batch_size == 0 {
            return Vec::new();
        }
        let mut all: Vec<Sample> = Vec::new();
        for (_, bucket) in &self.per_exp {
            all.extend(bucket.iter().cloned());
        }
        rng.shuffle(&mut all);
        all.truncate(batch_size.min(all.len()));
        all
    }
}

/// Complete report from the 4-domain sequential continual learning benchmark (`16D -> 4C`).
#[derive(Clone, Debug)]
pub struct GeneralContinualReport {
    pub experience_names: Vec<String>,
    pub ewc_lambda: f64,
    pub naive_retention_matrix: Vec<Vec<f64>>,
    pub ewc_replay_retention_matrix: Vec<Vec<f64>>,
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
}

impl GeneralContinualReport {
    pub fn to_json(&self) -> String {
        let names: Vec<String> = self
            .experience_names
            .iter()
            .map(|n| format!("\"{}\"", json_escape(n)))
            .collect();
        let fmt_mat = |m: &[Vec<f64>]| -> String {
            let rows: Vec<String> = m
                .iter()
                .map(|r| {
                    let vals: Vec<String> = r.iter().map(|&v| format!("{v:.6}")).collect();
                    format!("[{}]", vals.join(", "))
                })
                .collect();
            format!("[{}]", rows.join(", "))
        };
        let traces: Vec<String> = self
            .anchor_fisher_traces
            .iter()
            .map(|&v| format!("{v:.6}"))
            .collect();

        format!(
            "{{\n  \"experience_names\": [{}],\n  \"ewc_lambda\": {:.6},\n  \"naive_avg_acc\": {:.6},\n  \"ewc_replay_avg_acc\": {:.6},\n  \"avg_acc_gain\": {:.6},\n  \"naive_forgetting\": {:.6},\n  \"ewc_replay_forgetting\": {:.6},\n  \"forgetting_reduction\": {:.6},\n  \"naive_bwt\": {:.6},\n  \"ewc_replay_bwt\": {:.6},\n  \"bwt_gain\": {:.6},\n  \"anchor_fisher_traces\": [{}],\n  \"naive_retention_matrix\": {},\n  \"ewc_replay_retention_matrix\": {}\n}}",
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
            traces.join(", "),
            fmt_mat(&self.naive_retention_matrix),
            fmt_mat(&self.ewc_replay_retention_matrix),
        )
    }
}

/// Runs the 4-domain sequential continual learning benchmark (`GraphNeighborhoodTopology ->
/// ChaoticDynamicalSystem -> ShiftedTemporalSignal -> NonlinearRadialManifold`, all `16D -> 4C`)
/// on a unified `16 -> 20(silu) -> 16(gelu) -> 4` `NeuralModel`.
///
/// Compares **Naive Continual** against **Universal Empirical-Fisher EWC + Multi-Class Balanced
/// Reservoir Replay**, evaluating the full `4x4` retention matrix strictly read-only on `unseen_holdout`.
pub fn run_general_continual_benchmark(seed: u64, ewc_lambda: f64) -> GeneralContinualReport {
    let lambda = if ewc_lambda.is_finite() && ewc_lambda >= 0.0 {
        ewc_lambda
    } else {
        0.5
    };

    // Build 4 genuinely distinct 16D -> 4C unfamiliar domains.
    let exp0 = generate_graph_topology_problem(seed ^ 0x1001_6A9F);
    let exp1 = generate_chaotic_dynamics_problem(seed ^ 0x2002_C4A0);
    let exp2 = generate_procedural_problem(ProceduralTaskSpec {
        id: format!("cl_temporal_{seed:x}"),
        family: ProceduralConceptFamily::ShiftedTemporalSignal,
        input_dim: 16,
        num_classes: 4,
        seed: seed ^ 0x3003_7E39,
        n_train: 240,
        n_val: 80,
        n_unseen: 160,
    });
    let exp3 = generate_procedural_problem(ProceduralTaskSpec {
        id: format!("cl_radial_{seed:x}"),
        family: ProceduralConceptFamily::NonlinearRadialManifold,
        input_dim: 16,
        num_classes: 4,
        seed: seed ^ 0x4004_9AD1,
        n_train: 240,
        n_val: 80,
        n_unseen: 160,
    });

    let stream = [exp0, exp1, exp2, exp3];
    let experience_names = vec![
        "Exp0: GraphNeighborhoodTopology (16D->4C)".to_string(),
        "Exp1: ChaoticDynamicalSystem (16D->4C)".to_string(),
        "Exp2: ShiftedTemporalSignal (16D->4C)".to_string(),
        "Exp3: NonlinearRadialManifold (16D->4C)".to_string(),
    ];

    let mut init_rng = Rng::new(seed ^ 0xC100_1620);
    let base_model = build_unified_cl_model(&mut init_rng);
    let steps_per_exp = 75usize;

    // 1. Naive Continual Learning baseline (no EWC, no replay).
    let mut naive_model = base_model.clone();
    let mut naive_matrix = vec![vec![0.0; 4]; 4];
    for (t, exp) in stream.iter().enumerate() {
        naive_model.train_adam(&exp.train_val_dataset.train, steps_per_exp, None);
        for (j, eval_exp) in stream.iter().enumerate() {
            naive_matrix[t][j] = evaluate_model_unseen(&naive_model, &eval_exp.unseen_holdout)
                .map(|(acc, _)| acc)
                .unwrap_or(0.0);
        }
    }

    // 2. Universal Empirical-Fisher EWC + Multi-Class Balanced Reservoir Replay.
    let mut cl_model = base_model;
    let mut cl_rng = Rng::new(seed ^ 0xE7C0_9E91);
    let mut replay = MultiClassReplayBuffer::new(480, 4);
    let mut anchors: Vec<EwcAnchor> = Vec::with_capacity(4);
    let mut cl_matrix = vec![vec![0.0; 4]; 4];

    for (t, exp) in stream.iter().enumerate() {
        let cur_train = &exp.train_val_dataset.train;
        let anchor_refs: Vec<(&[f64], &[f64])> = anchors
            .iter()
            .map(|a| (a.theta_star.as_slice(), a.fisher_diag.as_slice()))
            .collect();

        for _ in 0..steps_per_exp {
            let mut batch: Vec<Sample> = Vec::with_capacity(cur_train.len() + 360);
            batch.extend_from_slice(cur_train);
            if !replay.is_empty() {
                batch.extend(replay.sample_batch(360, &mut cl_rng));
            }
            cl_model.train_adam_ewc_step(&batch, &anchor_refs, lambda);
        }

        for (j, eval_exp) in stream.iter().enumerate() {
            cl_matrix[t][j] = evaluate_model_unseen(&cl_model, &eval_exp.unseen_holdout)
                .map(|(acc, _)| acc)
                .unwrap_or(0.0);
        }

        // Snapshot exact Empirical Fisher EWC anchor & add balanced multi-class exemplars.
        let anchor = EwcAnchor::compute(t, &cl_model, cur_train);
        anchors.push(anchor);
        replay.add_experience(t, cur_train, &mut cl_rng);
    }

    let (naive_avg_acc, naive_bwt, naive_forgetting) = compute_retention_stats(&naive_matrix);
    let (ewc_replay_avg_acc, ewc_replay_bwt, ewc_replay_forgetting) =
        compute_retention_stats(&cl_matrix);
    let anchor_fisher_traces = anchors.iter().map(|a| a.fisher_trace).collect();

    GeneralContinualReport {
        experience_names,
        ewc_lambda: lambda,
        naive_retention_matrix: naive_matrix,
        ewc_replay_retention_matrix: cl_matrix,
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
    }
}

fn build_unified_cl_model(rng: &mut Rng) -> NeuralModel {
    let l0 = Layer::new(16, 20, Activation::Silu, false, rng);
    let l1 = Layer::new(20, 16, Activation::Gelu, false, rng);
    let head = Layer::new(16, 4, Activation::Linear, false, rng);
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
            l2: 3e-4,
            grad_clip: 5.0,
            ..HyperParams::default()
        },
        adam_step: 0,
        lineage: vec!["unified_cl(16->20(silu)->16(gelu)->4)".to_string()],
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

// ============================================================================
// Strict Compute-Matched + System-Level Blind Unseen Generalization Suite
// ============================================================================

/// Exact paired Student-t test summary across `n` blind unseen tasks.
#[derive(Clone, Debug)]
pub struct PairedStats {
    pub n: usize,
    pub mean_delta: f64,
    pub sample_std: f64,
    pub t_stat: f64,
    pub p_value_two_tailed: f64,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
}

impl PairedStats {
    pub fn from_deltas(deltas: &[f64]) -> Self {
        let finite: Vec<f64> = deltas.iter().copied().filter(|d| d.is_finite()).collect();
        let n = finite.len();
        if n == 0 {
            return Self {
                n: 0,
                mean_delta: 0.0,
                sample_std: 0.0,
                t_stat: 0.0,
                p_value_two_tailed: 1.0,
                wins: 0,
                ties: 0,
                losses: 0,
            };
        }
        let mut wins = 0usize;
        let mut ties = 0usize;
        let mut losses = 0usize;
        for &d in &finite {
            if d > 1e-6 {
                wins += 1;
            } else if d < -1e-6 {
                losses += 1;
            } else {
                ties += 1;
            }
        }
        let raw_mean = finite.iter().sum::<f64>() / (n as f64);
        let mean_delta = if raw_mean.is_finite() { raw_mean } else { 0.0 };
        if n < 2 {
            return Self {
                n,
                mean_delta,
                sample_std: 0.0,
                t_stat: 0.0,
                p_value_two_tailed: 1.0,
                wins,
                ties,
                losses,
            };
        }
        let var = finite
            .iter()
            .map(|&d| {
                let diff = d - mean_delta;
                diff * diff
            })
            .sum::<f64>()
            / ((n - 1) as f64);
        let sample_std = if var.is_finite() {
            var.max(0.0).sqrt()
        } else {
            0.0
        };
        let se = sample_std / (n as f64).sqrt();
        let (t_stat, p_val) = if !se.is_finite() || se <= 1e-15 {
            if mean_delta.abs() <= 1e-15 {
                (0.0, 1.0)
            } else {
                (mean_delta.signum() * 1e6, 0.0)
            }
        } else {
            let t = mean_delta / se;
            let p = student_t_two_tailed_p(t, (n - 1) as f64);
            (
                if t.is_finite() { t } else { 0.0 },
                if p.is_finite() { p } else { 1.0 },
            )
        };
        Self {
            n,
            mean_delta,
            sample_std,
            t_stat,
            p_value_two_tailed: p_val.clamp(0.0, 1.0),
            wins,
            ties,
            losses,
        }
    }

    pub fn to_json(&self) -> String {
        let san = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
        format!(
            "{{\"n\":{},\"mean_delta\":{:.6},\"sample_std\":{:.6},\"t_stat\":{:.6},\"p_value_two_tailed\":{:.8},\"wins\":{},\"ties\":{},\"losses\":{}}}",
            self.n,
            san(self.mean_delta, 0.0),
            san(self.sample_std, 0.0).max(0.0),
            san(self.t_stat, 0.0),
            san(self.p_value_two_tailed, 1.0).clamp(0.0, 1.0),
            self.wins,
            self.ties,
            self.losses,
        )
    }
}

/// Executes [`train_model_with_algorithm`] and returns `(loss, actual_steps_executed)` so any
/// early exit on non-finite loss/gradients or empty inputs is billed with 100% accuracy.
pub(crate) fn train_model_with_algorithm_counted(
    model: &mut NeuralModel,
    samples: &[Sample],
    steps: usize,
    algo: &LearningAlgorithmProgram,
    ewc: Option<&[(&[f64], &[f64], f64)]>,
    seed: u64,
) -> (f64, usize) {
    let init_valid = !samples.is_empty()
        && steps > 0
        && model.param_count() > 0
        && model.flatten_params().iter().all(|v| v.is_finite());
    let before = model.adam_step;
    let loss = train_model_with_algorithm(model, samples, steps, algo, ewc, seed);
    let completed = model.adam_step.saturating_sub(before) as usize;
    let executed = if !init_valid {
        0
    } else if completed >= steps {
        completed
    } else {
        // Early break occurred after executing the backprop pass of step `completed`.
        completed.saturating_add(1).min(steps)
    };
    (loss, executed)
}

/// Executes [`train_model_with_expr_rule`] and returns `(loss, actual_steps_executed)` so any
/// early exit on non-finite loss/gradients or invalid programs is billed with 100% accuracy.
pub(crate) fn train_model_with_expr_rule_counted(
    model: &mut NeuralModel,
    samples: &[Sample],
    steps: usize,
    rule: &EvolvedUpdateRule,
    ewc: Option<&[(&[f64], &[f64], f64)]>,
    seed: u64,
) -> (f64, usize) {
    let init_valid = !samples.is_empty()
        && steps > 0
        && model.param_count() > 0
        && rule.program.validate().is_ok();
    let before = model.adam_step;
    let loss = train_model_with_expr_rule(model, samples, steps, rule, ewc, seed);
    let completed = model.adam_step.saturating_sub(before) as usize;
    let executed = if !init_valid {
        0
    } else if completed >= steps {
        completed
    } else {
        completed.saturating_add(1).min(steps)
    };
    (loss, executed)
}

fn softmax_local(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let mut exps: Vec<f64> = logits
        .iter()
        .map(|&l| (l - max_l).clamp(-60.0, 0.0).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-12);
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

fn evolved_act_net_loss_and_grads(
    net: &EvolvedActivationNet,
    samples: &[Sample],
    label_smoothing: f64,
) -> (f64, Vec<f64>, Vec<bool>) {
    let total = net.param_count();
    let mut is_weight = Vec::with_capacity(total);
    is_weight.extend(std::iter::repeat_n(true, net.w1.len()));
    is_weight.extend(std::iter::repeat_n(false, net.b1.len()));
    is_weight.extend(std::iter::repeat_n(true, net.w2.len()));
    is_weight.extend(std::iter::repeat_n(false, net.b2.len()));
    is_weight.extend(std::iter::repeat_n(true, net.w3.len()));
    is_weight.extend(std::iter::repeat_n(false, net.b3.len()));

    if samples.is_empty() {
        return (0.0, vec![0.0; total], is_weight);
    }

    let mut dw1 = vec![0.0; net.w1.len()];
    let mut db1 = vec![0.0; net.b1.len()];
    let mut dw2 = vec![0.0; net.w2.len()];
    let mut db2 = vec![0.0; net.b2.len()];
    let mut dw3 = vec![0.0; net.w3.len()];
    let mut db3 = vec![0.0; net.b3.len()];

    let eps = if label_smoothing.is_finite() {
        label_smoothing.clamp(0.0, 0.20)
    } else {
        0.0
    };
    let k_f = net.num_classes as f64;
    let smooth_other = eps / k_f;
    let smooth_true = (1.0 - eps) + smooth_other;

    let mut a1 = vec![0.0; net.h1];
    let mut d1_act = vec![0.0; net.h1];
    let mut a2 = vec![0.0; net.h2];
    let mut d2_act = vec![0.0; net.h2];
    let mut logits = vec![0.0; net.num_classes];
    let mut d_a2 = vec![0.0; net.h2];
    let mut d_a1 = vec![0.0; net.h1];

    let mut loss_sum = 0.0;
    let inv_n = 1.0 / (samples.len() as f64);

    for s in samples {
        for i in 0..net.h1 {
            let row = i * net.input_dim;
            let mut z = net.b1[i];
            for j in 0..net.input_dim.min(s.features.len()) {
                z += net.w1[row + j] * s.features[j];
            }
            let (y, dy) = net.activation.eval_with_deriv(z);
            a1[i] = y;
            d1_act[i] = dy;
        }
        for i in 0..net.h2 {
            let row = i * net.h1;
            let mut z = net.b2[i];
            for j in 0..net.h1 {
                z += net.w2[row + j] * a1[j];
            }
            let (y, dy) = net.activation.eval_with_deriv(z);
            a2[i] = y;
            d2_act[i] = dy;
        }
        for c in 0..net.num_classes {
            let row = c * net.h2;
            let mut z = net.b3[c];
            for j in 0..net.h2 {
                z += net.w3[row + j] * a2[j];
            }
            logits[c] = if z.is_finite() { z.clamp(-80.0, 80.0) } else { 0.0 };
        }

        let probs = softmax_local(&logits);
        for (c, &p) in probs.iter().enumerate() {
            let target = if c == s.label {
                smooth_true
            } else {
                smooth_other
            };
            loss_sum += -target * p.max(1e-12).ln();
        }

        for v in &mut d_a2 {
            *v = 0.0;
        }
        for c in 0..net.num_classes {
            let target = if c == s.label {
                smooth_true
            } else {
                smooth_other
            };
            let d_logit = (probs[c] - target) * inv_n;
            db3[c] += d_logit;
            let row = c * net.h2;
            for j in 0..net.h2 {
                dw3[row + j] += d_logit * a2[j];
                d_a2[j] += d_logit * net.w3[row + j];
            }
        }

        for v in &mut d_a1 {
            *v = 0.0;
        }
        for i in 0..net.h2 {
            let d_z2 = d_a2[i] * d2_act[i];
            db2[i] += d_z2;
            let row = i * net.h1;
            for j in 0..net.h1 {
                dw2[row + j] += d_z2 * a1[j];
                d_a1[j] += d_z2 * net.w2[row + j];
            }
        }

        for i in 0..net.h1 {
            let d_z1 = d_a1[i] * d1_act[i];
            db1[i] += d_z1;
            let row = i * net.input_dim;
            for j in 0..net.input_dim.min(s.features.len()) {
                dw1[row + j] += d_z1 * s.features[j];
            }
        }
    }

    let mut grads = Vec::with_capacity(total);
    grads.extend_from_slice(&dw1);
    grads.extend_from_slice(&db1);
    grads.extend_from_slice(&dw2);
    grads.extend_from_slice(&db2);
    grads.extend_from_slice(&dw3);
    grads.extend_from_slice(&db3);
    (loss_sum * inv_n, grads, is_weight)
}

/// Trains [`EvolvedActivationNet`] with an [`EvolvedUpdateRule`] identically to
/// [`EvolvedActivationNet::train_with_expr_rule`], returning `(loss, actual_steps_executed)` so
/// any early exit on divergence is billed accurately.
pub(crate) fn train_evolved_act_net_counted(
    net: &mut EvolvedActivationNet,
    samples: &[Sample],
    steps: usize,
    rule: &EvolvedUpdateRule,
) -> (f64, usize) {
    if samples.is_empty() || steps == 0 {
        return (net.evaluate(samples).1, 0);
    }
    let mut clean_rule = rule.clone();
    clean_rule.clamp_bounds();
    if clean_rule.program.validate().is_err() {
        return (net.evaluate(samples).1, 0);
    }

    let mut theta = net.flatten_params();
    let n_params = theta.len();
    let init_loss = net.evaluate(samples).1;
    let mut best_theta = theta.clone();
    let mut best_loss = if init_loss.is_finite() {
        init_loss
    } else {
        f64::INFINITY
    };

    let mut m = vec![0.0; n_params];
    let mut v = vec![0.0; n_params];
    let b1 = clean_rule.beta1;
    let b2 = clean_rule.beta2;
    let mut steps_executed = 0usize;

    for step_idx in 0..steps {
        let step_frac = (step_idx as f64) / (steps.max(1) as f64);
        let cos_mult = 0.30 + 0.70 * 0.5 * (1.0 + (PI * step_frac).cos());
        let eff_lr = (clean_rule.lr * cos_mult).max(1e-5);

        let (loss, mut grads, is_weight) =
            evolved_act_net_loss_and_grads(net, samples, clean_rule.label_smoothing);
        steps_executed = steps_executed.saturating_add(1);
        if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
            let _ = net.load_flat_params(&best_theta);
            return (
                if best_loss.is_finite() { best_loss } else { init_loss },
                steps_executed,
            );
        }
        if loss < best_loss {
            best_loss = loss;
            best_theta.copy_from_slice(&theta);
        }

        let grad_norm_raw = grads.iter().map(|g| g * g).sum::<f64>().sqrt();
        if grad_norm_raw.is_finite() && grad_norm_raw > 5.0 {
            let scale = 5.0 / grad_norm_raw;
            for g in &mut grads {
                *g *= scale;
            }
        }
        let grad_norm = grad_norm_raw.min(5.0);
        let param_norm = theta.iter().map(|w| w * w).sum::<f64>().sqrt().min(100.0);

        let t = (step_idx + 1) as f64;
        let bc1 = (1.0 - b1.powf(t)).max(1e-8);
        let bc2 = (1.0 - b2.powf(t)).max(1e-8);
        let keep = (1.0 - eff_lr * clean_rule.weight_decay).clamp(0.5, 1.0);

        let mut ok = true;
        for i in 0..n_params {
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
            let next_w = base_w - delta_w;
            if !next_w.is_finite() || next_w.abs() > 1.0e4 {
                ok = false;
                break;
            }
            theta[i] = next_w;
        }
        if !ok || net.load_flat_params(&theta).is_err() {
            let _ = net.load_flat_params(&best_theta);
            return (
                if best_loss.is_finite() { best_loss } else { init_loss },
                steps_executed,
            );
        }
    }

    let final_loss = net.evaluate(samples).1;
    let out_loss = if final_loss.is_finite() && final_loss <= best_loss {
        final_loss
    } else {
        let _ = net.load_flat_params(&best_theta);
        if best_loss.is_finite() {
            best_loss
        } else {
            init_loss
        }
    };
    (out_loss, steps_executed)
}

/// Per-task result for the 3-way blind unseen generalization benchmark.
#[derive(Clone, Debug)]
pub struct ComputeMatchedTaskResult {
    pub task_id: String,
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

impl ComputeMatchedTaskResult {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"task_id\":\"{}\",\"input_dim\":{},\"num_classes\":{},\"single_shot_steps\":{},\"compute_matched_steps\":{},\"evolved_steps\":{},\"single_shot_unseen_acc\":{:.6},\"single_shot_unseen_loss\":{:.6},\"compute_matched_unseen_acc\":{:.6},\"compute_matched_unseen_loss\":{:.6},\"evolved_unseen_acc\":{:.6},\"evolved_unseen_loss\":{:.6},\"evolved_selected_source\":\"{}\",\"delta_vs_single_shot\":{:.6},\"delta_vs_compute_matched\":{:.6}}}",
            json_escape(&self.task_id),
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

/// Complete report across all 8 blind unseen unfamiliar problems.
#[derive(Clone, Debug)]
pub struct ComputeMatchedBlindReport {
    pub tasks: Vec<ComputeMatchedTaskResult>,
    pub single_shot_mean_acc: f64,
    pub compute_matched_mean_acc: f64,
    pub evolved_mean_acc: f64,
    pub single_shot_total_steps: usize,
    pub compute_matched_total_steps: usize,
    pub evolved_total_steps: usize,
    pub stats_vs_single_shot: PairedStats,
    pub stats_vs_compute_matched: PairedStats,
    pub wall_ms: f64,
}

impl ComputeMatchedBlindReport {
    pub fn to_json(&self) -> String {
        let items: Vec<String> = self.tasks.iter().map(|t| t.to_json()).collect();
        format!(
            "{{\n  \"task_count\": {},\n  \"single_shot_mean_acc\": {:.6},\n  \"compute_matched_mean_acc\": {:.6},\n  \"evolved_mean_acc\": {:.6},\n  \"single_shot_total_steps\": {},\n  \"compute_matched_total_steps\": {},\n  \"evolved_total_steps\": {},\n  \"stats_vs_single_shot\": {},\n  \"stats_vs_compute_matched\": {},\n  \"wall_ms\": {:.3},\n  \"tasks\": [\n    {}\n  ]\n}}",
            self.tasks.len(),
            self.single_shot_mean_acc,
            self.compute_matched_mean_acc,
            self.evolved_mean_acc,
            self.single_shot_total_steps,
            self.compute_matched_total_steps,
            self.evolved_total_steps,
            self.stats_vs_single_shot.to_json(),
            self.stats_vs_compute_matched.to_json(),
            self.wall_ms,
            items.join(",\n    "),
        )
    }
}

enum SelectedEvolvedCandidate {
    Neural(NeuralModel),
    EvolvedAct(EvolvedActivationNet),
}

impl SelectedEvolvedCandidate {
    fn evaluate_read_only(&self, unseen: &[Sample]) -> Result<(f64, f64), String> {
        match self {
            Self::Neural(m) => evaluate_model_unseen(m, unseen),
            Self::EvolvedAct(net) => {
                if unseen.is_empty() {
                    return Err("empty unseen slice".to_string());
                }
                let (acc, loss) = net.evaluate(unseen);
                if !acc.is_finite() || !loss.is_finite() {
                    return Err("non-finite EvolvedActivationNet unseen evaluation".to_string());
                }
                Ok((acc, loss))
            }
        }
    }
}

/// Evaluates 8 completely unseen unfamiliar problems (6 procedural blind tasks + 1 unseen
/// `GraphNeighborhoodTopology` + 1 unseen `ChaoticDynamicalSystem`) across three contenders:
/// 1. `SingleShotStatic`: static `MLP (Tanh)` trained 48 steps with `baseline_adam`.
/// 2. `ComputeMatchedBaseline`: Best-of-5 multi-start `MLP` (`Tanh/SiLU/GELU`) trained with
///    `baseline_adam` at the **EXACT SAME total gradient-step budget** as `EvolvedV3System`.
/// 3. `EvolvedV3System`: zero-hardcoding `DatasetProfile` family + top proven `AlgorithmLibrary`
///    + top invented `EvolvedUpdateRule` + top invented `EvolvedActivationNet` + top proven
///    `OperatorLibrary` elites (`inner_val` selection strictly, 100% read-only `unseen_holdout`).
pub fn run_compute_matched_blind_suite(
    master_seed: u64,
    algo_lib: &AlgorithmLibrary,
    op_lib: &OperatorLibrary,
    expr_archive: &ExprEngineArchive,
) -> Result<ComputeMatchedBlindReport, String> {
    let t0 = Instant::now();
    let mut suite = generate_blind_transfer_suite(master_seed, 6);
    suite.push(generate_graph_topology_problem(
        master_seed ^ 0x9A9F_B11D_0001,
    ));
    suite.push(generate_chaotic_dynamics_problem(
        master_seed ^ 0xC4A0_B11D_0002,
    ));

    let baseline_adam = LearningAlgorithmProgram::baseline_adam();
    let proven_algos = algo_lib.top_proven_algorithms(2);
    let primary_algo = proven_algos
        .first()
        .cloned()
        .unwrap_or_else(|| algo_lib.best_algorithm());
    let best_expr_rule = expr_archive.best_update_rule();
    let best_expr_act = expr_archive.best_activation();
    let top_ops = op_lib.select_proven_elites(2);

    let mut tasks = Vec::with_capacity(suite.len());
    let mut deltas_vs_single = Vec::with_capacity(suite.len());
    let mut deltas_vs_matched = Vec::with_capacity(suite.len());
    let mut single_acc_sum = 0.0;
    let mut matched_acc_sum = 0.0;
    let mut evo_acc_sum = 0.0;
    let mut single_total_steps = 0usize;
    let mut matched_total_steps = 0usize;
    let mut evo_total_steps = 0usize;

    for (idx, prob) in suite.iter().enumerate() {
        let task_seed = master_seed
            ^ 0xB11D_3000
            ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let train = &prob.train_val_dataset.train;
        let inner_val = &prob.train_val_dataset.val;
        let unseen = &prob.unseen_holdout;

        // --------------------------------------------------------------------
        // Contender 1: SingleShotStatic (MLP Tanh, 48 steps, baseline_adam)
        // --------------------------------------------------------------------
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

        // --------------------------------------------------------------------
        // Contender 3: EvolvedV3System (5 inner-val candidates, exact tracked steps)
        // --------------------------------------------------------------------
        let mut evo_rng = Rng::new(task_seed ^ 0xE703_0001);
        let suggested_family = prob.profile.suggest_initial_family();
        let mut evolved_steps = 0usize;

        // Candidate 1: DatasetProfile-suggested family + top AlgorithmLibrary program (48 steps)
        let mut cand1 = NeuralModel::new_seed_for_family(
            1,
            suggested_family,
            prob.spec.input_dim,
            14,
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
            48,
            &primary_algo,
            None,
            task_seed ^ 0xE703_0010,
        );
        evolved_steps = evolved_steps.saturating_add(steps1);
        let (mut best_val_acc, mut best_val_loss) =
            evaluate_model_unseen(&cand1, inner_val).unwrap_or((0.0, f64::INFINITY));
        let mut best_neural_seed = cand1.clone();
        let mut best_evo_cand = SelectedEvolvedCandidate::Neural(cand1);
        let mut best_source = format!("algo_lib:{}:{}", suggested_family.name(), primary_algo.name);

        // Candidate 2: DatasetProfile-suggested family + top ExprProgram EvolvedUpdateRule (48 steps)
        let mut cand2 = NeuralModel::new_seed_for_family(
            2,
            suggested_family,
            prob.spec.input_dim,
            14,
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
            48,
            &best_expr_rule,
            None,
            task_seed ^ 0xE703_0020,
        );
        evolved_steps = evolved_steps.saturating_add(steps2);
        if let Ok((acc, loss)) = evaluate_model_unseen(&cand2, inner_val) {
            if is_strict_val_better(acc, loss, best_val_acc, best_val_loss) {
                best_val_acc = acc;
                best_val_loss = loss;
                best_neural_seed = cand2.clone();
                best_evo_cand = SelectedEvolvedCandidate::Neural(cand2);
                best_source = format!("expr_rule:{}:{}", suggested_family.name(), best_expr_rule.name);
            }
        }

        // Candidate 3: Standalone EvolvedActivationNet with invented differentiable activation (48 steps)
        let mut cand3 = EvolvedActivationNet::new(
            prob.spec.input_dim,
            16,
            12,
            prob.spec.num_classes,
            best_expr_act.clone(),
            &mut evo_rng,
        );
        let (_, steps3) = train_evolved_act_net_counted(&mut cand3, train, 48, &best_expr_rule);
        evolved_steps = evolved_steps.saturating_add(steps3);
        let (act_val_acc, act_val_loss) = cand3.evaluate(inner_val);
        if act_val_acc.is_finite()
            && act_val_loss.is_finite()
            && is_strict_val_better(act_val_acc, act_val_loss, best_val_acc, best_val_loss)
        {
            best_val_acc = act_val_acc;
            best_val_loss = act_val_loss;
            best_evo_cand = SelectedEvolvedCandidate::EvolvedAct(cand3);
            best_source = format!("evolved_act_net:{}", best_expr_act.name);
        }

        // Candidates 4..=5: Top 2 proven elite operators from OperatorLibrary applied to best neural seed.
        let op_base = best_neural_seed;
        for op in &top_ops {
            let exec = execute_operator(op, &op_base, train, inner_val, algo_lib, 1.0, &mut evo_rng);
            evolved_steps = evolved_steps.saturating_add(exec.actual_train_steps);
            if let Ok((acc, loss)) = evaluate_model_unseen(&exec.candidate, inner_val) {
                if is_strict_val_better(acc, loss, best_val_acc, best_val_loss) {
                    best_val_acc = acc;
                    best_val_loss = loss;
                    best_evo_cand = SelectedEvolvedCandidate::Neural(exec.candidate);
                    best_source = format!("proven_op:{}", op.name);
                }
            }
        }

        let (evo_acc, evo_loss) = best_evo_cand.evaluate_read_only(unseen)?;

        // --------------------------------------------------------------------
        // Contender 2: ComputeMatchedBaseline (Best-of-5 MLP with EXACT SAME step budget!)
        // --------------------------------------------------------------------
        let mut m_rng = Rng::new(task_seed ^ 0xBA5E_5555);
        let acts = [
            Activation::Tanh,
            Activation::Silu,
            Activation::Gelu,
            Activation::Tanh,
            Activation::Silu,
        ];
        let mut matched_steps_used = 0usize;
        let mut best_matched_model: Option<NeuralModel> = None;
        let mut best_matched_val_acc = -1.0;
        let mut best_matched_val_loss = f64::INFINITY;

        for (r_idx, &act) in acts.iter().enumerate() {
            let remaining_slots = acts.len() - r_idx;
            let remaining_budget = evolved_steps.saturating_sub(matched_steps_used);
            if remaining_budget == 0 {
                break;
            }
            let r_steps = remaining_budget / remaining_slots
                + usize::from(remaining_budget % remaining_slots > 0);
            let mut m_cand = NeuralModel::new_seed_for_family(
                10 + r_idx,
                ModelFamily::Mlp,
                prob.spec.input_dim,
                14,
                prob.spec.num_classes,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                act,
                HyperParams::default(),
                &mut m_rng,
            );
            let (_, ran_steps) = train_model_with_algorithm_counted(
                &mut m_cand,
                train,
                r_steps,
                &baseline_adam,
                None,
                task_seed ^ (0xBA5E_0100 + r_idx as u64),
            );
            matched_steps_used = matched_steps_used.saturating_add(ran_steps);
            if let Ok((acc, loss)) = evaluate_model_unseen(&m_cand, inner_val) {
                if best_matched_model.is_none()
                    || is_strict_val_better(acc, loss, best_matched_val_acc, best_matched_val_loss)
                {
                    best_matched_val_acc = acc;
                    best_matched_val_loss = loss;
                    best_matched_model = Some(m_cand);
                }
            }
        }
        // Bounded top-up if any candidate exited early before consuming its share.
        let mut topup_attempt = 0usize;
        while matched_steps_used < evolved_steps && !train.is_empty() && topup_attempt < 4 {
            let need = evolved_steps - matched_steps_used;
            let mut safe_adam = baseline_adam.clone();
            safe_adam.lr = 0.01;
            let mut fb = NeuralModel::new_seed_for_family(
                20 + topup_attempt,
                ModelFamily::Mlp,
                prob.spec.input_dim,
                14,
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
                task_seed ^ (0xBA5E_0900 + topup_attempt as u64),
            );
            if ran == 0 {
                break;
            }
            matched_steps_used = matched_steps_used.saturating_add(ran);
            if let Ok((acc, loss)) = evaluate_model_unseen(&fb, inner_val) {
                if best_matched_model.is_none()
                    || is_strict_val_better(acc, loss, best_matched_val_acc, best_matched_val_loss)
                {
                    best_matched_val_acc = acc;
                    best_matched_val_loss = loss;
                    best_matched_model = Some(fb);
                }
            }
            topup_attempt += 1;
        }

        let matched_winner = best_matched_model
            .ok_or_else(|| format!("ComputeMatchedBaseline failed on task '{}'", prob.spec.id))?;
        let (matched_acc, matched_loss) = evaluate_model_unseen(&matched_winner, unseen)?;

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

        tasks.push(ComputeMatchedTaskResult {
            task_id: prob.spec.id.clone(),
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
            evolved_selected_source: best_source,
            delta_vs_single_shot: delta_single,
            delta_vs_compute_matched: delta_matched,
        });
    }

    let n_f = tasks.len().max(1) as f64;
    Ok(ComputeMatchedBlindReport {
        tasks,
        single_shot_mean_acc: single_acc_sum / n_f,
        compute_matched_mean_acc: matched_acc_sum / n_f,
        evolved_mean_acc: evo_acc_sum / n_f,
        single_shot_total_steps: single_total_steps,
        compute_matched_total_steps: matched_total_steps,
        evolved_total_steps: evo_total_steps,
        stats_vs_single_shot: PairedStats::from_deltas(&deltas_vs_single),
        stats_vs_compute_matched: PairedStats::from_deltas(&deltas_vs_matched),
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn is_strict_val_better(acc: f64, loss: f64, best_acc: f64, best_loss: f64) -> bool {
    if !acc.is_finite() || !loss.is_finite() {
        return false;
    }
    if acc > best_acc + 1e-6 {
        true
    } else if (acc - best_acc).abs() <= 1e-6 {
        loss < best_loss - 1e-6
    } else {
        false
    }
}

// ============================================================================
// Normalization & Exact Student-t Two-Tailed p-value (Pure Rust)
// ============================================================================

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

/// Exact two-tailed p-value for Student's t-distribution with `df > 0`:
/// `p = I_x(df / 2, 1 / 2)` where `x = df / (df + t^2)`.
pub fn student_t_two_tailed_p(t: f64, df: f64) -> f64 {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return 1.0;
    }
    if t.abs() <= 1e-15 {
        return 1.0;
    }
    let x = df / (df + t * t);
    reg_incomplete_beta(x, 0.5 * df, 0.5).clamp(0.0, 1.0)
}

/// Lanczos approximation of `ln(Gamma(z))` accurate to ~15 significant digits for `z > 0`.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Regularized incomplete beta function `I_x(a, b)` via modified Lentz continued fraction.
fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-13;
    const FPMIN: f64 = 1.0e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfamiliar_graph_and_chaos_domains_are_leak_free_and_learnable() {
        // 1. GraphNeighborhoodTopology (16D -> 4C)
        let graph_prob = generate_graph_topology_problem(101);
        assert_eq!(graph_prob.spec.input_dim, 16);
        assert_eq!(graph_prob.spec.num_classes, 4);
        assert_eq!(graph_prob.train_val_dataset.train.len(), 240);
        assert_eq!(graph_prob.train_val_dataset.val.len(), 80);
        assert_eq!(graph_prob.unseen_holdout.len(), 160);
        // Verify train-only z-score (train mean ~ 0, std ~ 1; unseen holdout independent).
        for j in 0..16 {
            let tr_mean = graph_prob
                .train_val_dataset
                .train
                .iter()
                .map(|s| s.features[j])
                .sum::<f64>()
                / 240.0;
            assert!(tr_mean.abs() < 1e-9, "train mean col {j} not zeroed: {tr_mean}");
        }

        let mut rng_g = Rng::new(101);
        let mut g_model = NeuralModel::new_seed(
            0,
            16,
            18,
            4,
            Activation::Silu,
            HyperParams::default(),
            &mut rng_g,
        );
        let algo = LearningAlgorithmProgram::baseline_adamw_cosine();
        train_model_with_algorithm(&mut g_model, &graph_prob.train_val_dataset.train, 90, &algo, None, 11);
        let (g_acc, g_loss) =
            evaluate_model_unseen(&g_model, &graph_prob.unseen_holdout).expect("graph eval");
        assert!(
            g_acc >= 0.75 && g_loss.is_finite(),
            "GraphNeighborhoodTopology should be >= 75% learnable on unseen holdout (got {:.1}%)",
            g_acc * 100.0
        );

        // 2. ChaoticDynamicalSystem (16D -> 4C)
        let chaos_prob = generate_chaotic_dynamics_problem(202);
        assert_eq!(chaos_prob.spec.input_dim, 16);
        assert_eq!(chaos_prob.spec.num_classes, 4);
        assert_eq!(chaos_prob.unseen_holdout.len(), 160);

        let mut rng_c = Rng::new(202);
        let mut c_model = NeuralModel::new_seed(
            1,
            16,
            18,
            4,
            Activation::Gelu,
            HyperParams::default(),
            &mut rng_c,
        );
        train_model_with_algorithm(&mut c_model, &chaos_prob.train_val_dataset.train, 90, &algo, None, 22);
        let (c_acc, c_loss) =
            evaluate_model_unseen(&c_model, &chaos_prob.unseen_holdout).expect("chaos eval");
        assert!(
            c_acc >= 0.75 && c_loss.is_finite(),
            "ChaoticDynamicalSystem should be >= 75% learnable on unseen holdout (got {:.1}%)",
            c_acc * 100.0
        );
        eprintln!(
            "[continual_general domains] GraphTopology unseen={:.2}% (loss={:.4}), ChaoticDynamics unseen={:.2}% (loss={:.4})",
            g_acc * 100.0, g_loss, c_acc * 100.0, c_loss
        );
    }

    #[test]
    fn general_continual_benchmark_reduces_catastrophic_forgetting_across_4_domains() {
        let report = run_general_continual_benchmark(42, 0.45);
        assert_eq!(report.experience_names.len(), 4);
        assert_eq!(report.naive_retention_matrix.len(), 4);
        assert_eq!(report.ewc_replay_retention_matrix.len(), 4);
        assert_eq!(report.anchor_fisher_traces.len(), 4);
        assert!(report.anchor_fisher_traces.iter().all(|&t| t.is_finite() && t > 0.0));
        eprintln!(
            "[general_continual 4-domain] Naive: avg_acc={:.2}% forg={:.2}% bwt={:+.2}% | EWC+Replay: avg_acc={:.2}% forg={:.2}% bwt={:+.2}% | forg_reduction={:+.2}% acc_gain={:+.2}% bwt_gain={:+.2}%",
            report.naive_avg_acc * 100.0,
            report.naive_forgetting * 100.0,
            report.naive_bwt * 100.0,
            report.ewc_replay_avg_acc * 100.0,
            report.ewc_replay_forgetting * 100.0,
            report.ewc_replay_bwt * 100.0,
            report.forgetting_reduction * 100.0,
            report.avg_acc_gain * 100.0,
            report.bwt_gain * 100.0,
        );
        assert!(
            report.ewc_replay_forgetting < report.naive_forgetting,
            "EWC+Replay forgetting ({:.3}) must be strictly lower than Naive forgetting ({:.3}); reduction={:.3}",
            report.ewc_replay_forgetting,
            report.naive_forgetting,
            report.forgetting_reduction
        );
        assert!(
            report.ewc_replay_avg_acc > report.naive_avg_acc,
            "EWC+Replay avg acc ({:.3}) must exceed Naive ({:.3})",
            report.ewc_replay_avg_acc,
            report.naive_avg_acc
        );
        let json = report.to_json();
        assert!(json.contains("\"forgetting_reduction\""));
        assert!(json.contains("\"ewc_replay_retention_matrix\""));
    }

    #[test]
    fn paired_student_t_p_value_matches_exact_textbook_quantiles() {
        // df = 7, two-tailed critical values: t=2.364624 -> p=0.05; t=3.499483 -> p=0.01
        let p_05 = student_t_two_tailed_p(2.364_624_25, 7.0);
        let p_01 = student_t_two_tailed_p(3.499_483_30, 7.0);
        let p_cauchy = student_t_two_tailed_p(1.0, 1.0); // exact 0.5
        assert!((p_05 - 0.05).abs() < 1e-6, "df=7 t=2.3646 got p={p_05}");
        assert!((p_01 - 0.01).abs() < 1e-6, "df=7 t=3.4995 got p={p_01}");
        assert!((p_cauchy - 0.5).abs() < 1e-9, "df=1 t=1.0 got p={p_cauchy}");
    }

    #[test]
    fn compute_matched_blind_suite_enforces_exact_step_parity_across_8_unseen_tasks() {
        let algo_lib = AlgorithmLibrary::new_seeded();
        let op_lib = OperatorLibrary::new_seeded();
        let expr_archive = ExprEngineArchive::new_seeded();

        let report =
            run_compute_matched_blind_suite(42, &algo_lib, &op_lib, &expr_archive)
                .expect("blind suite");

        assert_eq!(report.tasks.len(), 8);
        assert_eq!(
            report.compute_matched_total_steps, report.evolved_total_steps,
            "aggregate step parity violation: matched={} vs evolved={}",
            report.compute_matched_total_steps, report.evolved_total_steps
        );
        eprintln!(
            "[compute_matched 8-task blind] SingleShot={:.2}% ({} steps) | ComputeMatched={:.2}% ({} steps) | EvolvedV3={:.2}% ({} steps)",
            report.single_shot_mean_acc * 100.0,
            report.single_shot_total_steps,
            report.compute_matched_mean_acc * 100.0,
            report.compute_matched_total_steps,
            report.evolved_mean_acc * 100.0,
            report.evolved_total_steps,
        );
        eprintln!(
            "[compute_matched stats] vs SingleShot: delta={:+.2}% std={:.2}% t={:.3} p={:.5} W/T/L={}/{}/{} | vs ComputeMatched: delta={:+.2}% std={:.2}% t={:.3} p={:.5} W/T/L={}/{}/{}",
            report.stats_vs_single_shot.mean_delta * 100.0,
            report.stats_vs_single_shot.sample_std * 100.0,
            report.stats_vs_single_shot.t_stat,
            report.stats_vs_single_shot.p_value_two_tailed,
            report.stats_vs_single_shot.wins,
            report.stats_vs_single_shot.ties,
            report.stats_vs_single_shot.losses,
            report.stats_vs_compute_matched.mean_delta * 100.0,
            report.stats_vs_compute_matched.sample_std * 100.0,
            report.stats_vs_compute_matched.t_stat,
            report.stats_vs_compute_matched.p_value_two_tailed,
            report.stats_vs_compute_matched.wins,
            report.stats_vs_compute_matched.ties,
            report.stats_vs_compute_matched.losses,
        );
        for task in &report.tasks {
            eprintln!(
                "  task={:<34} steps={} single={:.1}% matched={:.1}% evolved={:.1}% ({})",
                task.task_id,
                task.evolved_steps,
                task.single_shot_unseen_acc * 100.0,
                task.compute_matched_unseen_acc * 100.0,
                task.evolved_unseen_acc * 100.0,
                task.evolved_selected_source,
            );
            assert_eq!(
                task.compute_matched_steps, task.evolved_steps,
                "per-task step parity violation on '{}': matched={} vs evolved={}",
                task.task_id, task.compute_matched_steps, task.evolved_steps
            );
            assert!(task.single_shot_unseen_acc.is_finite());
            assert!(task.compute_matched_unseen_acc.is_finite());
            assert!(task.evolved_unseen_acc.is_finite());
        }
        assert!(report.stats_vs_single_shot.p_value_two_tailed.is_finite());
        assert!(report.stats_vs_compute_matched.p_value_two_tailed.is_finite());

        // BLOCKING-6 regression check: verify GroMoExpand's internal gradient/Adam steps (1 + 25)
        // are explicitly counted in OperatorExecutionResult::actual_train_steps and propagated
        // into ComputeMatchedBaseline's exact matched budget!
        let probe_prob = generate_graph_topology_problem(303);
        let mut p_rng = Rng::new(303);
        let base_mlp = NeuralModel::new_seed(
            0,
            probe_prob.spec.input_dim,
            10,
            probe_prob.spec.num_classes,
            Activation::Tanh,
            HyperParams::default(),
            &mut p_rng,
        );
        let gromo_op = &op_lib.operators[0]; // gromo_expand(4) -> train(steps=24)
        let gromo_exec = execute_operator(
            gromo_op,
            &base_mlp,
            &probe_prob.train_val_dataset.train,
            &probe_prob.train_val_dataset.val,
            &algo_lib,
            1.0,
            &mut p_rng,
        );
        assert_eq!(
            gromo_exec.actual_train_steps, 50,
            "gromo_train must count 24 explicit TrainWithAlgo steps + 26 internal GroMo steps (1 bottleneck + 25 Adam), got {}",
            gromo_exec.actual_train_steps
        );
        // At least one MLP-seeded task in the 8-task suite runs gromo_train and therefore exceeds
        // the old uncounted step budget (48*3 + 24 + 32 = 200).
        assert!(
            report.tasks.iter().any(|t| t.evolved_steps > 200),
            "expected GroMoExpand's hidden 26 steps to appear in evolved_steps & compute_matched_steps: {:?}",
            report.tasks.iter().map(|t| (&t.task_id, t.evolved_steps)).collect::<Vec<_>>()
        );

        let json = report.to_json();
        assert!(json.contains("\"stats_vs_compute_matched\""));
        assert!(json.contains("\"compute_matched_total_steps\""));
    }

    #[test]
    fn paired_stats_filters_nan_and_inf_and_sanitizes_json_output() {
        let stats = PairedStats::from_deltas(&[
            f64::NAN,
            0.10,
            f64::INFINITY,
            0.20,
            f64::NEG_INFINITY,
            0.30,
        ]);
        assert_eq!(stats.n, 3);
        assert!((stats.mean_delta - 0.20).abs() < 1e-12);
        assert!((stats.sample_std - 0.10).abs() < 1e-12);
        assert!(stats.t_stat.is_finite());
        assert!(stats.p_value_two_tailed.is_finite());
        assert_eq!(stats.wins, 3);
        assert_eq!(stats.ties, 0);
        assert_eq!(stats.losses, 0);
        let json = stats.to_json();
        assert!(!json.contains("NaN") && !json.contains("inf"));

        let all_bad = PairedStats::from_deltas(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(all_bad.n, 0);
        assert_eq!(all_bad.mean_delta, 0.0);
        assert_eq!(all_bad.p_value_two_tailed, 1.0);
        let bad_json = all_bad.to_json();
        assert!(!bad_json.contains("NaN") && !bad_json.contains("inf"));

        // Manual struct with non-finite fields still serializes to strictly valid JSON.
        let manual = PairedStats {
            n: 2,
            mean_delta: f64::NAN,
            sample_std: f64::INFINITY,
            t_stat: f64::NEG_INFINITY,
            p_value_two_tailed: f64::NAN,
            wins: 1,
            ties: 0,
            losses: 1,
        };
        let manual_json = manual.to_json();
        assert!(!manual_json.contains("NaN") && !manual_json.contains("inf"));
        assert!(manual_json.contains("\"p_value_two_tailed\":1.00000000"));
    }

    #[test]
    fn counted_evolved_act_net_training_matches_native_and_handles_empty_samples() {
        let prob = generate_graph_topology_problem(505);
        let archive = ExprEngineArchive::new_seeded();
        let act = archive.best_activation();
        let rule = archive.best_update_rule();
        let mut rng_a = Rng::new(505);
        let mut rng_b = Rng::new(505);
        let mut net_a = EvolvedActivationNet::new(16, 8, 6, 4, act.clone(), &mut rng_a);
        let mut net_b = EvolvedActivationNet::new(16, 8, 6, 4, act, &mut rng_b);

        let loss_native = net_a.train_with_expr_rule(&prob.train_val_dataset.train, 12, &rule);
        let (loss_counted, ran_steps) =
            train_evolved_act_net_counted(&mut net_b, &prob.train_val_dataset.train, 12, &rule);
        assert_eq!(ran_steps, 12);
        assert!((loss_native - loss_counted).abs() < 1e-12);
        assert_eq!(net_a.flatten_params(), net_b.flatten_params());

        let (_, empty_steps) = train_evolved_act_net_counted(&mut net_b, &[], 12, &rule);
        assert_eq!(empty_steps, 0);
    }
}
