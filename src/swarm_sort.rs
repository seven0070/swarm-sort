//! Odd-Even Parallel Pairwise Swarm Sort Engine with Adaptive Elemental Swarm Roster
//! and Multi-Provider Routing (Token Harbor + NVIDIA NIM + Local TCB fallback).

use std::thread;

use crate::dataset::Dataset;
use crate::model::{Activation, EvalMetrics, HyperParams, LayerDiagnostics, ModelFamily, NeuralModel};
use crate::pair::{run_pair_step, Candidate, PairReport};
use crate::providers::{ProviderId, ProviderPool, RouteStats};
use crate::researcher::ResearchLedger;
use crate::rng::Rng;
use crate::roster::{RosterMode, SwarmAgentLedger, SwarmRoster};

#[derive(Clone, Debug)]
pub struct SwarmConfig {
    pub swarm_size: usize,
    pub passes: usize,
    pub seed: u64,
    pub warmup_steps: usize,
    pub roster_mode: RosterMode,
    pub family: ModelFamily,
}

impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            swarm_size: 6,
            passes: 14,
            seed: 42,
            warmup_steps: 25,
            roster_mode: RosterMode::Auto,
            family: ModelFamily::Mlp,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PassSummary {
    pub pass: usize,
    pub reports: Vec<PairReport>,
    pub accepts: usize,
    pub swaps: usize,
    pub llm_guided_count: usize,
    pub leader_id: usize,
    pub leader_score: f64,
    pub leader_val_acc: f64,
    pub leader_val_loss: f64,
    pub leader_arch: String,
    pub leader_params: usize,
}

#[derive(Clone, Debug)]
pub struct SwarmRunResult {
    pub initial_best_val_acc: f64,
    pub initial_best_val_loss: f64,
    pub roster: SwarmRoster,
    pub swarm: Vec<Candidate>,
    pub champion_test: EvalMetrics,
    pub champion_diagnostics: Vec<LayerDiagnostics>,
    pub baseline_test: EvalMetrics,
    pub baseline_arch: String,
    pub baseline_params: usize,
    pub pass_history: Vec<PassSummary>,
    pub ledger: ResearchLedger,
    pub agent_ledger: SwarmAgentLedger,
    pub provider_telemetry: Vec<(String, RouteStats)>,
    pub tripped_providers: Vec<(ProviderId, String)>,
}

pub struct SwarmSortEngine {
    pub config: SwarmConfig,
}

impl SwarmSortEngine {
    pub fn new(config: SwarmConfig) -> Self {
        Self { config }
    }

    pub fn run(&self, dataset: &Dataset, pool: &ProviderPool) -> SwarmRunResult {
        let n = self.config.swarm_size.max(2);
        let master_rng = Rng::new(self.config.seed);

        // Build adaptive swarm roster (Auto selects Core4 / Elemental8 / Dynamic by workload).
        let roster = SwarmRoster::build(
            self.config.roster_mode,
            n,
            self.config.passes,
            dataset.input_dim,
        );

        // 1. Initialize diverse minimal seed models for the selected architecture family.
        let seed_activations = Activation::hidden_variants();
        let mut swarm: Vec<Candidate> = Vec::with_capacity(n);
        for id in 0..n {
            let mut m_rng = master_rng.fork(0xA000 + id as u64);
            let width = 4 + (id % 3) * 2;
            let act = seed_activations[id % seed_activations.len()];
            let lr = 0.015 + (id as f64) * 0.005;
            let l2 = 1e-4 * (1.0 + (id % 3) as f64);
            let mut model = NeuralModel::new_seed_for_family(
                id,
                self.config.family,
                dataset.input_dim,
                width,
                dataset.num_classes,
                dataset.class_names.clone(),
                dataset.norm_mean.clone(),
                dataset.norm_std.clone(),
                act,
                HyperParams {
                    lr,
                    l2,
                    ..HyperParams::default()
                },
                &mut m_rng,
            );
            model.train_adam(&dataset.train, self.config.warmup_steps, None);
            swarm.push(Candidate::evaluate_new(model, dataset));
        }

        swarm.sort_by(|a, b| {
            b.score
                .composite
                .partial_cmp(&a.score.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let initial_best_val_acc = swarm[0].score.val_acc;
        let initial_best_val_loss = swarm[0].score.val_loss;

        // Train fixed-seed baseline model (no Swarm Sort) for honest comparison.
        let (baseline_test, baseline_arch, baseline_params) = {
            let mut b_rng = Rng::new(self.config.seed ^ 0xBA5E_11EE);
            let mut base = NeuralModel::new_seed(
                999,
                dataset.input_dim,
                6,
                dataset.num_classes,
                Activation::Tanh,
                HyperParams::default(),
                &mut b_rng,
            );
            base.attach_dataset_metadata(dataset);
            base.train_adam(
                &dataset.train,
                self.config.warmup_steps + self.config.passes * 35,
                None,
            );
            let eval = base.evaluate(&dataset.test);
            let arch = base.architecture_summary();
            let params = base.param_count();
            (eval, arch, params)
        };

        // 2. Run Odd-Even Parallel Pairwise Swarm Sort passes.
        let mut ledger = ResearchLedger::default();
        let mut agent_ledger = SwarmAgentLedger::default();
        let mut pass_history = Vec::with_capacity(self.config.passes);

        for pass in 1..=self.config.passes {
            let mut pass_reports = Vec::new();

            // Even phase: (0,1), (2,3), (4,5), ... in parallel.
            let even_reports = run_phase_parallel(
                &mut swarm,
                0,
                dataset,
                &ledger,
                &roster,
                pool,
                pass,
                self.config.seed,
            );
            for r in &even_reports {
                let delta = r.score_after - r.score_before;
                ledger.record(r.work_kind, r.accepted, delta);
                agent_ledger.record(
                    &r.agent_name,
                    r.agent_role,
                    &r.route_used,
                    r.llm_guided,
                    r.accepted,
                    delta,
                );
            }
            pass_reports.extend(even_reports);

            // Odd phase: (1,2), (3,4), (5,6), ... in parallel.
            if swarm.len() >= 3 {
                let odd_reports = run_phase_parallel(
                    &mut swarm,
                    1,
                    dataset,
                    &ledger,
                    &roster,
                    pool,
                    pass,
                    self.config.seed ^ 0x0DD0_FACE,
                );
                for r in &odd_reports {
                    let delta = r.score_after - r.score_before;
                    ledger.record(r.work_kind, r.accepted, delta);
                    agent_ledger.record(
                        &r.agent_name,
                        r.agent_role,
                        &r.route_used,
                        r.llm_guided,
                        r.accepted,
                        delta,
                    );
                }
                pass_reports.extend(odd_reports);
            }

            let accepts = pass_reports.iter().filter(|r| r.accepted).count();
            let swaps = pass_reports.iter().filter(|r| r.swapped).count();
            let llm_guided_count = pass_reports.iter().filter(|r| r.llm_guided).count();
            let leader = &swarm[0];

            pass_history.push(PassSummary {
                pass,
                reports: pass_reports,
                accepts,
                swaps,
                llm_guided_count,
                leader_id: leader.model.id,
                leader_score: leader.score.composite,
                leader_val_acc: leader.score.val_acc,
                leader_val_loss: leader.score.val_loss,
                leader_arch: leader.model.architecture_summary(),
                leader_params: leader.model.param_count(),
            });
        }

        swarm.sort_by(|a, b| {
            b.score
                .composite
                .partial_cmp(&a.score.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // 3. Evaluate #1 Champion once on the untouched held-out Test set + final bit scan.
        let champion_test = swarm[0].model.evaluate(&dataset.test);
        let champion_diagnostics = swarm[0]
            .model
            .inspect_layer_bits(&dataset.train, &dataset.val);

        SwarmRunResult {
            initial_best_val_acc,
            initial_best_val_loss,
            roster,
            swarm,
            champion_test,
            champion_diagnostics,
            baseline_test,
            baseline_arch,
            baseline_params,
            pass_history,
            ledger,
            agent_ledger,
            provider_telemetry: pool.telemetry_snapshot(),
            tripped_providers: pool.tripped_reasons(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_phase_parallel(
    swarm: &mut [Candidate],
    offset: usize,
    dataset: &Dataset,
    ledger: &ResearchLedger,
    roster: &SwarmRoster,
    pool: &ProviderPool,
    pass: usize,
    phase_seed: u64,
) -> Vec<PairReport> {
    let slice = &mut swarm[offset..];
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (pair_idx, pair_slice) in slice.chunks_exact_mut(2).enumerate() {
            let left_slot = offset + pair_idx * 2;
            let right_slot = left_slot + 1;
            let (left_part, right_part) = pair_slice.split_at_mut(1);
            let left = &mut left_part[0];
            let right = &mut right_part[0];
            let pair_seed = phase_seed
                ^ ((pass as u64).wrapping_mul(0x9E37_79B9))
                ^ ((left_slot as u64).wrapping_mul(0xBF58_476D));

            handles.push(scope.spawn(move || {
                let mut rng = Rng::new(pair_seed);
                run_pair_step(
                    left_slot,
                    right_slot,
                    left,
                    right,
                    dataset,
                    ledger,
                    roster,
                    pool,
                    pass,
                    &mut rng,
                )
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().expect("pair worker thread panicked"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::TaskKind;

    #[test]
    fn swarm_sort_improves_and_beats_random_on_spirals() {
        let ds = Dataset::generate(TaskKind::Spirals, 42);
        let pool = ProviderPool::from_env(false, None, 10);
        let engine = SwarmSortEngine::new(SwarmConfig {
            swarm_size: 4,
            passes: 8,
            seed: 42,
            warmup_steps: 20,
            roster_mode: RosterMode::Auto,
            family: ModelFamily::Mlp,
        });
        let res = engine.run(&ds, &pool);

        for w in res.swarm.windows(2) {
            assert!(w[0].score.composite >= w[1].score.composite);
        }
        assert!(res.swarm[0].score.val_acc >= res.initial_best_val_acc);
        assert!(
            res.champion_test.accuracy >= 0.80,
            "expected >=80% test accuracy on spirals, got {:.2}%",
            res.champion_test.accuracy * 100.0
        );
    }

    #[test]
    fn swarm_sort_is_deterministic_across_parallel_runs() {
        let ds = Dataset::generate(TaskKind::BitLogic, 99);
        let pool = ProviderPool::from_env(false, None, 10);
        let cfg = SwarmConfig {
            swarm_size: 4,
            passes: 5,
            seed: 99,
            warmup_steps: 15,
            roster_mode: RosterMode::Auto,
            family: ModelFamily::Mlp,
        };
        let r1 = SwarmSortEngine::new(cfg.clone()).run(&ds, &pool);
        let r2 = SwarmSortEngine::new(cfg).run(&ds, &pool);

        assert_eq!(
            r1.swarm[0].model.architecture_summary(),
            r2.swarm[0].model.architecture_summary()
        );
        assert!((r1.champion_test.loss - r2.champion_test.loss).abs() < 1e-12);
        assert_eq!(r1.champion_test.correct, r2.champion_test.correct);
    }

    #[test]
    fn moe_and_conv1d_families_learn_inside_swarm_sort() {
        let pool = ProviderPool::from_env(false, None, 10);

        let ds_moe = Dataset::generate(TaskKind::BitLogic, 21);
        let res_moe = SwarmSortEngine::new(SwarmConfig {
            swarm_size: 4,
            passes: 4,
            seed: 21,
            warmup_steps: 20,
            roster_mode: RosterMode::Core4,
            family: ModelFamily::Moe,
        })
        .run(&ds_moe, &pool);
        assert!(
            res_moe.champion_test.accuracy >= 0.80,
            "MoE test acc too low: {:.2}%",
            res_moe.champion_test.accuracy * 100.0
        );

        let ds_conv = Dataset::generate(TaskKind::Waveforms, 21);
        let res_conv = SwarmSortEngine::new(SwarmConfig {
            swarm_size: 4,
            passes: 4,
            seed: 21,
            warmup_steps: 20,
            roster_mode: RosterMode::Core4,
            family: ModelFamily::Conv1d,
        })
        .run(&ds_conv, &pool);
        assert!(
            res_conv.champion_test.accuracy >= 0.80,
            "Conv1d test acc too low: {:.2}%",
            res_conv.champion_test.accuracy * 100.0
        );
    }
}
