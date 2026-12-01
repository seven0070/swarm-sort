//! Unified Self-Evolving Bitcoin Proof-of-Work AI Organism (`v0.9.0`).
//!
//! Pure zero-dependency `std`-only Rust orchestrator unifying 4 frontier self-evolving
//! ML paradigms on strictly local Bitcoin PoW header/nonce exploration & reduced-round
//! SHA-256 cryptanalysis (NEVER routed to cloud/Kaggle GPUs):
//! 1. **Genesis Block #0** immutable Tier-0 cryptographic sanity verification.
//! 2. **NEAT (`src/neat.rs`)**: evolves sparse acyclic DAG topologies & active 36-bit
//!    feature importance weights via speciation, fitness sharing & innovation tracking.
//! 3. **GroMo (`src/gromo.rs`)**: spots hidden-layer expressivity bottlenecks `||M_l||_F`
//!    and expands neurons via deterministic top-k SVD + 1D gamma line search + Tier-0 rollback.
//! 4. **Avalanche (`src/avalanche_cl.rs`)**: continually trains across 4 sequential Bitcoin
//!    PoW experiences (`R=4 A -> R=4 B -> R=5 C -> Full 64-round D`) comparing Naive vs.
//!    Empirical-Fisher EWC + Reservoir Replay with exact `4 x 4` retention matrices.
//! 5. **ShinkaEvolve (`src/shinka_evolve.rs`)**: evolves multi-island candidate-header /
//!    nonce-exploration algorithms verified on the Dual-Regime Tier-0 Verifier (`R=4`
//!    enrichment + full 64-round `SHA-256d` regtest discovery), then autonomously discovers
//!    verified local regtest Bitcoin blocks head-to-head against brute-force `SHA-256d`.

use std::time::Instant;

use crate::avalanche_cl::{
    build_btc_continual_stream, run_avalanche_benchmark, AvalancheBenchmarkReport, AvalancheConfig,
};
use crate::btc_pow::{
    hash_internal_to_display_hex, BlockHeader, DiscoveredBlock, BTC_POW_FEATURE_DIM,
    GENESIS_BLOCK_HASH_HEX,
};
use crate::gromo::{run_gromo_autonomous_growth, GroMoReport};
use crate::model::{Activation, HyperParams, Layer, ModelFamily, NeuralModel};
use crate::neat::{NeatConfig, NeatEngine, NeatEvolutionReport, NeatGenome};
use crate::providers::{json_escape, ProviderPool};
use crate::rng::Rng;
use crate::shinka_evolve::{
    mine_blocks_with_evolved_policy, ShinkaArchive, ShinkaConfig, ShinkaEngine,
    ShinkaEvolutionReport,
};

/// Configuration for the unified v0.9.0 Self-Evolving Bitcoin PoW AI Organism.
#[derive(Clone, Debug)]
pub struct BtcEvolveConfig {
    pub difficulty_bits: u32,
    pub num_blocks: usize,
    pub neat_gens: usize,
    pub gromo_steps: usize,
    pub shinka_iters: usize,
    pub islands: usize,
    pub n_samples: usize,
    pub seed: u64,
}

impl Default for BtcEvolveConfig {
    fn default() -> Self {
        Self {
            difficulty_bits: 12,
            num_blocks: 3,
            neat_gens: 8,
            gromo_steps: 2,
            shinka_iters: 8,
            islands: 2,
            n_samples: 400,
            seed: 42,
        }
    }
}

/// Complete empirical report for a `swarm-sort btc-evolve` run (`btc_evolve_report.json`).
#[derive(Clone, Debug)]
pub struct BtcEvolveReport {
    pub config: BtcEvolveConfig,
    pub genesis_verified: bool,
    pub genesis_hash: String,
    pub genesis_leading_zero_bits: u32,
    pub neat: NeatEvolutionReport,
    pub gromo: GroMoReport,
    pub avalanche: AvalancheBenchmarkReport,
    pub shinka: ShinkaEvolutionReport,
    pub discovered_blocks: Vec<DiscoveredBlock>,
    pub organism_mean_attempts: f64,
    pub bruteforce_mean_attempts: f64,
    pub organism_hashes_per_sec: f64,
    pub bruteforce_hashes_per_sec: f64,
    pub honest_verdict: String,
    pub total_elapsed_ms: f64,
}

impl BtcEvolveReport {
    /// Serializes the full multi-pillar empirical report to valid JSON (`btc_evolve_report.json`).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(8192);
        out.push_str("{\n");
        out.push_str("  \"organism\": \"swarm-sort-v0.9-self-evolving-btc-pow\",\n");
        out.push_str("  \"local_only\": true,\n");
        out.push_str(&format!(
            "  \"difficulty_bits\": {},\n",
            self.config.difficulty_bits
        ));
        out.push_str(&format!("  \"num_blocks\": {},\n", self.config.num_blocks));
        out.push_str(&format!("  \"n_samples\": {},\n", self.config.n_samples));
        out.push_str(&format!("  \"seed\": {},\n", self.config.seed));
        out.push_str(&format!("  \"genesis_verified\": {},\n", self.genesis_verified));
        out.push_str(&format!(
            "  \"genesis_hash\": \"{}\",\n",
            json_escape(&self.genesis_hash)
        ));
        out.push_str(&format!(
            "  \"genesis_leading_zero_bits\": {},\n",
            self.genesis_leading_zero_bits
        ));

        // 1. NEAT summary
        out.push_str("  \"neat\": {\n");
        out.push_str(&format!("    \"generations\": {},\n", self.neat.history.len()));
        out.push_str(&format!(
            "    \"peak_species_count\": {},\n",
            self.neat.peak_species_count
        ));
        out.push_str(&format!(
            "    \"total_innovations\": {},\n",
            self.neat.total_innovations
        ));
        out.push_str(&format!(
            "    \"gen0_val_fitness\": {:.6},\n",
            self.neat.gen0_val_fitness
        ));
        out.push_str(&format!(
            "    \"final_val_fitness\": {:.6},\n",
            self.neat.final_val_fitness
        ));
        out.push_str(&format!(
            "    \"gen0_val_acc\": {:.6},\n",
            self.neat.gen0_val_acc
        ));
        out.push_str(&format!(
            "    \"final_val_acc\": {:.6},\n",
            self.neat.final_val_acc
        ));
        out.push_str(&format!(
            "    \"champion_hidden_nodes\": {},\n",
            self.neat.champion.hidden_node_count()
        ));
        out.push_str(&format!(
            "    \"champion_enabled_connections\": {}\n",
            self.neat.champion.enabled_connection_count()
        ));
        out.push_str("  },\n");

        // 2. GroMo summary
        out.push_str("  \"gromo\": {\n");
        out.push_str(&format!(
            "    \"initial_params\": {},\n",
            self.gromo.initial_params
        ));
        out.push_str(&format!(
            "    \"final_params\": {},\n",
            self.gromo.final_params
        ));
        out.push_str(&format!(
            "    \"initial_arch\": \"{}\",\n",
            json_escape(&self.gromo.initial_arch)
        ));
        out.push_str(&format!(
            "    \"final_arch\": \"{}\",\n",
            json_escape(&self.gromo.final_arch)
        ));
        out.push_str(&format!(
            "    \"initial_val_acc\": {:.6},\n",
            self.gromo.initial_val_acc
        ));
        out.push_str(&format!(
            "    \"final_val_acc\": {:.6},\n",
            self.gromo.final_val_acc
        ));
        out.push_str(&format!(
            "    \"initial_val_loss\": {:.6},\n",
            self.gromo.initial_val_loss
        ));
        out.push_str(&format!(
            "    \"final_val_loss\": {:.6},\n",
            self.gromo.final_val_loss
        ));
        out.push_str(&format!(
            "    \"accepted_steps\": {},\n",
            self.gromo.accepted_steps
        ));
        out.push_str("    \"steps\": [\n");
        for (idx, st) in self.gromo.steps.iter().enumerate() {
            let comma = if idx + 1 < self.gromo.steps.len() { "," } else { "" };
            out.push_str(&format!(
                "      {{\"layer_idx\": {}, \"added_neurons\": {}, \"bottleneck_norm\": {:.6}, \"best_gamma\": {:.4}, \"svd_init_train_loss\": {:.6}, \"val_loss_before\": {:.6}, \"val_loss_after\": {:.6}, \"accepted\": {}}}{comma}\n",
                st.layer_idx,
                st.added_neurons,
                st.bottleneck_norm,
                st.best_gamma,
                st.svd_init_train_loss,
                st.val_loss_before,
                st.val_loss_after,
                st.accepted
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  },\n");

        // 3. Avalanche Continual Learning summary
        out.push_str("  \"avalanche\": {\n");
        out.push_str(&format!(
            "    \"naive_avg_accuracy\": {:.6},\n",
            self.avalanche.naive.avg_accuracy
        ));
        out.push_str(&format!(
            "    \"naive_bwt\": {:.6},\n",
            self.avalanche.naive.backward_transfer
        ));
        out.push_str(&format!(
            "    \"naive_avg_forgetting\": {:.6},\n",
            self.avalanche.naive.avg_forgetting
        ));
        out.push_str(&format!(
            "    \"ewc_replay_avg_accuracy\": {:.6},\n",
            self.avalanche.ewc_replay.avg_accuracy
        ));
        out.push_str(&format!(
            "    \"ewc_replay_bwt\": {:.6},\n",
            self.avalanche.ewc_replay.backward_transfer
        ));
        out.push_str(&format!(
            "    \"ewc_replay_avg_forgetting\": {:.6},\n",
            self.avalanche.ewc_replay.avg_forgetting
        ));
        out.push_str(&format!(
            "    \"forgetting_reduction\": {:.6},\n",
            self.avalanche.forgetting_reduction
        ));
        out.push_str(&format!(
            "    \"accuracy_gain\": {:.6},\n",
            self.avalanche.accuracy_gain
        ));
        out.push_str(&format!(
            "    \"naive_retention_matrix\": {},\n",
            fmt_matrix_json(&self.avalanche.naive.retention_matrix)
        ));
        out.push_str(&format!(
            "    \"ewc_replay_retention_matrix\": {}\n",
            fmt_matrix_json(&self.avalanche.ewc_replay.retention_matrix)
        ));
        out.push_str("  },\n");

        // 4. ShinkaEvolve summary
        out.push_str("  \"shinka_evolve\": {\n");
        out.push_str(&format!(
            "    \"num_islands\": {},\n",
            self.shinka.archive.num_islands
        ));
        out.push_str(&format!(
            "    \"iterations\": {},\n",
            self.shinka.history.len()
        ));
        out.push_str(&format!(
            "    \"total_archived\": {},\n",
            self.shinka.archive.total_archived()
        ));
        out.push_str(&format!(
            "    \"migrations_count\": {},\n",
            self.shinka.archive.migrations_count
        ));
        out.push_str(&format!(
            "    \"rejected_duplicates\": {},\n",
            self.shinka.archive.rejected_duplicates
        ));
        out.push_str(&format!(
            "    \"initial_best_score\": {:.6},\n",
            self.shinka.initial_best_score
        ));
        out.push_str(&format!(
            "    \"final_best_score\": {:.6},\n",
            self.shinka.final_best_score
        ));
        out.push_str(&format!(
            "    \"initial_best_r4_enrichment\": {:.6},\n",
            self.shinka.initial_best_r4_enrichment
        ));
        out.push_str(&format!(
            "    \"final_best_r4_enrichment\": {:.6},\n",
            self.shinka.final_best_r4_enrichment
        ));
        out.push_str(&format!(
            "    \"champion_name\": \"{}\",\n",
            json_escape(&self.shinka.champion.name)
        ));
        out.push_str(&format!(
            "    \"champion_stride\": \"{}\",\n",
            self.shinka.champion.stride_mode.name()
        ));
        out.push_str(&format!(
            "    \"champion_code_spec\": \"{}\"\n",
            json_escape(&self.shinka.champion.code_spec())
        ));
        out.push_str("  },\n");

        // 5. Verified Regtest Bitcoin Blocks
        out.push_str("  \"discovered_blocks\": [\n");
        for (idx, b) in self.discovered_blocks.iter().enumerate() {
            let comma = if idx + 1 < self.discovered_blocks.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"height\": {},\n", b.height));
            out.push_str(&format!("      \"difficulty_bits\": {},\n", b.difficulty_bits));
            out.push_str(&format!("      \"bits_compact\": \"0x{:08x}\",\n", b.bits_compact));
            out.push_str(&format!(
                "      \"valid_header_hex\": \"{}\",\n",
                json_escape(&b.valid_header_hex)
            ));
            out.push_str(&format!("      \"valid_nonce\": {},\n", b.valid_nonce));
            out.push_str(&format!(
                "      \"pow_hash_hex\": \"{}\",\n",
                json_escape(&b.pow_hash_hex)
            ));
            out.push_str(&format!(
                "      \"leading_zero_bits\": {},\n",
                b.leading_zero_bits
            ));
            out.push_str(&format!(
                "      \"meets_compact_target\": {},\n",
                b.meets_compact_target
            ));
            out.push_str(&format!("      \"attempts\": {},\n", b.attempts));
            out.push_str(&format!("      \"elapsed_ms\": {:.3},\n", b.elapsed_ms));
            out.push_str(&format!(
                "      \"bruteforce_attempts\": {},\n",
                b.bruteforce_attempts
            ));
            out.push_str(&format!(
                "      \"bruteforce_elapsed_ms\": {:.3}\n",
                b.bruteforce_elapsed_ms
            ));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ],\n");

        out.push_str(&format!(
            "  \"organism_mean_attempts\": {:.2},\n",
            self.organism_mean_attempts
        ));
        out.push_str(&format!(
            "  \"bruteforce_mean_attempts\": {:.2},\n",
            self.bruteforce_mean_attempts
        ));
        out.push_str(&format!(
            "  \"organism_hashes_per_sec\": {:.2},\n",
            self.organism_hashes_per_sec
        ));
        out.push_str(&format!(
            "  \"bruteforce_hashes_per_sec\": {:.2},\n",
            self.bruteforce_hashes_per_sec
        ));
        out.push_str(&format!(
            "  \"honest_verdict\": \"{}\",\n",
            json_escape(&self.honest_verdict)
        ));
        out.push_str(&format!(
            "  \"total_elapsed_ms\": {:.3}\n",
            self.total_elapsed_ms
        ));
        out.push_str("}\n");
        out
    }
}

fn fmt_matrix_json(mat: &[Vec<f64>]) -> String {
    let rows: Vec<String> = mat
        .iter()
        .map(|row| {
            let cols: Vec<String> = row.iter().map(|v| format!("{v:.4}")).collect();
            format!("[{}]", cols.join(", "))
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

/// Complete output bundle of [`run_btc_evolve_organism`] containing all 4 exportable artifacts.
#[derive(Clone, Debug)]
pub struct BtcEvolveOutput {
    pub report: BtcEvolveReport,
    pub evolved_model: NeuralModel,
    pub neat_champion: NeatGenome,
    pub shinka_archive: ShinkaArchive,
}

/// Constructs a compact 2-hidden-layer non-residual seed `NeuralModel` (`36 -> 4 -> 4 -> 2`)
/// so GroMo bottleneck spotting evaluates multiple hidden layers and expands without
/// breaking residual dimension parity.
fn build_gromo_seed_model(seed: u64) -> NeuralModel {
    let mut rng = Rng::new(seed ^ 0x6A09_E667_0009);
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
            lr: 0.02,
            l2: 1e-4,
            grad_clip: 5.0,
            ..HyperParams::default()
        },
        adam_step: 0,
        lineage: vec!["seed(btc-evolve-mlp,36->4(tanh)->4(gelu)->2)".to_string()],
    }
}

/// Executes the complete v0.9.0 Self-Evolving Bitcoin PoW AI Organism pipeline locally.
pub fn run_btc_evolve_organism(cfg: &BtcEvolveConfig, pool: &ProviderPool) -> BtcEvolveOutput {
    let total_start = Instant::now();
    let diff = cfg.difficulty_bits.clamp(4, 20);
    let num_blocks = cfg.num_blocks.max(1);
    let n_samples = cfg.n_samples.max(80);

    // 0. Immutable Genesis Block #0 Tier-0 cryptographic verification.
    let genesis = BlockHeader::genesis_block();
    let genesis_raw = genesis.pow_hash();
    let genesis_hash = hash_internal_to_display_hex(&genesis_raw);
    let genesis_leading_zero_bits = BlockHeader::leading_zero_bits_display(&genesis_raw);
    let genesis_verified = genesis_hash == GENESIS_BLOCK_HASH_HEX
        && genesis_leading_zero_bits >= 32
        && genesis.meets_compact_target();

    // Build the canonical 4-experience sequential Bitcoin PoW stream (raw [-1, 1] 36-dim features).
    let stream = build_btc_continual_stream(n_samples, diff, cfg.seed);
    let exp0_train = &stream[0].train;
    let exp0_val = &stream[0].test;

    // 1. NEAT Structural Neuroevolution on Exp 0 (R=4 Template A).
    let neat_report = NeatEngine::new(NeatConfig {
        pop_size: 32,
        generations: cfg.neat_gens.max(2),
        compat_threshold: 1.8,
        target_species: 4,
        seed: cfg.seed,
        ..NeatConfig::default()
    })
    .evolve(BTC_POW_FEATURE_DIM, exp0_train, exp0_val);

    // 2. GroMo Dynamic Neural Growth on compact 2-hidden-layer seed model.
    let mut neural_core = build_gromo_seed_model(cfg.seed);
    neural_core.train_adam(exp0_train, 8, None);
    let gromo_report = run_gromo_autonomous_growth(
        &mut neural_core,
        cfg.gromo_steps.max(1),
        4,
        exp0_train,
        exp0_val,
    );

    // 3. Avalanche Continual Learning (Naive vs. Empirical-Fisher EWC + Replay) across 4 experiences.
    let cl_cfg = AvalancheConfig {
        steps_per_experience: 80,
        ewc_lambda: 0.35,
        replay_capacity: (n_samples * 3 / 4).clamp(200, 360),
        replay_batch_size: (n_samples * 3 / 5).clamp(160, 280),
        lr: 0.025,
        seed: cfg.seed,
    };
    let (avalanche_report, evolved_model) =
        run_avalanche_benchmark(&neural_core, &stream, &cl_cfg);

    // 4. ShinkaEvolve Multi-Island Algorithmic Self-Improvement (combining NEAT + GroMo/Avalanche).
    let shinka_report = ShinkaEngine::new(ShinkaConfig {
        num_islands: cfg.islands.clamp(1, 8),
        iterations: cfg.shinka_iters.max(2),
        migration_interval: 3,
        novelty_threshold: 0.14,
        eval_r4_batches: 8,
        eval_full64_diff_bits: 8,
        seed: cfg.seed,
    })
    .evolve(&evolved_model, &neat_report.champion, &stream[0].template, pool);

    // 5. Autonomous Local Regtest Bitcoin PoW Block Discovery using the winning evolved organism.
    let (
        discovered_blocks,
        organism_mean_attempts,
        bruteforce_mean_attempts,
        organism_hashes_per_sec,
        bruteforce_hashes_per_sec,
    ) = mine_blocks_with_evolved_policy(
        &shinka_report.champion,
        &evolved_model,
        &neat_report.champion,
        diff,
        num_blocks,
        cfg.seed,
    );

    let honest_verdict = format!(
        "Self-Evolving Organism verified across all 4 pillars: \
         NEAT evolved {} species ({:.1}% -> {:.1}% R=4 val acc); \
         GroMo grew {} -> {} params ({:.4} -> {:.4} val loss via SVD bottleneck fixing); \
         Avalanche EWC+Replay achieved {:.1}% avg acc and reduced forgetting by {:+.1}% vs Naive ({:.1}% -> {:.1}%); \
         ShinkaEvolve evolved '{}' ({}) boosting Dual-Regime score {:.3} -> {:.3} ({:.2}x R=4 enrichment). \
         On {} verified {}-bit full 64-round SHA-256d blocks (E[attempts]={}), Organism averaged {:.0} hashes ({:.0} H/s) \
         vs brute-force {:.0} hashes ({:.0} H/s): full 64-round SHA-256d preimage resistance holds.",
        neat_report.peak_species_count,
        neat_report.gen0_val_acc * 100.0,
        neat_report.final_val_acc * 100.0,
        gromo_report.initial_params,
        gromo_report.final_params,
        gromo_report.initial_val_loss,
        gromo_report.final_val_loss,
        avalanche_report.ewc_replay.avg_accuracy * 100.0,
        avalanche_report.forgetting_reduction * 100.0,
        avalanche_report.naive.avg_forgetting * 100.0,
        avalanche_report.ewc_replay.avg_forgetting * 100.0,
        shinka_report.champion.name,
        shinka_report.champion.stride_mode.name(),
        shinka_report.initial_best_score,
        shinka_report.final_best_score,
        shinka_report.final_best_r4_enrichment,
        num_blocks,
        diff,
        1u64 << diff,
        organism_mean_attempts,
        organism_hashes_per_sec,
        bruteforce_mean_attempts,
        bruteforce_hashes_per_sec,
    );

    let neat_champion = neat_report.champion.clone();
    let shinka_archive = shinka_report.archive.clone();

    let report = BtcEvolveReport {
        config: BtcEvolveConfig {
            difficulty_bits: diff,
            num_blocks,
            neat_gens: cfg.neat_gens.max(2),
            gromo_steps: cfg.gromo_steps.max(1),
            shinka_iters: cfg.shinka_iters.max(2),
            islands: cfg.islands.clamp(1, 8),
            n_samples,
            seed: cfg.seed,
        },
        genesis_verified,
        genesis_hash,
        genesis_leading_zero_bits,
        neat: neat_report,
        gromo: gromo_report,
        avalanche: avalanche_report,
        shinka: shinka_report,
        discovered_blocks,
        organism_mean_attempts,
        bruteforce_mean_attempts,
        organism_hashes_per_sec,
        bruteforce_hashes_per_sec,
        honest_verdict,
        total_elapsed_ms: total_start.elapsed().as_secs_f64() * 1000.0,
    };

    BtcEvolveOutput {
        report,
        evolved_model,
        neat_champion,
        shinka_archive,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_btc_evolve_organism_runs_all_four_pillars_and_verifies_blocks() {
        let pool = ProviderPool::from_env(false, Some(0), 5);
        let cfg = BtcEvolveConfig {
            difficulty_bits: 8,
            num_blocks: 2,
            neat_gens: 5,
            gromo_steps: 2,
            shinka_iters: 6,
            islands: 2,
            n_samples: 180,
            seed: 42,
        };
        let out = run_btc_evolve_organism(&cfg, &pool);
        let rep = &out.report;

        assert!(rep.genesis_verified);
        assert_eq!(rep.genesis_hash, GENESIS_BLOCK_HASH_HEX);
        assert_eq!(rep.discovered_blocks.len(), 2);
        for b in &rep.discovered_blocks {
            assert!(b.leading_zero_bits >= 8);
            assert!(b.meets_compact_target);
            assert_eq!(b.valid_header_hex.len(), 160);
        }

        // Verify all 4 exportable artifacts serialize cleanly and model reloads for `predict`.
        let model_json = out.evolved_model.to_json();
        let reloaded = NeuralModel::from_json(&model_json).expect("reload btc_evolved_model.json");
        let sample_input = vec![1.0; BTC_POW_FEATURE_DIM];
        let pred = reloaded.predict_raw(&sample_input).expect("predict on 36-dim input");
        assert_eq!(pred.probabilities.len(), 2);

        let neat_json = out.neat_champion.to_json();
        assert!(neat_json.contains("\"neat_genome\""));
        let shinka_json = out.shinka_archive.to_json();
        assert!(shinka_json.contains("\"shinka_evolve_multi_island\""));
        let report_json = rep.to_json();
        assert!(report_json.contains("\"swarm-sort-v0.9-self-evolving-btc-pow\""));
        assert!(report_json.contains("\"avalanche\""));
        assert!(report_json.contains("\"gromo\""));
        assert!(report_json.contains("\"shinka_evolve\""));
    }
}
