//! ShinkaEvolve Algorithmic Self-Improvement (`SakanaAI/ShinkaEvolve`, arXiv:2509.19349, ICLR 2026).
//!
//! Pure zero-dependency `std`-only Rust implementation of a multi-island evolutionary
//! program archive that iteratively evolves autonomous Bitcoin PoW nonce-exploration &
//! header-scoring policies (`SearchPolicyProgram`):
//! 1. **Multi-Island Archive (`ShinkaArchive`)**: independent islands with periodic
//!    ring elite migration, Power-Law + UCB parent sampling, and behavioral novelty
//!    distance rejection on fixed probe headers.
//! 2. **Online LLM / Deterministic Offline Mutator**: proposes mutated policies via live
//!    NVIDIA NIM (`nemotron-3-ultra`, `kimi-k3.1-pro`) or Token Harbor when online
//!    (strictly clamped by Tier-0 bounds), with a deterministic evolutionary mutator offline.
//! 3. **Dual-Regime Tier-0 Verifier**:
//!    - Regime 1: Real reduced-round `R=4` top-k hit-rate enrichment (`sha256_header_reduced_rounds`).
//!    - Regime 2: Real full 64-round Bitcoin `SHA-256d` autonomous regtest block discovery
//!      and bit-for-bit `BlockHeader::pow_hash()` + `meets_compact_target()` verification.

use std::collections::HashSet;
use std::time::Instant;

use crate::btc_pow::{
    compact_bits_to_target, encode_header_nonce_features, hash_internal_to_display_hex,
    sha256_header_reduced_rounds, BlockHeader, DiscoveredBlock,
};
use crate::model::{extract_json_bracket_section, split_top_level_objects, NeuralModel};
use crate::neat::NeatGenome;
use crate::providers::{
    extract_json_number_for_key, extract_json_string_for_key, json_escape, ModelRoute, ProviderId,
    ProviderPool,
};
use crate::rng::Rng;
use crate::roster::{NimModels, TokenHarborModels};

/// Evolvable nonce-space traversal strategy for a [`SearchPolicyProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrideMode {
    Sequential,
    GrayCode,
    XorShiftJump,
    BitFlipLocal,
    GoldenRatioStride,
}

impl StrideMode {
    pub fn all() -> [Self; 5] {
        [
            Self::Sequential,
            Self::GrayCode,
            Self::XorShiftJump,
            Self::BitFlipLocal,
            Self::GoldenRatioStride,
        ]
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Sequential => "Sequential",
            Self::GrayCode => "GrayCode",
            Self::XorShiftJump => "XorShiftJump",
            Self::BitFlipLocal => "BitFlipLocal",
            Self::GoldenRatioStride => "GoldenRatioStride",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::Sequential => 0,
            Self::GrayCode => 1,
            Self::XorShiftJump => 2,
            Self::BitFlipLocal => 3,
            Self::GoldenRatioStride => 4,
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "sequential" | "seq" => Some(Self::Sequential),
            "graycode" | "gray" => Some(Self::GrayCode),
            "xorshiftjump" | "xorshift" | "jump" => Some(Self::XorShiftJump),
            "bitfliplocal" | "bitflip" | "local" => Some(Self::BitFlipLocal),
            "goldenratiostride" | "goldenratio" | "golden" | "weyl" => {
                Some(Self::GoldenRatioStride)
            }
            _ => None,
        }
    }

    /// Generates the `step`-th candidate nonce given `base_nonce` and `anchor_best`.
    #[inline]
    pub fn next_nonce(self, base_nonce: u32, step: u32, anchor_best: u32) -> u32 {
        match self {
            Self::Sequential => base_nonce.wrapping_add(step),
            Self::GrayCode => base_nonce ^ (step ^ (step >> 1)),
            Self::XorShiftJump => {
                let mut x = step.wrapping_add(0x9E37_79B9);
                x ^= x >> 16;
                x = x.wrapping_mul(0x7FEB_352D);
                x ^= x >> 15;
                x = x.wrapping_mul(0x846C_A68B);
                x ^= x >> 16;
                base_nonce ^ x
            }
            Self::BitFlipLocal => {
                let bit_a = step & 31;
                let round = step >> 5;
                if round == 0 {
                    anchor_best ^ (1u32 << bit_a)
                } else {
                    let bit_b = (bit_a + (round % 31) + 1) & 31;
                    anchor_best
                        .wrapping_add(round.wrapping_mul(0x0100_0193))
                        ^ (1u32 << bit_a)
                        ^ (1u32 << bit_b)
                }
            }
            Self::GoldenRatioStride => base_nonce.wrapping_add(step.wrapping_mul(0x9E37_79B9)),
        }
    }
}

/// Evolvable algorithmic nonce-exploration & header-scoring policy program.
#[derive(Clone, Debug)]
pub struct SearchPolicyProgram {
    pub id: usize,
    pub island_id: usize,
    pub generation: usize,
    pub parent_id: Option<usize>,
    pub name: String,
    pub w_gromo: f64,
    pub w_neat: f64,
    pub w_bit_balance: f64,
    pub exploration_eps: f64,
    pub stride_mode: StrideMode,
    pub batch_size: usize,
    pub rescore_top_k: usize,
    pub notes: String,
    pub proposed_by: String,
    // Dual-Regime Tier-0 evaluation metrics
    pub r4_hit_rate: f64,
    pub r4_enrichment: f64,
    pub full64_hashes_per_sec: f64,
    pub full64_blocks_verified: usize,
    pub combined_score: f64,
    pub behavior_signature: Vec<f64>,
    pub novelty_distance: f64,
    pub children_spawned: usize,
}

impl SearchPolicyProgram {
    /// Strictly enforces Tier-0 safety & stability bounds on every evolvable parameter.
    pub fn clamp_tier0_bounds(&mut self) {
        self.w_gromo = if self.w_gromo.is_finite() {
            self.w_gromo.clamp(0.0, 2.0)
        } else {
            0.5
        };
        self.w_neat = if self.w_neat.is_finite() {
            self.w_neat.clamp(0.0, 2.0)
        } else {
            0.5
        };
        self.w_bit_balance = if self.w_bit_balance.is_finite() {
            self.w_bit_balance.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.exploration_eps = if self.exploration_eps.is_finite() {
            self.exploration_eps.clamp(0.0, 0.50)
        } else {
            0.10
        };
        self.batch_size = self.batch_size.clamp(8, 64);
        self.rescore_top_k = self.rescore_top_k.clamp(1, self.batch_size);
    }

    /// Compact algorithmic specification string describing this search policy.
    pub fn code_spec(&self) -> String {
        format!(
            "score = {:.3}*(p_gromo-0.5) + {:.3}*(p_neat-0.5) + {:.3}*bit_bal | stride={} | batch={} | top_k={} | eps={:.3}",
            self.w_gromo,
            self.w_neat,
            self.w_bit_balance,
            self.stride_mode.name(),
            self.batch_size,
            self.rescore_top_k,
            self.exploration_eps
        )
    }

    /// Scores a candidate feature vector combining the GroMo/Avalanche neural core,
    /// the evolved NEAT topology, and the bit-balance/transition heuristic.
    #[inline]
    pub fn score_candidate(
        &self,
        feats: &[f64],
        gromo_model: &NeuralModel,
        neat_champ: &NeatGenome,
    ) -> f64 {
        let p_gromo = if self.w_gromo.abs() > 1e-9 {
            gromo_model
                .predict_raw(feats)
                .ok()
                .and_then(|p| p.probabilities.get(1).map(|(_, pr)| *pr))
                .unwrap_or(0.5)
        } else {
            0.5
        };
        let p_neat = if self.w_neat.abs() > 1e-9 {
            neat_champ.predict_hit_prob(feats)
        } else {
            0.5
        };
        let hamming = feats.get(32).copied().unwrap_or(0.0);
        let trans = feats.get(33).copied().unwrap_or(0.0);
        let bit_bal = 0.5 * (hamming + trans);

        let raw = self.w_gromo * (p_gromo - 0.5)
            + self.w_neat * (p_neat - 0.5)
            + self.w_bit_balance * bit_bal;
        if raw.is_finite() { raw } else { 0.0 }
    }
}

/// Outcome of attempting to admit a verified candidate program into [`ShinkaArchive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionOutcome {
    AdmittedNewBest,
    AdmittedImprovement,
    AdmittedParetoNovel,
    RejectedDuplicateBehavior,
    RejectedLowScore,
}

impl AdmissionOutcome {
    pub fn admitted(self) -> bool {
        matches!(
            self,
            Self::AdmittedNewBest | Self::AdmittedImprovement | Self::AdmittedParetoNovel
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::AdmittedNewBest => "ADMIT_BEST",
            Self::AdmittedImprovement => "ADMIT_IMPROVE",
            Self::AdmittedParetoNovel => "ADMIT_NOVEL",
            Self::RejectedDuplicateBehavior => "REJECT_DUP",
            Self::RejectedLowScore => "REJECT_LOW",
        }
    }
}

/// Multi-island evolutionary program archive inspired by `SakanaAI/ShinkaEvolve`.
#[derive(Clone, Debug)]
pub struct ShinkaArchive {
    pub num_islands: usize,
    pub islands: Vec<Vec<SearchPolicyProgram>>,
    pub novelty_threshold: f64,
    pub migrations_count: usize,
    pub rejected_duplicates: usize,
    pub rejected_low_score: usize,
    pub total_evaluated: usize,
    next_id: usize,
}

impl ShinkaArchive {
    pub fn new(num_islands: usize, novelty_threshold: f64) -> Self {
        let n = num_islands.clamp(1, 8);
        Self {
            num_islands: n,
            islands: vec![Vec::new(); n],
            novelty_threshold: novelty_threshold.max(0.02),
            migrations_count: 0,
            rejected_duplicates: 0,
            rejected_low_score: 0,
            total_evaluated: 0,
            next_id: 1,
        }
    }

    pub fn allocate_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    pub fn total_archived(&self) -> usize {
        self.islands.iter().map(Vec::len).sum()
    }

    /// Computes minimum L2 behavioral distance between `sig` and existing programs in `island_id`.
    pub fn nearest_behavior_distance(&self, island_id: usize, sig: &[f64]) -> f64 {
        let island = &self.islands[island_id % self.num_islands];
        if island.is_empty() || sig.is_empty() {
            return f64::INFINITY;
        }
        let mut min_d = f64::INFINITY;
        for prog in island {
            let d = l2_distance(sig, &prog.behavior_signature);
            if d < min_d {
                min_d = d;
            }
        }
        min_d
    }

    /// Power-Law + UCB parent sampling within `island_id`, also returning up to 2 archive
    /// inspiration programs from the island.
    pub fn sample_parent_and_inspirations(
        &mut self,
        island_id: usize,
        rng: &mut Rng,
    ) -> Option<(SearchPolicyProgram, Vec<SearchPolicyProgram>)> {
        let idx = island_id % self.num_islands;
        let island = &mut self.islands[idx];
        if island.is_empty() {
            return None;
        }

        // Rank indices descending by combined_score.
        let mut ranked: Vec<usize> = (0..island.len()).collect();
        ranked.sort_by(|&a, &b| {
            island[b]
                .combined_score
                .partial_cmp(&island[a].combined_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let total_t = (self.total_evaluated.max(1) as f64) + 2.0;
        let alpha = 1.25;
        let mut weights: Vec<f64> = Vec::with_capacity(ranked.len());
        let mut sum_w = 0.0;

        for (rank_pos, &prog_idx) in ranked.iter().enumerate() {
            let power_law = ((rank_pos + 1) as f64).powf(-alpha);
            let visits = (island[prog_idx].children_spawned as f64) + 1.0;
            let ucb = 0.30 * (total_t.ln() / visits).sqrt();
            let w = (power_law + ucb).max(1e-4);
            weights.push(w);
            sum_w += w;
        }

        let mut draw = rng.next_f64() * sum_w;
        let mut picked_pos = 0usize;
        for (pos, &w) in weights.iter().enumerate() {
            draw -= w;
            if draw <= 0.0 {
                picked_pos = pos;
                break;
            }
        }

        let parent_idx = ranked[picked_pos];
        island[parent_idx].children_spawned =
            island[parent_idx].children_spawned.saturating_add(1);
        let parent = island[parent_idx].clone();

        let mut inspirations = Vec::new();
        for &cand_idx in ranked.iter().take(4) {
            if cand_idx != parent_idx && inspirations.len() < 2 {
                inspirations.push(island[cand_idx].clone());
            }
        }
        Some((parent, inspirations))
    }

    /// Evaluates behavioral novelty and Tier-0 quality before admitting `candidate`.
    pub fn try_admit(
        &mut self,
        mut candidate: SearchPolicyProgram,
        parent_score: Option<f64>,
    ) -> AdmissionOutcome {
        self.total_evaluated = self.total_evaluated.saturating_add(1);
        let island_idx = candidate.island_id % self.num_islands;
        candidate.island_id = island_idx;

        if candidate.full64_blocks_verified == 0 || !candidate.combined_score.is_finite() {
            self.rejected_low_score = self.rejected_low_score.saturating_add(1);
            return AdmissionOutcome::RejectedLowScore;
        }

        let min_dist = self.nearest_behavior_distance(island_idx, &candidate.behavior_signature);
        candidate.novelty_distance = if min_dist.is_finite() { min_dist } else { 1.0 };

        let island = &mut self.islands[island_idx];
        if island.is_empty() {
            island.push(candidate);
            return AdmissionOutcome::AdmittedNewBest;
        }

        let best_score = island
            .iter()
            .map(|p| p.combined_score)
            .fold(f64::NEG_INFINITY, f64::max);

        // Strict behavioral novelty check: reject near-duplicates unless strictly setting a new record.
        if min_dist < self.novelty_threshold && candidate.combined_score <= best_score + 1e-3 {
            self.rejected_duplicates = self.rejected_duplicates.saturating_add(1);
            return AdmissionOutcome::RejectedDuplicateBehavior;
        }

        if candidate.combined_score > best_score + 1e-6 {
            island.push(candidate);
            return AdmissionOutcome::AdmittedNewBest;
        }

        if let Some(ps) = parent_score {
            if candidate.combined_score > ps + 1e-4 {
                island.push(candidate);
                return AdmissionOutcome::AdmittedImprovement;
            }
        }

        // Admit if Pareto-undominated on (r4_enrichment, full64_hashes_per_sec) AND behaviorally novel.
        let dominated = island.iter().any(|p| {
            p.r4_enrichment >= candidate.r4_enrichment - 1e-4
                && p.full64_hashes_per_sec >= candidate.full64_hashes_per_sec * 0.99
        });
        if !dominated && min_dist >= self.novelty_threshold {
            island.push(candidate);
            return AdmissionOutcome::AdmittedParetoNovel;
        }

        self.rejected_low_score = self.rejected_low_score.saturating_add(1);
        AdmissionOutcome::RejectedLowScore
    }

    /// Ring-migrates each island's elite champion to `(island + 1) % num_islands`,
    /// preserving cross-island diversity without duplicating identical behaviors.
    pub fn migrate_elites(&mut self) -> usize {
        if self.num_islands < 2 {
            return 0;
        }
        let elites: Vec<Option<SearchPolicyProgram>> = self
            .islands
            .iter()
            .map(|isl| {
                isl.iter()
                    .max_by(|a, b| {
                        a.combined_score
                            .partial_cmp(&b.combined_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .cloned()
            })
            .collect();

        let mut migrated = 0usize;
        for (src_idx, maybe_elite) in elites.into_iter().enumerate() {
            let Some(mut migrant) = maybe_elite else {
                continue;
            };
            let dst_idx = (src_idx + 1) % self.num_islands;
            let dist = self.nearest_behavior_distance(dst_idx, &migrant.behavior_signature);
            if dist >= self.novelty_threshold * 0.5 {
                migrant.id = self.allocate_id();
                migrant.island_id = dst_idx;
                migrant.children_spawned = 0;
                migrant.notes = format!("migrated from island {} ({})", src_idx, migrant.notes);
                self.islands[dst_idx].push(migrant);
                self.migrations_count = self.migrations_count.saturating_add(1);
                migrated += 1;
            }
        }
        migrated
    }

    /// Returns the global highest-scoring Tier-0 verified program across all islands.
    pub fn champion(&self) -> Option<&SearchPolicyProgram> {
        self.islands
            .iter()
            .flat_map(|isl| isl.iter())
            .max_by(|a, b| {
                a.combined_score
                    .partial_cmp(&b.combined_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }

    /// Serializes the full multi-island evolutionary archive to valid JSON (`shinka_archive.json`).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(8192);
        out.push_str("{\n");
        out.push_str("  \"archive_type\": \"shinka_evolve_multi_island\",\n");
        out.push_str(&format!("  \"num_islands\": {},\n", self.num_islands));
        out.push_str(&format!(
            "  \"novelty_threshold\": {:.6},\n",
            self.novelty_threshold
        ));
        out.push_str(&format!("  \"total_archived\": {},\n", self.total_archived()));
        out.push_str(&format!("  \"total_evaluated\": {},\n", self.total_evaluated));
        out.push_str(&format!("  \"migrations_count\": {},\n", self.migrations_count));
        out.push_str(&format!(
            "  \"rejected_duplicates\": {},\n",
            self.rejected_duplicates
        ));
        out.push_str(&format!(
            "  \"rejected_low_score\": {},\n",
            self.rejected_low_score
        ));
        if let Some(champ) = self.champion() {
            out.push_str(&format!("  \"champion_id\": {},\n", champ.id));
            out.push_str(&format!(
                "  \"champion_name\": \"{}\",\n",
                json_escape(&champ.name)
            ));
            out.push_str(&format!(
                "  \"champion_combined_score\": {:.6},\n",
                champ.combined_score
            ));
            out.push_str(&format!(
                "  \"champion_r4_enrichment\": {:.6},\n",
                champ.r4_enrichment
            ));
        }

        out.push_str("  \"islands\": [\n");
        for (i_idx, island) in self.islands.iter().enumerate() {
            let i_comma = if i_idx + 1 < self.islands.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"island_id\": {i_idx},\n"));
            out.push_str("      \"programs\": [\n");
            for (p_idx, p) in island.iter().enumerate() {
                let p_comma = if p_idx + 1 < island.len() { "," } else { "" };
                out.push_str("        {\n");
                out.push_str(&format!("          \"id\": {},\n", p.id));
                out.push_str(&format!("          \"generation\": {},\n", p.generation));
                match p.parent_id {
                    Some(pid) => out.push_str(&format!("          \"parent_id\": {pid},\n")),
                    None => out.push_str("          \"parent_id\": null,\n"),
                }
                out.push_str(&format!("          \"name\": \"{}\",\n", json_escape(&p.name)));
                out.push_str(&format!(
                    "          \"code_spec\": \"{}\",\n",
                    json_escape(&p.code_spec())
                ));
                out.push_str(&format!("          \"w_gromo\": {:.6},\n", p.w_gromo));
                out.push_str(&format!("          \"w_neat\": {:.6},\n", p.w_neat));
                out.push_str(&format!("          \"w_bit_balance\": {:.6},\n", p.w_bit_balance));
                out.push_str(&format!(
                    "          \"exploration_eps\": {:.6},\n",
                    p.exploration_eps
                ));
                out.push_str(&format!(
                    "          \"stride_mode\": \"{}\",\n",
                    p.stride_mode.name()
                ));
                out.push_str(&format!("          \"batch_size\": {},\n", p.batch_size));
                out.push_str(&format!("          \"rescore_top_k\": {},\n", p.rescore_top_k));
                out.push_str(&format!("          \"r4_hit_rate\": {:.6},\n", p.r4_hit_rate));
                out.push_str(&format!("          \"r4_enrichment\": {:.6},\n", p.r4_enrichment));
                out.push_str(&format!(
                    "          \"full64_hashes_per_sec\": {:.2},\n",
                    p.full64_hashes_per_sec
                ));
                out.push_str(&format!(
                    "          \"full64_blocks_verified\": {},\n",
                    p.full64_blocks_verified
                ));
                out.push_str(&format!(
                    "          \"combined_score\": {:.6},\n",
                    p.combined_score
                ));
                out.push_str(&format!(
                    "          \"novelty_distance\": {:.6},\n",
                    p.novelty_distance
                ));
                out.push_str(&format!(
                    "          \"children_spawned\": {},\n",
                    p.children_spawned
                ));
                out.push_str(&format!(
                    "          \"proposed_by\": \"{}\",\n",
                    json_escape(&p.proposed_by)
                ));
                out.push_str(&format!("          \"notes\": \"{}\"\n", json_escape(&p.notes)));
                out.push_str(&format!("        }}{p_comma}\n"));
            }
            out.push_str("      ]\n");
            out.push_str(&format!("    }}{i_comma}\n"));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }

    /// Deserializes a [`ShinkaArchive`] from JSON produced by [`ShinkaArchive::to_json`],
    /// restoring all islands, strictly bounded telemetry counters, `next_id`, and clamping
    /// every loaded [`SearchPolicyProgram`] to Tier-0 bounds.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let parse_bounded = |src: &str, key: &str, max_v: f64, default: Option<usize>| -> Result<usize, String> {
            match extract_json_number_for_key(src, key) {
                Some(v) if v.is_finite() && (0.0..=max_v).contains(&v) => Ok(v.round() as usize),
                Some(v) => Err(format!("shinka archive JSON field '{key}' out of bounds: {v}")),
                None => default.ok_or_else(|| format!("shinka archive JSON missing '{key}'")),
            }
        };

        let num_islands_f = extract_json_number_for_key(json, "num_islands")
            .ok_or_else(|| "shinka archive JSON missing 'num_islands'".to_string())?;
        if !num_islands_f.is_finite() || !(1.0..=8.0).contains(&num_islands_f) {
            return Err("shinka archive JSON has invalid or out-of-range 'num_islands'".to_string());
        }
        let num_islands = num_islands_f.round() as usize;
        let novelty_threshold = extract_json_number_for_key(json, "novelty_threshold")
            .filter(|v| v.is_finite())
            .unwrap_or(0.14)
            .clamp(0.02, 5.0);
        let migrations_count = parse_bounded(json, "migrations_count", 1_000_000_000.0, Some(0))?;
        let rejected_duplicates =
            parse_bounded(json, "rejected_duplicates", 1_000_000_000.0, Some(0))?;
        let rejected_low_score =
            parse_bounded(json, "rejected_low_score", 1_000_000_000.0, Some(0))?;
        let total_evaluated = parse_bounded(json, "total_evaluated", 1_000_000_000.0, Some(0))?;

        let islands_section = extract_json_bracket_section(json, "\"islands\"", '[', ']')
            .ok_or_else(|| "shinka archive JSON missing 'islands' array".to_string())?;
        let mut islands: Vec<Vec<SearchPolicyProgram>> = vec![Vec::new(); num_islands];
        let mut max_id = 0usize;

        for (fallback_idx, isl_obj) in split_top_level_objects(islands_section)
            .into_iter()
            .enumerate()
        {
            let island_id = parse_bounded(isl_obj, "island_id", 1_000_000.0, Some(fallback_idx))?
                % num_islands;
            let Some(progs_section) = extract_json_bracket_section(isl_obj, "\"programs\"", '[', ']')
            else {
                continue;
            };
            for p_obj in split_top_level_objects(progs_section) {
                let id = parse_bounded(p_obj, "id", 1_000_000_000.0, None)?;
                if id > max_id {
                    max_id = id;
                }
                let generation = parse_bounded(p_obj, "generation", 1_000_000.0, Some(0))?;
                let parent_id = match extract_json_number_for_key(p_obj, "parent_id") {
                    Some(v) if v.is_finite() && (0.0..=1_000_000_000.0).contains(&v) => {
                        Some(v.round() as usize)
                    }
                    Some(v) => {
                        return Err(format!("shinka program 'parent_id' out of bounds: {v}"));
                    }
                    None => None,
                };
                let name = extract_json_string_for_key(p_obj, "name")
                    .unwrap_or_else(|| format!("loaded_policy_{id}"));
                let w_gromo = extract_json_number_for_key(p_obj, "w_gromo").unwrap_or(0.5);
                let w_neat = extract_json_number_for_key(p_obj, "w_neat").unwrap_or(0.5);
                let w_bit_balance =
                    extract_json_number_for_key(p_obj, "w_bit_balance").unwrap_or(0.0);
                let exploration_eps =
                    extract_json_number_for_key(p_obj, "exploration_eps").unwrap_or(0.10);
                let stride_mode = extract_json_string_for_key(p_obj, "stride_mode")
                    .and_then(|s| StrideMode::from_str(&s))
                    .unwrap_or(StrideMode::GoldenRatioStride);
                let batch_size = parse_bounded(p_obj, "batch_size", 1024.0, Some(16))?;
                let rescore_top_k = parse_bounded(p_obj, "rescore_top_k", 1024.0, Some(4))?;
                let r4_hit_rate = extract_json_number_for_key(p_obj, "r4_hit_rate")
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.5)
                    .clamp(0.0, 1.0);
                let r4_enrichment = extract_json_number_for_key(p_obj, "r4_enrichment")
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.0, 2.5);
                let full64_hashes_per_sec =
                    extract_json_number_for_key(p_obj, "full64_hashes_per_sec")
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.0)
                        .clamp(0.0, 1e12);
                let full64_blocks_verified =
                    parse_bounded(p_obj, "full64_blocks_verified", 1_000_000_000.0, Some(0))?;
                let combined_score = extract_json_number_for_key(p_obj, "combined_score")
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0)
                    .clamp(0.0, 10.0);
                let novelty_distance = extract_json_number_for_key(p_obj, "novelty_distance")
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.0, 100.0);
                let children_spawned =
                    parse_bounded(p_obj, "children_spawned", 1_000_000_000.0, Some(0))?;
                let proposed_by = extract_json_string_for_key(p_obj, "proposed_by")
                    .unwrap_or_else(|| "loaded".to_string());
                let notes = extract_json_string_for_key(p_obj, "notes").unwrap_or_default();

                let mut prog = SearchPolicyProgram {
                    id,
                    island_id,
                    generation,
                    parent_id,
                    name,
                    w_gromo,
                    w_neat,
                    w_bit_balance,
                    exploration_eps,
                    stride_mode,
                    batch_size,
                    rescore_top_k,
                    notes,
                    proposed_by,
                    r4_hit_rate,
                    r4_enrichment,
                    full64_hashes_per_sec,
                    full64_blocks_verified,
                    combined_score,
                    behavior_signature: Vec::new(),
                    novelty_distance,
                    children_spawned,
                };
                prog.clamp_tier0_bounds();
                islands[island_id].push(prog);
            }
        }

        Ok(Self {
            num_islands,
            islands,
            novelty_threshold,
            migrations_count,
            rejected_duplicates,
            rejected_low_score,
            total_evaluated,
            next_id: max_id.saturating_add(1),
        })
    }
}

fn l2_distance(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::INFINITY;
    }
    let mut sq = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        if d.is_finite() {
            sq += d * d;
        }
    }
    sq.sqrt()
}

/// Configuration for [`ShinkaEngine`].
#[derive(Clone, Debug)]
pub struct ShinkaConfig {
    pub num_islands: usize,
    pub iterations: usize,
    pub migration_interval: usize,
    pub novelty_threshold: f64,
    pub eval_r4_batches: usize,
    pub eval_full64_diff_bits: u32,
    pub seed: u64,
}

impl Default for ShinkaConfig {
    fn default() -> Self {
        Self {
            num_islands: 2,
            iterations: 8,
            migration_interval: 3,
            novelty_threshold: 0.14,
            eval_r4_batches: 8,
            eval_full64_diff_bits: 8,
            seed: 42,
        }
    }
}

/// Trace record of one ShinkaEvolve self-improvement iteration.
#[derive(Clone, Debug)]
pub struct ShinkaIterRecord {
    pub iteration: usize,
    pub island_id: usize,
    pub program_id: usize,
    pub program_name: String,
    pub proposed_by: String,
    pub stride_mode: StrideMode,
    pub r4_enrichment: f64,
    pub full64_hashes_per_sec: f64,
    pub combined_score: f64,
    pub novelty_distance: f64,
    pub outcome: AdmissionOutcome,
}

/// Complete report returned by [`ShinkaEngine::evolve`].
#[derive(Clone, Debug)]
pub struct ShinkaEvolutionReport {
    pub archive: ShinkaArchive,
    pub champion: SearchPolicyProgram,
    pub initial_best_score: f64,
    pub final_best_score: f64,
    pub initial_best_r4_enrichment: f64,
    pub final_best_r4_enrichment: f64,
    pub llm_proposed_count: usize,
    pub history: Vec<ShinkaIterRecord>,
}

/// Precomputed fixed probe features for deterministic behavioral novelty fingerprinting.
struct BehavioralProbes {
    probe_features: Vec<Vec<f64>>,
    r4_template: BlockHeader,
    full64_template: BlockHeader,
}

impl BehavioralProbes {
    fn new(r4_template: BlockHeader, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x5414_CA01);
        let mut probe_features = Vec::with_capacity(16);
        let mut hdr = r4_template;
        for _ in 0..16 {
            // Restrict probe nonces strictly to the training/evolution half-space (MSB == 0).
            hdr.nonce = ((rng.next_u64() & 0x7fff_ffff) as u32) & 0x7fff_ffff;
            probe_features.push(encode_header_nonce_features(&hdr));
        }
        let full64_template = BlockHeader::build_candidate_template(9001, 8, seed ^ 0xF064);
        Self {
            probe_features,
            r4_template,
            full64_template,
        }
    }

    fn compute_signature(
        &self,
        prog: &SearchPolicyProgram,
        gromo_model: &NeuralModel,
        neat_champ: &NeatGenome,
    ) -> Vec<f64> {
        let mut scores: Vec<f64> = self
            .probe_features
            .iter()
            .map(|f| prog.score_candidate(f, gromo_model, neat_champ))
            .collect();

        // Standardize probe scores to capture ranking behavior independent of global scale.
        let mean = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
        let var = scores
            .iter()
            .map(|&s| {
                let d = s - mean;
                d * d
            })
            .sum::<f64>()
            / scores.len().max(1) as f64;
        let std = var.sqrt();
        for s in &mut scores {
            *s = if std > 1e-9 {
                ((*s - mean) / std).clamp(-3.0, 3.0) * 0.25
            } else {
                0.0
            };
        }

        // Append structural algorithm operating point (stride, batch size, top-k selectivity, eps).
        scores.push((prog.stride_mode.index() as f64) * 0.35);
        scores.push((prog.batch_size as f64) / 64.0);
        scores.push((prog.rescore_top_k as f64) / (prog.batch_size.max(1) as f64));
        scores.push(prog.exploration_eps * 2.0);
        scores
    }
}

/// Evaluates a candidate [`SearchPolicyProgram`] deterministically on the Dual-Regime
/// Tier-0 Verifier:
/// 1. Real reduced-round `R=4` top-k hit-rate enrichment (`sha256_header_reduced_rounds`).
/// 2. Real full 64-round Bitcoin `SHA-256d` autonomous regtest block discovery + verification.
pub fn evaluate_search_policy(
    prog: &mut SearchPolicyProgram,
    gromo_model: &NeuralModel,
    neat_champ: &NeatGenome,
    r4_template: &BlockHeader,
    full64_template: &BlockHeader,
    eval_r4_batches: usize,
    eval_full64_diff_bits: u32,
    seed: u64,
) {
    evaluate_search_policy_with_fixed_hps(
        prog,
        gromo_model,
        neat_champ,
        r4_template,
        full64_template,
        eval_r4_batches,
        eval_full64_diff_bits,
        seed,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn evaluate_search_policy_with_fixed_hps(
    prog: &mut SearchPolicyProgram,
    gromo_model: &NeuralModel,
    neat_champ: &NeatGenome,
    r4_template: &BlockHeader,
    full64_template: &BlockHeader,
    eval_r4_batches: usize,
    eval_full64_diff_bits: u32,
    seed: u64,
    fixed_full64_hps: Option<f64>,
) {
    prog.clamp_tier0_bounds();

    // Regime 1: Real reduced-round R=4 top-k hit-rate enrichment across balanced nonce quadrants
    // so sequential-stride aliasing cannot skew random baselines above 50%.
    let mut r4_rng =
        Rng::new(seed ^ 0xA4E4_0001 ^ (prog.stride_mode.index() as u64).wrapping_mul(17));
    let base_r4 = (seed as u32).wrapping_mul(2_654_435_761).wrapping_add(7_919);
    let mut r4_hits = 0usize;
    let mut r4_verified = 0usize;
    let mut seen_r4: HashSet<u32> = HashSet::new();

    for batch_idx in 0..eval_r4_batches.max(4) {
        // Alternate bit-7 / quadrant phase per batch deterministically so all 32-bit regions
        // are fairly represented regardless of stride geometry.
        let batch_base = base_r4
            .wrapping_add((batch_idx as u32).wrapping_mul(0x9E37_79B9))
            ^ (((batch_idx as u32) & 1) << 7);
        let mut r4_step = 0u32;
        let r4_anchor = batch_base;
        let mut cands: Vec<(u32, f64)> = Vec::with_capacity(prog.batch_size);
        let mut guard = 0usize;
        while cands.len() < prog.batch_size && guard < prog.batch_size * 8 {
            guard += 1;
            // Enforce strict training/evolution nonce half-space (MSB == 0) so evolution
            // NEVER touches unseen holdout nonces (MSB == 1).
            let nonce = prog.stride_mode.next_nonce(batch_base, r4_step, r4_anchor) & 0x7fff_ffff;
            r4_step = r4_step.wrapping_add(1);
            if !seen_r4.insert(nonce) {
                continue;
            }
            let mut hdr = *r4_template;
            hdr.nonce = nonce;
            let feats = encode_header_nonce_features(&hdr);
            let sc = prog.score_candidate(&feats, gromo_model, neat_champ);
            cands.push((nonce, sc));
        }

        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if r4_rng.next_f64() < prog.exploration_eps && cands.len() > 1 {
            let pick = 1 + r4_rng.usize_range(cands.len() - 1);
            cands.swap(0, pick);
        }

        for &(nonce, _) in cands.iter().take(prog.rescore_top_k) {
            let mut hdr = *r4_template;
            hdr.nonce = nonce;
            let digest = sha256_header_reduced_rounds(&hdr.serialize_80(), 4);
            r4_verified += 1;
            if (digest[0] & 0x80) == 0 {
                r4_hits += 1;
            }
        }
    }

    let r4_hit_rate = if r4_verified > 0 {
        r4_hits as f64 / r4_verified as f64
    } else {
        0.5
    };
    let r4_enrichment = r4_hit_rate / 0.5;

    // Regime 2: Real full 64-round Bitcoin SHA-256d autonomous regtest discovery & verification.
    let diff = eval_full64_diff_bits.clamp(6, 12);
    let mut template = *full64_template;
    template.bits = crate::btc_pow::compact_bits_for_leading_zeros(diff);
    let target_be = compact_bits_to_target(template.bits).expect("valid regtest target");

    let t0 = Instant::now();
    let mut f64_rng = Rng::new(seed ^ 0xF064_0009);
    let base_f64 = (seed as u32).wrapping_mul(1_597_334_677).wrapping_add(101);
    let mut step_f64 = 0u32;
    let mut anchor_f64 = base_f64;
    let mut attempts = 0u64;
    let mut blocks_verified = 0usize;
    let max_attempts = (1u64 << diff).saturating_mul(24).max(2048);

    'full64_loop: while attempts < max_attempts {
        let mut cands: Vec<(u32, f64)> = Vec::with_capacity(prog.batch_size);
        for _ in 0..prog.batch_size {
            let nonce = prog.stride_mode.next_nonce(base_f64, step_f64, anchor_f64);
            step_f64 = step_f64.wrapping_add(1);
            let mut hdr = template;
            hdr.nonce = nonce;
            let feats = encode_header_nonce_features(&hdr);
            let sc = prog.score_candidate(&feats, gromo_model, neat_champ);
            cands.push((nonce, sc));
        }

        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some(&(best_n, _)) = cands.first() {
            anchor_f64 = best_n;
        }
        if f64_rng.next_f64() < prog.exploration_eps && cands.len() > 1 {
            let pick = 1 + f64_rng.usize_range(cands.len() - 1);
            cands.swap(0, pick);
        }

        for &(nonce, _) in cands.iter().take(prog.rescore_top_k) {
            attempts += 1;
            let mut hdr = template;
            hdr.nonce = nonce;
            let h = hdr.pow_hash();
            if BlockHeader::leading_zero_bits_display(&h) >= diff
                && hash_meets_be_target(&h, &target_be)
                && hdr.meets_compact_target()
            {
                blocks_verified += 1;
                if blocks_verified >= 2 || attempts >= (1u64 << diff) {
                    break 'full64_loop;
                }
            }
            if attempts >= max_attempts {
                break 'full64_loop;
            }
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let full64_hps = match fixed_full64_hps {
        Some(h) if h.is_finite() && h > 0.0 => h,
        _ => attempts as f64 / elapsed_s,
    };

    // Combined Dual-Regime score balancing R=4 neural enrichment and full-64 throughput + verification.
    let throughput_score = (1.0 + full64_hps / 25_000.0).ln().clamp(0.0, 4.0);
    let verified_bonus = if blocks_verified >= 1 { 0.25 } else { 0.0 };
    let combined = 0.65 * r4_enrichment + 0.20 * throughput_score + verified_bonus;

    prog.r4_hit_rate = r4_hit_rate;
    prog.r4_enrichment = r4_enrichment;
    prog.full64_hashes_per_sec = full64_hps;
    prog.full64_blocks_verified = blocks_verified;
    prog.combined_score = if combined.is_finite() { combined } else { 0.0 };
}

/// Evaluates a [`SearchPolicyProgram`] strictly on the **Independent Unseen Nonce Half-Space**
/// where every tested nonce satisfies `(nonce & 0x8000_0000) != 0`, guaranteeing mathematical
/// zero-overlap disjointness from training/evolution nonces `(nonce & 0x7fff_ffff)`.
///
/// Returns `(unseen_hit_rate, unseen_enrichment)`.
pub fn evaluate_policy_on_unseen_nonces(
    prog: &SearchPolicyProgram,
    gromo_model: &NeuralModel,
    neat_champ: &NeatGenome,
    template: &BlockHeader,
    unseen_batches: usize,
    seed: u64,
) -> (f64, f64) {
    let mut clamped = prog.clone();
    clamped.clamp_tier0_bounds();

    let mut r4_rng = Rng::new(
        seed ^ 0xD00D_8000_0001 ^ (clamped.stride_mode.index() as u64).wrapping_mul(31),
    );
    let base_r4 = ((seed as u32).wrapping_mul(1_597_334_677).wrapping_add(13_337)) | 0x8000_0000;
    let mut r4_hits = 0usize;
    let mut r4_verified = 0usize;
    let mut seen_r4: HashSet<u32> = HashSet::new();

    for batch_idx in 0..unseen_batches.max(4) {
        let batch_base = (base_r4
            .wrapping_add((batch_idx as u32).wrapping_mul(0x9E37_79B9))
            ^ (((batch_idx as u32) & 1) << 7))
            | 0x8000_0000;
        let mut r4_step = 0u32;
        let r4_anchor = batch_base;
        let mut cands: Vec<(u32, f64)> = Vec::with_capacity(clamped.batch_size);
        let mut guard = 0usize;
        while cands.len() < clamped.batch_size && guard < clamped.batch_size * 8 {
            guard += 1;
            let nonce =
                clamped.stride_mode.next_nonce(batch_base, r4_step, r4_anchor) | 0x8000_0000;
            r4_step = r4_step.wrapping_add(1);
            debug_assert!((nonce & 0x8000_0000) != 0);
            if !seen_r4.insert(nonce) {
                continue;
            }
            let mut hdr = *template;
            hdr.nonce = nonce;
            let feats = encode_header_nonce_features(&hdr);
            let sc = clamped.score_candidate(&feats, gromo_model, neat_champ);
            cands.push((nonce, sc));
        }

        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if r4_rng.next_f64() < clamped.exploration_eps && cands.len() > 1 {
            let pick = 1 + r4_rng.usize_range(cands.len() - 1);
            cands.swap(0, pick);
        }

        for &(nonce, _) in cands.iter().take(clamped.rescore_top_k) {
            debug_assert!((nonce & 0x8000_0000) != 0);
            let mut hdr = *template;
            hdr.nonce = nonce;
            let digest = sha256_header_reduced_rounds(&hdr.serialize_80(), 4);
            r4_verified += 1;
            if (digest[0] & 0x80) == 0 {
                r4_hits += 1;
            }
        }
    }

    let hit_rate = if r4_verified > 0 {
        r4_hits as f64 / r4_verified as f64
    } else {
        0.5
    };
    let enrichment = hit_rate / 0.5;
    (hit_rate, enrichment)
}

/// Evaluates a [`SearchPolicyProgram`] strictly inside the **Inner-Validation Nonce Half-Space**
/// where every tested nonce satisfies `(nonce & 0x8000_0000) == 0`, guaranteeing zero peeking
/// at independent unseen holdout nonces (`MSB == 1`) during selection and promotion ratcheting.
pub fn evaluate_policy_on_inner_val_nonces(
    prog: &SearchPolicyProgram,
    gromo_model: &NeuralModel,
    neat_champ: &NeatGenome,
    template: &BlockHeader,
    val_batches: usize,
    seed: u64,
) -> (f64, f64) {
    let mut clamped = prog.clone();
    clamped.clamp_tier0_bounds();

    let mut r4_rng = Rng::new(
        seed ^ 0x1A1A_7000_0001 ^ (clamped.stride_mode.index() as u64).wrapping_mul(29),
    );
    let base_r4 = ((seed as u32).wrapping_mul(2_246_822_519).wrapping_add(31_337)) & 0x7fff_ffff;
    let mut r4_hits = 0usize;
    let mut r4_verified = 0usize;
    let mut seen_r4: HashSet<u32> = HashSet::new();

    for batch_idx in 0..val_batches.max(4) {
        let batch_base = (base_r4
            .wrapping_add((batch_idx as u32).wrapping_mul(0x9E37_79B9))
            ^ (((batch_idx as u32) & 1) << 7))
            & 0x7fff_ffff;
        let mut r4_step = 0u32;
        let r4_anchor = batch_base;
        let mut cands: Vec<(u32, f64)> = Vec::with_capacity(clamped.batch_size);
        let mut guard = 0usize;
        while cands.len() < clamped.batch_size && guard < clamped.batch_size * 8 {
            guard += 1;
            let nonce =
                clamped.stride_mode.next_nonce(batch_base, r4_step, r4_anchor) & 0x7fff_ffff;
            r4_step = r4_step.wrapping_add(1);
            debug_assert!((nonce & 0x8000_0000) == 0);
            if !seen_r4.insert(nonce) {
                continue;
            }
            let mut hdr = *template;
            hdr.nonce = nonce;
            let feats = encode_header_nonce_features(&hdr);
            let sc = clamped.score_candidate(&feats, gromo_model, neat_champ);
            cands.push((nonce, sc));
        }

        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if r4_rng.next_f64() < clamped.exploration_eps && cands.len() > 1 {
            let pick = 1 + r4_rng.usize_range(cands.len() - 1);
            cands.swap(0, pick);
        }

        for &(nonce, _) in cands.iter().take(clamped.rescore_top_k) {
            debug_assert!((nonce & 0x8000_0000) == 0);
            let mut hdr = *template;
            hdr.nonce = nonce;
            let digest = sha256_header_reduced_rounds(&hdr.serialize_80(), 4);
            r4_verified += 1;
            if (digest[0] & 0x80) == 0 {
                r4_hits += 1;
            }
        }
    }

    let hit_rate = if r4_verified > 0 {
        r4_hits as f64 / r4_verified as f64
    } else {
        0.5
    };
    let enrichment = hit_rate / 0.5;
    (hit_rate, enrichment)
}

#[inline]
fn hash_meets_be_target(hash_internal: &[u8; 32], target_be: &[u8; 32]) -> bool {
    for i in 0..32 {
        let h = hash_internal[31 - i];
        let t = target_be[i];
        if h < t {
            return true;
        }
        if h > t {
            return false;
        }
    }
    true
}

fn shinka_llm_routes() -> Vec<ModelRoute> {
    let nim = NimModels::from_env();
    let th = TokenHarborModels::from_env();
    vec![
        ModelRoute::new(ProviderId::NvidiaNim, nim.ultra),
        ModelRoute::new(ProviderId::NvidiaNim, nim.kimi),
        ModelRoute::new(ProviderId::TokenHarbor, th.coder_free),
        ModelRoute::new(ProviderId::TokenHarbor, th.audit_free),
    ]
}

fn propose_mutated_policy_llm(
    parent: &SearchPolicyProgram,
    inspirations: &[SearchPolicyProgram],
    recent_history: &[ShinkaIterRecord],
    iter: usize,
    new_id: usize,
    generation: usize,
    pool: &ProviderPool,
) -> Option<SearchPolicyProgram> {
    if !pool.llm_enabled || !pool.has_any_cloud_key() {
        return None;
    }

    let sys = "You are ShinkaEvolve Algorithmic Mutator for Bitcoin PoW nonce search. \
               Propose a NOVEL mutated SearchPolicyProgram maximizing combined_score = 0.65*r4_enrichment + 0.20*ln(1+hps/25000) + 0.25*verified. \
               Key domain insights: \
               (1) Each batch scores batch_size nonces with GroMo+NEAT and hashes only top rescore_top_k; selective filtering (rescore_top_k 2..8 out of batch_size 16..48, strong w_neat/w_gromo 0.4..1.8, low eps 0.0..0.15) boosts r4_enrichment. \
               (2) Stride physics: Sequential and GrayCode only flip low nonce bits (0..5) inside a batch, leaving high active SHA-256 bits (e.g. bit 24) frozen per batch so enrichment stalls near 1.0-1.2x; GoldenRatioStride and XorShiftJump disperse all 32 nonce bits within every batch, enabling 1.8-2.0x r4_enrichment! \
               (3) Never repeat a previously tried spec (duplicates are rejected). Reply ONLY with compact JSON: \
               {\"name\":\"short\",\"w_gromo\":0.0..2.0,\"w_neat\":0.0..2.0,\"w_bit_balance\":-1.0..1.0,\
               \"exploration_eps\":0.0..0.5,\"stride_mode\":\"Sequential|GrayCode|XorShiftJump|BitFlipLocal|GoldenRatioStride\",\
               \"batch_size\":8..64,\"rescore_top_k\":1..64,\"notes\":\"short\"}";

    let insp_str: String = inspirations
        .iter()
        .map(|p| {
            format!(
                "[{} score={:.3} r4={:.2}x hps={:.0} spec=({})]",
                p.name, p.combined_score, p.r4_enrichment, p.full64_hashes_per_sec, p.code_spec()
            )
        })
        .collect::<Vec<_>>()
        .join("; ");

    let hist_str: String = recent_history
        .iter()
        .rev()
        .take(5)
        .map(|r| {
            format!(
                "(iter={} {} stride={} score={:.3} r4={:.2}x hps={:.0} {:?})",
                r.iteration,
                r.program_name,
                r.stride_mode.name(),
                r.combined_score,
                r.r4_enrichment,
                r.full64_hashes_per_sec,
                r.outcome
            )
        })
        .collect::<Vec<_>>()
        .join("; ");

    let usr = format!(
        "iter={} | parent: name={} score={:.4} r4_enrich={:.3}x hps={:.0} spec=({}) | inspirations: {} | recent_evals: {}",
        iter + 1,
        parent.name,
        parent.combined_score,
        parent.r4_enrichment,
        parent.full64_hashes_per_sec,
        parent.code_spec(),
        if insp_str.is_empty() { "none" } else { &insp_str },
        if hist_str.is_empty() { "none" } else { &hist_str }
    );

    let routes = shinka_llm_routes();
    let resp = pool.request_with_failover(&routes, sys, &usr, 220, 0.55)?;
    let content = &resp.content;

    let name = extract_json_string_for_key(content, "name")
        .unwrap_or_else(|| format!("shinka_llm_g{generation}_{new_id}"));
    let w_gromo = extract_json_number_for_key(content, "w_gromo").unwrap_or(parent.w_gromo);
    let w_neat = extract_json_number_for_key(content, "w_neat").unwrap_or(parent.w_neat);
    let w_bit_balance =
        extract_json_number_for_key(content, "w_bit_balance").unwrap_or(parent.w_bit_balance);
    let exploration_eps =
        extract_json_number_for_key(content, "exploration_eps").unwrap_or(parent.exploration_eps);
    let stride_mode = extract_json_string_for_key(content, "stride_mode")
        .and_then(|s| StrideMode::from_str(&s))
        .unwrap_or(parent.stride_mode);
    let batch_size = extract_json_number_for_key(content, "batch_size")
        .map(|v| v.round() as usize)
        .unwrap_or(parent.batch_size);
    let rescore_top_k = extract_json_number_for_key(content, "rescore_top_k")
        .map(|v| v.round() as usize)
        .unwrap_or(parent.rescore_top_k);
    let notes = extract_json_string_for_key(content, "notes")
        .unwrap_or_else(|| "cloud LLM policy mutation".to_string());

    let mut child = SearchPolicyProgram {
        id: new_id,
        island_id: parent.island_id,
        generation,
        parent_id: Some(parent.id),
        name,
        w_gromo,
        w_neat,
        w_bit_balance,
        exploration_eps,
        stride_mode,
        batch_size,
        rescore_top_k,
        notes,
        proposed_by: resp.route_used.label(),
        r4_hit_rate: 0.0,
        r4_enrichment: 0.0,
        full64_hashes_per_sec: 0.0,
        full64_blocks_verified: 0,
        combined_score: 0.0,
        behavior_signature: Vec::new(),
        novelty_distance: 0.0,
        children_spawned: 0,
    };
    child.clamp_tier0_bounds();
    Some(child)
}

fn propose_mutated_policy_offline(
    parent: &SearchPolicyProgram,
    inspirations: &[SearchPolicyProgram],
    new_id: usize,
    generation: usize,
    iter: usize,
    rng: &mut Rng,
) -> SearchPolicyProgram {
    let mut child = parent.clone();
    child.id = new_id;
    child.generation = generation;
    child.parent_id = Some(parent.id);
    child.children_spawned = 0;
    child.proposed_by = "local-tcb-shinka".to_string();

    // Blend with an inspiration program 40% of the time for cross-lineage recombination.
    if let Some(insp) = inspirations.first() {
        if rng.next_f64() < 0.40 {
            let alpha = rng.uniform(0.25, 0.65);
            child.w_gromo = (1.0 - alpha) * child.w_gromo + alpha * insp.w_gromo;
            child.w_neat = (1.0 - alpha) * child.w_neat + alpha * insp.w_neat;
            child.w_bit_balance =
                (1.0 - alpha) * child.w_bit_balance + alpha * insp.w_bit_balance;
            child.exploration_eps =
                (1.0 - alpha) * child.exploration_eps + alpha * insp.exploration_eps;
        }
    }

    // Cycle across distinct evolutionary operators for high behavioral diversity.
    let mode_tag = match iter % 5 {
        0 => {
            // Focus on neural consensus (GroMo + NEAT) with tighter top-k selectivity.
            child.w_gromo = (child.w_gromo + rng.uniform(0.25, 0.75)).clamp(0.0, 2.0);
            child.w_neat = (child.w_neat + rng.uniform(0.15, 0.65)).clamp(0.0, 2.0);
            child.w_bit_balance *= 0.35;
            child.exploration_eps = (child.exploration_eps * 0.55).clamp(0.0, 0.25);
            child.batch_size = [24, 32, 48, 64][rng.usize_range(4)];
            child.rescore_top_k = (child.batch_size / 6).max(2);
            "neural_focus"
        }
        1 => {
            // Switch stride geometry + balanced neural/throughput tradeoff.
            let all_strides = StrideMode::all();
            let mut next_s = all_strides[(parent.stride_mode.index() + 1 + rng.usize_range(4)) % 5];
            if next_s == parent.stride_mode {
                next_s = all_strides[(parent.stride_mode.index() + 1) % 5];
            }
            child.stride_mode = next_s;
            child.w_gromo = (child.w_gromo + rng.normal() * 0.35).clamp(0.1, 2.0);
            child.w_neat = (child.w_neat + rng.normal() * 0.35).clamp(0.05, 2.0);
            child.batch_size = [16, 24, 32, 40][rng.usize_range(4)];
            child.rescore_top_k = (child.batch_size / 3).max(3);
            "stride_shift"
        }
        2 => {
            // High-throughput Pareto explorer (higher top-k/batch ratio + GoldenRatio/GrayCode).
            child.stride_mode = if rng.next_f64() < 0.5 {
                StrideMode::GoldenRatioStride
            } else {
                StrideMode::GrayCode
            };
            child.w_gromo = (child.w_gromo + rng.uniform(0.1, 0.5)).clamp(0.2, 2.0);
            child.w_neat = (child.w_neat * 0.5 + rng.uniform(0.0, 0.4)).clamp(0.0, 2.0);
            child.batch_size = [12, 16, 20, 24][rng.usize_range(4)];
            child.rescore_top_k = ((child.batch_size * 2) / 3).max(4);
            child.exploration_eps = rng.uniform(0.02, 0.14);
            "throughput_pareto"
        }
        3 => {
            // Sharp NEAT-led bit-feature exploitation with BitFlipLocal neighborhood search.
            child.stride_mode = StrideMode::BitFlipLocal;
            child.w_neat = (child.w_neat + rng.uniform(0.35, 0.90)).clamp(0.2, 2.0);
            child.w_gromo = (child.w_gromo + rng.uniform(0.15, 0.55)).clamp(0.2, 2.0);
            child.w_bit_balance = rng.uniform(-0.2, 0.2);
            child.exploration_eps = rng.uniform(0.0, 0.08);
            child.batch_size = [24, 32, 48][rng.usize_range(3)];
            child.rescore_top_k = [2, 3, 4, 6][rng.usize_range(4)];
            "neat_bitflip"
        }
        _ => {
            // Fine Gaussian refinement around the parent elite.
            child.w_gromo += rng.normal() * 0.25;
            child.w_neat += rng.normal() * 0.25;
            child.w_bit_balance += rng.normal() * 0.15;
            child.exploration_eps += rng.normal() * 0.05;
            let all_strides = StrideMode::all();
            if rng.next_f64() < 0.45 {
                child.stride_mode = all_strides[rng.usize_range(all_strides.len())];
            }
            let delta_b: isize = [-8, -4, 0, 4, 8][rng.usize_range(5)];
            child.batch_size = (child.batch_size as isize + delta_b).clamp(8, 64) as usize;
            let delta_k: isize = [-3, -1, 0, 1, 2][rng.usize_range(5)];
            child.rescore_top_k =
                (child.rescore_top_k as isize + delta_k).clamp(1, child.batch_size as isize) as usize;
            "elite_refine"
        }
    };

    child.clamp_tier0_bounds();
    child.name = format!(
        "{}_{}_g{}",
        mode_tag,
        child.stride_mode.name().to_ascii_lowercase(),
        generation
    );
    child.notes = format!(
        "evolved via {} from parent #{} (batch={}, top_k={}, eps={:.2})",
        mode_tag, parent.id, child.batch_size, child.rescore_top_k, child.exploration_eps
    );
    child
}

/// Multi-island ShinkaEvolve self-improvement engine.
pub struct ShinkaEngine {
    pub cfg: ShinkaConfig,
    pub fixed_full64_hps: Option<f64>,
}

impl ShinkaEngine {
    pub fn new(cfg: ShinkaConfig) -> Self {
        Self {
            cfg,
            fixed_full64_hps: None,
        }
    }

    /// Optional deterministic full-64 throughput override for reproducible test harnesses.
    pub fn with_fixed_full64_hps(mut self, hps: Option<f64>) -> Self {
        self.fixed_full64_hps = hps;
        self
    }

    /// Runs the iterative multi-island algorithmic self-improvement loop over
    /// `SearchPolicyProgram` policies, evaluating every candidate on the Dual-Regime
    /// Tier-0 Verifier (`R=4` enrichment + full 64-round `SHA-256d` regtest discovery).
    pub fn evolve(
        &self,
        gromo_model: &NeuralModel,
        neat_champ: &NeatGenome,
        r4_template: &BlockHeader,
        pool: &ProviderPool,
    ) -> ShinkaEvolutionReport {
        let rng = Rng::new(self.cfg.seed ^ 0x5414_EA01_0009);
        let probes = BehavioralProbes::new(*r4_template, self.cfg.seed);
        let num_islands = self.cfg.num_islands.clamp(1, 8);
        let mut archive = ShinkaArchive::new(num_islands, self.cfg.novelty_threshold);

        // Seed each island with a distinct baseline policy (deliberately conservative/unoptimized
        // so iterative evolution must discover better weighting, selectivity, and strides).
        for island_idx in 0..num_islands {
            let id = archive.allocate_id();
            let mut seed_prog = match island_idx % 4 {
                0 => SearchPolicyProgram {
                    id,
                    island_id: island_idx,
                    generation: 0,
                    parent_id: None,
                    name: format!("baseline_seq_i{island_idx}"),
                    w_gromo: 0.05,
                    w_neat: 0.05,
                    w_bit_balance: 0.65,
                    exploration_eps: 0.45,
                    stride_mode: StrideMode::Sequential,
                    batch_size: 16,
                    rescore_top_k: 16,
                    notes: "seed baseline: sequential unselective heuristic".to_string(),
                    proposed_by: "seed-baseline".to_string(),
                    r4_hit_rate: 0.0,
                    r4_enrichment: 0.0,
                    full64_hashes_per_sec: 0.0,
                    full64_blocks_verified: 0,
                    combined_score: 0.0,
                    behavior_signature: Vec::new(),
                    novelty_distance: 1.0,
                    children_spawned: 0,
                },
                1 => SearchPolicyProgram {
                    id,
                    island_id: island_idx,
                    generation: 0,
                    parent_id: None,
                    name: format!("baseline_gray_i{island_idx}"),
                    w_gromo: 0.10,
                    w_neat: 0.10,
                    w_bit_balance: -0.50,
                    exploration_eps: 0.40,
                    stride_mode: StrideMode::GrayCode,
                    batch_size: 20,
                    rescore_top_k: 18,
                    notes: "seed baseline: gray-code broad verification".to_string(),
                    proposed_by: "seed-baseline".to_string(),
                    r4_hit_rate: 0.0,
                    r4_enrichment: 0.0,
                    full64_hashes_per_sec: 0.0,
                    full64_blocks_verified: 0,
                    combined_score: 0.0,
                    behavior_signature: Vec::new(),
                    novelty_distance: 1.0,
                    children_spawned: 0,
                },
                2 => SearchPolicyProgram {
                    id,
                    island_id: island_idx,
                    generation: 0,
                    parent_id: None,
                    name: format!("baseline_xor_i{island_idx}"),
                    w_gromo: 0.10,
                    w_neat: 0.35,
                    w_bit_balance: 0.40,
                    exploration_eps: 0.30,
                    stride_mode: StrideMode::XorShiftJump,
                    batch_size: 24,
                    rescore_top_k: 18,
                    notes: "seed baseline: xorshift exploratory seed".to_string(),
                    proposed_by: "seed-baseline".to_string(),
                    r4_hit_rate: 0.0,
                    r4_enrichment: 0.0,
                    full64_hashes_per_sec: 0.0,
                    full64_blocks_verified: 0,
                    combined_score: 0.0,
                    behavior_signature: Vec::new(),
                    novelty_distance: 1.0,
                    children_spawned: 0,
                },
                _ => SearchPolicyProgram {
                    id,
                    island_id: island_idx,
                    generation: 0,
                    parent_id: None,
                    name: format!("baseline_golden_i{island_idx}"),
                    w_gromo: 0.25,
                    w_neat: 0.10,
                    w_bit_balance: -0.35,
                    exploration_eps: 0.38,
                    stride_mode: StrideMode::GoldenRatioStride,
                    batch_size: 16,
                    rescore_top_k: 12,
                    notes: "seed baseline: golden-ratio stride seed".to_string(),
                    proposed_by: "seed-baseline".to_string(),
                    r4_hit_rate: 0.0,
                    r4_enrichment: 0.0,
                    full64_hashes_per_sec: 0.0,
                    full64_blocks_verified: 0,
                    combined_score: 0.0,
                    behavior_signature: Vec::new(),
                    novelty_distance: 1.0,
                    children_spawned: 0,
                },
            };

            evaluate_search_policy_with_fixed_hps(
                &mut seed_prog,
                gromo_model,
                neat_champ,
                &probes.r4_template,
                &probes.full64_template,
                self.cfg.eval_r4_batches,
                self.cfg.eval_full64_diff_bits,
                self.cfg.seed,
                self.fixed_full64_hps,
            );
            seed_prog.behavior_signature =
                probes.compute_signature(&seed_prog, gromo_model, neat_champ);
            archive.try_admit(seed_prog, None);
        }

        self.run_archive_iterations(archive, probes, gromo_model, neat_champ, pool, rng)
    }

    /// Continues multi-island ShinkaEvolve search directly from an optional persisted
    /// [`ShinkaArchive`].
    ///
    /// When `initial_archive` is `None` or contains no archived programs, delegates cleanly
    /// to [`ShinkaEngine::evolve`]. Otherwise recomputes behavioral novelty signatures for
    /// all archived programs against the current `gromo_model` and `neat_champ`, records
    /// `initial_best_score` from the loaded archive champion, and continues parent sampling,
    /// mutation, Dual-Regime Tier-0 evaluation, novelty filtering, and periodic migration.
    pub fn evolve_continuing(
        &self,
        initial_archive: Option<ShinkaArchive>,
        gromo_model: &NeuralModel,
        neat_champ: &NeatGenome,
        r4_template: &BlockHeader,
        pool: &ProviderPool,
    ) -> ShinkaEvolutionReport {
        let Some(mut archive) = initial_archive else {
            return self.evolve(gromo_model, neat_champ, r4_template, pool);
        };
        if archive.total_archived() == 0 {
            return self.evolve(gromo_model, neat_champ, r4_template, pool);
        }

        let probes = BehavioralProbes::new(*r4_template, self.cfg.seed);
        archive.novelty_threshold = self.cfg.novelty_threshold.max(0.02);

        // Recompute behavioral novelty signatures against the current evolved neural cores.
        for island in &mut archive.islands {
            for prog in island.iter_mut() {
                prog.clamp_tier0_bounds();
                prog.behavior_signature = probes.compute_signature(prog, gromo_model, neat_champ);
            }
        }

        // Mix archive evaluation history into the RNG seed so continuation explores fresh mutations.
        let rng = Rng::new(
            self.cfg.seed
                ^ 0x5414_C047_0010
                ^ (archive.total_evaluated as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        self.run_archive_iterations(archive, probes, gromo_model, neat_champ, pool, rng)
    }

    fn run_archive_iterations(
        &self,
        mut archive: ShinkaArchive,
        probes: BehavioralProbes,
        gromo_model: &NeuralModel,
        neat_champ: &NeatGenome,
        pool: &ProviderPool,
        mut rng: Rng,
    ) -> ShinkaEvolutionReport {
        let num_islands = archive.num_islands.max(1);
        let initial_champ = archive
            .champion()
            .expect("archive contains at least one program")
            .clone();
        let initial_best_score = initial_champ.combined_score;
        let initial_best_r4_enrichment = initial_champ.r4_enrichment;

        let mut history = Vec::with_capacity(self.cfg.iterations);
        let mut llm_proposed_count = 0usize;
        let mig_interval = self.cfg.migration_interval.max(2);

        for iter in 0..self.cfg.iterations {
            let mut island_idx = iter % num_islands;
            if archive.islands[island_idx].is_empty() {
                if let Some(non_empty) = archive.islands.iter().position(|isl| !isl.is_empty()) {
                    island_idx = non_empty;
                } else {
                    continue;
                }
            }
            let Some((parent, inspirations)) =
                archive.sample_parent_and_inspirations(island_idx, &mut rng)
            else {
                continue;
            };
            let new_id = archive.allocate_id();
            let gen = parent.generation + 1;

            let mut candidate = if let Some(llm_cand) =
                propose_mutated_policy_llm(&parent, &inspirations, &history, iter, new_id, gen, pool)
            {
                llm_proposed_count += 1;
                llm_cand
            } else {
                propose_mutated_policy_offline(&parent, &inspirations, new_id, gen, iter, &mut rng)
            };

            evaluate_search_policy_with_fixed_hps(
                &mut candidate,
                gromo_model,
                neat_champ,
                &probes.r4_template,
                &probes.full64_template,
                self.cfg.eval_r4_batches,
                self.cfg.eval_full64_diff_bits,
                self.cfg.seed,
                self.fixed_full64_hps,
            );
            candidate.behavior_signature =
                probes.compute_signature(&candidate, gromo_model, neat_champ);

            let rec_id = candidate.id;
            let rec_name = candidate.name.clone();
            let rec_by = candidate.proposed_by.clone();
            let rec_stride = candidate.stride_mode;
            let rec_r4 = candidate.r4_enrichment;
            let rec_hps = candidate.full64_hashes_per_sec;
            let rec_score = candidate.combined_score;
            let rec_nov = archive
                .nearest_behavior_distance(island_idx, &candidate.behavior_signature);

            let outcome = archive.try_admit(candidate, Some(parent.combined_score));

            history.push(ShinkaIterRecord {
                iteration: iter + 1,
                island_id: island_idx,
                program_id: rec_id,
                program_name: rec_name,
                proposed_by: rec_by,
                stride_mode: rec_stride,
                r4_enrichment: rec_r4,
                full64_hashes_per_sec: rec_hps,
                combined_score: rec_score,
                novelty_distance: if rec_nov.is_finite() { rec_nov } else { 1.0 },
                outcome,
            });

            if num_islands >= 2 && (iter + 1) % mig_interval == 0 {
                archive.migrate_elites();
            }
        }

        let champion = archive
            .champion()
            .expect("archive always retains baseline or evolved champion")
            .clone();

        ShinkaEvolutionReport {
            final_best_score: champion.combined_score,
            final_best_r4_enrichment: champion.r4_enrichment,
            initial_best_score,
            initial_best_r4_enrichment,
            llm_proposed_count,
            archive,
            champion,
            history,
        }
    }
}

/// Runs the winning evolved [`SearchPolicyProgram`] (combining `gromo_model`, `neat_champ`,
/// and `policy.stride_mode`) to autonomously discover `num_blocks` bit-for-bit verified
/// full 64-round Bitcoin regtest PoW blocks at `difficulty_bits`, benchmarked head-to-head
/// against a sequential SHA-256d brute-force baseline on the exact same templates.
pub fn mine_blocks_with_evolved_policy(
    policy: &SearchPolicyProgram,
    gromo_model: &NeuralModel,
    neat_champ: &NeatGenome,
    difficulty_bits: u32,
    num_blocks: usize,
    seed: u64,
) -> (Vec<DiscoveredBlock>, f64, f64, f64, f64) {
    mine_blocks_with_evolved_policy_at_base_height(
        policy,
        gromo_model,
        neat_champ,
        difficulty_bits,
        num_blocks,
        1,
        seed,
    )
}

/// Variant of [`mine_blocks_with_evolved_policy`] mining fresh candidate block headers
/// starting at `base_height` (`base_height, base_height + 1, ...`) for independent
/// per-generation unseen regtest verification.
pub fn mine_blocks_with_evolved_policy_at_base_height(
    policy: &SearchPolicyProgram,
    gromo_model: &NeuralModel,
    neat_champ: &NeatGenome,
    difficulty_bits: u32,
    num_blocks: usize,
    base_height: u32,
    seed: u64,
) -> (Vec<DiscoveredBlock>, f64, f64, f64, f64) {
    let diff = difficulty_bits.clamp(4, 20);
    let blocks_count = num_blocks.max(1);
    let mut discovered = Vec::with_capacity(blocks_count);

    let mut total_ai_attempts = 0u64;
    let mut total_ai_secs = 0.0f64;
    let mut total_bf_attempts = 0u64;
    let mut total_bf_secs = 0.0f64;

    let batch_size = policy.batch_size.clamp(8, 64);
    let top_k = policy.rescore_top_k.clamp(1, batch_size);

    for block_idx in 0..blocks_count {
        let height = base_height.saturating_add(block_idx as u32);
        let template = BlockHeader::build_candidate_template(height, diff, seed ^ 0xE701_0009);
        let target_be = compact_bits_to_target(template.bits)
            .expect("compact_bits_for_leading_zeros always yields valid target");

        // 1. Evolved Organism Policy Search (NEAT + GroMo/Avalanche + ShinkaEvolve stride).
        let ai_start = Instant::now();
        let mut rng = Rng::new(
            seed ^ ((height as u64).wrapping_mul(0xA076_1D64_78BD_642F)) ^ 0x5414_B7C9,
        );
        let base_nonce = (rng.next_u64() & 0xffff_ffff) as u32;
        let mut step = 0u32;
        let mut anchor_best = base_nonce;
        let mut visited: HashSet<u32> = HashSet::new();
        let mut ai_attempts = 0u64;

        let (win_hdr, win_hash, win_lz, win_prob) = 'search: loop {
            let mut batch: Vec<(u32, f64, f64)> = Vec::with_capacity(batch_size);
            let mut guard = 0usize;
            while batch.len() < batch_size && guard < batch_size * 12 {
                guard += 1;
                let nonce = policy.stride_mode.next_nonce(base_nonce, step, anchor_best);
                step = step.wrapping_add(1);
                if !visited.insert(nonce) {
                    continue;
                }
                let mut cand = template;
                cand.nonce = nonce;
                let feats = encode_header_nonce_features(&cand);
                let score = policy.score_candidate(&feats, gromo_model, neat_champ);
                let hit_prob = 1.0 / (1.0 + (-score.clamp(-12.0, 12.0)).exp());
                batch.push((nonce, score, hit_prob));
            }
            if batch.is_empty() {
                let fallback_nonce = (rng.next_u64() & 0xffff_ffff) as u32;
                batch.push((fallback_nonce, 0.0, 0.5));
            }

            batch.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            anchor_best = batch[0].0;

            if rng.next_f64() < policy.exploration_eps && batch.len() > 1 {
                let pick = 1 + rng.usize_range(batch.len() - 1);
                batch.swap(0, pick);
            }

            for &(nonce, _, hit_prob) in batch.iter().take(top_k) {
                ai_attempts += 1;
                let mut cand = template;
                cand.nonce = nonce;
                let hash = cand.pow_hash();
                let lz = BlockHeader::leading_zero_bits_display(&hash);
                if lz >= diff && hash_meets_be_target(&hash, &target_be) && cand.meets_compact_target()
                {
                    break 'search (cand, hash, lz, hit_prob);
                }
            }
        };

        let ai_secs = ai_start.elapsed().as_secs_f64().max(1e-6);
        total_ai_attempts += ai_attempts;
        total_ai_secs += ai_secs;

        // 2. Sequential Brute-Force SHA-256d Baseline on the EXACT same block template.
        let bf_start = Instant::now();
        let mut bf_cand = template;
        let mut bf_nonce = (seed as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(height.wrapping_mul(1_000_003));
        let mut bf_attempts = 0u64;
        let bf_hash: [u8; 32];
        loop {
            bf_attempts += 1;
            bf_cand.nonce = bf_nonce;
            let h = bf_cand.pow_hash();
            if BlockHeader::leading_zero_bits_display(&h) >= diff
                && hash_meets_be_target(&h, &target_be)
            {
                bf_hash = h;
                break;
            }
            bf_nonce = bf_nonce.wrapping_add(1);
        }
        let bf_secs = bf_start.elapsed().as_secs_f64().max(1e-6);
        total_bf_attempts += bf_attempts;
        total_bf_secs += bf_secs;

        discovered.push(DiscoveredBlock {
            height,
            difficulty_bits: diff,
            bits_compact: win_hdr.bits,
            valid_header_hex: win_hdr.serialize_80_hex(),
            valid_nonce: win_hdr.nonce,
            pow_hash_hex: hash_internal_to_display_hex(&win_hash),
            leading_zero_bits: win_lz,
            meets_compact_target: win_hdr.meets_compact_target(),
            ai_predicted_hit_prob: win_prob,
            attempts: ai_attempts,
            elapsed_ms: ai_secs * 1000.0,
            bruteforce_nonce: bf_nonce,
            bruteforce_pow_hash_hex: hash_internal_to_display_hex(&bf_hash),
            bruteforce_attempts: bf_attempts,
            bruteforce_elapsed_ms: bf_secs * 1000.0,
        });
    }

    let n_f = discovered.len() as f64;
    let ai_mean_attempts = total_ai_attempts as f64 / n_f;
    let bf_mean_attempts = total_bf_attempts as f64 / n_f;
    let ai_hps = total_ai_attempts as f64 / total_ai_secs.max(1e-6);
    let bf_hps = total_bf_attempts as f64 / total_bf_secs.max(1e-6);

    (discovered, ai_mean_attempts, bf_mean_attempts, ai_hps, bf_hps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::{build_pow_dataset, BTC_POW_FEATURE_DIM};
    use crate::model::{Activation, HyperParams};
    use crate::neat::{NeatConfig, NeatEngine};

    fn dummy_program(id: usize, island: usize, score: f64, sig: Vec<f64>) -> SearchPolicyProgram {
        SearchPolicyProgram {
            id,
            island_id: island,
            generation: 0,
            parent_id: None,
            name: format!("p{id}"),
            w_gromo: 1.0,
            w_neat: 0.5,
            w_bit_balance: 0.0,
            exploration_eps: 0.05,
            stride_mode: StrideMode::GrayCode,
            batch_size: 32,
            rescore_top_k: 4,
            notes: "test".to_string(),
            proposed_by: "test".to_string(),
            r4_hit_rate: 0.85,
            r4_enrichment: 1.70,
            full64_hashes_per_sec: 40_000.0,
            full64_blocks_verified: 1,
            combined_score: score,
            behavior_signature: sig,
            novelty_distance: 1.0,
            children_spawned: 0,
        }
    }

    #[test]
    fn shinka_archive_enforces_novelty_rejection_and_multi_island_migration() {
        let mut archive = ShinkaArchive::new(2, 0.25);

        let p0 = dummy_program(1, 0, 1.50, vec![0.0, 0.0, 0.0, 0.0]);
        let p1 = dummy_program(2, 1, 1.10, vec![2.0, 2.0, 2.0, 2.0]);
        assert_eq!(archive.try_admit(p0, None), AdmissionOutcome::AdmittedNewBest);
        assert_eq!(archive.try_admit(p1, None), AdmissionOutcome::AdmittedNewBest);

        // Near-duplicate behavior on island 0 with non-record score MUST be rejected.
        let dup = dummy_program(3, 0, 1.45, vec![0.01, -0.01, 0.0, 0.0]);
        assert_eq!(
            archive.try_admit(dup, Some(1.40)),
            AdmissionOutcome::RejectedDuplicateBehavior
        );
        assert_eq!(archive.rejected_duplicates, 1);

        // Elite migration should copy island 0's elite to island 1 and island 1's to island 0.
        let moved = archive.migrate_elites();
        assert_eq!(moved, 2);
        assert_eq!(archive.migrations_count, 2);
        assert_eq!(archive.islands[0].len(), 2);
        assert_eq!(archive.islands[1].len(), 2);
    }

    #[test]
    fn shinka_offline_evolution_improves_score_and_exports_valid_json() {
        let template = BlockHeader::build_candidate_template(1, 12, 42);
        let ds = build_pow_dataset(&template, 4, false, 320, 42);

        // Train a compact R=4 neural model + NEAT champion so Regime 1 enrichment has real signal.
        let mut rng = Rng::new(42);
        let mut model = NeuralModel::new_seed(
            0,
            BTC_POW_FEATURE_DIM,
            10,
            2,
            Activation::Tanh,
            HyperParams {
                lr: 0.025,
                ..HyperParams::default()
            },
            &mut rng,
        );
        // Use raw unnormalized R=4 features matching `encode_header_nonce_features`.
        let mut raw_train = Vec::new();
        let mut hdr = template;
        for nonce in 0..240u32 {
            hdr.nonce = nonce.wrapping_mul(2654435761);
            let d = sha256_header_reduced_rounds(&hdr.serialize_80(), 4);
            let label = if (d[0] & 0x80) == 0 { 1 } else { 0 };
            raw_train.push(crate::dataset::Sample {
                features: encode_header_nonce_features(&hdr),
                label,
            });
        }
        model.train_adam(&raw_train, 40, None);

        let neat = NeatEngine::new(NeatConfig {
            pop_size: 20,
            generations: 5,
            seed: 42,
            ..NeatConfig::default()
        })
        .evolve(BTC_POW_FEATURE_DIM, &raw_train, &ds.val);

        let pool = ProviderPool::from_env(false, Some(0), 5);
        let shinka = ShinkaEngine::new(ShinkaConfig {
            num_islands: 2,
            iterations: 8,
            migration_interval: 3,
            novelty_threshold: 0.12,
            eval_r4_batches: 6,
            eval_full64_diff_bits: 7,
            seed: 42,
        })
        .with_fixed_full64_hps(Some(500_000.0));
        let rep = shinka.evolve(&model, &neat.champion, &template, &pool);

        assert_eq!(rep.history.len(), 8);
        assert!(rep.champion.full64_blocks_verified >= 1);
        assert!(
            rep.final_best_score > rep.initial_best_score,
            "expected ShinkaEvolve offline evolution to improve combined_score: init={:.4}, final={:.4}",
            rep.initial_best_score,
            rep.final_best_score
        );
        assert!(
            rep.final_best_r4_enrichment >= rep.initial_best_r4_enrichment,
            "expected R=4 enrichment to improve or hold: init={:.3}x, final={:.3}x",
            rep.initial_best_r4_enrichment,
            rep.final_best_r4_enrichment
        );
        assert!(rep.archive.migrations_count >= 1);

        let json = rep.archive.to_json();
        assert!(json.contains("\"shinka_evolve_multi_island\""));
        assert!(json.contains("\"champion_combined_score\""));
        assert!(json.contains("\"stride_mode\""));
    }

    #[test]
    fn shinka_archive_json_round_trip_and_evolve_continuing_advances() {
        let template = BlockHeader::build_candidate_template(1, 12, 55);
        let mut rng = Rng::new(55);
        let mut model = NeuralModel::new_seed(
            0,
            BTC_POW_FEATURE_DIM,
            8,
            2,
            Activation::Tanh,
            HyperParams {
                lr: 0.025,
                ..HyperParams::default()
            },
            &mut rng,
        );
        let mut raw_train = Vec::new();
        let mut hdr = template;
        for i in 0..200u32 {
            // Strictly training half-space (MSB == 0).
            hdr.nonce = i.wrapping_mul(2_654_435_761) & 0x7fff_ffff;
            let d = sha256_header_reduced_rounds(&hdr.serialize_80(), 4);
            let label = if (d[0] & 0x80) == 0 { 1 } else { 0 };
            raw_train.push(crate::dataset::Sample {
                features: encode_header_nonce_features(&hdr),
                label,
            });
        }
        model.train_adam(&raw_train, 30, None);

        let neat = NeatEngine::new(NeatConfig {
            pop_size: 16,
            generations: 4,
            seed: 55,
            ..NeatConfig::default()
        })
        .evolve(BTC_POW_FEATURE_DIM, &raw_train, &raw_train[..40]);

        let pool = ProviderPool::from_env(false, Some(0), 5);
        let shinka = ShinkaEngine::new(ShinkaConfig {
            num_islands: 2,
            iterations: 4,
            migration_interval: 2,
            novelty_threshold: 0.12,
            eval_r4_batches: 5,
            eval_full64_diff_bits: 7,
            seed: 55,
        });
        let rep1 = shinka.evolve(&model, &neat.champion, &template, &pool);

        let json = rep1.archive.to_json();
        let reloaded = ShinkaArchive::from_json(&json).expect("reload ShinkaArchive JSON");
        assert_eq!(reloaded.num_islands, rep1.archive.num_islands);
        assert_eq!(reloaded.total_archived(), rep1.archive.total_archived());
        assert_eq!(reloaded.total_evaluated, rep1.archive.total_evaluated);
        assert_eq!(reloaded.migrations_count, rep1.archive.migrations_count);
        let c1 = rep1.archive.champion().unwrap();
        let c2 = reloaded.champion().unwrap();
        assert_eq!(c1.name, c2.name);
        assert_eq!(c1.stride_mode, c2.stride_mode);
        assert!((c1.combined_score - c2.combined_score).abs() < 1e-5);

        let rep2 = shinka.evolve_continuing(Some(reloaded), &model, &neat.champion, &template, &pool);
        assert_eq!(rep2.history.len(), 4);
        assert!(rep2.archive.total_evaluated > rep1.archive.total_evaluated);
        assert!(rep2.final_best_score >= rep2.initial_best_score - 1e-6);

        let (unseen_hr, unseen_enr) =
            evaluate_policy_on_unseen_nonces(&rep2.champion, &model, &neat.champion, &template, 6, 55);
        assert!((0.0..=1.0).contains(&unseen_hr));
        assert!((0.0..=2.01).contains(&unseen_enr));

        let (inner_hr, inner_enr) =
            evaluate_policy_on_inner_val_nonces(&rep2.champion, &model, &neat.champion, &template, 6, 55);
        assert!((0.0..=1.0).contains(&inner_hr));
        assert!((0.0..=2.01).contains(&inner_enr));

        // Overflowing 1e30 IDs / counters must be rejected cleanly without wraparound (Fix B3).
        let huge_id_json = r#"{
            "num_islands": 1, "total_evaluated": 1e30,
            "islands": [{"island_id": 0, "programs": [{"id": 1e30, "name": "bad"}]}]
        }"#;
        assert!(ShinkaArchive::from_json(huge_id_json).is_err());
    }
}
