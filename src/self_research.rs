//! Autonomous Limitation Diagnosis & Self-Directed Research Engine (`v1.0.0`).
//!
//! Inspects real empirical scores from the Independent Unseen Holdout Suite against
//! training accuracy, GroMo expressivity bottleneck norm `||M||_F`, architecture families,
//! Avalanche continual forgetting, ShinkaEvolve unseen selectivity, and full 64-round
//! Bitcoin `SHA-256d` cryptographic measurements to:
//! 1. Rank genuine performance limitations by empirical severity (`diagnose_limitations`),
//!    always honestly diagnosing `Full64CryptographicWall` as a mathematical invariant.
//! 2. Avoid repeating recently failed research queries recorded in `research_memory`.
//! 3. Conduct targeted live research via `run_live_research` (when enabled & online, short
//!    timeout with instant offline fallback) or grounded algorithmic literature synthesis.
//! 4. Emit prioritized `ExperimentDirective`s driving architectural mutation (`Conv1d`, `MoE`,
//!    `Residual MLP`), GroMo SVD growth, NEAT continuation, Avalanche EWC+Replay adaptation,
//!    and ShinkaEvolve multi-island policy search.

use crate::model::ModelFamily;
use crate::providers::ProviderPool;
use crate::research_web::run_live_research;
use crate::unseen_bench::UnseenSuiteScores;

/// Categorized empirical limitation diagnosed from independent unseen validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitationKind {
    ManifoldUnderfitting,
    ManifoldOverfitting,
    BitLogicNonlinearityGap,
    WaveformTemporalGap,
    BtcReducedRoundCeiling,
    CatastrophicForgetting,
    SearchPolicySelectivityGap,
    Full64CryptographicWall,
}

impl LimitationKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ManifoldUnderfitting => "ManifoldUnderfitting",
            Self::ManifoldOverfitting => "ManifoldOverfitting",
            Self::BitLogicNonlinearityGap => "BitLogicNonlinearityGap",
            Self::WaveformTemporalGap => "WaveformTemporalGap",
            Self::BtcReducedRoundCeiling => "BtcReducedRoundCeiling",
            Self::CatastrophicForgetting => "CatastrophicForgetting",
            Self::SearchPolicySelectivityGap => "SearchPolicySelectivityGap",
            Self::Full64CryptographicWall => "Full64CryptographicWall",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim() {
            "ManifoldUnderfitting" => Some(Self::ManifoldUnderfitting),
            "ManifoldOverfitting" => Some(Self::ManifoldOverfitting),
            "BitLogicNonlinearityGap" => Some(Self::BitLogicNonlinearityGap),
            "WaveformTemporalGap" => Some(Self::WaveformTemporalGap),
            "BtcReducedRoundCeiling" => Some(Self::BtcReducedRoundCeiling),
            "CatastrophicForgetting" => Some(Self::CatastrophicForgetting),
            "SearchPolicySelectivityGap" => Some(Self::SearchPolicySelectivityGap),
            "Full64CryptographicWall" => Some(Self::Full64CryptographicWall),
            _ => None,
        }
    }
}

/// Training-split accuracies used strictly to diagnose generalization vs underfitting gaps.
#[derive(Clone, Copy, Debug)]
pub struct DomainTrainAccs {
    pub manifold_train_acc: f64,
    pub bitlogic_train_acc: f64,
    pub waveforms_train_acc: f64,
    pub btc_r4_train_acc: f64,
}

/// Structured empirical diagnosis of one detected limitation.
#[derive(Clone, Debug)]
pub struct LimitationDiagnosis {
    pub kind: LimitationKind,
    pub severity: f64,
    pub domain: String,
    pub evidence: String,
    pub recommended_query: String,
    pub suggested_action: String,
}

/// Concrete experimental action synthesized by self-directed research.
#[derive(Clone, Debug)]
pub struct ExperimentDirective {
    pub domain: String,
    pub operator: String,
    pub rationale: String,
    pub priority: f64,
    pub research_source: String,
}

/// Persistent memory entry capturing a self-directed research hypothesis and its
/// verified outcome on inner-validation selection.
#[derive(Clone, Debug)]
pub struct ResearchMemoryEntry {
    pub generation: usize,
    pub domain: String,
    pub operator: String,
    pub query: String,
    pub limitation: String,
    pub source_summary: String,
    pub hypothesis: String,
    pub promoted: bool,
    pub unseen_delta: f64,
}

/// Complete research brief produced before each generation's Experiment Arena.
#[derive(Clone, Debug)]
pub struct SelfResearchBrief {
    pub generation: usize,
    pub diagnoses: Vec<LimitationDiagnosis>,
    pub queries_executed: Vec<String>,
    pub directives: Vec<ExperimentDirective>,
    pub memory_entries_proposed: Vec<ResearchMemoryEntry>,
    pub live_research_used: bool,
}

/// Diagnoses genuine empirical limitations across all 4 domains, continual retention,
/// search policy selectivity, and full 64-round Bitcoin SHA-256d cryptography.
pub fn diagnose_limitations(
    scores: &UnseenSuiteScores,
    train_accs: &DomainTrainAccs,
    gromo_norm: f64,
    manifold_family: ModelFamily,
    waveforms_family: ModelFamily,
    generation: usize,
) -> Vec<LimitationDiagnosis> {
    let mut diagnoses = Vec::new();

    // 1. 1D Time-Series Waveforms: check for temporal/phase-shift architectural gap.
    if scores.waveforms_unseen_acc < 0.96 {
        let is_flat_mlp = waveforms_family == ModelFamily::Mlp;
        let base_gap = (0.98 - scores.waveforms_unseen_acc).max(0.05);
        let severity = if is_flat_mlp {
            (base_gap + 0.30).clamp(0.25, 0.98)
        } else {
            (base_gap * 1.1).clamp(0.10, 0.85)
        };
        let (query, action, evidence) = if is_flat_mlp {
            (
                "1D convolutional shift invariant waveform time-series neural architecture".to_string(),
                "arch_mutate_conv1d".to_string(),
                format!(
                    "Gen {generation}: Waveforms inner_val={:.1}% (train={:.1}%) using flat MLP without shift-invariant 1D filters",
                    scores.waveforms_unseen_acc * 100.0,
                    train_accs.waveforms_train_acc * 100.0
                ),
            )
        } else {
            (
                "multi-scale 1D CNN mixture of experts waveform classification".to_string(),
                "arch_mutate_conv1d".to_string(),
                format!(
                    "Gen {generation}: Waveforms inner_val={:.1}% (train={:.1}%) on {} still has temporal margin",
                    scores.waveforms_unseen_acc * 100.0,
                    train_accs.waveforms_train_acc * 100.0,
                    waveforms_family.name()
                ),
            )
        };
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::WaveformTemporalGap,
            severity,
            domain: "waveforms".to_string(),
            evidence,
            recommended_query: query,
            suggested_action: action,
        });
    }

    // 2. Geometric Manifold (Interlocking Spirals): overfitting vs expressivity bottleneck.
    let manifold_gap = train_accs.manifold_train_acc - scores.manifold_unseen_acc;
    if manifold_gap > 0.08 && scores.manifold_unseen_acc < 0.95 {
        let severity = (manifold_gap * 2.2).clamp(0.18, 0.94);
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::ManifoldOverfitting,
            severity,
            domain: "manifold".to_string(),
            evidence: format!(
                "Gen {generation}: Manifold train={:.1}% vs inner_val={:.1}% (generalization gap={:+.1}% on {})",
                train_accs.manifold_train_acc * 100.0,
                scores.manifold_unseen_acc * 100.0,
                manifold_gap * 100.0,
                manifold_family.name()
            ),
            recommended_query: "regularized residual MLP sparse MoE smooth manifold generalization".to_string(),
            suggested_action: "arch_mutate_residual_mlp".to_string(),
        });
    } else if scores.manifold_unseen_acc < 0.96 {
        let bottleneck_boost = if gromo_norm.is_finite() && gromo_norm > 0.05 {
            0.12
        } else {
            0.0
        };
        let severity = ((0.98 - scores.manifold_unseen_acc) + bottleneck_boost).clamp(0.12, 0.96);
        let action = if manifold_family == ModelFamily::Mlp && gromo_norm > 0.03 {
            "gromo_svd_growth"
        } else {
            "arch_mutate_moe"
        };
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::ManifoldUnderfitting,
            severity,
            domain: "manifold".to_string(),
            evidence: format!(
                "Gen {generation}: Manifold inner_val={:.1}% (train={:.1}%, ||M||_F={:.4}, family={})",
                scores.manifold_unseen_acc * 100.0,
                train_accs.manifold_train_acc * 100.0,
                gromo_norm,
                manifold_family.name()
            ),
            recommended_query: "GroMo dynamic neural network SVD bottleneck growth nonlinear spiral manifold".to_string(),
            suggested_action: action.to_string(),
        });
    }

    // 3. Compositional Bit-Logic (5-bit Parity + Majority): sharp XOR/parity nonlinearity gap.
    if scores.bitlogic_unseen_acc < 0.98 {
        let severity = ((0.99 - scores.bitlogic_unseen_acc) * 1.15).clamp(0.12, 0.95);
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::BitLogicNonlinearityGap,
            severity,
            domain: "bitlogic".to_string(),
            evidence: format!(
                "Gen {generation}: BitLogic inner_val={:.1}% (train={:.1}%) shows parity/majority routing margin",
                scores.bitlogic_unseen_acc * 100.0,
                train_accs.bitlogic_train_acc * 100.0
            ),
            recommended_query: "sparse mixture of experts gated routing parity boolean logic neural networks".to_string(),
            suggested_action: "arch_mutate_moe".to_string(),
        });
    }

    // 4. Bitcoin Reduced-Round (R=4) Cryptanalysis: neural core & NEAT sparse topology headroom.
    let min_btc_val = scores.btc_r4_neural_unseen_acc.min(scores.btc_r4_neat_unseen_acc);
    if scores.btc_r4_neural_unseen_acc < 0.96 || scores.btc_r4_neat_unseen_acc < 0.92 {
        let severity = ((0.98 - min_btc_val) * 1.1).clamp(0.12, 0.92);
        let (domain, action) = if scores.btc_r4_neat_unseen_acc < scores.btc_r4_neural_unseen_acc {
            ("btc_neat", "neat_topology_continuation")
        } else {
            ("btc_r4", "gromo_svd_growth")
        };
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::BtcReducedRoundCeiling,
            severity,
            domain: domain.to_string(),
            evidence: format!(
                "Gen {generation}: BTC R=4 inner_val neural={:.1}% (train={:.1}%), NEAT={:.1}% on MSB=0 validation nonces",
                scores.btc_r4_neural_unseen_acc * 100.0,
                train_accs.btc_r4_train_acc * 100.0,
                scores.btc_r4_neat_unseen_acc * 100.0
            ),
            recommended_query: "NEAT neuroevolution reduced round SHA-256 bit sensitivity neural cryptanalysis".to_string(),
            suggested_action: action.to_string(),
        });
    }

    // 5. Continual Learning Catastrophic Forgetting (Avalanche EWC + Replay).
    if scores.avalanche_avg_forgetting > 0.04 || scores.avalanche_bwt < -0.04 {
        let severity = (scores.avalanche_avg_forgetting * 2.4 + (-scores.avalanche_bwt).max(0.0))
            .clamp(0.14, 0.93);
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::CatastrophicForgetting,
            severity,
            domain: "avalanche".to_string(),
            evidence: format!(
                "Gen {generation}: Avalanche avg_forgetting={:.1}%, BWT={:+.1}%, avg_acc={:.1}%",
                scores.avalanche_avg_forgetting * 100.0,
                scores.avalanche_bwt * 100.0,
                scores.avalanche_avg_accuracy * 100.0
            ),
            recommended_query: "elastic weight consolidation empirical fisher reservoir replay continual learning".to_string(),
            suggested_action: "avalanche_ewc_replay".to_string(),
        });
    }

    // 6. ShinkaEvolve Inner-Validation Nonce Search Selectivity Gap.
    if scores.shinka_unseen_enrichment < 1.88 {
        let severity = ((1.95 - scores.shinka_unseen_enrichment) / 1.05).clamp(0.12, 0.90);
        diagnoses.push(LimitationDiagnosis {
            kind: LimitationKind::SearchPolicySelectivityGap,
            severity,
            domain: "shinka".to_string(),
            evidence: format!(
                "Gen {generation}: ShinkaEvolve inner_val enrichment={:.2}x (hit_rate={:.1}% on MSB=0 validation nonces)",
                scores.shinka_unseen_enrichment,
                scores.shinka_unseen_hit_rate * 100.0
            ),
            recommended_query: "ShinkaEvolve multi-island evolutionary algorithm high-dispersion stride search policy".to_string(),
            suggested_action: "shinka_policy_continuation".to_string(),
        });
    }

    // 7. Full 64-Round Bitcoin SHA-256d Cryptographic Wall (ALWAYS reported honestly!).
    diagnoses.push(LimitationDiagnosis {
        kind: LimitationKind::Full64CryptographicWall,
        severity: 0.05,
        domain: "btc_full64".to_string(),
        evidence: format!(
            "Gen {generation}: Verified {} full 64-round SHA-256d block(s): organism avg {:.0} attempts ({:.0} H/s) vs brute-force {:.0} attempts ({:.0} H/s) — full 64-round cryptographic preimage resistance is a mathematical invariant",
            scores.full64_blocks_verified,
            scores.full64_avg_attempts,
            scores.full64_hashes_per_sec,
            scores.full64_bf_avg_attempts,
            scores.full64_bf_hashes_per_sec
        ),
        recommended_query: "SHA-256 full 64-round preimage resistance diffusion avalanche cryptographic invariant".to_string(),
        suggested_action: "verify_and_report_honestly".to_string(),
    });

    diagnoses.sort_by(|a, b| {
        b.severity
            .partial_cmp(&a.severity)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.domain.cmp(&b.domain))
    });
    diagnoses
}

fn recently_failed_query(
    research_memory: &[ResearchMemoryEntry],
    limitation_name: &str,
    query: &str,
    current_gen: usize,
) -> bool {
    research_memory.iter().rev().take(12).any(|entry| {
        !entry.promoted
            && entry.unseen_delta <= 1e-6
            && current_gen.saturating_sub(entry.generation) <= 2
            && (entry.query.eq_ignore_ascii_case(query)
                || entry.limitation.eq_ignore_ascii_case(limitation_name))
    })
}

fn pivot_operator_and_query(diag: &LimitationDiagnosis, generation: usize) -> (String, String) {
    match diag.kind {
        LimitationKind::ManifoldUnderfitting | LimitationKind::ManifoldOverfitting => {
            if diag.suggested_action == "gromo_svd_growth" {
                (
                    "arch_mutate_moe".to_string(),
                    format!("sparse mixture of experts nonlinear spiral manifold gen{generation}"),
                )
            } else {
                (
                    "arch_mutate_residual_mlp".to_string(),
                    format!("deep residual SiLU GELU MLP manifold generalization gen{generation}"),
                )
            }
        }
        LimitationKind::BitLogicNonlinearityGap => {
            if diag.suggested_action == "arch_mutate_moe" {
                (
                    "gromo_svd_growth".to_string(),
                    format!("SVD bottleneck expansion parity boolean neural networks gen{generation}"),
                )
            } else {
                (
                    "arch_mutate_residual_mlp".to_string(),
                    format!("residual nonlinear boolean parity architecture gen{generation}"),
                )
            }
        }
        LimitationKind::WaveformTemporalGap => (
            "arch_mutate_conv1d".to_string(),
            format!("multi-filter 1D convolutional temporal signal pooling gen{generation}"),
        ),
        LimitationKind::BtcReducedRoundCeiling => {
            if diag.suggested_action == "neat_topology_continuation" {
                (
                    "arch_mutate_moe".to_string(),
                    format!("sparse MoE reduced-round SHA-256 bit feature classifier gen{generation}"),
                )
            } else {
                (
                    "neat_topology_continuation".to_string(),
                    format!("speciated NEAT sparse DAG reduced-round SHA-256 cryptanalysis gen{generation}"),
                )
            }
        }
        LimitationKind::CatastrophicForgetting => (
            "avalanche_ewc_replay".to_string(),
            format!("adaptive lambda empirical Fisher EWC balanced reservoir replay gen{generation}"),
        ),
        LimitationKind::SearchPolicySelectivityGap => (
            "shinka_policy_continuation".to_string(),
            format!("GoldenRatioStride XorShiftJump top-k selective neural search policy gen{generation}"),
        ),
        LimitationKind::Full64CryptographicWall => (
            "verify_and_report_honestly".to_string(),
            diag.recommended_query.clone(),
        ),
    }
}

fn grounded_offline_knowledge(kind: LimitationKind, operator: &str) -> (String, String) {
    match kind {
        LimitationKind::WaveformTemporalGap => (
            "Local KB [Shift-Invariant 1D-CNN / SwarmSort Conv1d]".to_string(),
            format!(
                "Mutate flat MLP to sliding 1D Conv filter bank with global mean+max pooling ({operator}) to capture phase-shifted sine/square/chirp/impulse patterns"
            ),
        ),
        LimitationKind::ManifoldUnderfitting => (
            "Local KB [GroMo TMLR 2024 + Shazeer Sparse MoE]".to_string(),
            format!(
                "Expand hidden expressivity along top singular vectors of M=(1/N)G^T X or compete routed experts ({operator}) to separate tightly wound spirals"
            ),
        ),
        LimitationKind::ManifoldOverfitting => (
            "Local KB [Residual Skip Regularization + SwarmSort Critic]".to_string(),
            format!(
                "Introduce L2-regularized residual/MoE capacity with strict Tier-0 holdout gating ({operator}) to close train-vs-unseen gap"
            ),
        ),
        LimitationKind::BitLogicNonlinearityGap => (
            "Local KB [Sparse Gated MoE + GroMo SVD Growth]".to_string(),
            format!(
                "Combine learned-router experts with SVD bottleneck expansion ({operator}) to solve 5-bit XOR parity and majority cleanly"
            ),
        ),
        LimitationKind::BtcReducedRoundCeiling => (
            "Local KB [Stanley & Miikkulainen NEAT + GroMo R=4 Cryptanalysis]".to_string(),
            format!(
                "Continue speciated NEAT innovation lineage and SVD/MoE neural competition ({operator}) on disjoint MSB=0 training nonces"
            ),
        ),
        LimitationKind::CatastrophicForgetting => (
            "Local KB [ContinualAI Avalanche Empirical Fisher EWC + Reservoir Replay]".to_string(),
            format!(
                "Adapt EWC Fisher penalty lambda upward with balanced class reservoir replay ({operator}) to preserve R=4/R=5 retention across tasks"
            ),
        ),
        LimitationKind::SearchPolicySelectivityGap => (
            "Local KB [SakanaAI ShinkaEvolve ICLR 2026 Multi-Island Archive]".to_string(),
            format!(
                "Continue multi-island archive with GoldenRatioStride/XorShiftJump bit dispersion and tighter top-k selectivity ({operator})"
            ),
        ),
        LimitationKind::Full64CryptographicWall => (
            "Local KB [FIPS 180-4 SHA-256d Diffusion Invariant]".to_string(),
            "Verify every discovered regtest block bit-for-bit and report 2^d brute-force wall honestly".to_string(),
        ),
    }
}

/// Conducts autonomous self-directed research targeted at the top actionable limitations,
/// consulting `research_memory` to avoid repeating recently failed queries, optionally
/// executing live web/arXiv/HF/GitHub research when `live_research && pool.llm_enabled`,
/// and synthesizing structured [`ExperimentDirective`]s for the Experiment Arena.
pub fn conduct_self_directed_research(
    diagnoses: &[LimitationDiagnosis],
    research_memory: &[ResearchMemoryEntry],
    live_research: bool,
    pool: &ProviderPool,
    generation: usize,
) -> SelfResearchBrief {
    let actionable: Vec<&LimitationDiagnosis> = diagnoses
        .iter()
        .filter(|d| d.kind != LimitationKind::Full64CryptographicWall)
        .take(3)
        .collect();

    let mut queries_executed = Vec::new();
    let mut directives = Vec::new();
    let mut memory_entries_proposed = Vec::new();
    let mut live_research_used = false;

    for diag in actionable {
        let (operator, query) = if recently_failed_query(
            research_memory,
            diag.kind.name(),
            &diag.recommended_query,
            generation,
        ) {
            pivot_operator_and_query(diag, generation)
        } else {
            (diag.suggested_action.clone(), diag.recommended_query.clone())
        };

        queries_executed.push(query.clone());

        let (mut source_summary, mut hypothesis) = grounded_offline_knowledge(diag.kind, &operator);

        if live_research && pool.llm_enabled {
            // Short 6-second timeout so autonomous cycles never block indefinitely.
            let dossier = run_live_research(&query, pool, 6);
            if !dossier.papers.is_empty() || !dossier.github_repos.is_empty() || !dossier.key_insights.is_empty() {
                live_research_used = true;
                let brief = dossier.prompt_brief();
                if !brief.is_empty() {
                    source_summary = format!("Live Research [{}]: {}", dossier.distilled_by, brief);
                }
                if let Some(first_insight) = dossier.key_insights.first() {
                    hypothesis = format!("{hypothesis}; live finding: {first_insight}");
                }
            }
        }

        directives.push(ExperimentDirective {
            domain: diag.domain.clone(),
            operator: operator.clone(),
            rationale: hypothesis.clone(),
            priority: diag.severity,
            research_source: source_summary.clone(),
        });

        memory_entries_proposed.push(ResearchMemoryEntry {
            generation,
            domain: diag.domain.clone(),
            operator,
            query,
            limitation: diag.kind.name().to_string(),
            source_summary,
            hypothesis,
            promoted: false,
            unseen_delta: 0.0,
        });
    }

    SelfResearchBrief {
        generation,
        diagnoses: diagnoses.to_vec(),
        queries_executed,
        directives,
        memory_entries_proposed,
        live_research_used,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_scores() -> UnseenSuiteScores {
        let mut s = UnseenSuiteScores {
            manifold_unseen_acc: 0.72,
            manifold_unseen_loss: 0.65,
            bitlogic_unseen_acc: 0.80,
            bitlogic_unseen_loss: 0.50,
            waveforms_unseen_acc: 0.64,
            waveforms_unseen_loss: 0.82,
            btc_r4_neural_unseen_acc: 0.84,
            btc_r4_neural_unseen_loss: 0.41,
            btc_r4_neat_unseen_acc: 0.76,
            btc_r4_neat_unseen_loss: 0.52,
            shinka_unseen_hit_rate: 0.70,
            shinka_unseen_enrichment: 1.40,
            avalanche_avg_accuracy: 0.68,
            avalanche_avg_forgetting: 0.14,
            avalanche_forgetting_reduction: 0.12,
            avalanche_bwt: -0.10,
            full64_blocks_verified: 2,
            full64_avg_attempts: 4096.0,
            full64_bf_avg_attempts: 4100.0,
            full64_hashes_per_sec: 120_000.0,
            full64_bf_hashes_per_sec: 350_000.0,
            composite_unseen_score: 0.0,
        };
        s.composite_unseen_score = s.compute_composite();
        s
    }

    #[test]
    fn diagnoses_waveform_gap_forgetting_and_honest_full64_wall_and_pivots_failed_memory() {
        let scores = sample_scores();
        let train = DomainTrainAccs {
            manifold_train_acc: 0.76,
            bitlogic_train_acc: 0.84,
            waveforms_train_acc: 0.70,
            btc_r4_train_acc: 0.88,
        };
        let diags = diagnose_limitations(&scores, &train, 0.22, ModelFamily::Mlp, ModelFamily::Mlp, 1);

        assert!(diags.iter().any(|d| d.kind == LimitationKind::WaveformTemporalGap && d.suggested_action == "arch_mutate_conv1d"));
        assert!(diags.iter().any(|d| d.kind == LimitationKind::CatastrophicForgetting));
        assert!(diags.iter().any(|d| d.kind == LimitationKind::Full64CryptographicWall));

        // Verify research avoids repeating recently failed query from memory.
        let top = &diags[0];
        let failed_mem = vec![ResearchMemoryEntry {
            generation: 1,
            domain: top.domain.clone(),
            operator: top.suggested_action.clone(),
            query: top.recommended_query.clone(),
            limitation: top.kind.name().to_string(),
            source_summary: "prior".to_string(),
            hypothesis: "failed".to_string(),
            promoted: false,
            unseen_delta: 0.0,
        }];
        let pool = ProviderPool::from_env(false, Some(0), 5);
        let brief = conduct_self_directed_research(&diags, &failed_mem, false, &pool, 2);
        assert!(!brief.directives.is_empty());
        assert_ne!(
            brief.queries_executed[0], top.recommended_query,
            "self-research must pivot query after recent unpromoted attempt"
        );
    }
}
