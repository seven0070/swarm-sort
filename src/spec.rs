//! Request-to-Blueprint Planner (`--request "..."`):
//! Translates a user's plain-English AI model description + optional `--data` file
//! into a verified `ModelBlueprint` using `neon` (Architect via NVIDIA NIM / Token Harbor)
//! with deterministic Local TCB fallback.

use std::path::Path;

use crate::dataset::TaskKind;
use crate::factory::FactoryLang;
use crate::kaggle_bridge::KaggleModelArch;
use crate::model::ModelFamily;
use crate::providers::{extract_json_string_for_key, ProviderPool};
use crate::research_web::ResearchDossier;
use crate::roster::{RosterMode, SwarmRoster};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildBackend {
    Auto,
    Native,
    Factory,
    Kaggle,
}

impl BuildBackend {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "native" | "rust-native" => Ok(Self::Native),
            "factory" | "code" | "synth" => Ok(Self::Factory),
            "kaggle" | "gpu" | "cloud-gpu" => Ok(Self::Kaggle),
            other => Err(format!(
                "unknown --backend '{other}' (expected auto, native, factory, or kaggle)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestedArch {
    Auto,
    Mlp,
    Moe,
    Conv1d,
    TransformerLm,
    PlatonicCore,
}

impl RequestedArch {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "mlp" | "dense" | "tabular" => Ok(Self::Mlp),
            "moe" | "experts" | "mixture" => Ok(Self::Moe),
            "conv" | "conv1d" | "cnn" => Ok(Self::Conv1d),
            "transformer" | "lm" | "llm" | "gpt" | "text" => Ok(Self::TransformerLm),
            "platonic" | "looped" | "reasoning" | "platonic-core" => Ok(Self::PlatonicCore),
            other => Err(format!(
                "unknown --arch '{other}' (expected auto, mlp, moe, conv1d, transformer, or platonic)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub enum ResolvedPlan {
    NativeVector {
        family: ModelFamily,
        task: TaskKind,
    },
    NativeTransformerLm {
        corpus_path: Option<String>,
        d_model: usize,
        n_heads: usize,
        ctx_len: usize,
    },
    CodeFactory {
        lang: FactoryLang,
        data_csv: Option<String>,
    },
    KaggleGpu {
        arch: KaggleModelArch,
    },
    BtcPowModel {
        family: ModelFamily,
    },
    BtcEvolveOrganism,
    AutonomousEvolution,
}

/// Returns `true` when text (a request, slug, dataset ID, or file path) targets
/// Bitcoin/cryptocurrency mining, proof-of-work nonce search, or SHA-256 cryptanalysis.
/// Such workloads are strictly local-only and MUST NEVER be routed or pushed to Kaggle.
pub fn is_btc_pow_request(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    if low.contains("proof-of-work") || low.contains("proof of work") {
        return true;
    }

    let words: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let has_word = |needle: &str| words.iter().any(|&w| w == needle);

    let direct_block = has_word("bitcoin")
        || has_word("btc")
        || has_word("pow")
        || has_word("nonce")
        || has_word("nonces")
        || has_word("mining")
        || has_word("miner")
        || has_word("miners")
        || has_word("cryptominer")
        || has_word("cryptomining")
        || has_word("hashrate")
        || has_word("hashcash")
        || has_word("stratum")
        || has_word("ethash")
        || has_word("randomx")
        || has_word("xmrig")
        || low.contains("getblocktemplate")
        || low.contains("submitblock")
        || low.contains("scriptpubkey")
        || low.contains("bc1q")
        || low.contains("bc1p")
        || low.contains("tb1q")
        || low.contains("tb1p")
        || low.contains("bcrt1");

    let has_mine_crypto = has_word("mine")
        && (has_word("crypto")
            || has_word("cryptocurrency")
            || has_word("coin")
            || has_word("coins")
            || has_word("block")
            || has_word("blocks")
            || has_word("hash")
            || has_word("hashes")
            || has_word("sha256")
            || has_word("sha256d")
            || low.contains("sha-256")
            || has_word("ethereum")
            || has_word("monero")
            || has_word("mainnet"));

    let has_sha_crypt = (has_word("sha256") || has_word("sha256d") || low.contains("sha-256"))
        && (has_word("cryptanalysis")
            || has_word("avalanche")
            || has_word("block")
            || has_word("blocks")
            || has_word("header")
            || has_word("headers")
            || low.contains("reduced-round")
            || low.contains("reduced round"));

    direct_block || has_mine_crypto || has_sha_crypt
}

/// Returns `true` when a plain-English request asks for the v1.0.0/v2.0.0/v3.0.0 fully autonomous,
/// continuously evolving recursive AI system across generations, open-ended engine evolution,
/// unseen problems, or live Bitcoin mainnet block-template mining.
/// Always stays strictly local-only (NEVER routed to Kaggle).
pub fn is_autonomous_evolution_request(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    let direct_trigger = low.contains("continuously evolving")
        || low.contains("continuous evolution")
        || low.contains("recursive self-improvement")
        || low.contains("self-directed research")
        || low.contains("persistent knowledge retention")
        || low.contains("hundreds or thousands of generations")
        || low.contains("engine-level recursive")
        || low.contains("engine level recursive")
        || low.contains("open-ended autonomous learning")
        || low.contains("open ended autonomous learning")
        || low.contains("live block-template")
        || low.contains("live block template")
        || low.contains("wallet reward")
        || low.contains("mainnet mining")
        || low.contains("self-modifying rust")
        || low.contains("sandboxed rustc");
    if direct_trigger {
        return true;
    }

    let signals = [
        low.contains("recursively improve") || low.contains("recursive improvement"),
        low.contains("autonomous research") || low.contains("autonomous learning"),
        low.contains("persistent knowledge") || low.contains("across generations"),
        low.contains("without requiring human intervention")
            || low.contains("without human intervention"),
        low.contains("successive generation") || low.contains("multi-generation"),
        low.contains("unseen problems") || low.contains("unseen benchmark"),
        low.contains("fully autonomous") || low.contains("autonomous model-building"),
        low.contains("production-ready") || low.contains("production ready"),
        low.contains("learning algorithms"),
        low.contains("evolutionary operators"),
        low.contains("failure recovery"),
        low.contains("mainnet compatibility"),
        low.contains("open-ended") || low.contains("open ended"),
        low.contains("block template") || low.contains("getblocktemplate") || low.contains("stratum"),
        low.contains("wallet payout") || low.contains("scriptpubkey"),
        low.contains("compute-matched") || low.contains("compute matched"),
        low.contains("cross-domain continual") || low.contains("unfamiliar domain"),
    ];
    signals.iter().filter(|&&b| b).count() >= 2
}

#[derive(Clone, Debug)]
pub struct ModelBlueprint {
    pub request: String,
    pub plan: ResolvedPlan,
    pub planned_by: String,
    pub rationale: String,
}

/// Resolves a plain-English `--request` + optional `--data` + optional live `ResearchDossier`
/// into a concrete runnable `ModelBlueprint`.
pub fn plan_blueprint(
    request: &str,
    data_path: Option<&str>,
    backend_hint: BuildBackend,
    arch_hint: RequestedArch,
    factory_lang_hint: Option<FactoryLang>,
    dossier: Option<&ResearchDossier>,
    pool: &ProviderPool,
) -> ModelBlueprint {
    let low = request.to_ascii_lowercase();
    let data_ext = data_path
        .and_then(|p| Path::new(p).extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    // Hard Tier-0 Safety Guard (v3.0.0): Fully autonomous multi-generation evolving systems
    // (including engine-level recursive self-improvement, sandboxed rustc code synthesis,
    // unfamiliar continual learning, and live Bitcoin mainnet block-template mining) run
    // strictly locally via `ResolvedPlan::AutonomousEvolution` and are NEVER routed to Kaggle GPUs.
    if is_autonomous_evolution_request(request) {
        return ModelBlueprint {
            request: request.to_string(),
            plan: ResolvedPlan::AutonomousEvolution,
            planned_by: "local-tcb-guard".to_string(),
            rationale: "Local-only v3.0.0 Engine-Level Recursive Self-Improvement & Live Mainnet Autonomous AI System (open-ended ExprProgram evolution, sandboxed rustc code synthesis, 4-domain unfamiliar continual learning, compute-matched blind unseen transfer, SHA-256 chaos recovery, and live Bitcoin mainnet mining with statistical hypothesis testing; never routed to Kaggle)".to_string(),
        };
    }

    // Hard Tier-0 Safety Guard: Bitcoin PoW / SHA-256 nonce exploration is ALWAYS local-only
    // and NEVER routed to Kaggle GPUs regardless of backend hints or prompt phrasing.
    if is_btc_pow_request(request) {
        let wants_evolve = low.contains("gromo")
            || low.contains("neat")
            || low.contains("avalanche")
            || low.contains("shinka")
            || low.contains("self-evolving")
            || low.contains("self evolving")
            || low.contains("neuroevolution")
            || low.contains("continual learning")
            || low.contains("organism");
        if wants_evolve {
            return ModelBlueprint {
                request: request.to_string(),
                plan: ResolvedPlan::BtcEvolveOrganism,
                planned_by: "local-tcb-guard".to_string(),
                rationale: "Local-only v0.9 Self-Evolving Bitcoin PoW AI Organism (GroMo + NEAT + Avalanche EWC/Replay + ShinkaEvolve; never routed to Kaggle)".to_string(),
            };
        }
        let family = match arch_hint {
            RequestedArch::Mlp => ModelFamily::Mlp,
            RequestedArch::Conv1d => ModelFamily::Conv1d,
            RequestedArch::Moe => ModelFamily::Moe,
            _ => {
                if low.contains("mlp") || low.contains("dense") {
                    ModelFamily::Mlp
                } else if low.contains("conv") || low.contains("cnn") {
                    ModelFamily::Conv1d
                } else {
                    ModelFamily::Moe
                }
            }
        };
        return ModelBlueprint {
            request: request.to_string(),
            plan: ResolvedPlan::BtcPowModel { family },
            planned_by: "local-tcb-guard".to_string(),
            rationale: format!(
                "Local-only Autonomous Bitcoin PoW Explorer & Reduced-Round SHA-256 Neural Cryptanalysis ({}; never routed to Kaggle)",
                family.name()
            ),
        };
    }

    let wants_kaggle = backend_hint == BuildBackend::Kaggle
        || (backend_hint == BuildBackend::Auto
            && (low.contains("kaggle") || low.contains("t4 gpu") || low.contains("cloud gpu")));

    let wants_factory = !wants_kaggle
        && (backend_hint == BuildBackend::Factory
            || (backend_hint == BuildBackend::Auto
                && (low.contains("factory")
                    || low.contains("pytorch")
                    || low.contains("python")
                    || low.contains("codebase")
                    || low.contains("generate code")
                    || low.contains("standalone repo")
                    || low.contains("custom script"))));

    let wants_platonic = arch_hint == RequestedArch::PlatonicCore
        || (arch_hint == RequestedArch::Auto
            && (low.contains("platonic")
                || low.contains("looped reasoning")
                || low.contains("small reasoning core")));

    let wants_lm = arch_hint == RequestedArch::TransformerLm
        || wants_platonic
        || (arch_hint == RequestedArch::Auto
            && (data_ext.as_deref() == Some("txt")
                || data_ext.as_deref() == Some("md")
                || low.contains("language model")
                || low.contains("transformer")
                || low.contains("chatbot")
                || low.contains("text gen")
                || low.contains("next token")
                || low.contains("story")
                || low.contains("stories")
                || low.contains("gpt")
                || low.contains("llm")));

    let default_family = match arch_hint {
        RequestedArch::Moe => ModelFamily::Moe,
        RequestedArch::Conv1d => ModelFamily::Conv1d,
        RequestedArch::Mlp => ModelFamily::Mlp,
        _ => {
            if let Some(rec) = dossier.and_then(|d| d.recommended_arch.as_deref()) {
                if let Ok(f) = ModelFamily::from_str(rec) {
                    f
                } else if low.contains("moe") || low.contains("expert") || low.contains("router") {
                    ModelFamily::Moe
                } else if low.contains("conv") || low.contains("wave") || low.contains("signal") {
                    ModelFamily::Conv1d
                } else {
                    ModelFamily::Mlp
                }
            } else if low.contains("moe") || low.contains("expert") || low.contains("router") {
                ModelFamily::Moe
            } else if low.contains("conv")
                || low.contains("cnn")
                || low.contains("wave")
                || low.contains("signal")
                || low.contains("audio")
                || low.contains("time series")
                || low.contains("time-series")
            {
                ModelFamily::Conv1d
            } else {
                ModelFamily::Mlp
            }
        }
    };

    let default_task = if let Some(dp) = data_path {
        TaskKind::Csv(dp.to_string())
    } else if default_family == ModelFamily::Conv1d {
        TaskKind::Waveforms
    } else if low.contains("bit") || low.contains("logic") || low.contains("parity") || low.contains("xor") {
        TaskKind::BitLogic
    } else {
        TaskKind::Spirals
    };

    let default_factory_lang = factory_lang_hint.unwrap_or_else(|| {
        if low.contains("rust") && !low.contains("python") && !low.contains("pytorch") {
            FactoryLang::Rust
        } else {
            FactoryLang::Python
        }
    });

    // Optional live `neon` Architect review informed by live ResearchDossier.
    let mut llm_plan: Option<(String, String, String, String)> = None;
    if pool.llm_enabled
        && pool.has_any_cloud_key()
        && (backend_hint == BuildBackend::Auto || arch_hint == RequestedArch::Auto)
    {
        let roster = SwarmRoster::build(RosterMode::Core4, 4, 4, 4);
        let neon = &roster.agents[0];
        let sys = "You are 'neon', Swarm Sort Lead Architect. Map the user's AI model request and live research dossier to a blueprint. \
                   Reply ONLY with compact JSON: \
                   {\"mode\":\"native_vector|native_lm|code_factory|kaggle_gpu\",\"family\":\"mlp|moe|conv1d|transformer\",\"lang\":\"python|rust\",\"reason\":\"short\"}";
        let research_ctx = dossier
            .map(ResearchDossier::prompt_brief)
            .unwrap_or_else(|| "none".to_string());
        let usr = format!(
            "request=\"{}\" data_file=\"{}\" backend_hint=\"{:?}\" arch_hint=\"{:?}\" live_research=\"{}\"",
            request,
            data_path.unwrap_or("none"),
            backend_hint,
            arch_hint,
            research_ctx
        );
        if let Some(resp) = pool.request_with_failover(&neon.routes, sys, &usr, 180, 0.1) {
            if let Some(mode) = extract_json_string_for_key(&resp.content, "mode") {
                let fam = extract_json_string_for_key(&resp.content, "family").unwrap_or_default();
                let lang = extract_json_string_for_key(&resp.content, "lang").unwrap_or_default();
                let reason = extract_json_string_for_key(&resp.content, "reason")
                    .unwrap_or_else(|| "architect blueprint".to_string());
                llm_plan = Some((mode, fam, lang, format!("{} ({})", resp.route_used.label(), reason)));
            }
        }
    }

    // Honor explicit user CLI overrides first (Kaggle GPU -> CodeFactory -> neon LLM -> deterministic).
    if wants_kaggle {
        let k_arch = match arch_hint {
            RequestedArch::Mlp => KaggleModelArch::Mlp,
            RequestedArch::Moe => KaggleModelArch::Moe,
            RequestedArch::Conv1d => KaggleModelArch::Conv1d,
            RequestedArch::TransformerLm => KaggleModelArch::TransformerLm,
            RequestedArch::PlatonicCore => KaggleModelArch::PlatonicCore,
            RequestedArch::Auto => {
                if wants_platonic {
                    KaggleModelArch::PlatonicCore
                } else if wants_lm {
                    KaggleModelArch::TransformerLm
                } else if let Some((_, ref fam, _, _)) = llm_plan {
                    KaggleModelArch::from_str(fam).unwrap_or(match default_family {
                        ModelFamily::Moe => KaggleModelArch::Moe,
                        ModelFamily::Conv1d => KaggleModelArch::Conv1d,
                        ModelFamily::Mlp => KaggleModelArch::Mlp,
                    })
                } else {
                    match default_family {
                        ModelFamily::Moe => KaggleModelArch::Moe,
                        ModelFamily::Conv1d => KaggleModelArch::Conv1d,
                        ModelFamily::Mlp => KaggleModelArch::Mlp,
                    }
                }
            }
        };
        let planned_by = llm_plan
            .as_ref()
            .map_or_else(|| "local-tcb".to_string(), |(_, _, _, r)| r.clone());
        return ModelBlueprint {
            request: request.to_string(),
            plan: ResolvedPlan::KaggleGpu { arch: k_arch },
            planned_by,
            rationale: format!(
                "Kaggle Cloud GPU PyTorch Swarm Sort Bridge ({}) tailored to request",
                k_arch.name()
            ),
        };
    }

    if backend_hint == BuildBackend::Factory || (backend_hint == BuildBackend::Auto && wants_factory) {
        let lang = factory_lang_hint.unwrap_or_else(|| {
            if let Some((_, _, ref l, _)) = llm_plan {
                if l.eq_ignore_ascii_case("rust") {
                    FactoryLang::Rust
                } else if l.eq_ignore_ascii_case("python") {
                    FactoryLang::Python
                } else {
                    default_factory_lang
                }
            } else {
                default_factory_lang
            }
        });
        let planned_by = llm_plan
            .as_ref()
            .map_or_else(|| "local-tcb".to_string(), |(_, _, _, r)| r.clone());
        return ModelBlueprint {
            request: request.to_string(),
            plan: ResolvedPlan::CodeFactory {
                lang,
                data_csv: data_path
                    .filter(|p| p.ends_with(".csv"))
                    .map(ToString::to_string),
            },
            planned_by,
            rationale: format!(
                "Code-Synthesizing Swarm Sort Factory ({}) tailored to request",
                lang.name()
            ),
        };
    }

    if backend_hint == BuildBackend::Auto && arch_hint == RequestedArch::Auto {
        if let Some((ref mode, ref fam, ref lang, ref who)) = llm_plan {
            if mode.eq_ignore_ascii_case("code_factory") {
                let fl = factory_lang_hint.unwrap_or_else(|| {
                    if lang.eq_ignore_ascii_case("rust") {
                        FactoryLang::Rust
                    } else {
                        FactoryLang::Python
                    }
                });
                return ModelBlueprint {
                    request: request.to_string(),
                    plan: ResolvedPlan::CodeFactory {
                        lang: fl,
                        data_csv: data_path
                            .filter(|p| p.ends_with(".csv"))
                            .map(ToString::to_string),
                    },
                    planned_by: who.clone(),
                    rationale: format!("neon selected Code-Synthesizing Factory ({})", fl.name()),
                };
            }
            let lm_allowed = wants_lm
                || (!low.contains("moe")
                    && !low.contains("conv")
                    && !low.contains("tabular")
                    && !low.contains("diagnosis")
                    && !low.contains("classifier"));
            if lm_allowed && (mode.eq_ignore_ascii_case("native_lm") || fam.eq_ignore_ascii_case("transformer")) {
                return ModelBlueprint {
                    request: request.to_string(),
                    plan: ResolvedPlan::NativeTransformerLm {
                        corpus_path: data_path
                            .filter(|p| !p.ends_with(".csv"))
                            .map(ToString::to_string),
                        d_model: 16,
                        n_heads: 2,
                        ctx_len: 24,
                    },
                    planned_by: who.clone(),
                    rationale: "neon selected Native Causal Transformer LM".to_string(),
                };
            }
            if let Ok(parsed_fam) = ModelFamily::from_str(fam) {
                let task = if let Some(dp) = data_path {
                    TaskKind::Csv(dp.to_string())
                } else if parsed_fam == ModelFamily::Conv1d {
                    TaskKind::Waveforms
                } else {
                    default_task
                };
                return ModelBlueprint {
                    request: request.to_string(),
                    plan: ResolvedPlan::NativeVector {
                        family: parsed_fam,
                        task,
                    },
                    planned_by: who.clone(),
                    rationale: format!("neon selected Native {} architecture", parsed_fam.name()),
                };
            }
        }
    }

    if wants_lm {
        return ModelBlueprint {
            request: request.to_string(),
            plan: ResolvedPlan::NativeTransformerLm {
                corpus_path: data_path
                    .filter(|p| !p.ends_with(".csv"))
                    .map(ToString::to_string),
                d_model: 16,
                n_heads: 2,
                ctx_len: 24,
            },
            planned_by: "local-tcb".to_string(),
            rationale: "Selected Native Causal Self-Attention Transformer LM".to_string(),
        };
    }

    ModelBlueprint {
        request: request.to_string(),
        plan: ResolvedPlan::NativeVector {
            family: default_family,
            task: default_task,
        },
        planned_by: "local-tcb".to_string(),
        rationale: format!("Selected Native {} architecture", default_family.name()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn btc_pow_requests_route_locally_and_never_to_kaggle() {
        let pool = ProviderPool::from_env(false, Some(0), 5);
        let bp = plan_blueprint(
            "build an AI model to explore Bitcoin proof-of-work headers and nonces",
            None,
            BuildBackend::Auto,
            RequestedArch::Auto,
            None,
            None,
            &pool,
        );
        assert!(matches!(
            bp.plan,
            ResolvedPlan::BtcPowModel {
                family: ModelFamily::Moe
            }
        ));

        // Even with explicit Kaggle backend hint & prompt mention, PoW MUST stay local.
        let guarded = plan_blueprint(
            "mine bitcoin proof-of-work nonces on kaggle t4 gpu using mlp",
            None,
            BuildBackend::Kaggle,
            RequestedArch::Auto,
            None,
            None,
            &pool,
        );
        assert!(matches!(
            guarded.plan,
            ResolvedPlan::BtcPowModel {
                family: ModelFamily::Mlp
            }
        ));

        // Self-evolving Bitcoin organism requests (GroMo/NEAT/Avalanche/Shinka) MUST route strictly locally to BtcEvolveOrganism.
        for evo_req in [
            "build a self-evolving bitcoin PoW organism with GroMo, NEAT, Avalanche and ShinkaEvolve",
            "train a GroMo + NEAT bitcoin miner on kaggle t4 gpu",
            "use shinka and avalanche continual learning on bitcoin sha-256 nonces",
        ] {
            let evo_bp = plan_blueprint(
                evo_req,
                None,
                BuildBackend::Kaggle,
                RequestedArch::Auto,
                None,
                None,
                &pool,
            );
            assert!(
                matches!(evo_bp.plan, ResolvedPlan::BtcEvolveOrganism),
                "expected local BtcEvolveOrganism for '{evo_req}', got {:?}",
                evo_bp.plan
            );
        }

        // Verify all bypass phrases caught by Tier-0 audit are strictly blocked from Kaggle.
        for blocked in [
            "crypto mining on gpu",
            "cryptocurrency mining",
            "ethereum mining",
            "monero mining",
            "mine crypto",
            "gpu miner",
            "predict winning block nonces",
            "nonce mining",
            "nonce search",
            "mine sha256 blocks",
            "mine sha256d blocks",
            "sha256d header cryptanalysis",
            "sha-256 miner",
            "train a pow classifier",
            "gpu pow solver",
            "btc-miner",
            "btc_nonces.csv",
        ] {
            assert!(
                is_btc_pow_request(blocked),
                "expected Kaggle guard to block '{blocked}'"
            );
        }

        // Verify benign ML workloads with 'power'/'powder' do not false-positive.
        for allowed in [
            "predict solar power grid output on kaggle gpu",
            "classify milk powder quality tabular csv",
            "build a sparse MoE heart failure risk classifier on Kaggle GPU",
            "build a causal transformer language model for short stories",
        ] {
            assert!(
                !is_btc_pow_request(allowed),
                "unexpected false positive on '{allowed}'"
            );
        }

        // Verify hard Tier-0 backstop inside run_kaggle_build blocks slug/data bypasses.
        let bad_cfg = crate::kaggle_bridge::KaggleBuildConfig {
            request: "build a clean tabular classifier".to_string(),
            arch: crate::kaggle_bridge::KaggleModelArch::Mlp,
            accelerator: crate::kaggle_bridge::KaggleAccelerator::NvidiaTeslaT4,
            is_private: true,
            enable_internet: true,
            kaggle_dataset: None,
            hf_dataset: None,
            local_data_path: Some(std::path::PathBuf::from("btc_nonces.csv")),
            slug: Some("btc-miner".to_string()),
            swarm_size: 2,
            passes: 1,
            epochs_per_step: Some(2),
            rounds: 1,
            timeout_secs: 60,
            poll_interval_secs: 5,
            dry_run: true,
            out_dir: std::env::temp_dir().join("swarm_sort_kaggle_block_test"),
            seed: 42,
            research_brief: None,
            verbose: false,
        };
        assert!(crate::kaggle_bridge::run_kaggle_build(&bad_cfg, None, &pool).is_err());
    }

    #[test]
    fn autonomous_evolution_prompts_route_locally_without_breaking_v09_routing() {
        let pool = ProviderPool::from_env(false, Some(0), 5);

        let v1_prompts = [
            "Build a fully autonomous, continuously evolving AI model-building system capable of self-directed research, recursive self-improvement, persistent knowledge retention, and validation on unseen problems including Bitcoin mining",
            "Create a multi-generation autonomous learning system that recursively improves without requiring human intervention on unseen problems on kaggle t4 gpu",
            "Run continuous evolution with persistent knowledge retention across successive generations including bitcoin mining",
        ];
        for req in v1_prompts {
            let bp = plan_blueprint(
                req,
                None,
                BuildBackend::Kaggle,
                RequestedArch::Auto,
                None,
                None,
                &pool,
            );
            assert!(
                matches!(bp.plan, ResolvedPlan::AutonomousEvolution),
                "expected local AutonomousEvolution for '{req}', got {:?}",
                bp.plan
            );
        }

        let v2_prompts = [
            "Build a production-ready autonomous system that evolves new learning algorithms and evolutionary operators over hundreds or thousands of generations with failure recovery and Bitcoin mainnet compatibility",
            "Run a production-ready system with automatic failure recovery and mainnet compatibility on kaggle t4 gpu",
        ];
        for req in v2_prompts {
            let bp = plan_blueprint(
                req,
                None,
                BuildBackend::Kaggle,
                RequestedArch::Auto,
                None,
                None,
                &pool,
            );
            assert!(
                matches!(bp.plan, ResolvedPlan::AutonomousEvolution),
                "expected local AutonomousEvolution for v2.0 prompt '{req}', got {:?}",
                bp.plan
            );
        }

        // Verify v0.9 and v0.8 prompts preserve their exact routing.
        let v09_bp = plan_blueprint(
            "build a self-evolving bitcoin PoW organism with GroMo, NEAT, Avalanche and ShinkaEvolve",
            None,
            BuildBackend::Auto,
            RequestedArch::Auto,
            None,
            None,
            &pool,
        );
        assert!(matches!(v09_bp.plan, ResolvedPlan::BtcEvolveOrganism));

        let v08_bp = plan_blueprint(
            "build an AI model to explore Bitcoin proof-of-work headers and nonces",
            None,
            BuildBackend::Auto,
            RequestedArch::Auto,
            None,
            None,
            &pool,
        );
        assert!(matches!(
            v08_bp.plan,
            ResolvedPlan::BtcPowModel {
                family: ModelFamily::Moe
            }
        ));
    }

    #[test]
    fn v3_engine_recursive_and_live_mainnet_prompts_route_locally() {
        let pool = ProviderPool::from_env(false, Some(0), 5);
        let v3_prompts = [
            "Build an engine-level recursive self-improvement system with sandboxed rustc compilation",
            "Run live block-template mainnet mining with wallet reward payout on kaggle t4 gpu",
            "Create an open-ended autonomous learning engine with cross-domain continual evaluation and compute-matched benchmarks",
            "Connect Stratum and getblocktemplate with wallet payout scriptPubKey for mainnet mining",
        ];
        for req in v3_prompts {
            let bp = plan_blueprint(
                req,
                None,
                BuildBackend::Kaggle,
                RequestedArch::Auto,
                None,
                None,
                &pool,
            );
            assert!(
                matches!(bp.plan, ResolvedPlan::AutonomousEvolution),
                "expected local AutonomousEvolution for v3.0 prompt '{req}', got {:?}",
                bp.plan
            );
        }
        assert!(is_btc_pow_request("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"));
        assert!(is_btc_pow_request("tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx"));
        assert!(is_btc_pow_request("tb1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vq47zagq"));
        assert!(is_btc_pow_request("bcrt1qexampleaddress"));
        assert!(is_btc_pow_request("mine mainnet on gpu"));
        assert!(is_btc_pow_request("call getblocktemplate and submitblock"));
    }
}
