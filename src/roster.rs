//! Adaptive Elemental Swarm Roster & Work-Aware Multi-Provider Dispatcher.
//!
//! Supports three roster topologies + `Auto` mode (which picks the right topology
//! automatically based on swarm size, passes, and task complexity):
//!   - `Core4`:      neon, carbon, argon, hydrogen
//!   - `Elemental8`: neon, carbon, argon, hydrogen, helium, lithium, boron, silicon
//!   - `Dynamic`:    Elemental8 + auto-scaled extra cells (nitrogen, oxygen, fluorine, ...)
//!
//! Routes agents across Token Harbor (`mimo-v2.6-flash:free`, `deepseek-v4.1-flash:free`,
//! `qwen3.8-27b`, `inkling-2-small`), NVIDIA NIM (Nemotron, DeepSeek-R1, Qwen Coder, Llama 3.3),
//! and deterministic `LocalTcb` fallback.

use std::collections::HashMap;
use std::env;

use crate::model::{Activation, EvalMetrics, LayerDiagnostics, NeuralModel};
use crate::providers::{
    extract_json_number_for_key, extract_json_string_for_key, ModelRoute, ProviderId, ProviderPool,
};
use crate::researcher::{WorkAction, WorkKind, WorkOrder};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RosterMode {
    /// Automatically picks Core4, Elemental8, or Dynamic based on workload & swarm size.
    Auto,
    /// Core 4-agent team: neon, carbon, argon, hydrogen.
    Core4,
    /// Full 8-agent elemental team across Token Harbor + NVIDIA NIM.
    Elemental8,
    /// Scales dynamically to match swarm size across both providers.
    Dynamic,
}

impl RosterMode {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "core4" | "4" => Ok(Self::Core4),
            "elemental8" | "8" | "elemental" => Ok(Self::Elemental8),
            "dynamic" | "pool" => Ok(Self::Dynamic),
            other => Err(format!(
                "unknown --roster '{other}' (expected auto, core4, elemental8, or dynamic)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Core4 => "core4",
            Self::Elemental8 => "elemental8",
            Self::Dynamic => "dynamic",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentRole {
    /// Deep architectural reasoning: depth/width design, residual blocks, escalation.
    Architect,
    /// Fast pragmatic builder: hard-example training, rapid iteration, hyperparams.
    FastBuilder,
    /// Deep bit-level & contrarian researcher: IEEE-754 mantissa sensitivity & bit refinement.
    BitResearcher,
    /// Read-only diagnostic auditor: dead neurons, overfitting, activation & Critic advisory.
    ReadOnlyAuditor,
    /// Pairwise crossover & knowledge grafting specialist across adjacent sort slots.
    GraftSpecialist,
}

impl AgentRole {
    pub fn name(self) -> &'static str {
        match self {
            Self::Architect => "architect",
            Self::FastBuilder => "fast-builder",
            Self::BitResearcher => "bit-researcher",
            Self::ReadOnlyAuditor => "auditor(ro)",
            Self::GraftSpecialist => "graft-specialist",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SwarmAgent {
    pub name: String,
    pub role: AgentRole,
    pub read_only: bool,
    pub preferred_work: Vec<WorkKind>,
    pub routes: Vec<ModelRoute>,
}

impl SwarmAgent {
    pub fn primary_route_label(&self) -> String {
        self.routes
            .first()
            .map(ModelRoute::label)
            .unwrap_or_else(|| ModelRoute::local().label())
    }
}

#[derive(Clone, Debug)]
pub struct NimModels {
    pub ultra: String,
    pub super_vl: String,
    pub reasoning: String,
    pub lightning: String,
    pub bolt: String,
    pub kimi: String,
}

impl NimModels {
    pub fn from_env() -> Self {
        Self {
            ultra: env_or(
                "NVIDIA_NIM_ARCHITECT_MODEL",
                "nvidia/nemotron-3-ultra-550b-a55b",
            ),
            super_vl: env_or(
                "NVIDIA_NIM_SUPER_MODEL",
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
            ),
            reasoning: env_or(
                "NVIDIA_NIM_REASONER_MODEL",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            ),
            lightning: env_or(
                "NVIDIA_NIM_CODER_MODEL",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
            ),
            bolt: env_or("NVIDIA_NIM_FAST_MODEL", "nvidia/nemotron-3.5-bolt-e4b"),
            kimi: env_or("NVIDIA_NIM_KIMI_MODEL", "moonshotai/kimi-k3.1-pro"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TokenHarborModels {
    pub coder_free: String,
    pub coder_alt_free: String,
    pub audit_free: String,
    pub audit_alt_free: String,
    /// Optional paid/plan override (e.g. `qwen3.8-27b` when active on plan).
    pub architect_opt: Option<String>,
    /// Optional paid/plan override (e.g. `inkling-2-small` when active on plan).
    pub researcher_opt: Option<String>,
}

impl TokenHarborModels {
    pub fn from_env() -> Self {
        Self {
            coder_free: env_or("TOKEN_HARBOR_CODER_MODEL", "deepseek-v4.1-flash:free"),
            coder_alt_free: env_or("TOKEN_HARBOR_CODER_ALT_MODEL", "deepseek-v4-flash:free"),
            audit_free: env_or("TOKEN_HARBOR_AUDIT_MODEL", "mimo-v2.6-flash:free"),
            audit_alt_free: env_or("TOKEN_HARBOR_AUDIT_ALT_MODEL", "mimo-v2.5:free"),
            architect_opt: env::var("TOKEN_HARBOR_ARCHITECT_MODEL")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            researcher_opt: env::var("TOKEN_HARBOR_RESEARCHER_MODEL")
                .ok()
                .filter(|s| !s.trim().is_empty()),
        }
    }
}

fn env_or(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

#[derive(Clone, Debug)]
pub struct SwarmRoster {
    pub requested_mode: RosterMode,
    pub resolved_mode: RosterMode,
    pub resolution_reason: String,
    pub agents: Vec<SwarmAgent>,
}

impl SwarmRoster {
    /// Builds the swarm roster, automatically choosing between Core4, Elemental8, and Dynamic
    /// when `mode == RosterMode::Auto`.
    pub fn build(mode: RosterMode, swarm_size: usize, passes: usize, feature_dim: usize) -> Self {
        let (resolved_mode, reason) = match mode {
            RosterMode::Auto => {
                if swarm_size <= 4 && passes <= 8 && feature_dim <= 4 {
                    (
                        RosterMode::Core4,
                        format!(
                            "auto -> core4 (compact workload: swarm_size={swarm_size}, passes={passes})"
                        ),
                    )
                } else if swarm_size <= 8 {
                    (
                        RosterMode::Elemental8,
                        format!(
                            "auto -> elemental8 (balanced two-provider fan-out for swarm_size={swarm_size}, passes={passes})"
                        ),
                    )
                } else {
                    (
                        RosterMode::Dynamic,
                        format!(
                            "auto -> dynamic (scaled pool to {swarm_size} specialists for wide swarm)"
                        ),
                    )
                }
            }
            explicit => (explicit, format!("explicit --roster {}", explicit.name())),
        };

        let nim = NimModels::from_env();
        let th = TokenHarborModels::from_env();
        let mut agents = build_core4(&nim, &th);

        if matches!(resolved_mode, RosterMode::Elemental8 | RosterMode::Dynamic) {
            agents.extend(build_extra4(&nim, &th));
        }

        if resolved_mode == RosterMode::Dynamic && swarm_size > agents.len() {
            let extra_needed = swarm_size - agents.len();
            agents.extend(build_dynamic_overflow(extra_needed, &nim, &th));
        }

        Self {
            requested_mode: mode,
            resolved_mode,
            resolution_reason: reason,
            agents,
        }
    }

    /// Work-aware agent selector: picks the best specialist agent for the current pair's
    /// researched WorkKind and slot context while rotating across matching specialists.
    pub fn assign_agent(&self, work_kind: WorkKind, pass: usize, left_slot: usize) -> &SwarmAgent {
        let matching: Vec<&SwarmAgent> = self
            .agents
            .iter()
            .filter(|a| a.preferred_work.contains(&work_kind))
            .collect();

        if !matching.is_empty() {
            let pick = (pass + left_slot) % matching.len();
            matching[pick]
        } else {
            &self.agents[(pass + left_slot) % self.agents.len()]
        }
    }

    /// Exports the active roster & provider route table as JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"requested_mode\": \"{}\",\n",
            self.requested_mode.name()
        ));
        out.push_str(&format!(
            "  \"resolved_mode\": \"{}\",\n",
            self.resolved_mode.name()
        ));
        out.push_str(&format!(
            "  \"resolution_reason\": \"{}\",\n",
            self.resolution_reason
        ));
        out.push_str("  \"agents\": [\n");
        for (i, a) in self.agents.iter().enumerate() {
            let comma = if i + 1 < self.agents.len() { "," } else { "" };
            let routes: Vec<String> = a
                .routes
                .iter()
                .map(|r| format!("\"{}\"", r.label()))
                .collect();
            let works: Vec<String> = a
                .preferred_work
                .iter()
                .map(|w| format!("\"{}\"", w.name()))
                .collect();
            out.push_str(&format!(
                "    {{\"name\":\"{}\",\"role\":\"{}\",\"read_only\":{},\"preferred_work\":[{}],\"routes\":[{}]}}{comma}\n",
                a.name,
                a.role.name(),
                a.read_only,
                works.join(","),
                routes.join(",")
            ));
        }
        out.push_str("  ]\n}\n");
        out
    }
}

fn build_core4(nim: &NimModels, th: &TokenHarborModels) -> Vec<SwarmAgent> {
    let mut neon_routes = Vec::new();
    if let Some(m) = &th.architect_opt {
        neon_routes.push(ModelRoute::new(ProviderId::TokenHarbor, m));
    }
    neon_routes.push(ModelRoute::new(ProviderId::NvidiaNim, &nim.ultra));
    neon_routes.push(ModelRoute::new(ProviderId::NvidiaNim, &nim.kimi));
    neon_routes.push(ModelRoute::new(ProviderId::NvidiaNim, &nim.super_vl));
    neon_routes.push(ModelRoute::new(ProviderId::TokenHarbor, &th.coder_free));
    neon_routes.push(ModelRoute::local());

    let mut argon_routes = Vec::new();
    if let Some(m) = &th.researcher_opt {
        argon_routes.push(ModelRoute::new(ProviderId::TokenHarbor, m));
    }
    argon_routes.push(ModelRoute::new(ProviderId::NvidiaNim, &nim.reasoning));
    argon_routes.push(ModelRoute::new(ProviderId::NvidiaNim, &nim.kimi));
    argon_routes.push(ModelRoute::new(ProviderId::NvidiaNim, &nim.super_vl));
    argon_routes.push(ModelRoute::new(ProviderId::TokenHarbor, &th.coder_free));
    argon_routes.push(ModelRoute::local());

    vec![
        // 1. neon — Lead Architect (NVIDIA NIM Nemotron-3-Ultra-550B -> Kimi-K3.1-Pro -> Super-VL-120B -> Token Harbor DeepSeek V4.1 -> Local)
        SwarmAgent {
            name: "neon".to_string(),
            role: AgentRole::Architect,
            read_only: false,
            preferred_work: vec![WorkKind::GrowDepth, WorkKind::GrowWidth],
            routes: neon_routes,
        },
        // 2. carbon — Fast Pragmatic Builder (Token Harbor DeepSeek V4.1 Flash -> NVIDIA NIM Lightning 30B -> DeepSeek V4 -> Local)
        SwarmAgent {
            name: "carbon".to_string(),
            role: AgentRole::FastBuilder,
            read_only: false,
            preferred_work: vec![WorkKind::HardExampleTrain, WorkKind::TuneHyperParams],
            routes: vec![
                ModelRoute::new(ProviderId::TokenHarbor, &th.coder_free),
                ModelRoute::new(ProviderId::NvidiaNim, &nim.lightning),
                ModelRoute::new(ProviderId::TokenHarbor, &th.coder_alt_free),
                ModelRoute::local(),
            ],
        },
        // 3. argon — Deep Bit-Level & Contrarian Researcher (NVIDIA NIM Nano-Omni Reasoning -> Super-VL -> Token Harbor -> Local)
        SwarmAgent {
            name: "argon".to_string(),
            role: AgentRole::BitResearcher,
            read_only: false,
            preferred_work: vec![WorkKind::BitRefine, WorkKind::GrowDepth],
            routes: argon_routes,
        },
        // 4. hydrogen — Read-Only Diagnostic Auditor (Token Harbor MiMo V2.6 Flash -> NVIDIA NIM Bolt -> MiMo V2.5 -> Local)
        SwarmAgent {
            name: "hydrogen".to_string(),
            role: AgentRole::ReadOnlyAuditor,
            read_only: true,
            preferred_work: vec![WorkKind::SwapActivation, WorkKind::PairwiseGraft],
            routes: vec![
                ModelRoute::new(ProviderId::TokenHarbor, &th.audit_free),
                ModelRoute::new(ProviderId::NvidiaNim, &nim.bolt),
                ModelRoute::new(ProviderId::TokenHarbor, &th.audit_alt_free),
                ModelRoute::local(),
            ],
        },
    ]
}

fn build_extra4(nim: &NimModels, th: &TokenHarborModels) -> Vec<SwarmAgent> {
    vec![
        // 5. helium — Fast Parallel Read-Only Scout (NVIDIA NIM Bolt E4B -> Token Harbor MiMo V2.5 -> Local)
        SwarmAgent {
            name: "helium".to_string(),
            role: AgentRole::ReadOnlyAuditor,
            read_only: true,
            preferred_work: vec![WorkKind::HardExampleTrain, WorkKind::SwapActivation],
            routes: vec![
                ModelRoute::new(ProviderId::NvidiaNim, &nim.bolt),
                ModelRoute::new(ProviderId::TokenHarbor, &th.audit_alt_free),
                ModelRoute::local(),
            ],
        },
        // 6. lithium — Optimizer & Hyperparameter Specialist (Token Harbor DeepSeek V4 Flash -> NVIDIA NIM Lightning -> Local)
        SwarmAgent {
            name: "lithium".to_string(),
            role: AgentRole::FastBuilder,
            read_only: false,
            preferred_work: vec![WorkKind::TuneHyperParams, WorkKind::GrowWidth],
            routes: vec![
                ModelRoute::new(ProviderId::TokenHarbor, &th.coder_alt_free),
                ModelRoute::new(ProviderId::NvidiaNim, &nim.lightning),
                ModelRoute::local(),
            ],
        },
        // 7. boron — Pairwise Graft Specialist (NVIDIA NIM Super-VL 120B -> Kimi-K3.1-Pro -> Token Harbor DeepSeek V4.1 -> Local)
        SwarmAgent {
            name: "boron".to_string(),
            role: AgentRole::GraftSpecialist,
            read_only: false,
            preferred_work: vec![WorkKind::PairwiseGraft, WorkKind::GrowWidth],
            routes: vec![
                ModelRoute::new(ProviderId::NvidiaNim, &nim.super_vl),
                ModelRoute::new(ProviderId::NvidiaNim, &nim.kimi),
                ModelRoute::new(ProviderId::TokenHarbor, &th.coder_free),
                ModelRoute::local(),
            ],
        },
        // 8. silicon — Low-Bit Precision Specialist (NVIDIA NIM Lightning 30B -> Token Harbor MiMo V2.6 -> Local)
        SwarmAgent {
            name: "silicon".to_string(),
            role: AgentRole::BitResearcher,
            read_only: false,
            preferred_work: vec![WorkKind::BitRefine, WorkKind::GrowDepth],
            routes: vec![
                ModelRoute::new(ProviderId::NvidiaNim, &nim.lightning),
                ModelRoute::new(ProviderId::TokenHarbor, &th.audit_free),
                ModelRoute::local(),
            ],
        },
    ]
}

fn build_dynamic_overflow(
    count: usize,
    nim: &NimModels,
    th: &TokenHarborModels,
) -> Vec<SwarmAgent> {
    let extra_names = [
        "nitrogen",
        "oxygen",
        "fluorine",
        "phosphorus",
        "sulfur",
        "titanium",
        "cobalt",
        "nickel",
        "copper",
        "zinc",
        "krypton",
        "xenon",
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let name = if i < extra_names.len() {
            extra_names[i].to_string()
        } else {
            format!("cell-{}", i + 9)
        };
        let (role, read_only, preferred_work, routes) = match i % 4 {
            0 => (
                AgentRole::Architect,
                false,
                vec![WorkKind::GrowDepth, WorkKind::GrowWidth],
                vec![
                    ModelRoute::new(ProviderId::NvidiaNim, &nim.ultra),
                    ModelRoute::new(ProviderId::TokenHarbor, &th.coder_free),
                    ModelRoute::local(),
                ],
            ),
            1 => (
                AgentRole::FastBuilder,
                false,
                vec![WorkKind::HardExampleTrain, WorkKind::TuneHyperParams],
                vec![
                    ModelRoute::new(ProviderId::TokenHarbor, &th.coder_free),
                    ModelRoute::new(ProviderId::NvidiaNim, &nim.lightning),
                    ModelRoute::local(),
                ],
            ),
            2 => (
                AgentRole::BitResearcher,
                false,
                vec![WorkKind::BitRefine, WorkKind::PairwiseGraft],
                vec![
                    ModelRoute::new(ProviderId::NvidiaNim, &nim.reasoning),
                    ModelRoute::new(ProviderId::TokenHarbor, &th.coder_alt_free),
                    ModelRoute::local(),
                ],
            ),
            _ => (
                AgentRole::ReadOnlyAuditor,
                true,
                vec![WorkKind::SwapActivation, WorkKind::PairwiseGraft],
                vec![
                    ModelRoute::new(ProviderId::TokenHarbor, &th.audit_free),
                    ModelRoute::new(ProviderId::NvidiaNim, &nim.bolt),
                    ModelRoute::local(),
                ],
            ),
        };
        out.push(SwarmAgent {
            name,
            role,
            read_only,
            preferred_work,
            routes,
        });
    }
    out
}

#[derive(Clone, Debug)]
pub struct AgentDecision {
    pub agent_name: String,
    pub agent_role: AgentRole,
    pub route_used: ModelRoute,
    pub llm_guided: bool,
    pub llm_latency_ms: u64,
    pub order: WorkOrder,
}

/// Optional Hybrid LLM planning step: sends compact bit/layer diagnostics to the assigned
/// Swarm Agent (`neon`/`carbon`/`argon`/`hydrogen`/... via Token Harbor or NVIDIA NIM).
/// Strictly validates & clamps every returned parameter before returning a `WorkOrder`.
/// Falls back instantaneously to `default_order` (`LocalTcb`) if offline, unconfigured, or invalid.
#[allow(clippy::too_many_arguments)]
pub fn advise_work_order(
    agent: &SwarmAgent,
    default_order: WorkOrder,
    target: &NeuralModel,
    partner: &NeuralModel,
    target_train: &EvalMetrics,
    target_val: &EvalMetrics,
    partner_val: &EvalMetrics,
    diagnostics: &[LayerDiagnostics],
    pool: &ProviderPool,
) -> AgentDecision {
    if !pool.llm_enabled || !pool.has_any_cloud_key() {
        return AgentDecision {
            agent_name: agent.name.clone(),
            agent_role: agent.role,
            route_used: ModelRoute::local(),
            llm_guided: false,
            llm_latency_ms: 0,
            order: default_order,
        };
    }

    let system_prompt = format!(
        "You are Swarm Sort specialist '{}' (role: {}). \
         Analyze neural layer & IEEE-754 bit-sensitivity diagnostics and pick ONE high-impact model build action. \
         Reply ONLY with compact JSON: \
         {{\"action\":\"grow_width|grow_depth|bit_refine|hard_train|swap_act|tune_hp|pair_graft\",\
         \"layer_idx\":0,\"add_units\":3,\"activation\":\"gelu|silu|tanh|relu\",\
         \"steps\":55,\"lr_scale\":0.85,\"l2_scale\":1.15,\"blend\":0.65,\"reason\":\"short\"}}",
        agent.name,
        agent.role.name()
    );

    let mut diag_lines = String::new();
    for d in diagnostics {
        diag_lines.push_str(&format!(
            "L{}({}->{} {},|g|={:.3},dead={:.0}%,q4_dL={:.4},q8_dL={:.5}); ",
            d.layer_idx,
            d.in_dim,
            d.out_dim,
            d.activation.name(),
            d.grad_norm,
            d.dead_neuron_ratio * 100.0,
            d.q4_loss_delta,
            d.q8_loss_delta
        ));
    }

    let user_prompt = format!(
        "target_arch={} params={} lr={:.4} l2={:.5} train_acc={:.1}% val_acc={:.1}% val_loss={:.4} | \
         partner_arch={} partner_val_acc={:.1}% partner_val_loss={:.4} | \
         layers=[{}] | local_suggestion={}",
        target.architecture_summary(),
        target.param_count(),
        target.hparams.lr,
        target.hparams.l2,
        target_train.accuracy * 100.0,
        target_val.accuracy * 100.0,
        target_val.loss,
        partner.architecture_summary(),
        partner_val.accuracy * 100.0,
        partner_val.loss,
        diag_lines,
        default_order.action.short_label(),
    );

    if let Some(resp) = pool.request_with_failover(&agent.routes, &system_prompt, &user_prompt, 320, 0.2) {
        if let Some(parsed) = parse_llm_work_order(
            &resp.content,
            target,
            partner,
            diagnostics,
            &agent.name,
        ) {
            return AgentDecision {
                agent_name: agent.name.clone(),
                agent_role: agent.role,
                route_used: resp.route_used,
                llm_guided: true,
                llm_latency_ms: resp.latency_ms,
                order: parsed,
            };
        }
    }

    AgentDecision {
        agent_name: agent.name.clone(),
        agent_role: agent.role,
        route_used: ModelRoute::local(),
        llm_guided: false,
        llm_latency_ms: 0,
        order: default_order,
    }
}

/// Strictly validates and clamps an untrusted LLM JSON response into a safe Tier-0 `WorkOrder`.
pub fn parse_llm_work_order(
    raw: &str,
    target: &NeuralModel,
    partner: &NeuralModel,
    diagnostics: &[LayerDiagnostics],
    agent_name: &str,
) -> Option<WorkOrder> {
    // Strip optional <think>...</think> blocks emitted by reasoning models like DeepSeek-R1.
    let cleaned = match raw.rfind("</think>") {
        Some(pos) => &raw[pos + "</think>".len()..],
        None => raw,
    };
    let json_slice = match (cleaned.find('{'), cleaned.rfind('}')) {
        (Some(s), Some(e)) if e > s => &cleaned[s..=e],
        _ => cleaned,
    };

    let action_name = extract_json_string_for_key(json_slice, "action")?.to_ascii_lowercase();
    let reason = extract_json_string_for_key(json_slice, "reason")
        .unwrap_or_else(|| "llm-advised".to_string());
    let num_hidden = target.num_hidden_layers();
    let max_hidden_idx = num_hidden.saturating_sub(1);
    let max_layer_idx = target.layers.len().saturating_sub(1);

    let layer_idx_raw = extract_json_number_for_key(json_slice, "layer_idx")
        .unwrap_or(0.0)
        .max(0.0) as usize;
    let steps = extract_json_number_for_key(json_slice, "steps")
        .unwrap_or(55.0)
        .clamp(20.0, 85.0) as usize;

    let parse_act = || -> Activation {
        match extract_json_string_for_key(json_slice, "activation")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "relu" => Activation::Relu,
            "tanh" => Activation::Tanh,
            "silu" => Activation::Silu,
            _ => Activation::Gelu,
        }
    };

    let action = match action_name.as_str() {
        "grow_width" if num_hidden > 0 => {
            let l = layer_idx_raw.min(max_hidden_idx);
            let add = extract_json_number_for_key(json_slice, "add_units")
                .unwrap_or(3.0)
                .clamp(1.0, 6.0) as usize;
            WorkAction::GrowWidth {
                layer_idx: l,
                add_units: add,
                finetune_steps: steps,
            }
        }
        "grow_depth" if num_hidden > 0 && num_hidden < 4 => {
            let after = layer_idx_raw.min(max_hidden_idx);
            WorkAction::GrowDepth {
                after_layer: after,
                activation: parse_act(),
                finetune_steps: steps,
            }
        }
        "bit_refine" => {
            let l = layer_idx_raw.min(max_layer_idx);
            let top_weights = diagnostics
                .get(l)
                .map(|d| d.top_sensitive_weights.clone())
                .unwrap_or_default();
            WorkAction::BitRefine {
                layer_idx: l,
                top_weights,
                polish_steps: steps.min(45),
            }
        }
        "hard_train" => WorkAction::HardExampleTrain {
            steps,
            hardness_power: 1.15,
        },
        "swap_act" if num_hidden > 0 => WorkAction::SwapActivation {
            layer_idx: layer_idx_raw.min(max_hidden_idx),
            new_activation: parse_act(),
            adapt_steps: steps,
        },
        "tune_hp" => {
            let lr_scale = extract_json_number_for_key(json_slice, "lr_scale")
                .unwrap_or(0.85)
                .clamp(0.55, 1.45);
            let l2_scale = extract_json_number_for_key(json_slice, "l2_scale")
                .unwrap_or(1.15)
                .clamp(0.5, 2.5);
            WorkAction::TuneHyperParams {
                lr_scale,
                l2_scale,
                steps,
            }
        }
        "pair_graft" => {
            let matching_layer = (0..target.layers.len().min(partner.layers.len())).find(|&i| {
                target.layers[i].in_dim == partner.layers[i].in_dim
                    && target.layers[i].out_dim == partner.layers[i].out_dim
            });
            let blend = extract_json_number_for_key(json_slice, "blend")
                .unwrap_or(0.65)
                .clamp(0.25, 0.90);
            WorkAction::PairwiseGraft {
                layer_idx: matching_layer,
                blend,
                clone_partner_base: matching_layer.is_none(),
                finetune_steps: steps,
            }
        }
        _ => return None,
    };

    Some(WorkOrder {
        action,
        priority: 1.0,
        rationale: format!("[{agent_name}] {reason}"),
    })
}

#[derive(Clone, Debug, Default)]
pub struct AgentStats {
    pub role_name: &'static str,
    pub attempts: usize,
    pub accepts: usize,
    pub llm_calls: usize,
    pub total_gain: f64,
    pub last_route: String,
}

impl AgentStats {
    pub fn accept_rate(&self) -> f64 {
        if self.attempts == 0 {
            0.0
        } else {
            self.accepts as f64 / self.attempts as f64
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SwarmAgentLedger {
    pub by_agent: HashMap<String, AgentStats>,
}

impl SwarmAgentLedger {
    pub fn record(
        &mut self,
        agent_name: &str,
        role: AgentRole,
        route_label: &str,
        llm_guided: bool,
        accepted: bool,
        score_delta: f64,
    ) {
        let entry = self
            .by_agent
            .entry(agent_name.to_string())
            .or_insert_with(|| AgentStats {
                role_name: role.name(),
                ..AgentStats::default()
            });
        entry.attempts += 1;
        if accepted {
            entry.accepts += 1;
            entry.total_gain += score_delta.max(0.0);
        }
        if llm_guided {
            entry.llm_calls += 1;
        }
        entry.last_route = route_label.to_string();
    }

    pub fn sorted_rows(&self) -> Vec<(String, AgentStats)> {
        let mut rows: Vec<(String, AgentStats)> = self
            .by_agent
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        rows.sort_by(|a, b| {
            b.1.total_gain
                .partial_cmp(&a.1.total_gain)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.attempts.cmp(&a.1.attempts))
        });
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Dataset, TaskKind};
    use crate::model::HyperParams;
    use crate::rng::Rng;

    #[test]
    fn auto_roster_selects_expected_tier_by_workload() {
        let small = SwarmRoster::build(RosterMode::Auto, 4, 6, 2);
        assert_eq!(small.resolved_mode, RosterMode::Core4);
        assert_eq!(small.agents.len(), 4);

        let med = SwarmRoster::build(RosterMode::Auto, 6, 14, 2);
        assert_eq!(med.resolved_mode, RosterMode::Elemental8);
        assert_eq!(med.agents.len(), 8);

        let large = SwarmRoster::build(RosterMode::Auto, 12, 14, 5);
        assert_eq!(large.resolved_mode, RosterMode::Dynamic);
        assert_eq!(large.agents.len(), 12);
    }

    #[test]
    fn llm_parser_strips_think_tags_and_clamps_out_of_bounds_values() {
        let ds = Dataset::generate(TaskKind::Spirals, 1);
        let mut rng = Rng::new(1);
        let m = NeuralModel::new_seed(
            0,
            ds.input_dim,
            6,
            ds.num_classes,
            Activation::Relu,
            HyperParams::default(),
            &mut rng,
        );
        let diags = m.inspect_layer_bits(&ds.train, &ds.val);
        let raw = "<think>analyze layer 99</think>\n{\"action\":\"grow_width\",\"layer_idx\":99,\"add_units\":500,\"steps\":9999,\"reason\":\"expand L0\"}";
        let order = parse_llm_work_order(raw, &m, &m, &diags, "neon").expect("valid directive");
        match order.action {
            WorkAction::GrowWidth {
                layer_idx,
                add_units,
                finetune_steps,
            } => {
                assert_eq!(layer_idx, 0);
                assert_eq!(add_units, 6);
                assert_eq!(finetune_steps, 85);
            }
            other => panic!("unexpected action: {other:?}"),
        }
    }

    #[test]
    fn nim_kimi_route_is_configured_on_neon_argon_and_boron() {
        let nim = NimModels::from_env();
        assert!(!nim.kimi.is_empty());
        let expected_route = ModelRoute::new(ProviderId::NvidiaNim, &nim.kimi);
        let roster = SwarmRoster::build(RosterMode::Elemental8, 8, 8, 4);
        for agent_name in ["neon", "argon", "boron"] {
            let agent = roster
                .agents
                .iter()
                .find(|a| a.name == agent_name)
                .unwrap_or_else(|| panic!("missing agent {agent_name}"));
            assert!(
                agent.routes.contains(&expected_route),
                "agent '{agent_name}' should include Kimi-K3.1-Pro NIM route"
            );
        }
    }
}
