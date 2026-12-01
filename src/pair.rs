//! The Pair Unit inside Swarm Sort:
//!   Researcher (bit & layer diagnostics)
//!     -> Specialist Swarm Agent (neon / carbon / argon / hydrogen / ... via Token Harbor or NVIDIA NIM, fallback LocalTcb)
//!     -> Builder (executes 1 researched model-building work order in Rust)
//!     -> Critic (immutable Tier-0 Validation gate — rejects regressions)
//!     -> Compare-and-Swap (bubbles the stronger AI model upward in the sort)

use crate::dataset::Dataset;
use crate::model::{EvalMetrics, NeuralModel};
use crate::providers::ProviderPool;
use crate::researcher::{ResearchLedger, Researcher, WorkAction, WorkKind, WorkOrder};
use crate::rng::Rng;
use crate::roster::{advise_work_order, AgentRole, SwarmRoster};

#[derive(Clone, Copy, Debug)]
pub struct CriticScore {
    pub composite: f64,
    pub train_loss: f64,
    pub train_acc: f64,
    pub val_loss: f64,
    pub val_acc: f64,
    pub gen_gap: f64,
    pub params: usize,
}

impl CriticScore {
    /// Immutable Tier-0 Critic scoring function: strictly uses Validation + Train gap + parsimony
    /// (never touches the held-out Test set; cannot be bypassed by any LLM agent).
    pub fn compute(model: &NeuralModel, train: &EvalMetrics, val: &EvalMetrics) -> Self {
        let gen_gap = (val.loss - train.loss).max(0.0);
        let params = model.param_count();
        let composite = 2.0 * val.accuracy - val.loss - 0.15 * gen_gap - 0.00010 * (params as f64);
        Self {
            composite,
            train_loss: train.loss,
            train_acc: train.accuracy,
            val_loss: val.loss,
            val_acc: val.accuracy,
            gen_gap,
            params,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub model: NeuralModel,
    pub score: CriticScore,
}

impl Candidate {
    pub fn evaluate_new(model: NeuralModel, dataset: &Dataset) -> Self {
        let train = model.evaluate(&dataset.train);
        let val = model.evaluate(&dataset.val);
        let score = CriticScore::compute(&model, &train, &val);
        Self { model, score }
    }
}

#[derive(Clone, Debug)]
pub struct PairReport {
    pub left_slot: usize,
    pub right_slot: usize,
    pub target_slot: usize,
    pub target_model_id: usize,
    pub agent_name: String,
    pub agent_role: AgentRole,
    pub route_used: String,
    pub llm_guided: bool,
    pub llm_latency_ms: u64,
    pub work_kind: WorkKind,
    pub work_label: String,
    pub rationale: String,
    pub accepted: bool,
    pub score_before: f64,
    pub score_after: f64,
    pub swapped: bool,
    pub arch_after: String,
    pub val_acc_after: f64,
    pub val_loss_after: f64,
}

pub struct Builder;

impl Builder {
    /// Executes exactly one researched `WorkOrder` on a cloned candidate model.
    pub fn execute(
        base: &NeuralModel,
        partner: &NeuralModel,
        order: &WorkOrder,
        dataset: &Dataset,
        rng: &mut Rng,
    ) -> NeuralModel {
        let mut candidate = base.clone();
        candidate.generation += 1;

        match &order.action {
            WorkAction::GrowWidth {
                layer_idx,
                add_units,
                finetune_steps,
            } => {
                if candidate.grow_hidden_layer(*layer_idx, *add_units, rng) {
                    candidate.train_adam(&dataset.train, *finetune_steps, None);
                }
            }
            WorkAction::GrowDepth {
                after_layer,
                activation,
                finetune_steps,
            } => {
                if candidate.insert_residual_layer(*after_layer, *activation, rng) {
                    candidate.train_adam(&dataset.train, *finetune_steps, None);
                }
            }
            WorkAction::BitRefine {
                layer_idx,
                top_weights,
                polish_steps,
            } => {
                let _touched = candidate.bit_level_refine(*layer_idx, &dataset.train, top_weights);
                let orig_lr = candidate.hparams.lr;
                candidate.hparams.lr = (orig_lr * 0.5).clamp(0.002, 0.08);
                candidate.train_adam(&dataset.train, *polish_steps, None);
                candidate.hparams.lr = orig_lr;
            }
            WorkAction::HardExampleTrain {
                steps,
                hardness_power,
            } => {
                let eval = candidate.evaluate(&dataset.train);
                let weights: Vec<f64> = eval
                    .per_sample_loss
                    .iter()
                    .map(|&l| (0.25 + l).powf(*hardness_power).clamp(0.2, 8.0))
                    .collect();
                let focus_steps = (*steps * 2) / 3;
                let stab_steps = steps.saturating_sub(focus_steps);
                candidate.train_adam(&dataset.train, focus_steps, Some(&weights));
                candidate.train_adam(&dataset.train, stab_steps, None);
            }
            WorkAction::SwapActivation {
                layer_idx,
                new_activation,
                adapt_steps,
            } => {
                if candidate.set_layer_activation(*layer_idx, *new_activation) {
                    candidate.train_adam(&dataset.train, *adapt_steps, None);
                }
            }
            WorkAction::TuneHyperParams {
                lr_scale,
                l2_scale,
                steps,
            } => {
                candidate.hparams.lr = (candidate.hparams.lr * lr_scale).clamp(0.002, 0.09);
                candidate.hparams.l2 = (candidate.hparams.l2 * l2_scale).clamp(1e-6, 2e-2);
                candidate.train_adam(&dataset.train, *steps, None);
            }
            WorkAction::PairwiseGraft {
                layer_idx,
                blend,
                clone_partner_base,
                finetune_steps,
            } => {
                if *clone_partner_base {
                    let keep_id = candidate.id;
                    let mut inherited = partner.clone();
                    inherited.id = keep_id;
                    inherited.generation = base.generation + 1;
                    for layer in &mut inherited.layers {
                        for w in &mut layer.weights {
                            *w += rng.normal() * 0.015;
                        }
                        layer.reset_moments();
                    }
                    inherited.train_adam(&dataset.train, *finetune_steps, None);
                    candidate = inherited;
                } else if let Some(idx) = *layer_idx {
                    if candidate.graft_layer_from(partner, idx, *blend) {
                        candidate.train_adam(&dataset.train, *finetune_steps, None);
                    }
                }
            }
        }

        candidate
    }
}

pub struct Critic;

impl Critic {
    pub fn evaluate(model: &NeuralModel, dataset: &Dataset) -> CriticScore {
        let train = model.evaluate(&dataset.train);
        let val = model.evaluate(&dataset.val);
        CriticScore::compute(model, &train, &val)
    }

    /// Strict Tier-0 no-regression acceptance gate: only accepts verified validation improvements.
    pub fn accepts(before: &CriticScore, after: &CriticScore) -> bool {
        after.composite.is_finite()
            && after.val_loss.is_finite()
            && after.composite > before.composite + 1e-5
    }
}

/// Runs one complete Pairwise Swarm Sort cell on adjacent slots `(left_slot, right_slot)`.
#[allow(clippy::too_many_arguments)]
pub fn run_pair_step(
    left_slot: usize,
    right_slot: usize,
    left: &mut Candidate,
    right: &mut Candidate,
    dataset: &Dataset,
    ledger: &ResearchLedger,
    roster: &SwarmRoster,
    pool: &ProviderPool,
    pass: usize,
    rng: &mut Rng,
) -> PairReport {
    let left_is_stronger = left.score.composite >= right.score.composite;
    let work_on_stronger = (left_slot == 0 && pass % 2 == 0) || ((pass + left_slot) % 2 == 0);
    let target_is_left = if work_on_stronger {
        left_is_stronger
    } else {
        !left_is_stronger
    };

    let (target_slot, target_ref, partner_ref) = if target_is_left {
        (left_slot, &*left, &*right)
    } else {
        (right_slot, &*right, &*left)
    };

    let target_train = target_ref.model.evaluate(&dataset.train);
    let target_val = target_ref.model.evaluate(&dataset.val);
    let partner_val = partner_ref.model.evaluate(&dataset.val);

    // 1. Researcher scans every layer & IEEE-754 bit sensitivity and ranks the local WorkOrder.
    let (local_order, diagnostics) = Researcher::pick_work(
        &target_ref.model,
        &partner_ref.model,
        &target_train,
        &target_val,
        &partner_val,
        dataset,
        ledger,
        pass,
        rng,
    );

    // 2. Work-aware Swarm Agent dispatch (neon/carbon/argon/hydrogen/helium/lithium/boron/silicon/...)
    //    consults Token Harbor or NVIDIA NIM when live keys are set, with instant LocalTcb fallback.
    let agent = roster.assign_agent(local_order.action.kind(), pass, left_slot);
    let decision = advise_work_order(
        agent,
        local_order,
        &target_ref.model,
        &partner_ref.model,
        &target_train,
        &target_val,
        &partner_val,
        &diagnostics,
        pool,
    );

    let score_before = target_ref.score.composite;
    let target_model_id = target_ref.model.id;
    let work_kind = decision.order.action.kind();
    let work_label = decision.order.action.short_label();

    // 3. Builder executes that single unit of model-building work at native Rust speed.
    let mut proposal = Builder::execute(
        &target_ref.model,
        &partner_ref.model,
        &decision.order,
        dataset,
        rng,
    );

    // 4. Immutable Tier-0 Critic evaluates & strictly gates regressions.
    let proposal_score = Critic::evaluate(&proposal, dataset);
    let accepted = Critic::accepts(&target_ref.score, &proposal_score);

    if accepted {
        proposal.lineage.push(format!(
            "p{pass}:{}:{work_label}[val={:.1}%,L={:.3}]",
            decision.agent_name,
            proposal_score.val_acc * 100.0,
            proposal_score.val_loss
        ));
        if target_is_left {
            *left = Candidate {
                model: proposal,
                score: proposal_score,
            };
        } else {
            *right = Candidate {
                model: proposal,
                score: proposal_score,
            };
        }
    }

    let (score_after, arch_after, val_acc_after, val_loss_after) = if target_is_left {
        (
            left.score.composite,
            left.model.architecture_summary(),
            left.score.val_acc,
            left.score.val_loss,
        )
    } else {
        (
            right.score.composite,
            right.model.architecture_summary(),
            right.score.val_acc,
            right.score.val_loss,
        )
    };

    // 5. Swarm Sort Compare-and-Swap: stronger model bubbles toward slot 0.
    let swapped = if right.score.composite > left.score.composite {
        std::mem::swap(left, right);
        true
    } else {
        false
    };

    PairReport {
        left_slot,
        right_slot,
        target_slot,
        target_model_id,
        agent_name: decision.agent_name,
        agent_role: decision.agent_role,
        route_used: decision.route_used.label(),
        llm_guided: decision.llm_guided,
        llm_latency_ms: decision.llm_latency_ms,
        work_kind,
        work_label,
        rationale: decision.order.rationale,
        accepted,
        score_before,
        score_after,
        swapped,
        arch_after,
        val_acc_after,
        val_loss_after,
    }
}
