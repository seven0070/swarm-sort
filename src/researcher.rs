//! The Researcher: inspects every layer, neuron, gradient, and IEEE-754 mantissa
//! bit sensitivity of a model, tracks empirical win rates across the swarm, and
//! selects the single highest-leverage WorkOrder for a Swarm Sort pair to execute.

use crate::dataset::Dataset;
use crate::model::{Activation, EvalMetrics, LayerDiagnostics, NeuralModel};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkKind {
    GrowWidth,
    GrowDepth,
    BitRefine,
    HardExampleTrain,
    SwapActivation,
    TuneHyperParams,
    PairwiseGraft,
}

impl WorkKind {
    pub const ALL: [Self; 7] = [
        Self::GrowWidth,
        Self::GrowDepth,
        Self::BitRefine,
        Self::HardExampleTrain,
        Self::SwapActivation,
        Self::TuneHyperParams,
        Self::PairwiseGraft,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::GrowWidth => 0,
            Self::GrowDepth => 1,
            Self::BitRefine => 2,
            Self::HardExampleTrain => 3,
            Self::SwapActivation => 4,
            Self::TuneHyperParams => 5,
            Self::PairwiseGraft => 6,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::GrowWidth => "grow_width",
            Self::GrowDepth => "grow_depth",
            Self::BitRefine => "bit_refine",
            Self::HardExampleTrain => "hard_train",
            Self::SwapActivation => "swap_act",
            Self::TuneHyperParams => "tune_hp",
            Self::PairwiseGraft => "pair_graft",
        }
    }
}

/// Concrete single unit of work picked by the Researcher for the Builder.
#[derive(Clone, Debug)]
pub enum WorkAction {
    GrowWidth {
        layer_idx: usize,
        add_units: usize,
        finetune_steps: usize,
    },
    GrowDepth {
        after_layer: usize,
        activation: Activation,
        finetune_steps: usize,
    },
    BitRefine {
        layer_idx: usize,
        top_weights: Vec<(usize, f64)>,
        polish_steps: usize,
    },
    HardExampleTrain {
        steps: usize,
        hardness_power: f64,
    },
    SwapActivation {
        layer_idx: usize,
        new_activation: Activation,
        adapt_steps: usize,
    },
    TuneHyperParams {
        lr_scale: f64,
        l2_scale: f64,
        steps: usize,
    },
    PairwiseGraft {
        layer_idx: Option<usize>,
        blend: f64,
        clone_partner_base: bool,
        finetune_steps: usize,
    },
}

impl WorkAction {
    pub fn kind(&self) -> WorkKind {
        match self {
            Self::GrowWidth { .. } => WorkKind::GrowWidth,
            Self::GrowDepth { .. } => WorkKind::GrowDepth,
            Self::BitRefine { .. } => WorkKind::BitRefine,
            Self::HardExampleTrain { .. } => WorkKind::HardExampleTrain,
            Self::SwapActivation { .. } => WorkKind::SwapActivation,
            Self::TuneHyperParams { .. } => WorkKind::TuneHyperParams,
            Self::PairwiseGraft { .. } => WorkKind::PairwiseGraft,
        }
    }

    pub fn short_label(&self) -> String {
        match self {
            Self::GrowWidth {
                layer_idx,
                add_units,
                ..
            } => format!("grow_width(L{layer_idx},+{add_units})"),
            Self::GrowDepth {
                after_layer,
                activation,
                ..
            } => format!("grow_depth(after L{after_layer},{})", activation.name()),
            Self::BitRefine {
                layer_idx,
                top_weights,
                ..
            } => format!("bit_refine(L{layer_idx},top={})", top_weights.len()),
            Self::HardExampleTrain { steps, .. } => format!("hard_train({steps}s)"),
            Self::SwapActivation {
                layer_idx,
                new_activation,
                ..
            } => format!("swap_act(L{layer_idx}->{})", new_activation.name()),
            Self::TuneHyperParams {
                lr_scale, l2_scale, ..
            } => format!("tune_hp(lr*{lr_scale:.2},l2*{l2_scale:.2})"),
            Self::PairwiseGraft {
                layer_idx,
                clone_partner_base,
                ..
            } => {
                if *clone_partner_base {
                    "pair_graft(clone+refine)".to_string()
                } else {
                    format!("pair_graft(L{})", layer_idx.unwrap_or(0))
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct WorkOrder {
    pub action: WorkAction,
    pub priority: f64,
    pub rationale: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KindStats {
    pub attempts: usize,
    pub accepts: usize,
    pub total_gain: f64,
    pub best_gain: f64,
}

impl KindStats {
    pub fn accept_rate(&self) -> f64 {
        if self.attempts == 0 {
            0.0
        } else {
            self.accepts as f64 / self.attempts as f64
        }
    }
}

/// Shared empirical memory maintained across all Swarm Sort passes.
#[derive(Clone, Debug)]
pub struct ResearchLedger {
    pub stats: [KindStats; 7],
    pub total_attempts: usize,
}

impl Default for ResearchLedger {
    fn default() -> Self {
        Self {
            stats: [KindStats::default(); 7],
            total_attempts: 0,
        }
    }
}

impl ResearchLedger {
    pub fn record(&mut self, kind: WorkKind, accepted: bool, score_delta: f64) {
        self.total_attempts += 1;
        let s = &mut self.stats[kind.index()];
        s.attempts += 1;
        if accepted {
            s.accepts += 1;
            let gain = score_delta.max(0.0);
            s.total_gain += gain;
            if gain > s.best_gain {
                s.best_gain = gain;
            }
        }
    }

    /// Balanced UCB1 empirical bonus: guarantees every research work kind gets
    /// explored before exploiting the highest-yield updates, with mild anti-monopoly damping.
    pub fn empirical_bonus(&self, kind: WorkKind) -> f64 {
        let s = &self.stats[kind.index()];
        if s.attempts == 0 {
            return 0.60;
        }
        let avg_gain = s.total_gain / s.attempts as f64;
        let exploit = 0.25 * s.accept_rate() + 0.35 * avg_gain.min(0.35);
        let explore =
            0.28 * (((self.total_attempts + 1) as f64).ln() / s.attempts as f64).sqrt().min(1.6);
        let share = s.attempts as f64 / (self.total_attempts.max(1) as f64);
        let monopoly_penalty = if share > 0.30 { (share - 0.30) * 0.45 } else { 0.0 };
        exploit + explore - monopoly_penalty
    }
}

pub struct Researcher;

impl Researcher {
    /// Scans every layer and IEEE-754 bit sensitivity of `target`, compares with `partner`,
    /// and selects the single highest-priority WorkOrder for the pair to execute.
    #[allow(clippy::too_many_arguments)]
    pub fn pick_work(
        target: &NeuralModel,
        partner: &NeuralModel,
        target_train: &EvalMetrics,
        target_val: &EvalMetrics,
        partner_val: &EvalMetrics,
        dataset: &Dataset,
        ledger: &ResearchLedger,
        pass: usize,
        rng: &mut Rng,
    ) -> (WorkOrder, Vec<LayerDiagnostics>) {
        let diagnostics = target.inspect_layer_bits(&dataset.train, &dataset.val);
        let mut candidates: Vec<WorkOrder> = Vec::new();

        let num_hidden = target.num_hidden_layers();
        let gen_gap = (target_val.loss - target_train.loss).max(0.0);

        // 1. Research: Bit-level sensitivity scan across every layer.
        if let Some(most_bit_sensitive) = diagnostics.iter().max_by(|a, b| {
            let sa = a.q4_loss_delta + 2.5 * a.q8_loss_delta + 0.08 * a.grad_norm;
            let sb = b.q4_loss_delta + 2.5 * b.q8_loss_delta + 0.08 * b.grad_norm;
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let bit_signal = (most_bit_sensitive.q4_loss_delta * 2.0
                + most_bit_sensitive.q8_loss_delta * 6.0
                + 0.10 * most_bit_sensitive.grad_norm.min(3.0))
            .min(0.45);
            let priority = 0.46
                + bit_signal
                + ledger.empirical_bonus(WorkKind::BitRefine)
                + rng.uniform(0.0, 0.22);
            candidates.push(WorkOrder {
                action: WorkAction::BitRefine {
                    layer_idx: most_bit_sensitive.layer_idx,
                    top_weights: most_bit_sensitive.top_sensitive_weights.clone(),
                    polish_steps: 36,
                },
                priority,
                rationale: format!(
                    "L{} bit-scan: q4_dL={:.4}, q8_dL={:.5}, |g|={:.3}",
                    most_bit_sensitive.layer_idx,
                    most_bit_sensitive.q4_loss_delta,
                    most_bit_sensitive.q8_loss_delta,
                    most_bit_sensitive.grad_norm
                ),
            });
        }

        // 2. Research: Capacity / Width bottleneck on hidden layers.
        if num_hidden > 0 {
            if let Some(narrow_or_active) = diagnostics[..num_hidden]
                .iter()
                .filter(|d| d.out_dim < 24)
                .max_by(|a, b| {
                    let sa = (24.0 - a.out_dim as f64) * 0.03 + a.grad_norm + a.dead_neuron_ratio;
                    let sb = (24.0 - b.out_dim as f64) * 0.03 + b.grad_norm + b.dead_neuron_ratio;
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                let underfit_boost = if target_val.accuracy < 0.88 {
                    0.26
                } else {
                    0.06
                };
                let add_units = if narrow_or_active.out_dim < 10 { 4 } else { 3 };
                let priority = 0.40
                    + underfit_boost
                    + (1.0 - narrow_or_active.out_dim as f64 / 24.0) * 0.20
                    + ledger.empirical_bonus(WorkKind::GrowWidth)
                    + rng.uniform(0.0, 0.20);
                candidates.push(WorkOrder {
                    action: WorkAction::GrowWidth {
                        layer_idx: narrow_or_active.layer_idx,
                        add_units,
                        finetune_steps: 55,
                    },
                    priority,
                    rationale: format!(
                        "L{} width={} needs capacity (val_acc={:.1}%, dead={:.0}%)",
                        narrow_or_active.layer_idx,
                        narrow_or_active.out_dim,
                        target_val.accuracy * 100.0,
                        narrow_or_active.dead_neuron_ratio * 100.0
                    ),
                });
            }
        }

        // 3. Research: Depth growth (insert a near-identity residual layer).
        if num_hidden > 0 && num_hidden < 3 {
            let after_layer = num_hidden - 1;
            let width_ready = target.layers[after_layer].out_dim >= 6;
            if width_ready {
                let act_choices = [Activation::Tanh, Activation::Gelu, Activation::Silu];
                let new_act =
                    act_choices[(pass + target.id + rng.usize_range(3)) % act_choices.len()];
                let depth_need = if num_hidden == 1 && target_val.accuracy < 0.94 {
                    0.34
                } else if num_hidden == 2 && target_val.accuracy < 0.96 {
                    0.20
                } else {
                    0.04
                };
                let priority = 0.44
                    + depth_need
                    + ledger.empirical_bonus(WorkKind::GrowDepth)
                    + rng.uniform(0.0, 0.22);
                candidates.push(WorkOrder {
                    action: WorkAction::GrowDepth {
                        after_layer,
                        activation: new_act,
                        finetune_steps: 65,
                    },
                    priority,
                    rationale: format!(
                        "depth={num_hidden} limiting boundary (val_acc={:.1}%, val_loss={:.4})",
                        target_val.accuracy * 100.0,
                        target_val.loss
                    ),
                });
            }
        }

        // 4. Research: Hard-example weighted training for misclassified residual hotspots.
        {
            let max_sample_loss = target_train
                .per_sample_loss
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let hard_ratio = (1.0 - target_train.accuracy).max(0.0);
            let priority = 0.46
                + (0.28 * hard_ratio + 0.06 * max_sample_loss.min(3.0))
                + ledger.empirical_bonus(WorkKind::HardExampleTrain)
                + rng.uniform(0.0, 0.20);
            candidates.push(WorkOrder {
                action: WorkAction::HardExampleTrain {
                    steps: 65,
                    hardness_power: if target_val.accuracy > 0.85 { 1.35 } else { 0.85 },
                },
                priority,
                rationale: format!(
                    "hard-example focus: train_err={:.1}%, max_loss={:.3}",
                    hard_ratio * 100.0,
                    max_sample_loss
                ),
            });
        }

        // 5. Research: Activation swap if a hidden layer shows dead neurons or low gain.
        if num_hidden > 0 {
            if let Some(weak_act_layer) = diagnostics[..num_hidden].iter().max_by(|a, b| {
                a.dead_neuron_ratio
                    .partial_cmp(&b.dead_neuron_ratio)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                let alternatives: Vec<Activation> = Activation::hidden_variants()
                    .into_iter()
                    .filter(|&a| a != weak_act_layer.activation)
                    .collect();
                let picked = alternatives[rng.usize_range(alternatives.len())];
                let dead_boost = if weak_act_layer.dead_neuron_ratio > 0.08 {
                    0.35
                } else {
                    0.10
                };
                let priority = 0.38
                    + dead_boost
                    + ledger.empirical_bonus(WorkKind::SwapActivation)
                    + rng.uniform(0.0, 0.20);
                candidates.push(WorkOrder {
                    action: WorkAction::SwapActivation {
                        layer_idx: weak_act_layer.layer_idx,
                        new_activation: picked,
                        adapt_steps: 55,
                    },
                    priority,
                    rationale: format!(
                        "L{} dead_ratio={:.0}% -> test {} activation",
                        weak_act_layer.layer_idx,
                        weak_act_layer.dead_neuron_ratio * 100.0,
                        picked.name()
                    ),
                });
            }
        }

        // 6. Research: Hyperparameter adaptation based on generalization gap / plateau.
        {
            let (lr_scale, l2_scale, reason) = if gen_gap > 0.08 {
                (
                    0.72,
                    2.0,
                    format!("overfit gap={gen_gap:.4} -> shrink LR, raise L2"),
                )
            } else if target_val.loss > 0.35 {
                (
                    1.25,
                    0.75,
                    format!("underfit val_loss={:.4} -> boost LR, ease L2", target_val.loss),
                )
            } else {
                (
                    0.82,
                    1.15,
                    format!("fine convergence val_loss={:.4} -> anneal LR", target_val.loss),
                )
            };
            let priority = 0.42
                + (gen_gap * 1.4).min(0.35)
                + ledger.empirical_bonus(WorkKind::TuneHyperParams)
                + rng.uniform(0.0, 0.20);
            candidates.push(WorkOrder {
                action: WorkAction::TuneHyperParams {
                    lr_scale,
                    l2_scale,
                    steps: 55,
                },
                priority,
                rationale: reason,
            });
        }

        // 7. Research: Pairwise knowledge grafting from a stronger sort partner.
        if partner_val.loss + 0.015 < target_val.loss
            || partner_val.accuracy > target_val.accuracy + 0.01
        {
            let matching_layer = (0..target.layers.len().min(partner.layers.len())).find(|&i| {
                target.layers[i].in_dim == partner.layers[i].in_dim
                    && target.layers[i].out_dim == partner.layers[i].out_dim
            });
            let gap = (target_val.loss - partner_val.loss).max(0.0)
                + (partner_val.accuracy - target_val.accuracy).max(0.0);
            let clone_partner_base = matching_layer.is_none() || gap > 0.14;
            let priority = 0.50
                + (gap * 0.9).min(0.45)
                + ledger.empirical_bonus(WorkKind::PairwiseGraft)
                + rng.uniform(0.0, 0.18);
            candidates.push(WorkOrder {
                action: WorkAction::PairwiseGraft {
                    layer_idx: matching_layer,
                    blend: 0.65,
                    clone_partner_base,
                    finetune_steps: 55,
                },
                priority,
                rationale: format!(
                    "partner leads by val_dL={:.4}, dAcc={:+.1}% -> pairwise graft",
                    target_val.loss - partner_val.loss,
                    (partner_val.accuracy - target_val.accuracy) * 100.0
                ),
            });
        }

        // Select the single highest-priority WorkOrder.
        candidates.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let best = candidates.remove(0);
        (best, diagnostics)
    }
}
