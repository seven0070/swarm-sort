//! Dynamic Evolutionary Operator Creation & Recursive Meta-Evolution (`v2.0.0`).
//!
//! Composes multi-step neural evolution pipelines (`EvolutionaryOperatorProgram`) from
//! strongly typed [`AtomicOp`] primitives (GroMo SVD growth, residual depth insertion,
//! architecture family switches, MoE/Conv1d expansion, magnitude pruning, saddle-point
//! perturbation, IEEE-754 mantissa refinement, and symbolic learning-algorithm training),
//! and recursively evolves the operator library itself via UCB1-Pareto selection,
//! sub-pipeline crossover, and atomic primitive mutation.

use std::time::Instant;

use crate::algo_synth::{train_model_with_algorithm, AlgorithmLibrary};
use crate::dataset::Sample;
use crate::gromo;
use crate::model::{
    extract_json_bracket_section, extract_json_string_array, quantize_mantissa_bits,
    split_top_level_objects, Activation, ModelFamily, NeuralModel,
};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, json_escape};
use crate::rng::Rng;

const MAX_OPERATOR_STEPS: usize = 4;
const MAX_OPERATOR_LIBRARY_JSON: usize = 128;

/// Atomic architecture, weight, precision, or training transformation primitive.
#[derive(Clone, Debug, PartialEq)]
pub enum AtomicOp {
    GroMoExpand { add_neurons: usize },
    InsertResidual { act: Activation },
    SwitchFamily { family: ModelFamily, hidden: usize },
    AddMoeExpert,
    AddConvFilter,
    SwapHiddenActivation { act: Activation },
    PruneSmallWeights { ratio: f64 },
    PerturbWeights { sigma: f64 },
    MantissaRefine { bits: u8 },
    TrainWithAlgo { algo_id: Option<usize>, steps: usize },
}

impl AtomicOp {
    /// Clamps parameters into safe Tier-0 bounds.
    pub fn clamped(self) -> Self {
        match self {
            Self::GroMoExpand { add_neurons } => Self::GroMoExpand {
                add_neurons: add_neurons.clamp(1, 8),
            },
            Self::InsertResidual { act } => Self::InsertResidual {
                act: if act == Activation::Linear {
                    Activation::Silu
                } else {
                    act
                },
            },
            Self::SwitchFamily { family, hidden } => Self::SwitchFamily {
                family,
                hidden: hidden.clamp(4, 24),
            },
            Self::AddMoeExpert => Self::AddMoeExpert,
            Self::AddConvFilter => Self::AddConvFilter,
            Self::SwapHiddenActivation { act } => Self::SwapHiddenActivation {
                act: if act == Activation::Linear {
                    Activation::Gelu
                } else {
                    act
                },
            },
            Self::PruneSmallWeights { ratio } => Self::PruneSmallWeights {
                ratio: if ratio.is_finite() {
                    ratio.clamp(0.05, 0.35)
                } else {
                    0.15
                },
            },
            Self::PerturbWeights { sigma } => Self::PerturbWeights {
                sigma: if sigma.is_finite() {
                    sigma.clamp(0.005, 0.08)
                } else {
                    0.02
                },
            },
            Self::MantissaRefine { bits } => Self::MantissaRefine {
                bits: bits.clamp(6, 16),
            },
            Self::TrainWithAlgo { algo_id, steps } => Self::TrainWithAlgo {
                algo_id,
                steps: steps.clamp(6, 60),
            },
        }
    }

    /// Serializes this atomic primitive into a compact, unambiguous human-readable spec token.
    pub fn to_spec_str(&self) -> String {
        match *self {
            Self::GroMoExpand { add_neurons } => format!("gromo_expand({})", add_neurons.clamp(1, 8)),
            Self::InsertResidual { act } => format!("insert_residual({})", act.name()),
            Self::SwitchFamily { family, hidden } => {
                format!("switch_family({},{})", family.name(), hidden.clamp(4, 24))
            }
            Self::AddMoeExpert => "add_moe_expert".to_string(),
            Self::AddConvFilter => "add_conv_filter".to_string(),
            Self::SwapHiddenActivation { act } => format!("swap_activation({})", act.name()),
            Self::PruneSmallWeights { ratio } => format!("prune_weights({:.4})", ratio.clamp(0.05, 0.35)),
            Self::PerturbWeights { sigma } => format!("perturb_weights({:.4})", sigma.clamp(0.005, 0.08)),
            Self::MantissaRefine { bits } => format!("mantissa_refine({})", bits.clamp(6, 16)),
            Self::TrainWithAlgo { algo_id, steps } => match algo_id {
                Some(id) => format!("train(algo={id},steps={})", steps.clamp(6, 60)),
                None => format!("train(algo=auto,steps={})", steps.clamp(6, 60)),
            },
        }
    }

    /// Parses a serialized spec token produced by [`to_spec_str`].
    pub fn from_spec_str(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s == "add_moe_expert" {
            return Ok(Self::AddMoeExpert);
        }
        if s == "add_conv_filter" {
            return Ok(Self::AddConvFilter);
        }

        let open = s
            .find('(')
            .ok_or_else(|| format!("malformed atomic op spec '{s}'"))?;
        if !s.ends_with(')') {
            return Err(format!("missing closing ')' in atomic op spec '{s}'"));
        }
        let op_name = &s[..open];
        let args = &s[open + 1..s.len() - 1];

        let parsed = match op_name {
            "gromo_expand" => {
                let n = args
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid gromo_expand neurons '{args}'"))?;
                Self::GroMoExpand { add_neurons: n }
            }
            "insert_residual" => {
                let act = Activation::from_str(args.trim())
                    .ok_or_else(|| format!("invalid activation '{args}'"))?;
                Self::InsertResidual { act }
            }
            "switch_family" => {
                let parts: Vec<&str> = args.split(',').map(|p| p.trim()).collect();
                if parts.len() != 2 {
                    return Err(format!("switch_family expects 2 args, got '{args}'"));
                }
                let family = ModelFamily::from_str(parts[0])?;
                let hidden = parts[1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid hidden size '{}'", parts[1]))?;
                Self::SwitchFamily { family, hidden }
            }
            "swap_activation" => {
                let act = Activation::from_str(args.trim())
                    .ok_or_else(|| format!("invalid activation '{args}'"))?;
                Self::SwapHiddenActivation { act }
            }
            "prune_weights" => {
                let ratio = args
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("invalid prune ratio '{args}'"))?;
                if !ratio.is_finite() {
                    return Err("non-finite prune ratio".to_string());
                }
                Self::PruneSmallWeights { ratio }
            }
            "perturb_weights" => {
                let sigma = args
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("invalid perturb sigma '{args}'"))?;
                if !sigma.is_finite() {
                    return Err("non-finite perturb sigma".to_string());
                }
                Self::PerturbWeights { sigma }
            }
            "mantissa_refine" => {
                let bits = args
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| format!("invalid mantissa bits '{args}'"))?;
                Self::MantissaRefine { bits }
            }
            "train" => {
                let mut algo_id: Option<usize> = None;
                let mut steps: Option<usize> = None;
                for kv in args.split(',') {
                    let kv = kv.trim();
                    if let Some(v) = kv.strip_prefix("algo=") {
                        if v != "auto" {
                            let id = v
                                .parse::<usize>()
                                .map_err(|_| format!("invalid train algo id '{v}'"))?;
                            algo_id = Some(id);
                        }
                    } else if let Some(v) = kv.strip_prefix("steps=") {
                        let st = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid train steps '{v}'"))?;
                        steps = Some(st);
                    }
                }
                let st = steps.ok_or_else(|| format!("missing steps in '{s}'"))?;
                Self::TrainWithAlgo { algo_id, steps: st }
            }
            other => return Err(format!("unknown atomic op '{other}'")),
        };

        Ok(parsed.clamped())
    }
}

/// Multi-step composite evolutionary operator program (`1..=4` atomic primitives).
#[derive(Clone, Debug)]
pub struct EvolutionaryOperatorProgram {
    pub id: usize,
    pub name: String,
    pub generation_created: usize,
    pub parent_ids: Vec<usize>,
    pub steps: Vec<AtomicOp>,
    pub trials: usize,
    pub verified_wins: usize,
    pub cumulative_val_gain: f64,
    pub avg_cost_ms: f64,
    pub avg_param_delta: f64,
}

impl EvolutionaryOperatorProgram {
    /// UCB1-Pareto selection score combining verified win rate, mean validation gain,
    /// exploration bonus, and compute-time penalty relative to `budget_ms`.
    pub fn ucb1_pareto_score(&self, total_trials: usize, budget_ms: f64) -> f64 {
        if self.trials == 0 {
            return 3.0;
        }
        let n = self.trials as f64;
        let win_rate = self.verified_wins as f64 / n;
        let mean_gain = (self.cumulative_val_gain / n).clamp(-1.0, 1.0);
        let explore = 1.15 * (((total_trials.max(1) as f64).ln().max(0.0)) / n).sqrt();
        let time_penalty = 0.08 * (self.avg_cost_ms / budget_ms.max(1.0)).clamp(0.0, 4.0);
        0.50 * win_rate + 0.50 * (mean_gain * 5.0).clamp(-1.0, 1.5) + explore - time_penalty
    }

    fn empirical_roi(&self) -> f64 {
        if self.trials == 0 {
            return 0.0;
        }
        let n = self.trials as f64;
        let win_rate = self.verified_wins as f64 / n;
        let mean_gain = (self.cumulative_val_gain / n).clamp(-1.0, 1.0);
        0.55 * win_rate + 0.45 * (mean_gain * 5.0).clamp(-1.0, 1.5)
    }

    /// Human-readable pipeline specification, e.g.
    /// `"gromo_expand(4) -> insert_residual(silu) -> train(algo=5,steps=25)"`.
    pub fn pipeline_spec(&self) -> String {
        self.steps
            .iter()
            .map(AtomicOp::to_spec_str)
            .collect::<Vec<_>>()
            .join(" -> ")
    }

    pub fn to_json(&self) -> String {
        let parents: Vec<String> = self.parent_ids.iter().map(|p| p.to_string()).collect();
        let ops: Vec<String> = self
            .steps
            .iter()
            .map(|op| format!("\"{}\"", json_escape(&op.to_spec_str())))
            .collect();
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation_created\":{},\"parent_ids\":[{}],\"steps\":[{}],\"trials\":{},\"verified_wins\":{},\"cumulative_val_gain\":{:.8},\"avg_cost_ms\":{:.6},\"avg_param_delta\":{:.4}}}",
            self.id,
            json_escape(&self.name),
            self.generation_created,
            parents.join(","),
            ops.join(","),
            self.trials,
            self.verified_wins,
            self.cumulative_val_gain,
            self.avg_cost_ms,
            self.avg_param_delta,
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_usize_bounded(raw, "id", 1_000_000_000)?;
        let name = extract_json_string_for_key(raw, "name")
            .ok_or_else(|| "missing operator 'name'".to_string())?;
        let generation_created =
            extract_json_usize_bounded(raw, "generation_created", 10_000_000)?;
        let parent_ids = extract_json_usize_array(raw, "\"parent_ids\"", 16, 1_000_000_000)?;
        let step_strs = extract_json_string_array(raw, "\"steps\"")
            .ok_or_else(|| "missing operator 'steps'".to_string())?;
        if step_strs.is_empty() || step_strs.len() > MAX_OPERATOR_STEPS {
            return Err(format!(
                "operator steps count {} outside 1..={MAX_OPERATOR_STEPS}",
                step_strs.len()
            ));
        }
        let mut steps = Vec::with_capacity(step_strs.len());
        for s in &step_strs {
            steps.push(AtomicOp::from_spec_str(s)?);
        }

        let trials = extract_json_usize_bounded(raw, "trials", 100_000_000)?;
        let verified_wins = extract_json_usize_bounded(raw, "verified_wins", 100_000_000)?.min(trials);
        let cumulative_val_gain = extract_finite_f64(raw, "cumulative_val_gain")?;
        let avg_cost_ms = extract_finite_f64(raw, "avg_cost_ms")?.max(0.0);
        let avg_param_delta = extract_finite_f64(raw, "avg_param_delta")?;

        Ok(Self {
            id,
            name,
            generation_created,
            parent_ids,
            steps,
            trials,
            verified_wins,
            cumulative_val_gain,
            avg_cost_ms,
            avg_param_delta,
        })
    }
}

/// Output and resource telemetry of executing an [`EvolutionaryOperatorProgram`] on a base model.
#[derive(Clone, Debug)]
pub struct OperatorExecutionResult {
    pub candidate: NeuralModel,
    pub algo_used_id: usize,
    pub elapsed_ms: f64,
    pub param_delta: isize,
    pub applied_ops: usize,
    pub actual_train_steps: usize,
}

/// Executes every [`AtomicOp`] in `op` sequentially on a cloned `base` model.
/// Gracefully adapts non-applicable operations and guarantees finite weights via rollback.
pub fn execute_operator(
    op: &EvolutionaryOperatorProgram,
    base: &NeuralModel,
    train_samples: &[Sample],
    inner_val: &[Sample],
    algo_lib: &AlgorithmLibrary,
    step_scale: f64,
    rng: &mut Rng,
) -> OperatorExecutionResult {
    let t0 = Instant::now();
    let base_params = base.param_count();
    let mut cand = base.clone();
    let mut applied_ops = 0usize;
    let mut actual_train_steps = 0usize;
    let mut algo_used_id = algo_lib.best_algorithm().id;
    let scale = if step_scale.is_finite() {
        step_scale.clamp(0.25, 2.5)
    } else {
        1.0
    };

    for raw_step in &op.steps {
        let step = raw_step.clone().clamped();
        let pre_step = cand.clone();
        let did_apply = match step {
            AtomicOp::GroMoExpand { add_neurons } => {
                let mut ok = false;
                if cand.family == ModelFamily::Mlp
                    && cand.layers.len() >= 2
                    && !train_samples.is_empty()
                {
                    let (reports, mut matrices, spot_passes) =
                        gromo::spot_expressivity_bottleneck_with_matrices(&cand, train_samples);
                    // Unconditionally bill every full-dataset backprop pass executed during
                    // bottleneck spotting, even if select_top_bottleneck_layer returns None.
                    actual_train_steps = actual_train_steps.saturating_add(spot_passes);
                    if let Some(layer_idx) = gromo::select_top_bottleneck_layer(&reports, add_neurons) {
                        let precomputed = matrices.get_mut(layer_idx).and_then(Option::take);
                        let g_res = gromo::gromo_grow_layer_with_precomputed_bottleneck(
                            &mut cand,
                            layer_idx,
                            add_neurons,
                            train_samples,
                            inner_val,
                            precomputed,
                        );
                        actual_train_steps =
                            actual_train_steps.saturating_add(g_res.train_steps_executed);
                        if g_res.accepted {
                            cand.push_lineage(format!(
                                "op_gromo(L{layer_idx},+{})",
                                g_res.added_neurons
                            ));
                            ok = true;
                        } else if cand.grow_hidden_layer(layer_idx, add_neurons.min(4), rng) {
                            cand.push_lineage(format!(
                                "op_grow_fallback(L{layer_idx},+{})",
                                add_neurons.min(4)
                            ));
                            ok = true;
                        }
                    }
                }
                if !ok && cand.num_hidden_layers() > 0 {
                    let idx = rng.usize_range(cand.num_hidden_layers());
                    if cand.grow_hidden_layer(idx, add_neurons, rng) {
                        cand.push_lineage(format!("op_grow(L{idx},+{add_neurons})"));
                        ok = true;
                    }
                }
                ok
            }
            AtomicOp::InsertResidual { act } => {
                if cand.num_hidden_layers() > 0 {
                    let after = rng.usize_range(cand.num_hidden_layers());
                    if cand.insert_residual_layer(after, act, rng) {
                        cand.push_lineage(format!(
                            "op_insert_res(after={after},{})",
                            act.name()
                        ));
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            AtomicOp::SwitchFamily { family, hidden } => {
                let effective_family = if family == ModelFamily::Conv1d && cand.input_dim < 4 {
                    ModelFamily::Mlp
                } else {
                    family
                };
                let act = cand
                    .layers
                    .first()
                    .map(|l| l.activation)
                    .filter(|&a| a != Activation::Linear)
                    .unwrap_or(Activation::Silu);
                let mut switched = NeuralModel::new_seed_for_family(
                    cand.id,
                    effective_family,
                    cand.input_dim,
                    hidden,
                    cand.num_classes,
                    cand.class_names.clone(),
                    cand.norm_mean.clone(),
                    cand.norm_std.clone(),
                    act,
                    cand.hparams.clone(),
                    rng,
                );
                switched.generation = cand.generation;
                switched.push_lineage(format!(
                    "op_switch_family({},h={hidden})",
                    effective_family.name()
                ));
                cand = switched;
                true
            }
            AtomicOp::AddMoeExpert => {
                if cand.add_moe_expert(rng) {
                    true
                } else if cand.num_hidden_layers() > 0 && cand.grow_hidden_layer(0, 2, rng) {
                    cand.push_lineage("op_moe_fallback_grow(+2)".to_string());
                    true
                } else {
                    false
                }
            }
            AtomicOp::AddConvFilter => {
                if cand.add_conv_filter(rng) {
                    cand.push_lineage("op_add_conv_filter".to_string());
                    true
                } else if cand.num_hidden_layers() > 0 && cand.grow_hidden_layer(0, 2, rng) {
                    cand.push_lineage("op_conv_fallback_grow(+2)".to_string());
                    true
                } else {
                    false
                }
            }
            AtomicOp::SwapHiddenActivation { act } => {
                let nh = cand.num_hidden_layers();
                let mut ok = false;
                if nh > 0 {
                    let start = rng.usize_range(nh);
                    for off in 0..nh {
                        let idx = (start + off) % nh;
                        if cand.set_layer_activation(idx, act) {
                            cand.push_lineage(format!("op_swap_act(L{idx},{})", act.name()));
                            ok = true;
                            break;
                        }
                    }
                }
                ok
            }
            AtomicOp::PruneSmallWeights { ratio } => cand.prune_small_weights(ratio) > 0,
            AtomicOp::PerturbWeights { sigma } => {
                cand.perturb_weights(sigma, rng);
                true
            }
            AtomicOp::MantissaRefine { bits } => {
                let keep = bits as u32;
                let mut refined = 0usize;
                for layer in &mut cand.layers {
                    for w in &mut layer.weights {
                        let q = quantize_mantissa_bits(*w, keep);
                        if q.is_finite() {
                            *w = q;
                            refined += 1;
                        }
                    }
                }
                if let Some(m) = &mut cand.moe {
                    for ew in &mut m.expert_w {
                        for w in ew.iter_mut() {
                            let q = quantize_mantissa_bits(*w, keep);
                            if q.is_finite() {
                                *w = q;
                                refined += 1;
                            }
                        }
                    }
                }
                if let Some(c) = &mut cand.conv1d {
                    for w in &mut c.weights {
                        let q = quantize_mantissa_bits(*w, keep);
                        if q.is_finite() {
                            *w = q;
                            refined += 1;
                        }
                    }
                }
                if refined > 0 {
                    cand.push_lineage(format!("op_mantissa_refine(b={bits})"));
                    true
                } else {
                    false
                }
            }
            AtomicOp::TrainWithAlgo { algo_id, steps } => {
                let algo = algo_id
                    .and_then(|id| algo_lib.get_by_id(id).cloned())
                    .unwrap_or_else(|| algo_lib.select_ucb1(rng));
                let eff_steps = ((steps as f64) * scale).round().clamp(4.0, 80.0) as usize;
                let train_seed = rng.next_u64();
                let init_valid = !train_samples.is_empty()
                    && cand.param_count() > 0
                    && eff_steps > 0
                    && cand.flatten_params().iter().all(|v| v.is_finite());
                let before_adam = cand.adam_step;
                train_model_with_algorithm(&mut cand, train_samples, eff_steps, &algo, None, train_seed);
                let completed = cand.adam_step.saturating_sub(before_adam) as usize;
                let executed = if !init_valid {
                    0
                } else if completed >= eff_steps {
                    completed
                } else {
                    // Early exit occurred after executing the backprop pass of step `completed`.
                    completed.saturating_add(1).min(eff_steps)
                };
                actual_train_steps = actual_train_steps.saturating_add(executed);
                algo_used_id = algo.id;
                cand.push_lineage(format!("op_train(algo={},steps={executed})", algo.id));
                executed > 0
            }
        };

        let params_ok = cand.flatten_params().iter().all(|v| v.is_finite());
        let forward_ok = train_samples
            .first()
            .map_or(true, |s| cand.predict_logits(&s.features).iter().all(|v| v.is_finite()));
        if !params_ok || !forward_ok {
            cand = pre_step;
        } else if did_apply {
            applied_ops = applied_ops.saturating_add(1);
        }
    }

    if !cand.flatten_params().iter().all(|v| v.is_finite()) {
        cand = base.clone();
        applied_ops = 0;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let param_delta = cand.param_count() as isize - base_params as isize;
    OperatorExecutionResult {
        candidate: cand,
        algo_used_id,
        elapsed_ms,
        param_delta,
        applied_ops,
        actual_train_steps,
    }
}

/// Self-evolving library of composite [`EvolutionaryOperatorProgram`] pipelines.
#[derive(Clone, Debug)]
pub struct OperatorLibrary {
    pub operators: Vec<EvolutionaryOperatorProgram>,
    pub next_id: usize,
    pub total_created: usize,
    pub total_pruned: usize,
}

impl OperatorLibrary {
    /// Seeds the library with 6 foundational multi-family evolutionary operators.
    pub fn new_seeded() -> Self {
        let mk = |id: usize, name: &str, steps: Vec<AtomicOp>| EvolutionaryOperatorProgram {
            id,
            name: name.to_string(),
            generation_created: 0,
            parent_ids: Vec::new(),
            steps,
            trials: 0,
            verified_wins: 0,
            cumulative_val_gain: 0.0,
            avg_cost_ms: 0.0,
            avg_param_delta: 0.0,
        };

        Self {
            operators: vec![
                mk(
                    0,
                    "gromo_train",
                    vec![
                        AtomicOp::GroMoExpand { add_neurons: 4 },
                        AtomicOp::TrainWithAlgo {
                            algo_id: None,
                            steps: 24,
                        },
                    ],
                ),
                mk(
                    1,
                    "moe_switch_train",
                    vec![
                        AtomicOp::SwitchFamily {
                            family: ModelFamily::Moe,
                            hidden: 12,
                        },
                        AtomicOp::TrainWithAlgo {
                            algo_id: None,
                            steps: 32,
                        },
                    ],
                ),
                mk(
                    2,
                    "conv1d_switch_train",
                    vec![
                        AtomicOp::SwitchFamily {
                            family: ModelFamily::Conv1d,
                            hidden: 12,
                        },
                        AtomicOp::TrainWithAlgo {
                            algo_id: None,
                            steps: 32,
                        },
                    ],
                ),
                mk(
                    3,
                    "residual_insert_train",
                    vec![
                        AtomicOp::InsertResidual {
                            act: Activation::Silu,
                        },
                        AtomicOp::TrainWithAlgo {
                            algo_id: None,
                            steps: 24,
                        },
                    ],
                ),
                mk(
                    4,
                    "prune_retrain",
                    vec![
                        AtomicOp::PruneSmallWeights { ratio: 0.15 },
                        AtomicOp::TrainWithAlgo {
                            algo_id: None,
                            steps: 24,
                        },
                    ],
                ),
                mk(
                    5,
                    "perturb_refine",
                    vec![
                        AtomicOp::PerturbWeights { sigma: 0.025 },
                        AtomicOp::MantissaRefine { bits: 12 },
                        AtomicOp::TrainWithAlgo {
                            algo_id: None,
                            steps: 24,
                        },
                    ],
                ),
            ],
            next_id: 6,
            total_created: 0,
            total_pruned: 0,
        }
    }

    pub fn total_trials(&self) -> usize {
        self.operators
            .iter()
            .fold(0usize, |acc, o| acc.saturating_add(o.trials))
    }

    /// Selects the top `k` candidate operators using UCB1-Pareto scoring.
    pub fn select_candidates_ucb1(
        &self,
        k: usize,
        budget_ms: f64,
        rng: &mut Rng,
    ) -> Vec<EvolutionaryOperatorProgram> {
        if self.operators.is_empty() || k == 0 {
            return Vec::new();
        }
        let tot = self.total_trials();
        let mut scored: Vec<(usize, f64)> = self
            .operators
            .iter()
            .enumerate()
            .map(|(i, op)| (i, op.ucb1_pareto_score(tot, budget_ms) + rng.uniform(0.0, 1e-4)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(k.min(self.operators.len()))
            .map(|(i, _)| self.operators[i].clone())
            .collect()
    }

    /// Selects up to `k` empirically proven elite operators for deployment (strictly preferring
    /// `verified_wins >= 1` ranked by Bayesian-shrunk win rate + gain, without UCB1 exploration noise).
    pub fn select_proven_elites(&self, k: usize) -> Vec<EvolutionaryOperatorProgram> {
        if self.operators.is_empty() || k == 0 {
            return Vec::new();
        }
        let score_op = |op: &EvolutionaryOperatorProgram| -> f64 {
            let denom = (op.trials as f64) + 3.0;
            let win_bonus = if op.verified_wins > 0 { 1.0 } else { 0.0 };
            let shrunk_win = (op.verified_wins as f64) / denom;
            let shrunk_gain = op.cumulative_val_gain / denom;
            let s = win_bonus + shrunk_win * 2.0 + shrunk_gain * 4.0;
            if s.is_finite() { s } else { -1.0 }
        };
        let mut scored: Vec<(usize, f64)> = self
            .operators
            .iter()
            .enumerate()
            .map(|(i, op)| (i, score_op(op)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(k.min(self.operators.len()))
            .map(|(i, _)| self.operators[i].clone())
            .collect()
    }

    /// Dynamically invents a brand-new composite [`EvolutionaryOperatorProgram`] via sub-pipeline
    /// crossover from two top UCB1 parents plus atomic primitive mutation / insertion / deletion /
    /// parameter perturbation.
    pub fn create_evolved_operator(
        &mut self,
        generation: usize,
        algo_lib: &AlgorithmLibrary,
        budget_ms: f64,
        rng: &mut Rng,
    ) -> EvolutionaryOperatorProgram {
        let parents = self.select_candidates_ucb1(4, budget_ms, rng);
        let p1 = parents
            .first()
            .cloned()
            .unwrap_or_else(|| Self::new_seeded().operators[0].clone());
        let p2 = if parents.len() >= 2 {
            parents[1 + rng.usize_range(parents.len() - 1)].clone()
        } else {
            p1.clone()
        };

        // 1. Sub-pipeline crossover between p1 prefix and p2 suffix.
        let mut steps: Vec<AtomicOp> = Vec::new();
        let split1 = if p1.steps.len() > 1 {
            1 + rng.usize_range(p1.steps.len() - 1)
        } else {
            p1.steps.len()
        };
        steps.extend(p1.steps.iter().take(split1).cloned());

        let split2 = rng.usize_range(p2.steps.len());
        for op in p2.steps.iter().skip(split2) {
            if steps.len() < MAX_OPERATOR_STEPS {
                steps.push(op.clone());
            }
        }
        if steps.is_empty() {
            steps.push(random_atomic_op(algo_lib, rng));
        }

        // 2. Apply 1..=2 atomic mutations (insert, delete, replace, or perturb params).
        let n_muts = 1 + rng.usize_range(2);
        for _ in 0..n_muts {
            match rng.usize_range(4) {
                0 if steps.len() < MAX_OPERATOR_STEPS => {
                    let pos = rng.usize_range(steps.len() + 1);
                    steps.insert(pos, random_atomic_op(algo_lib, rng));
                }
                1 if steps.len() > 1 => {
                    let pos = rng.usize_range(steps.len());
                    steps.remove(pos);
                }
                2 => {
                    let pos = rng.usize_range(steps.len());
                    steps[pos] = mutate_atomic_op(&steps[pos], algo_lib, rng);
                }
                _ => {
                    let pos = rng.usize_range(steps.len());
                    steps[pos] = random_atomic_op(algo_lib, rng);
                }
            }
        }

        // Ensure pipeline ends with a training step when structural mutations are present.
        let has_train = steps
            .iter()
            .any(|s| matches!(s, AtomicOp::TrainWithAlgo { .. }));
        if !has_train {
            let best_algo_id = if rng.next_f64() < 0.6 && !algo_lib.algorithms.is_empty() {
                Some(algo_lib.best_algorithm().id)
            } else {
                None
            };
            let train_op = AtomicOp::TrainWithAlgo {
                algo_id: best_algo_id,
                steps: 18 + rng.usize_range(25),
            };
            if steps.len() < MAX_OPERATOR_STEPS {
                steps.push(train_op);
            } else if let Some(last) = steps.last_mut() {
                *last = train_op;
            }
        }

        steps.truncate(MAX_OPERATOR_STEPS);
        let steps: Vec<AtomicOp> = steps.into_iter().map(AtomicOp::clamped).collect();

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let parent_ids = if p1.id == p2.id {
            vec![p1.id]
        } else {
            vec![p1.id, p2.id]
        };

        EvolutionaryOperatorProgram {
            id,
            name: format!("evolved_op_g{generation}_{id}"),
            generation_created: generation,
            parent_ids,
            steps,
            trials: 0,
            verified_wins: 0,
            cumulative_val_gain: 0.0,
            avg_cost_ms: 0.0,
            avg_param_delta: 0.0,
        }
    }

    pub fn record_outcome(
        &mut self,
        op_id: usize,
        promoted: bool,
        val_gain: f64,
        elapsed_ms: f64,
        param_delta: isize,
    ) {
        let gain = if val_gain.is_finite() { val_gain } else { 0.0 };
        let ms = if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
            elapsed_ms
        } else {
            0.0
        };
        if let Some(op) = self.operators.iter_mut().find(|o| o.id == op_id) {
            let prev = op.trials;
            op.trials = op.trials.saturating_add(1);
            if promoted {
                op.verified_wins = op.verified_wins.saturating_add(1);
            }
            op.cumulative_val_gain += gain;
            let n = op.trials as f64;
            if prev == 0 {
                op.avg_cost_ms = ms;
                op.avg_param_delta = param_delta as f64;
            } else {
                op.avg_cost_ms = (op.avg_cost_ms * prev as f64 + ms) / n;
                op.avg_param_delta = (op.avg_param_delta * prev as f64 + param_delta as f64) / n;
            }
        }
    }

    /// Admits a newly created operator into the library and prunes stagnant low-ROI operators
    /// beyond `max_ops` while always protecting the top 4 elites.
    pub fn admit_and_prune(&mut self, mut op: EvolutionaryOperatorProgram, max_ops: usize) {
        if op.steps.is_empty() {
            return;
        }
        op.steps.truncate(MAX_OPERATOR_STEPS);
        op.steps = op.steps.into_iter().map(AtomicOp::clamped).collect();

        let spec = op.pipeline_spec();
        if self.operators.iter().any(|o| o.id == op.id || o.pipeline_spec() == spec) {
            return;
        }
        if op.id >= self.next_id {
            self.next_id = op.id.saturating_add(1);
        }
        self.operators.push(op);
        self.total_created = self.total_created.saturating_add(1);

        let cap = max_ops.max(4);
        while self.operators.len() > cap {
            let mut ranked: Vec<(usize, f64)> = self
                .operators
                .iter()
                .enumerate()
                .map(|(idx, o)| (idx, o.empirical_roi()))
                .collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let protected: Vec<usize> = ranked.iter().take(4).map(|&(idx, _)| idx).collect();

            let victim = self
                .operators
                .iter()
                .enumerate()
                .filter(|(idx, _)| !protected.contains(idx))
                .min_by(|(_, a), (_, b)| {
                    a.empirical_roi()
                        .partial_cmp(&b.empirical_roi())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx);

            if let Some(idx) = victim {
                self.operators.remove(idx);
                self.total_pruned = self.total_pruned.saturating_add(1);
            } else {
                break;
            }
        }
    }

    pub fn to_json(&self) -> String {
        let ops: Vec<String> = self.operators.iter().map(|o| o.to_json()).collect();
        format!(
            "{{\n  \"next_id\": {},\n  \"total_created\": {},\n  \"total_pruned\": {},\n  \"operators\": [\n    {}\n  ]\n}}",
            self.next_id,
            self.total_created,
            self.total_pruned,
            ops.join(",\n    ")
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let next_id = extract_json_usize_bounded(raw, "next_id", 1_000_000_000)?;
        let total_created = extract_json_usize_bounded(raw, "total_created", 100_000_000)?;
        let total_pruned = extract_json_usize_bounded(raw, "total_pruned", 100_000_000)?;

        let section = extract_json_bracket_section(raw, "\"operators\"", '[', ']')
            .ok_or_else(|| "missing 'operators' array".to_string())?;
        let objs = split_top_level_objects(section);
        if objs.is_empty() {
            return Err("empty 'operators' array".to_string());
        }
        if objs.len() > MAX_OPERATOR_LIBRARY_JSON {
            return Err(format!(
                "operator library exceeds safety bound ({} > {MAX_OPERATOR_LIBRARY_JSON})",
                objs.len()
            ));
        }

        let mut operators = Vec::with_capacity(objs.len());
        let mut max_seen_id = 0usize;
        for obj in objs {
            let prog = EvolutionaryOperatorProgram::from_json(obj)?;
            max_seen_id = max_seen_id.max(prog.id);
            operators.push(prog);
        }
        let safe_next_id = next_id.max(max_seen_id.saturating_add(1));

        Ok(Self {
            operators,
            next_id: safe_next_id,
            total_created,
            total_pruned,
        })
    }
}

fn random_hidden_activation(rng: &mut Rng) -> Activation {
    let acts = Activation::hidden_variants();
    acts[rng.usize_range(acts.len())]
}

fn random_atomic_op(algo_lib: &AlgorithmLibrary, rng: &mut Rng) -> AtomicOp {
    match rng.usize_range(10) {
        0 => AtomicOp::GroMoExpand {
            add_neurons: 1 + rng.usize_range(8),
        },
        1 => AtomicOp::InsertResidual {
            act: random_hidden_activation(rng),
        },
        2 => {
            let fams = [ModelFamily::Mlp, ModelFamily::Moe, ModelFamily::Conv1d];
            AtomicOp::SwitchFamily {
                family: fams[rng.usize_range(fams.len())],
                hidden: 6 + rng.usize_range(15), // 6..=20
            }
        }
        3 => AtomicOp::AddMoeExpert,
        4 => AtomicOp::AddConvFilter,
        5 => AtomicOp::SwapHiddenActivation {
            act: random_hidden_activation(rng),
        },
        6 => AtomicOp::PruneSmallWeights {
            ratio: rng.uniform(0.06, 0.30),
        },
        7 => AtomicOp::PerturbWeights {
            sigma: rng.uniform(0.008, 0.06),
        },
        8 => AtomicOp::MantissaRefine {
            bits: (8 + rng.usize_range(9)) as u8,
        },
        _ => {
            let algo_id = if !algo_lib.algorithms.is_empty() && rng.next_f64() < 0.65 {
                Some(algo_lib.select_ucb1(rng).id)
            } else {
                None
            };
            AtomicOp::TrainWithAlgo {
                algo_id,
                steps: 12 + rng.usize_range(36),
            }
        }
    }
    .clamped()
}

fn mutate_atomic_op(op: &AtomicOp, algo_lib: &AlgorithmLibrary, rng: &mut Rng) -> AtomicOp {
    match *op {
        AtomicOp::GroMoExpand { add_neurons } => {
            let delta: isize = if rng.next_u64() % 2 == 0 { 2 } else { -2 };
            AtomicOp::GroMoExpand {
                add_neurons: (add_neurons as isize + delta).clamp(1, 8) as usize,
            }
        }
        AtomicOp::InsertResidual { .. } => AtomicOp::InsertResidual {
            act: random_hidden_activation(rng),
        },
        AtomicOp::SwitchFamily { family, hidden } => {
            let fams = [ModelFamily::Mlp, ModelFamily::Moe, ModelFamily::Conv1d];
            let new_fam = if rng.next_f64() < 0.4 {
                fams[rng.usize_range(fams.len())]
            } else {
                family
            };
            let dh: isize = (rng.usize_range(9) as isize) - 4;
            AtomicOp::SwitchFamily {
                family: new_fam,
                hidden: (hidden as isize + dh).clamp(4, 24) as usize,
            }
        }
        AtomicOp::AddMoeExpert => AtomicOp::AddConvFilter,
        AtomicOp::AddConvFilter => AtomicOp::AddMoeExpert,
        AtomicOp::SwapHiddenActivation { .. } => AtomicOp::SwapHiddenActivation {
            act: random_hidden_activation(rng),
        },
        AtomicOp::PruneSmallWeights { ratio } => AtomicOp::PruneSmallWeights {
            ratio: (ratio + rng.uniform(-0.08, 0.08)).clamp(0.05, 0.35),
        },
        AtomicOp::PerturbWeights { sigma } => AtomicOp::PerturbWeights {
            sigma: (sigma * (rng.uniform(-0.4, 0.4)).exp()).clamp(0.005, 0.08),
        },
        AtomicOp::MantissaRefine { bits } => {
            let db: i16 = if rng.next_u64() % 2 == 0 { 2 } else { -2 };
            AtomicOp::MantissaRefine {
                bits: (bits as i16 + db).clamp(6, 16) as u8,
            }
        }
        AtomicOp::TrainWithAlgo { algo_id, steps } => {
            let new_algo = if rng.next_f64() < 0.5 && !algo_lib.algorithms.is_empty() {
                Some(algo_lib.select_ucb1(rng).id)
            } else if rng.next_f64() < 0.25 {
                None
            } else {
                algo_id
            };
            let ds: isize = (rng.usize_range(17) as isize) - 8;
            AtomicOp::TrainWithAlgo {
                algo_id: new_algo,
                steps: (steps as isize + ds).clamp(6, 60) as usize,
            }
        }
    }
    .clamped()
}

fn extract_finite_f64(json: &str, key: &str) -> Result<f64, String> {
    let val = extract_json_number_for_key(json, key)
        .ok_or_else(|| format!("missing or non-finite numeric field '{key}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite field '{key}'"));
    }
    Ok(val)
}

fn extract_json_usize_bounded(json: &str, key: &str, max_val: usize) -> Result<usize, String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            let end = val
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(val.len());
            if end == 0 {
                return Err(format!("invalid unsigned integer for '{key}'"));
            }
            if let Some(next_ch) = val[end..].chars().next() {
                if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                    return Err(format!("non-integer token for '{key}'"));
                }
            }
            let parsed = val[..end]
                .parse::<usize>()
                .map_err(|_| format!("integer overflow for '{key}'"))?;
            if parsed > max_val {
                return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
            }
            return Ok(parsed);
        }
        search_from = abs;
    }
    Err(format!("missing integer field '{key}'"))
}

fn extract_json_usize_array(
    json: &str,
    key_token: &str,
    max_len: usize,
    max_val: usize,
) -> Result<Vec<usize>, String> {
    let inner = extract_json_bracket_section(json, key_token, '[', ']')
        .ok_or_else(|| format!("missing array {key_token}"))?;
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if out.len() >= max_len {
            return Err(format!("array {key_token} exceeds max len {max_len}"));
        }
        let v = t
            .parse::<usize>()
            .map_err(|_| format!("invalid usize '{t}' in {key_token}"))?;
        if v > max_val {
            return Err(format!("value {v} exceeds bound {max_val} in {key_token}"));
        }
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::HyperParams;
    use crate::problem_gen::{
        generate_procedural_problem, ProceduralConceptFamily, ProceduralTaskSpec,
    };

    #[test]
    fn atomic_op_spec_string_round_trips_all_variants() {
        let ops = vec![
            AtomicOp::GroMoExpand { add_neurons: 4 },
            AtomicOp::InsertResidual {
                act: Activation::Silu,
            },
            AtomicOp::SwitchFamily {
                family: ModelFamily::Moe,
                hidden: 14,
            },
            AtomicOp::AddMoeExpert,
            AtomicOp::AddConvFilter,
            AtomicOp::SwapHiddenActivation {
                act: Activation::Gelu,
            },
            AtomicOp::PruneSmallWeights { ratio: 0.175 },
            AtomicOp::PerturbWeights { sigma: 0.0225 },
            AtomicOp::MantissaRefine { bits: 11 },
            AtomicOp::TrainWithAlgo {
                algo_id: Some(5),
                steps: 25,
            },
            AtomicOp::TrainWithAlgo {
                algo_id: None,
                steps: 18,
            },
        ];

        for op in ops {
            let s = op.to_spec_str();
            let parsed = AtomicOp::from_spec_str(&s).expect("valid spec must parse");
            assert_eq!(parsed.to_spec_str(), s);
        }
        assert!(AtomicOp::from_spec_str("unknown_op(123)").is_err());
    }

    #[test]
    fn execute_operator_works_across_4d_12d_16d_and_all_three_families() {
        let algo_lib = AlgorithmLibrary::new_seeded();
        let op_lib = OperatorLibrary::new_seeded();
        let mut rng = Rng::new(777);

        let configs = [
            (4usize, ProceduralConceptFamily::ModularParityInteraction, ModelFamily::Mlp),
            (12usize, ProceduralConceptFamily::NonlinearRadialManifold, ModelFamily::Moe),
            (16usize, ProceduralConceptFamily::ShiftedTemporalSignal, ModelFamily::Conv1d),
        ];

        for (idx, &(dim, concept, family)) in configs.iter().enumerate() {
            let prob = generate_procedural_problem(ProceduralTaskSpec {
                id: format!("op_exec_{dim}d"),
                family: concept,
                input_dim: dim,
                num_classes: 3,
                seed: 3000 + idx as u64,
                n_train: 90,
                n_val: 36,
                n_unseen: 45,
            });
            let base = NeuralModel::new_seed_for_family(
                idx,
                family,
                dim,
                10,
                3,
                prob.train_val_dataset.class_names.clone(),
                prob.train_val_dataset.norm_mean.clone(),
                prob.train_val_dataset.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut rng,
            );

            for op in &op_lib.operators {
                let res = execute_operator(
                    op,
                    &base,
                    &prob.train_val_dataset.train,
                    &prob.train_val_dataset.val,
                    &algo_lib,
                    0.5,
                    &mut rng,
                );
                assert!(res.elapsed_ms >= 0.0 && res.elapsed_ms.is_finite());
                assert!(res.applied_ops >= 1);
                assert!(res.candidate.flatten_params().iter().all(|w| w.is_finite()));
                let eval = res.candidate.evaluate(&prob.train_val_dataset.val);
                assert!(eval.loss.is_finite());
            }
        }
    }

    #[test]
    fn operator_evolution_json_roundtrip_and_elite_pruning() {
        let algo_lib = AlgorithmLibrary::new_seeded();
        let mut op_lib = OperatorLibrary::new_seeded();
        let mut rng = Rng::new(8888);

        for (i, op) in op_lib.operators.clone().iter().enumerate() {
            op_lib.record_outcome(op.id, i < 4, 0.04 - 0.005 * i as f64, 15.0, 20);
        }

        for gen in 1..=12 {
            let evolved = op_lib.create_evolved_operator(gen, &algo_lib, 50.0, &mut rng);
            assert!(!evolved.steps.is_empty() && evolved.steps.len() <= MAX_OPERATOR_STEPS);
            assert!(!evolved.pipeline_spec().is_empty());
            op_lib.admit_and_prune(evolved, 8);
        }

        assert!(op_lib.operators.len() <= 8);
        assert!(op_lib.total_created > 0);
        assert!(op_lib.total_pruned > 0);

        let json = op_lib.to_json();
        let parsed = OperatorLibrary::from_json(&json).expect("operator library JSON round-trip");
        assert_eq!(parsed.operators.len(), op_lib.operators.len());
        assert_eq!(parsed.next_id, op_lib.next_id);
        assert_eq!(parsed.total_created, op_lib.total_created);
        assert_eq!(parsed.total_pruned, op_lib.total_pruned);
    }

    #[test]
    fn execute_operator_bills_all_gromo_spot_passes_including_multi_layer_and_saturated_none() {
        let algo_lib = AlgorithmLibrary::new_seeded();
        let op_lib = OperatorLibrary::new_seeded();
        let mut rng = Rng::new(9090);

        let prob = generate_procedural_problem(ProceduralTaskSpec {
            id: "gromo_billing_probe".to_string(),
            family: ProceduralConceptFamily::NonlinearRadialManifold,
            input_dim: 8,
            num_classes: 3,
            seed: 4242,
            n_train: 60,
            n_val: 24,
            n_unseen: 24,
        });
        let train = &prob.train_val_dataset.train;
        let val = &prob.train_val_dataset.val;
        let gromo_train_op = &op_lib.operators[0]; // gromo_expand(4) -> train(steps=24)

        // 1. 1-hidden-layer MLP: 1 spot pass + 25 Adam refine + 24 train = 50 exact passes.
        let mlp1 = NeuralModel::new_seed(
            0,
            8,
            10,
            3,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let res1 = execute_operator(gromo_train_op, &mlp1, train, val, &algo_lib, 1.0, &mut rng);
        assert_eq!(
            res1.actual_train_steps, 50,
            "1-layer MLP gromo_train must bill 1 spot + 25 refine + 24 train = 50, got {}",
            res1.actual_train_steps
        );

        // 2. 2-hidden-layer MLP: 2 spot passes + 25 Adam refine + 24 train = 51 exact passes.
        let mut mlp2 = mlp1.clone();
        assert!(mlp2.insert_residual_layer(0, Activation::Silu, &mut rng));
        assert_eq!(mlp2.num_hidden_layers(), 2);
        let res2 = execute_operator(gromo_train_op, &mlp2, train, val, &algo_lib, 1.0, &mut rng);
        assert_eq!(
            res2.actual_train_steps, 51,
            "2-layer MLP gromo_train must bill 2 spot + 25 refine + 24 train = 51, got {}",
            res2.actual_train_steps
        );

        // 3. Saturated width-64 MLP where select_top_bottleneck_layer returns None:
        //    GroMoExpand MUST STILL unconditionally bill all hidden-layer spotting passes!
        let gromo_only_op = EvolutionaryOperatorProgram {
            id: 99,
            name: "gromo_only".to_string(),
            generation_created: 0,
            parent_ids: Vec::new(),
            steps: vec![AtomicOp::GroMoExpand { add_neurons: 4 }],
            trials: 0,
            verified_wins: 0,
            cumulative_val_gain: 0.0,
            avg_cost_ms: 0.0,
            avg_param_delta: 0.0,
        };
        let mut sat_mlp1 = NeuralModel::new_seed(
            1,
            8,
            64,
            3,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        let res_sat1 =
            execute_operator(&gromo_only_op, &sat_mlp1, train, val, &algo_lib, 1.0, &mut rng);
        assert_eq!(
            res_sat1.actual_train_steps, 1,
            "saturated 1-layer MLP must still bill its 1 spotting backprop pass"
        );
        assert!(sat_mlp1.insert_residual_layer(0, Activation::Silu, &mut rng));
        assert_eq!(sat_mlp1.num_hidden_layers(), 2);
        let res_sat2 =
            execute_operator(&gromo_only_op, &sat_mlp1, train, val, &algo_lib, 1.0, &mut rng);
        assert_eq!(
            res_sat2.actual_train_steps, 2,
            "saturated 2-layer MLP must still bill both spotting backprop passes"
        );

        // 4. Empty train slice bills 0 steps even for TrainWithAlgo.
        let res_empty = execute_operator(gromo_train_op, &mlp1, &[], val, &algo_lib, 1.0, &mut rng);
        assert_eq!(res_empty.actual_train_steps, 0);
    }
}
