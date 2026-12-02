#![forbid(unsafe_code)]
//! Open-Ended Primitive Discovery, Hierarchical Macro-Primitives, Evolved Losses & Gated Blocks,
//! Live Compiled-Kernel Execution, and Version-Controlled Engine Self-Modification (`v4.0.0`).
//!
//! Pure zero-dependency `std`-only Rust implementation providing:
//! 1. **Dead-Code Elimination & Canonicalization** for [`ExprProgram`] (`eliminate_dead_code`,
//!    `active_op_count`, `uses_input`, `sanitize_selection_policy`, `diversity_score`).
//! 2. **DreamCoder-Style Hierarchical Macro-Primitive Invention** (`MacroPrimitive`,
//!    `MacroPrimitiveLibrary`) mining connected 2..=5 op sub-DAGs into depth-1 macros, composing
//!    higher-order depth 2..=4 macros (`<= 12` ops), and synthesizing composed `ExprProgram`s.
//! 3. **4th Open-Ended Primitive Family**: differentiable loss/gradient-shaping equations
//!    ([`EvolvedLossExpr`], `train_model_with_evolved_loss`) and learned-gate residual neural
//!    architectural blocks ([`EvolvedLayerBlock`], [`EvolvedGatedNet`]).
//! 4. **Real Live Compiled-Kernel Execution** ([`CompiledKernelRunner`]): security-audited
//!    `rustc -O -D warnings` native kernel library + framed binary stdin/stdout batch runner
//!    running inside an `env_clear()` sandbox (`<= 4096` rows, `5s` timeout, `64 KiB` stdout cap).
//! 5. **Version-Controlled Engine Self-Modification & Automatic Rollback** ([`EnginePatchVcs`],
//!    [`EngineVcsCommit`]): real LCS unified diffs, 4 independent gates (security, compile,
//!    isolated parity, regression), atomic promotion, automatic SHA-256-verified rollback,
//!    explicit parent rollback, and cryptographic hash-chain integrity verification.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::btc_pow::{bytes_to_hex, sha256};
use crate::dataset::{Dataset, Sample};
use crate::expr_vm::{
    EngineSelectionExpr, EvolvedActivationExpr, EvolvedUpdateRule, ExprOp, ExprProgram,
    MAX_EXPR_INPUTS, MAX_EXPR_OPS,
};
use crate::model::{argmax, softmax, Activation, NeuralModel};
use crate::providers::json_escape;
use crate::recovery::{atomic_write_bytes, reject_symlinks_under};
use crate::rng::Rng;
use crate::self_modify::verify_generated_rust_security;

pub const LOSS_EXPR_INPUT_NAMES: [&str; 3] = ["prob", "target", "confidence"];
pub const GATE_EXPR_INPUT_NAMES: [&str; 2] = ["x", "h"];
const MACRO_PARAM_NAMES: [&str; 3] = ["p0", "p1", "p2"];

pub const DEFAULT_MAX_ACTIVE_MACROS: usize = 24;
pub const MAX_MACRO_ARITY: usize = 3;
pub const MAX_MACRO_DEPTH: usize = 4;
pub const MAX_MACRO_COMPOSED_OPS: usize = 12;
const MAX_MACRO_MINED_BODY_OPS: usize = 6;
const MAX_LIBRARY_JSON_MACROS: usize = 64;
const MAX_VCS_HISTORY_COMMITS: usize = 512;
const MAX_VCS_ARCHIVED_PROMOTED_SHAS: usize = 2048;
const MAX_GATED_NET_INPUT_DIM: usize = 4096;
const MAX_GATED_NET_CLASSES: usize = 1024;

pub const MAX_KERNEL_BATCH_ROWS: usize = 4096;
const RUSTC_TIMEOUT: Duration = Duration::from_secs(15);
const SANDBOX_RUN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SUBPROCESS_OUTPUT_BYTES: usize = 64 * 1024;
const PARITY_TOL: f64 = 1.0e-9;
const VERIFY_VECTORS: usize = 64;
const GENESIS_PARENT_SHA256: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

static SANDBOX_SEQ: AtomicU64 = AtomicU64::new(1);
static PARITY_NONCE_START: OnceLock<Instant> = OnceLock::new();

// ============================================================================
// Internal ExprOp / Numeric Helpers
// ============================================================================

#[inline]
fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn sigmoid_safe(x: f64) -> f64 {
    let xc = finite_clamp(x, -30.0, 30.0, 0.0);
    if xc >= 0.0 {
        1.0 / (1.0 + (-xc).exp())
    } else {
        let e = xc.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn op_reg_refs(op: &ExprOp) -> (Option<usize>, Option<usize>) {
    match *op {
        ExprOp::Input(_) | ExprOp::Const(_) => (None, None),
        ExprOp::Neg(a)
        | ExprOp::Abs(a)
        | ExprOp::Sign(a)
        | ExprOp::Tanh(a)
        | ExprOp::Sigmoid(a)
        | ExprOp::Sin(a)
        | ExprOp::SqrtAbs(a)
        | ExprOp::Softplus(a)
        | ExprOp::Pow2(a)
        | ExprOp::Clip(a, _) => (Some(a), None),
        ExprOp::Add(a, b)
        | ExprOp::Sub(a, b)
        | ExprOp::Mul(a, b)
        | ExprOp::SafeDiv(a, b)
        | ExprOp::Max(a, b)
        | ExprOp::Min(a, b)
        | ExprOp::Lerp(a, b, _) => (Some(a), Some(b)),
    }
}

#[inline]
fn remap_op_regs<F: FnMut(usize) -> usize>(op: ExprOp, mut f: F) -> ExprOp {
    match op {
        ExprOp::Input(k) => ExprOp::Input(k),
        ExprOp::Const(c) => ExprOp::Const(c),
        ExprOp::Add(a, b) => ExprOp::Add(f(a), f(b)),
        ExprOp::Sub(a, b) => ExprOp::Sub(f(a), f(b)),
        ExprOp::Mul(a, b) => ExprOp::Mul(f(a), f(b)),
        ExprOp::SafeDiv(a, b) => ExprOp::SafeDiv(f(a), f(b)),
        ExprOp::Neg(a) => ExprOp::Neg(f(a)),
        ExprOp::Abs(a) => ExprOp::Abs(f(a)),
        ExprOp::Sign(a) => ExprOp::Sign(f(a)),
        ExprOp::Tanh(a) => ExprOp::Tanh(f(a)),
        ExprOp::Sigmoid(a) => ExprOp::Sigmoid(f(a)),
        ExprOp::Sin(a) => ExprOp::Sin(f(a)),
        ExprOp::SqrtAbs(a) => ExprOp::SqrtAbs(f(a)),
        ExprOp::Softplus(a) => ExprOp::Softplus(f(a)),
        ExprOp::Pow2(a) => ExprOp::Pow2(f(a)),
        ExprOp::Clip(a, bound) => ExprOp::Clip(f(a), bound),
        ExprOp::Max(a, b) => ExprOp::Max(f(a), f(b)),
        ExprOp::Min(a, b) => ExprOp::Min(f(a), f(b)),
        ExprOp::Lerp(a, b, t) => ExprOp::Lerp(f(a), f(b), t),
    }
}

#[inline]
fn op_kind_discriminant(op: &ExprOp) -> u8 {
    match *op {
        ExprOp::Input(_) => 0,
        ExprOp::Const(_) => 1,
        ExprOp::Add(_, _) => 2,
        ExprOp::Sub(_, _) => 3,
        ExprOp::Mul(_, _) => 4,
        ExprOp::SafeDiv(_, _) => 5,
        ExprOp::Neg(_) => 6,
        ExprOp::Abs(_) => 7,
        ExprOp::Sign(_) => 8,
        ExprOp::Tanh(_) => 9,
        ExprOp::Sigmoid(_) => 10,
        ExprOp::Sin(_) => 11,
        ExprOp::SqrtAbs(_) => 12,
        ExprOp::Softplus(_) => 13,
        ExprOp::Pow2(_) => 14,
        ExprOp::Clip(_, _) => 15,
        ExprOp::Max(_, _) => 16,
        ExprOp::Min(_, _) => 17,
        ExprOp::Lerp(_, _, _) => 18,
    }
}

fn is_rust_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
            | "gen"
    )
}

fn sanitize_rust_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        return fallback.to_string();
    }
    let first = trimmed.chars().next().unwrap_or('a');
    let candidate: String = if first.is_ascii_digit() {
        format!("k_{trimmed}").chars().take(48).collect()
    } else {
        trimmed.chars().take(48).collect()
    };
    if is_rust_keyword(&candidate) {
        format!("k_{candidate}").chars().take(48).collect()
    } else {
        candidate
    }
}

fn sanitize_comment_token(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(48)
        .collect()
}

fn format_f64_lit(v: f64) -> String {
    let clean = if v.is_finite() { v } else { 0.0 };
    format!("{clean:.17e}_f64")
}

// ============================================================================
// 1. Dead-Code Elimination & Canonicalization for ExprProgram
// ============================================================================

/// Eliminates unreachable instructions from `prog` via backward reachability from the output
/// register (`prog.ops.len() - 1`), tightly remapping live register indices (`0..live_len`)
/// while preserving exact IEEE-754 evaluation semantics bit-for-bit on all inputs.
pub fn eliminate_dead_code(prog: &ExprProgram) -> ExprProgram {
    let n = prog.ops.len();
    if n == 0 {
        return prog.clone();
    }

    let mut live = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    live[n - 1] = true;
    stack.push(n - 1);

    while let Some(idx) = stack.pop() {
        let (ra, rb) = op_reg_refs(&prog.ops[idx]);
        if idx > 0 {
            let max_prev = idx - 1;
            if let Some(a) = ra {
                let target = a.min(max_prev);
                if !live[target] {
                    live[target] = true;
                    stack.push(target);
                }
            }
            if let Some(b) = rb {
                let target = b.min(max_prev);
                if !live[target] {
                    live[target] = true;
                    stack.push(target);
                }
            }
        }
    }

    let mut old_to_new = vec![0usize; n];
    let mut new_ops = Vec::with_capacity(n);
    for (old_idx, &is_live) in live.iter().enumerate() {
        if !is_live {
            continue;
        }
        let new_idx = new_ops.len();
        old_to_new[old_idx] = new_idx;
        let op = prog.ops[old_idx];
        let remapped = if old_idx == 0 {
            op
        } else {
            let max_prev = old_idx - 1;
            remap_op_regs(op, |r| old_to_new[r.min(max_prev)])
        };
        new_ops.push(remapped);
    }

    ExprProgram {
        num_inputs: prog.num_inputs,
        ops: new_ops,
    }
}

/// Counts live (output-reachable) instructions in `prog`.
pub fn active_op_count(prog: &ExprProgram) -> usize {
    eliminate_dead_code(prog).ops.len()
}

/// Returns `true` iff input register `input_idx` is live (actually affects the output of `prog`).
pub fn uses_input(prog: &ExprProgram, input_idx: usize) -> bool {
    if input_idx >= prog.num_inputs || prog.ops.is_empty() {
        return false;
    }
    let clean = eliminate_dead_code(prog);
    clean
        .ops
        .iter()
        .any(|op| matches!(*op, ExprOp::Input(k) if k == input_idx))
}

/// Computes a bounded `[0.0, 1.0]` structural & input diversity score for an [`ExprProgram`].
///
/// Rewards programs that actually consume multiple distinct input signals, use diverse compute
/// operators, and avoid dead-code bloat. Constant programs ignoring all inputs score `0.0`.
pub fn diversity_score(prog: &ExprProgram) -> f64 {
    if prog.ops.is_empty() || prog.num_inputs == 0 {
        return 0.0;
    }
    let clean = eliminate_dead_code(prog);
    if clean.ops.is_empty() {
        return 0.0;
    }

    let mut used_inputs: HashSet<usize> = HashSet::new();
    let mut compute_kinds: HashSet<u8> = HashSet::new();
    for op in &clean.ops {
        match *op {
            ExprOp::Input(k) if k < clean.num_inputs => {
                used_inputs.insert(k);
            }
            ExprOp::Const(_) | ExprOp::Input(_) => {}
            other => {
                compute_kinds.insert(op_kind_discriminant(&other));
            }
        }
    }

    if used_inputs.is_empty() {
        return 0.0;
    }

    let input_frac = (used_inputs.len() as f64) / (clean.num_inputs.max(1) as f64);
    let op_frac = (compute_kinds.len() as f64 / 4.0).min(1.0);
    let live_ratio = (clean.ops.len() as f64) / (prog.ops.len().max(1) as f64);

    let raw = 0.60 * input_frac + 0.25 * op_frac + 0.15 * live_ratio;
    raw.clamp(0.0, 1.0)
}

/// Sanitizes an evolutionary selection policy [`ExprProgram`] by:
/// 1. Running dead-code elimination (`eliminate_dead_code`),
/// 2. Checking whether the policy uses more than just `mean_gain` (inspecting exploration,
///    cost, recency, and win-rate inputs across `0..prog.num_inputs`, specifically checking
///    inputs beyond `mean_gain` alone),
/// 3. If degenerate (ignores exploration/cost/win-rate or uses `< 2` live inputs), blending in
///    a compact UCB exploration/win-rate/cost term within `MAX_EXPR_OPS` so evolved selection
///    policies never collapse to myopic exploitation.
pub fn sanitize_selection_policy(prog: &ExprProgram) -> ExprProgram {
    let clean = eliminate_dead_code(prog);
    if clean.validate().is_err() {
        if prog.num_inputs == 6 {
            return eliminate_dead_code(&EngineSelectionExpr::seed_ucb1_like().program);
        }
        return clean;
    }

    let n_in = clean.num_inputs;
    if n_in <= 1 {
        return clean;
    }

    let live_inputs: Vec<usize> = (0..n_in).filter(|&k| uses_input(&clean, k)).collect();
    let uses_non_mean_gain = live_inputs.iter().any(|&k| k != 1);
    let uses_explore_or_cost = if n_in >= 5 {
        // SELECTION_INPUT_NAMES: 0=win_rate, 1=mean_gain, 2=trials_norm, 3=log_total, 4=cost_ratio, 5=recency
        live_inputs.iter().any(|&k| k >= 2)
    } else {
        live_inputs.len() >= 2
    };

    if live_inputs.len() >= 2 && uses_non_mean_gain && uses_explore_or_cost {
        return clean;
    }

    // Degenerate policy (e.g. only `mean_gain`, constant, or lacks exploration/cost awareness).
    if n_in >= 5 {
        let mut ops = clean.ops.clone();
        let base_reg = ops.len() - 1;
        // Compact UCB exploration term: 0.45 * sqrt(|log_total /_s (trials_norm + 0.05)|)
        if ops.len() + 9 <= MAX_EXPR_OPS {
            let r_log = ops.len();
            ops.push(ExprOp::Input(3)); // log_total
            let r_tr = ops.len();
            ops.push(ExprOp::Input(2)); // trials_norm
            let r_eps = ops.len();
            ops.push(ExprOp::Const(0.05));
            let r_den = ops.len();
            ops.push(ExprOp::Add(r_tr, r_eps));
            let r_div = ops.len();
            ops.push(ExprOp::SafeDiv(r_log, r_den));
            let r_sq = ops.len();
            ops.push(ExprOp::SqrtAbs(r_div));
            let r_c = ops.len();
            ops.push(ExprOp::Const(0.45));
            let r_exp = ops.len();
            ops.push(ExprOp::Mul(r_sq, r_c));
            let mut cur = ops.len();
            ops.push(ExprOp::Add(base_reg, r_exp));

            // If win_rate (input 0) is also missing and room permits, fold in 0.25 * win_rate.
            if !live_inputs.contains(&0) && ops.len() + 4 <= MAX_EXPR_OPS {
                let r_wr = ops.len();
                ops.push(ExprOp::Input(0));
                let r_w = ops.len();
                ops.push(ExprOp::Const(0.25));
                let r_term = ops.len();
                ops.push(ExprOp::Mul(r_wr, r_w));
                let next = ops.len();
                ops.push(ExprOp::Add(cur, r_term));
                cur = next;
            }
            // If cost_ratio (input 4) is missing and room permits, subtract 0.06 * cost_ratio.
            if !live_inputs.contains(&4) && ops.len() + 4 <= MAX_EXPR_OPS {
                let r_cost = ops.len();
                ops.push(ExprOp::Input(4));
                let r_cw = ops.len();
                ops.push(ExprOp::Const(0.06));
                let r_pen = ops.len();
                ops.push(ExprOp::Mul(r_cost, r_cw));
                ops.push(ExprOp::Sub(cur, r_pen));
            }

            let augmented = ExprProgram {
                num_inputs: n_in,
                ops,
            };
            if augmented.validate().is_ok() {
                return eliminate_dead_code(&augmented);
            }
        }
        if n_in == 6 {
            return eliminate_dead_code(&EngineSelectionExpr::seed_ucb1_like().program);
        }
    }

    // Generic multi-input fallback for `2..=4` inputs: blend in an unused input.
    let missing_in = (0..n_in)
        .find(|k| !live_inputs.contains(k))
        .unwrap_or(if live_inputs.first() == Some(&0) { 1 } else { 0 });
    let mut ops = clean.ops.clone();
    if ops.len() + 4 <= MAX_EXPR_OPS {
        let base_reg = ops.len() - 1;
        let r_in = ops.len();
        ops.push(ExprOp::Input(missing_in));
        let r_w = ops.len();
        ops.push(ExprOp::Const(0.25));
        let r_scaled = ops.len();
        ops.push(ExprOp::Mul(r_in, r_w));
        ops.push(ExprOp::Add(base_reg, r_scaled));
        let augmented = ExprProgram {
            num_inputs: n_in,
            ops,
        };
        if augmented.validate().is_ok() {
            return eliminate_dead_code(&augmented);
        }
    }

    clean
}

// ============================================================================
// 2. DreamCoder-Style Hierarchical Macro-Primitive Invention
// ============================================================================

/// A reusable symbolic macro-primitive mined from high-performing [`ExprProgram`] sub-DAGs
/// (depth 1) or hierarchically composed from prior [`MacroPrimitive`]s (depth 2..=4).
#[derive(Clone, Debug, PartialEq)]
pub struct MacroPrimitive {
    pub id: u64,
    pub name: String,
    pub arity: usize,
    pub depth: usize,
    pub body: ExprProgram,
    pub parent_macro_ids: Vec<u64>,
    pub source_programs: Vec<String>,
    pub usage_count: usize,
    pub win_count: usize,
    pub mean_gain: f64,
    pub formula: String,
    pub discovered_gen: usize,
}

impl MacroPrimitive {
    pub fn win_rate(&self) -> f64 {
        if self.usage_count == 0 {
            0.0
        } else {
            self.win_count as f64 / self.usage_count as f64
        }
    }

    /// Confidence-weighted utility used for macro selection and bounded library eviction.
    pub fn utility_score(&self) -> f64 {
        let trials = self.usage_count as f64;
        let shrunk_gain = (self.mean_gain * trials) / (trials + 3.0);
        let shrunk_win = (self.win_count as f64) / (trials + 3.0);
        let depth_bonus = 0.04 * (self.depth.saturating_sub(1) as f64);
        let score = shrunk_gain * 3.0 + shrunk_win * 0.65 + depth_bonus;
        if score.is_finite() { score } else { -1.0 }
    }

    pub fn to_json(&self) -> String {
        let parents: Vec<String> = self
            .parent_macro_ids
            .iter()
            .map(u64::to_string)
            .collect();
        let sources: Vec<String> = self
            .source_programs
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect();
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"arity\":{},\"depth\":{},\"parent_macro_ids\":[{}],\"source_programs\":[{}],\"usage_count\":{},\"win_count\":{},\"mean_gain\":{:.8},\"formula\":\"{}\",\"discovered_gen\":{},\"body\":{}}}",
            self.id,
            json_escape(&self.name),
            self.arity,
            self.depth,
            parents.join(","),
            sources.join(","),
            self.usage_count,
            self.win_count,
            if self.mean_gain.is_finite() { self.mean_gain } else { 0.0 },
            json_escape(&self.formula),
            self.discovered_gen,
            self.body.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = json_field_u64(raw, "id", 1_000_000_000)?;
        let name = json_field_string(raw, "name")?;
        let arity = json_field_usize(raw, "arity", MAX_MACRO_ARITY)?;
        if arity == 0 || arity > MAX_MACRO_ARITY {
            return Err(format!("MacroPrimitive arity {arity} outside 1..={MAX_MACRO_ARITY}"));
        }
        let depth = json_field_usize(raw, "depth", MAX_MACRO_DEPTH)?;
        if depth == 0 || depth > MAX_MACRO_DEPTH {
            return Err(format!("MacroPrimitive depth {depth} outside 1..={MAX_MACRO_DEPTH}"));
        }
        let parent_macro_ids = json_field_u64_array(raw, "parent_macro_ids", 16)?;
        let source_programs = json_field_string_array(raw, "source_programs", 32)?;
        let usage_count = json_field_usize(raw, "usage_count", 100_000_000)?;
        let win_count = json_field_usize(raw, "win_count", 100_000_000)?;
        if win_count > usage_count {
            return Err(format!(
                "MacroPrimitive win_count ({win_count}) > usage_count ({usage_count})"
            ));
        }
        let mean_gain = json_field_f64(raw, "mean_gain")?;
        let formula = json_field_string(raw, "formula")?;
        let discovered_gen = json_field_usize(raw, "discovered_gen", 100_000_000)?;
        let body_obj = json_field_object(raw, "body")?;
        let body = ExprProgram::from_json(body_obj)?;
        if body.num_inputs != arity {
            return Err(format!(
                "MacroPrimitive body.num_inputs ({}) != arity ({arity})",
                body.num_inputs
            ));
        }
        if body.ops.len() < 2 || body.ops.len() > MAX_MACRO_COMPOSED_OPS {
            return Err(format!(
                "MacroPrimitive body ops {} outside 2..={MAX_MACRO_COMPOSED_OPS}",
                body.ops.len()
            ));
        }
        let expected_formula = body.to_formula(&MACRO_PARAM_NAMES[..arity]);
        if formula != expected_formula {
            return Err(format!(
                "MacroPrimitive formula mismatch: recorded '{formula}' != canonical '{expected_formula}'"
            ));
        }

        Ok(Self {
            id,
            name,
            arity,
            depth,
            body,
            parent_macro_ids,
            source_programs,
            usage_count,
            win_count,
            mean_gain,
            formula,
            discovered_gen,
        })
    }
}

/// Persistent hierarchical DreamCoder-style macro-primitive library.
#[derive(Clone, Debug)]
pub struct MacroPrimitiveLibrary {
    pub macros: Vec<MacroPrimitive>,
    pub next_id: u64,
    pub total_discovered: usize,
    pub total_composed: usize,
    pub max_active: usize,
}

impl Default for MacroPrimitiveLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroPrimitiveLibrary {
    pub fn new() -> Self {
        Self {
            macros: Vec::new(),
            next_id: 1,
            total_discovered: 0,
            total_composed: 0,
            max_active: DEFAULT_MAX_ACTIVE_MACROS,
        }
    }

    pub fn with_max_active(max_active: usize) -> Self {
        Self {
            max_active: max_active.clamp(4, MAX_LIBRARY_JSON_MACROS),
            ..Self::new()
        }
    }

    /// Mines connected 2..=5 op sub-DAGs from high-performing [`ExprProgram`]s, abstracts
    /// external boundary registers into canonical `0..arity` (`arity` in `1..=3`), deduplicates
    /// by canonical formula string, and registers genuinely novel depth-1 primitives.
    pub fn extract_and_register_from_programs(
        &mut self,
        programs: &[(&str, &ExprProgram, f64)],
        generation: usize,
    ) -> Vec<MacroPrimitive> {
        struct MinedCandidate {
            arity: usize,
            body: ExprProgram,
            formula: String,
            occurrences: usize,
            total_score: f64,
            sources: Vec<String>,
        }

        let mut candidates: HashMap<String, MinedCandidate> = HashMap::new();

        for &(prog_name, prog, score) in programs {
            if prog.validate().is_err() {
                continue;
            }
            let safe_score = if score.is_finite() { score } else { 0.0 };
            let clean = eliminate_dead_code(prog);
            let n = clean.ops.len();
            if n < 2 {
                continue;
            }

            let mut per_prog: Vec<(usize, ExprProgram, String)> = Vec::new();
            let mut seen_in_prog: HashSet<String> = HashSet::new();

            for root in 0..n {
                if matches!(clean.ops[root], ExprOp::Input(_) | ExprOp::Const(_)) {
                    continue;
                }
                let slices = enumerate_connected_slices(&clean, root);
                for slice in slices {
                    if let Some((arity, body, formula)) = abstract_slice_to_macro(&clean, &slice) {
                        if !seen_in_prog.insert(formula.clone()) {
                            continue;
                        }
                        if !is_nontrivial_macro(&body, arity) {
                            continue;
                        }
                        per_prog.push((arity, body, formula));
                    }
                }
            }

            // Keep top 4 highest-compression distinct abstractions per program so a single large
            // program never floods the active library and evicts primitives from other programs.
            per_prog.sort_by(|a, b| {
                b.1.ops
                    .len()
                    .cmp(&a.1.ops.len())
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (arity, body, formula) in per_prog.into_iter().take(4) {
                let entry = candidates.entry(formula.clone()).or_insert_with(|| MinedCandidate {
                    arity,
                    body,
                    formula,
                    occurrences: 0,
                    total_score: 0.0,
                    sources: Vec::new(),
                });
                entry.occurrences += 1;
                entry.total_score += safe_score;
                let src_str = prog_name.to_string();
                if entry.sources.len() < 8 && !entry.sources.contains(&src_str) {
                    entry.sources.push(src_str);
                }
            }
        }

        // Rank by DreamCoder compression utility: frequency * savings + mean performance.
        let mut ranked: Vec<MinedCandidate> = candidates.into_values().collect();
        ranked.sort_by(|a, b| {
            let ua = (a.occurrences as f64) * (a.body.ops.len().saturating_sub(1) as f64)
                + (a.total_score / a.occurrences.max(1) as f64);
            let ub = (b.occurrences as f64) * (b.body.ops.len().saturating_sub(1) as f64)
                + (b.total_score / b.occurrences.max(1) as f64);
            ub.partial_cmp(&ua)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.formula.cmp(&b.formula))
        });

        let mut registered = Vec::new();
        let cap = self.max_active.clamp(4, MAX_LIBRARY_JSON_MACROS);
        let d1_floor = (cap / 3).max(4).min(cap.saturating_sub(1).max(1));
        let mut newly_added_ids: HashSet<u64> = HashSet::new();

        for cand in ranked {
            if let Some(existing) = self.macros.iter_mut().find(|m| m.formula == cand.formula) {
                for src in cand.sources {
                    if existing.source_programs.len() < 8 && !existing.source_programs.contains(&src)
                    {
                        existing.source_programs.push(src);
                    }
                }
                continue;
            }
            if self.macros.len() >= cap {
                let d1_count = self.macros.iter().filter(|m| m.depth == 1).count();
                let has_evictable_victim = self.macros.iter().any(|m| {
                    !newly_added_ids.contains(&m.id)
                        && (m.usage_count == 0 || m.utility_score() < 0.0)
                });
                if d1_count >= d1_floor && !has_evictable_victim {
                    break;
                }
            }
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            let mac = MacroPrimitive {
                id,
                name: format!("macro_d1_a{}_g{}_{}", cand.arity, generation, id),
                arity: cand.arity,
                depth: 1,
                body: cand.body,
                parent_macro_ids: Vec::new(),
                source_programs: cand.sources,
                usage_count: 0,
                win_count: 0,
                mean_gain: 0.0,
                formula: cand.formula,
                discovered_gen: generation,
            };
            self.macros.push(mac.clone());
            self.total_discovered = self.total_discovered.saturating_add(1);
            registered.push(mac);
            newly_added_ids.insert(id);
            self.enforce_capacity_preserving(&newly_added_ids);
        }

        registered
    }

    /// Explicitly composes two existing macros `A` and `B` into a higher-order macro with
    /// `depth = max(A.depth, B.depth) + 1` (capped at depth 4, `<= 12` ops) and registers it
    /// if novel and non-trivial.
    pub fn compose_higher_order_macro(
        &mut self,
        generation: usize,
        rng: &mut Rng,
    ) -> Option<MacroPrimitive> {
        let eligible: Vec<usize> = self
            .macros
            .iter()
            .enumerate()
            .filter(|(_, m)| m.depth < MAX_MACRO_DEPTH)
            .map(|(i, _)| i)
            .collect();
        if eligible.is_empty() {
            return None;
        }

        for _attempt in 0..32 {
            let pos_a = rng.usize_range(eligible.len());
            let idx_a = eligible[pos_a];
            let idx_b = if eligible.len() >= 2 && rng.next_f64() < 0.85 {
                let pos_b = (pos_a + 1 + rng.usize_range(eligible.len() - 1)) % eligible.len();
                eligible[pos_b]
            } else {
                idx_a
            };

            let mac_a = self.macros[idx_a].clone();
            let mac_b = self.macros[idx_b].clone();
            let new_depth = mac_a.depth.max(mac_b.depth) + 1;
            if new_depth > MAX_MACRO_DEPTH {
                continue;
            }

            let target_arity = (mac_a.arity.max(mac_b.arity)).clamp(1, MAX_MACRO_ARITY);
            let mut ops: Vec<ExprOp> = (0..target_arity).map(ExprOp::Input).collect();

            // Wire macro A's inputs to macro parameters `0..target_arity`.
            let args_a: Vec<usize> = (0..mac_a.arity)
                .map(|k| if k < target_arity { k } else { rng.usize_range(target_arity) })
                .collect();
            let Some(reg_a) = inline_macro_into_ops(&mut ops, &mac_a.body, &args_a, MAX_EXPR_OPS)
            else {
                continue;
            };

            // Wire macro B's inputs so AT LEAST ONE argument consumes `reg_a` (true composition).
            let inject_slot = rng.usize_range(mac_b.arity);
            let mut args_b = Vec::with_capacity(mac_b.arity);
            for slot in 0..mac_b.arity {
                if slot == inject_slot {
                    args_b.push(reg_a);
                } else {
                    let inp_reg = (slot + rng.usize_range(target_arity)) % target_arity;
                    args_b.push(inp_reg);
                }
            }
            if inline_macro_into_ops(&mut ops, &mac_b.body, &args_b, MAX_EXPR_OPS).is_none() {
                continue;
            }

            let raw = ExprProgram {
                num_inputs: target_arity,
                ops,
            };
            if raw.validate().is_err() {
                continue;
            }
            let Some((compact_arity, body)) = compact_program_inputs(&eliminate_dead_code(&raw))
            else {
                continue;
            };
            if compact_arity == 0
                || compact_arity > MAX_MACRO_ARITY
                || body.ops.len() < 3
                || body.ops.len() > MAX_MACRO_COMPOSED_OPS
            {
                continue;
            }
            if body.validate().is_err() || !is_nontrivial_macro(&body, compact_arity) {
                continue;
            }

            let formula = body.to_formula(&MACRO_PARAM_NAMES[..compact_arity]);
            if self.macros.iter().any(|m| m.formula == formula) {
                continue;
            }

            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            let parent_macro_ids = if mac_a.id == mac_b.id {
                vec![mac_a.id]
            } else {
                vec![mac_a.id, mac_b.id]
            };
            let new_mac = MacroPrimitive {
                id,
                name: format!("macro_d{new_depth}_a{compact_arity}_g{generation}_{id}"),
                arity: compact_arity,
                depth: new_depth,
                body,
                parent_macro_ids,
                source_programs: vec![format!("compose({},{})", mac_a.name, mac_b.name)],
                usage_count: 0,
                win_count: 0,
                mean_gain: 0.0,
                formula,
                discovered_gen: generation,
            };
            self.macros.push(new_mac.clone());
            self.total_discovered = self.total_discovered.saturating_add(1);
            self.total_composed = self.total_composed.saturating_add(1);
            let mut protected = HashSet::new();
            protected.insert(id);
            self.enforce_capacity_preserving(&protected);
            return Some(new_mac);
        }

        None
    }

    /// Synthesizes a brand-new [`ExprProgram`] by inlining 1-2 existing [`MacroPrimitive`]s
    /// (potentially chaining a macro output into a second macro for depth >= 2 composition!)
    /// with randomized input wiring and optional post-ops, returning `(program, used_macro_ids)`.
    pub fn synthesize_composed_program(
        &mut self,
        target_num_inputs: usize,
        target_max_ops: usize,
        _generation: usize,
        rng: &mut Rng,
    ) -> Option<(ExprProgram, Vec<u64>)> {
        if self.macros.is_empty()
            || target_num_inputs == 0
            || target_num_inputs > MAX_EXPR_INPUTS
            || target_max_ops < 2
        {
            return None;
        }
        let cap = target_max_ops.clamp(2, MAX_EXPR_OPS);

        for _attempt in 0..24 {
            let m1 = self.select_macro_tournament(rng)?.clone();
            let mut ops: Vec<ExprOp> = Vec::with_capacity(cap);
            let mut used_ids: Vec<u64> = Vec::new();

            // Load 1..=min(3, target_num_inputs) distinct input registers.
            let num_seed_inputs = m1
                .arity
                .min(target_num_inputs)
                .max(1)
                .min(cap.saturating_sub(1).max(1));
            let mut chosen_inputs = Vec::with_capacity(num_seed_inputs);
            for _ in 0..num_seed_inputs {
                let mut k = rng.usize_range(target_num_inputs);
                for _ in 0..target_num_inputs {
                    if !chosen_inputs.contains(&k) {
                        break;
                    }
                    k = (k + 1) % target_num_inputs;
                }
                chosen_inputs.push(k);
                ops.push(ExprOp::Input(k));
            }

            let args1: Vec<usize> = (0..m1.arity)
                .map(|j| j % ops.len())
                .collect();
            let Some(reg1) = inline_macro_into_ops(&mut ops, &m1.body, &args1, cap) else {
                continue;
            };
            used_ids.push(m1.id);

            let mut out_reg = reg1;

            // Chain a second macro 65% of the time if budget permits (hierarchical composition).
            if rng.next_f64() < 0.65 && ops.len() + 3 <= cap {
                if let Some(m2) = self.select_macro_tournament(rng).cloned() {
                    let extra_needed = m2.arity.saturating_sub(1);
                    let mut extra_regs = Vec::with_capacity(extra_needed);
                    for _ in 0..extra_needed {
                        if ops.len() + m2.body.ops.len() <= cap {
                            let k = rng.usize_range(target_num_inputs);
                            let idx = ops.len();
                            ops.push(ExprOp::Input(k));
                            extra_regs.push(idx);
                        } else {
                            extra_regs.push(rng.usize_range(ops.len()));
                        }
                    }

                    let inject = rng.usize_range(m2.arity);
                    let mut args2 = Vec::with_capacity(m2.arity);
                    let mut extra_iter = extra_regs.into_iter();
                    for slot in 0..m2.arity {
                        if slot == inject {
                            args2.push(reg1);
                        } else {
                            args2.push(
                                extra_iter
                                    .next()
                                    .unwrap_or_else(|| rng.usize_range(ops.len())),
                            );
                        }
                    }
                    if let Some(reg2) = inline_macro_into_ops(&mut ops, &m2.body, &args2, cap) {
                        out_reg = reg2;
                        if !used_ids.contains(&m2.id) {
                            used_ids.push(m2.id);
                        }
                    }
                }
            }

            // Optional light post-op to adapt scale/nonlinearity to target task.
            if ops.len() + 2 <= cap && rng.next_f64() < 0.45 {
                let post = match rng.usize_range(4) {
                    0 => ExprOp::Tanh(out_reg),
                    1 => {
                        let c_idx = ops.len();
                        ops.push(ExprOp::Const(finite_clamp(
                            rng.uniform(0.3, 1.8),
                            -10.0,
                            10.0,
                            1.0,
                        )));
                        ExprOp::Mul(out_reg, c_idx)
                    }
                    2 => {
                        let other_r = rng.usize_range(ops.len());
                        ExprOp::Lerp(out_reg, other_r, finite_clamp(rng.uniform(0.2, 0.8), 0.0, 1.0, 0.5))
                    }
                    _ => ExprOp::Clip(out_reg, finite_clamp(rng.uniform(0.5, 4.0), 0.05, 10.0, 2.0)),
                };
                if ops.len() < cap {
                    ops.push(post);
                }
            }

            let raw = ExprProgram {
                num_inputs: target_num_inputs,
                ops,
            };
            if raw.validate().is_err() {
                continue;
            }
            let clean = eliminate_dead_code(&raw);
            if clean.validate().is_ok() && clean.ops.len() <= cap {
                return Some((clean, used_ids));
            }
        }

        None
    }

    /// Updates running outcome statistics (`usage_count`, `win_count`, `mean_gain`) for all
    /// referenced macro IDs.
    pub fn record_outcome(&mut self, macro_ids: &[u64], gain: f64, won: bool) {
        let g = if gain.is_finite() { gain } else { 0.0 };
        let mut seen: HashSet<u64> = HashSet::new();
        for &mid in macro_ids {
            if !seen.insert(mid) {
                continue;
            }
            if let Some(m) = self.macros.iter_mut().find(|m| m.id == mid) {
                m.usage_count = m.usage_count.saturating_add(1);
                if won {
                    m.win_count = m.win_count.saturating_add(1);
                }
                let n = m.usage_count as f64;
                m.mean_gain += (g - m.mean_gain) / n;
                if !m.mean_gain.is_finite() {
                    m.mean_gain = 0.0;
                }
            }
        }
    }

    pub fn max_depth(&self) -> usize {
        self.macros.iter().map(|m| m.depth).max().unwrap_or(0)
    }

    fn select_macro_tournament(&self, rng: &mut Rng) -> Option<&MacroPrimitive> {
        if self.macros.is_empty() {
            return None;
        }
        let i1 = rng.usize_range(self.macros.len());
        let i2 = rng.usize_range(self.macros.len());
        let a = &self.macros[i1];
        let b = &self.macros[i2];
        if a.utility_score() >= b.utility_score() {
            Some(a)
        } else {
            Some(b)
        }
    }

    fn enforce_capacity_preserving(&mut self, protected_ids: &HashSet<u64>) {
        let cap = self.max_active.clamp(4, MAX_LIBRARY_JSON_MACROS);
        let d1_floor = (cap / 3).max(4).min(cap.saturating_sub(1).max(1));

        while self.macros.len() > cap {
            let d1_count = self.macros.iter().filter(|m| m.depth == 1).count();
            let protect_depth1 = d1_count <= d1_floor
                && self
                    .macros
                    .iter()
                    .any(|m| m.depth > 1 && !protected_ids.contains(&m.id));

            let pick_victim = |only_non_d1: bool| -> Option<usize> {
                self.macros
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| {
                        !protected_ids.contains(&m.id) && (!only_non_d1 || m.depth > 1)
                    })
                    .min_by(|(_, a), (_, b)| {
                        let tier = |m: &MacroPrimitive| -> u8 {
                            if m.utility_score() < 0.0 {
                                0 // proven negative utility evicted first
                            } else if m.usage_count == 0 {
                                1 // stale unused macros evicted before proven winners
                            } else {
                                2 // proven non-negative winners evicted last
                            }
                        };
                        let ta = tier(a);
                        let tb = tier(b);
                        ta.cmp(&tb)
                            .then_with(|| {
                                if ta == 1 {
                                    // Among stale unused macros, evict oldest first.
                                    a.discovered_gen.cmp(&b.discovered_gen)
                                } else {
                                    std::cmp::Ordering::Equal
                                }
                            })
                            .then_with(|| {
                                a.utility_score()
                                    .partial_cmp(&b.utility_score())
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .then_with(|| a.discovered_gen.cmp(&b.discovered_gen))
                            .then_with(|| a.id.cmp(&b.id))
                    })
                    .map(|(i, _)| i)
            };

            let victim = pick_victim(protect_depth1).or_else(|| pick_victim(false));
            if let Some(idx) = victim {
                self.macros.remove(idx);
            } else {
                break;
            }
        }
    }

    pub fn to_json(&self) -> String {
        let items: Vec<String> = self.macros.iter().map(MacroPrimitive::to_json).collect();
        format!(
            "{{\n  \"next_id\": {},\n  \"total_discovered\": {},\n  \"total_composed\": {},\n  \"max_active\": {},\n  \"macros\": [\n    {}\n  ]\n}}",
            self.next_id,
            self.total_discovered,
            self.total_composed,
            self.max_active.clamp(4, MAX_LIBRARY_JSON_MACROS),
            items.join(",\n    "),
        )
    }

    pub fn from_json(s: &str) -> Result<Self, String> {
        let next_id = json_field_u64(s, "next_id", 1_000_000_000)?;
        let total_discovered = json_field_usize(s, "total_discovered", 100_000_000)?;
        let total_composed = json_field_usize(s, "total_composed", 100_000_000)?;
        let max_active = json_field_usize(s, "max_active", MAX_LIBRARY_JSON_MACROS)?;
        if max_active == 0 || max_active > MAX_LIBRARY_JSON_MACROS {
            return Err(format!(
                "MacroPrimitiveLibrary max_active {max_active} outside 1..={MAX_LIBRARY_JSON_MACROS}"
            ));
        }

        let arr_inner = json_field_array_inner(s, "macros")?;
        let objs = parse_json_object_array(arr_inner, "macros", MAX_LIBRARY_JSON_MACROS)?;
        if objs.len() > max_active {
            return Err(format!(
                "MacroPrimitiveLibrary macros count {} exceeds max_active {max_active}",
                objs.len()
            ));
        }

        let mut macros = Vec::with_capacity(objs.len());
        let mut seen_ids: HashSet<u64> = HashSet::with_capacity(objs.len());
        let mut max_seen_id = 0u64;
        for obj in objs {
            let m = MacroPrimitive::from_json(obj)?;
            if !seen_ids.insert(m.id) {
                return Err(format!(
                    "duplicate MacroPrimitive id {} in MacroPrimitiveLibrary",
                    m.id
                ));
            }
            let expected_formula = m.body.to_formula(&MACRO_PARAM_NAMES[..m.arity]);
            if m.formula != expected_formula {
                return Err(format!(
                    "MacroPrimitive id {} formula '{}' != canonical '{}'",
                    m.id, m.formula, expected_formula
                ));
            }
            max_seen_id = max_seen_id.max(m.id);
            macros.push(m);
        }

        Ok(Self {
            macros,
            next_id: next_id.max(max_seen_id.saturating_add(1)),
            total_discovered,
            total_composed,
            max_active: max_active.clamp(4, MAX_LIBRARY_JSON_MACROS),
        })
    }
}

/// Enumerates connected backward slices of 2..=5 non-Input instructions rooted at `root`.
fn enumerate_connected_slices(prog: &ExprProgram, root: usize) -> Vec<Vec<usize>> {
    let mut results: Vec<Vec<usize>> = Vec::new();
    let mut seen_sets: HashSet<Vec<usize>> = HashSet::new();
    let mut queue: Vec<Vec<usize>> = vec![vec![root]];

    while let Some(cur) = queue.pop() {
        if cur.len() >= 2 && cur.len() <= 5 {
            let compute_count = cur
                .iter()
                .filter(|&&i| !matches!(prog.ops[i], ExprOp::Input(_) | ExprOp::Const(_)))
                .count();
            if compute_count >= 2 && seen_sets.insert(cur.clone()) {
                results.push(cur.clone());
                if results.len() >= 16 {
                    break;
                }
            }
        }
        if cur.len() >= 5 {
            continue;
        }

        // Expand backward by adding one immediate non-Input predecessor of any node in `cur`.
        let mut frontier: Vec<usize> = Vec::new();
        for &idx in &cur {
            let (ra, rb) = op_reg_refs(&prog.ops[idx]);
            for r in [ra, rb].into_iter().flatten() {
                if r < idx
                    && !cur.contains(&r)
                    && !frontier.contains(&r)
                    && !matches!(prog.ops[r], ExprOp::Input(_))
                {
                    frontier.push(r);
                }
            }
        }
        frontier.sort_unstable();
        for pred in frontier {
            let mut next = cur.clone();
            next.push(pred);
            // Also absorb any directly referenced Const operands of `pred` so constants stay inside the macro.
            let (pra, prb) = op_reg_refs(&prog.ops[pred]);
            for cr in [pra, prb].into_iter().flatten() {
                if cr < pred
                    && matches!(prog.ops[cr], ExprOp::Const(_))
                    && !next.contains(&cr)
                    && next.len() < 5
                {
                    next.push(cr);
                }
            }
            next.sort_unstable();
            if next.len() <= 5 && !seen_sets.contains(&next) {
                queue.push(next);
            }
        }
    }

    results
}

/// Abstracts a connected slice `slice` (sorted ascending indices ending at root) into a
/// canonical DCE'd `ExprProgram` with `arity` in `1..=3` and `body.ops.len()` in `2..=6`.
fn abstract_slice_to_macro(
    prog: &ExprProgram,
    slice: &[usize],
) -> Option<(usize, ExprProgram, String)> {
    if slice.len() < 2 {
        return None;
    }
    let slice_set: HashSet<usize> = slice.iter().copied().collect();

    // Collect external boundary registers in deterministic first-use order.
    let mut boundary_regs: Vec<usize> = Vec::new();
    for &idx in slice {
        let (ra, rb) = op_reg_refs(&prog.ops[idx]);
        for r in [ra, rb].into_iter().flatten() {
            if r < idx && !slice_set.contains(&r) && !boundary_regs.contains(&r) {
                boundary_regs.push(r);
            }
        }
    }

    let arity = boundary_regs.len();
    if arity == 0 || arity > MAX_MACRO_ARITY {
        return None;
    }

    let mut reg_map: HashMap<usize, usize> = HashMap::new();
    let mut ops: Vec<ExprOp> = Vec::with_capacity(arity + slice.len());
    for (param_idx, &ext_reg) in boundary_regs.iter().enumerate() {
        reg_map.insert(ext_reg, ops.len());
        ops.push(ExprOp::Input(param_idx));
    }
    for &idx in slice {
        let new_idx = ops.len();
        let mapped = remap_op_regs(prog.ops[idx], |r| *reg_map.get(&r).unwrap_or(&0));
        ops.push(mapped);
        reg_map.insert(idx, new_idx);
    }

    let raw = ExprProgram {
        num_inputs: arity,
        ops,
    };
    if raw.validate().is_err() {
        return None;
    }
    let clean = eliminate_dead_code(&raw);
    if clean.ops.len() < 2 || clean.ops.len() > MAX_MACRO_MINED_BODY_OPS {
        return None;
    }
    if !(0..arity).all(|k| uses_input(&clean, k)) {
        return None;
    }

    let formula = clean.to_formula(&MACRO_PARAM_NAMES[..arity]);
    Some((arity, clean, formula))
}

/// Checks that a macro produces non-constant, non-identity outputs across probe inputs.
fn is_nontrivial_macro(body: &ExprProgram, arity: usize) -> bool {
    const PROBES: [[f64; 3]; 6] = [
        [-1.7, 0.4, 0.9],
        [-0.3, -1.2, 0.2],
        [0.0, 0.5, -0.5],
        [0.6, 1.5, -1.1],
        [1.4, -0.8, 0.7],
        [2.2, 0.3, 1.6],
    ];
    let mut vals = [0.0f64; 6];
    for (i, p) in PROBES.iter().enumerate() {
        let v = body.eval(&p[..arity]);
        if !v.is_finite() {
            return false;
        }
        vals[i] = v;
    }
    let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (max_v - min_v) < 1e-6 {
        return false;
    }
    // Reject trivial identity macro `f(p0, ...) = p_k`.
    for k in 0..arity {
        let is_ident = vals
            .iter()
            .enumerate()
            .all(|(i, &v)| (v - PROBES[i][k]).abs() < 1e-9);
        if is_ident {
            return false;
        }
    }
    true
}

/// Inlines `macro_body` into `ops` using existing register indices `arg_regs` for its inputs.
/// Returns the output register index in `ops`, or `None` if invalid or `max_ops` would be exceeded.
fn inline_macro_into_ops(
    ops: &mut Vec<ExprOp>,
    macro_body: &ExprProgram,
    arg_regs: &[usize],
    max_ops: usize,
) -> Option<usize> {
    macro_body.validate().ok()?;
    if macro_body.ops.is_empty() || arg_regs.len() < macro_body.num_inputs {
        return None;
    }
    let non_input_count = macro_body
        .ops
        .iter()
        .filter(|op| !matches!(**op, ExprOp::Input(_)))
        .count();
    if ops.len().checked_add(non_input_count)? > max_ops {
        return None;
    }

    let orig_len = ops.len();
    let mut local_map = vec![0usize; macro_body.ops.len()];
    for (i, &op) in macro_body.ops.iter().enumerate() {
        match op {
            ExprOp::Input(k) => {
                let Some(&target) = arg_regs.get(k) else {
                    ops.truncate(orig_len);
                    return None;
                };
                if target >= ops.len() {
                    ops.truncate(orig_len);
                    return None;
                }
                local_map[i] = target;
            }
            other => {
                let new_idx = ops.len();
                let (ra, rb) = op_reg_refs(&other);
                if let Some(a) = ra {
                    if a >= i || local_map.get(a).copied().is_none_or(|m| m >= new_idx) {
                        ops.truncate(orig_len);
                        return None;
                    }
                }
                if let Some(b) = rb {
                    if b >= i || local_map.get(b).copied().is_none_or(|m| m >= new_idx) {
                        ops.truncate(orig_len);
                        return None;
                    }
                }
                let remapped = remap_op_regs(other, |r| local_map.get(r).copied().unwrap_or(0));
                ops.push(remapped);
                local_map[i] = new_idx;
            }
        }
    }

    local_map.last().copied()
}

/// Compacts live `ExprOp::Input(k)` indices densely to `0..actual_arity` in first-use order.
fn compact_program_inputs(prog: &ExprProgram) -> Option<(usize, ExprProgram)> {
    let mut input_map: HashMap<usize, usize> = HashMap::new();
    let mut next_in = 0usize;
    let mut new_ops = Vec::with_capacity(prog.ops.len());
    for &op in &prog.ops {
        match op {
            ExprOp::Input(k) => {
                let mapped = *input_map.entry(k).or_insert_with(|| {
                    let id = next_in;
                    next_in += 1;
                    id
                });
                new_ops.push(ExprOp::Input(mapped));
            }
            other => new_ops.push(other),
        }
    }
    if next_in == 0 {
        return None;
    }
    let out = ExprProgram {
        num_inputs: next_in,
        ops: new_ops,
    };
    if out.validate().is_ok() {
        Some((next_in, out))
    } else {
        None
    }
}

// ============================================================================
// 3. 4th Open-Ended Primitive Family: EvolvedLossExpr & EvolvedLayerBlock
// ============================================================================

/// Open-ended differentiable loss / logit-gradient shaping primitive over 3 inputs:
/// `["prob", "target", "confidence"] -> dL/dz` (strictly finite, bounded in `[-6.0, 6.0]`,
/// sign-consistent with true-class descent direction).
#[derive(Clone, Debug)]
pub struct EvolvedLossExpr {
    pub id: u64,
    pub name: String,
    pub generation: usize,
    pub program: ExprProgram,
    pub trials: usize,
    pub wins: usize,
    pub cumulative_val_gain: f64,
}

impl EvolvedLossExpr {
    /// Exact standard softmax cross-entropy logit gradient: `prob - target`.
    pub fn seed_cross_entropy() -> Self {
        let program = ExprProgram::new(
            3,
            vec![ExprOp::Input(0), ExprOp::Input(1), ExprOp::Sub(0, 1)],
        )
        .expect("valid seed_cross_entropy");
        Self {
            id: 0,
            name: "loss_cross_entropy".to_string(),
            generation: 0,
            program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Focal-like hard-example gradient shaper: `(prob - target) * (0.20 + (1.0 - confidence)^2)`.
    pub fn seed_focal_like() -> Self {
        let program = ExprProgram::new(
            3,
            vec![
                ExprOp::Input(0),    // r0 = prob
                ExprOp::Input(1),    // r1 = target
                ExprOp::Sub(0, 1),   // r2 = prob - target
                ExprOp::Const(1.0),  // r3 = 1.0
                ExprOp::Input(2),    // r4 = confidence
                ExprOp::Sub(3, 4),   // r5 = 1.0 - confidence
                ExprOp::Pow2(5),     // r6 = (1 - conf)^2
                ExprOp::Const(0.20), // r7 = 0.20
                ExprOp::Add(6, 7),   // r8 = 0.20 + (1 - conf)^2
                ExprOp::Mul(2, 8),   // r9 = (prob - target) * focal_weight
            ],
        )
        .expect("valid seed_focal_like");
        Self {
            id: 1,
            name: "loss_focal_like".to_string(),
            generation: 0,
            program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Evaluates the shaped logit gradient `dL/dz` with strict finiteness, `[-6.0, 6.0]`
    /// bounding, and a sign-consistency safety guard ensuring gradient descent always pushes
    /// the true class logit upward (`dL/dz <= 0`) and wrong class logits downward (`dL/dz >= 0`).
    #[inline]
    pub fn eval_logit_grad(&self, prob: f64, target: f64, confidence: f64) -> f64 {
        let p = finite_clamp(prob, 0.0, 1.0, 0.5);
        let y = finite_clamp(target, 0.0, 1.0, 0.0);
        let conf = finite_clamp(confidence, 0.0, 1.0, 0.5);
        let base = p - y;

        let raw = self.program.eval(&[p, y, conf]);
        if !raw.is_finite() {
            return base.clamp(-6.0, 6.0);
        }

        // Sign-consistency guard:
        // - True class (y >= 0.5, base <= 0): gradient MUST be <= 0.0 to increase true logit.
        // - Non-true class (y < 0.5, base >= 0): gradient MUST be >= 0.0 to decrease wrong logit.
        let safe = if y >= 0.5 {
            if raw <= 0.0 {
                raw
            } else {
                let mag = (raw.abs().min(2.0) * base.abs()).max(0.15 * base.abs());
                -mag
            }
        } else if raw >= 0.0 {
            raw
        } else {
            let mag = (raw.abs().min(2.0) * base.abs()).max(0.15 * base.abs());
            mag
        };

        finite_clamp(safe, -6.0, 6.0, base.clamp(-6.0, 6.0))
    }

    /// Mutates this loss gradient equation, optionally composing a hierarchical [`MacroPrimitive`]
    /// into a positive modulating weight `(prob - target) * (0.1 + softplus(macro(...)))`.
    pub fn mutate(
        &self,
        id: u64,
        gen: usize,
        macros: Option<&MacroPrimitiveLibrary>,
        rng: &mut Rng,
    ) -> Self {
        let prog = if let Some(lib) = macros {
            if !lib.macros.is_empty() && rng.next_f64() < 0.40 {
                build_macro_shaped_loss_program(lib, rng)
                    .unwrap_or_else(|| eliminate_dead_code(&self.program.mutate(rng)))
            } else {
                eliminate_dead_code(&self.program.mutate(rng))
            }
        } else {
            eliminate_dead_code(&self.program.mutate(rng))
        };

        let valid_prog = if prog.validate().is_ok() && prog.num_inputs == 3 {
            prog
        } else {
            Self::seed_cross_entropy().program
        };

        Self {
            id,
            name: format!("loss_g{gen}_{id}"),
            generation: gen,
            program: valid_prog,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    pub fn formula(&self) -> String {
        self.program.to_formula(&LOSS_EXPR_INPUT_NAMES)
    }

    pub fn deployment_confidence(&self) -> f64 {
        let denom = (self.trials as f64) + 4.0;
        let s = (self.cumulative_val_gain / denom) * 3.0 + (self.wins as f64 / denom) * 0.65;
        if s.is_finite() { s } else { -1.0 }
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation\":{},\"trials\":{},\"wins\":{},\"cumulative_val_gain\":{:.6},\"program\":{}}}",
            self.id,
            json_escape(&self.name),
            self.generation,
            self.trials,
            self.wins,
            if self.cumulative_val_gain.is_finite() { self.cumulative_val_gain } else { 0.0 },
            self.program.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = json_field_u64(raw, "id", 1_000_000_000)?;
        let name = json_field_string(raw, "name")?;
        let generation = json_field_usize(raw, "generation", 100_000_000)?;
        let trials = json_field_usize(raw, "trials", 100_000_000)?;
        let wins = json_field_usize(raw, "wins", 100_000_000)?;
        if wins > trials {
            return Err(format!("EvolvedLossExpr wins ({wins}) > trials ({trials})"));
        }
        let cumulative_val_gain = json_field_f64(raw, "cumulative_val_gain")?;
        let prog_obj = json_field_object(raw, "program")?;
        let program = ExprProgram::from_json(prog_obj)?;
        if program.num_inputs != 3 {
            return Err(format!(
                "EvolvedLossExpr program expects 3 inputs, got {}",
                program.num_inputs
            ));
        }
        Ok(Self {
            id,
            name,
            generation,
            program,
            trials,
            wins,
            cumulative_val_gain,
        })
    }
}

fn build_macro_shaped_loss_program(
    lib: &MacroPrimitiveLibrary,
    rng: &mut Rng,
) -> Option<ExprProgram> {
    let mac = lib.select_macro_tournament(rng)?;
    let mut ops = vec![
        ExprOp::Input(0),  // 0 = prob
        ExprOp::Input(1),  // 1 = target
        ExprOp::Input(2),  // 2 = confidence
        ExprOp::Sub(0, 1), // 3 = prob - target
    ];
    let args: Vec<usize> = (0..mac.arity).map(|k| (k + rng.usize_range(3)) % 3).collect();
    let r_mac = inline_macro_into_ops(&mut ops, &mac.body, &args, MAX_EXPR_OPS.saturating_sub(4))?;
    let r_sp = ops.len();
    ops.push(ExprOp::Softplus(r_mac));
    let r_eps = ops.len();
    ops.push(ExprOp::Const(0.15));
    let r_w = ops.len();
    ops.push(ExprOp::Add(r_sp, r_eps));
    ops.push(ExprOp::Mul(3, r_w));
    let raw = ExprProgram { num_inputs: 3, ops };
    if raw.validate().is_ok() {
        Some(eliminate_dead_code(&raw))
    } else {
        None
    }
}

/// Computes exact analytical flattened gradients for any [`NeuralModel`] (`Mlp`/Linear, `Moe`,
/// or `Conv1d`) using [`EvolvedLossExpr`] at the softmax output head, ordered identically to
/// [`NeuralModel::flatten_params`].
pub fn compute_model_flat_grads_with_evolved_loss(
    model: &NeuralModel,
    samples: &[Sample],
    loss_expr: &EvolvedLossExpr,
) -> (f64, Vec<f64>, Vec<bool>) {
    let total_params = model.param_count();
    let mut is_weight = Vec::with_capacity(total_params);
    for layer in &model.layers {
        is_weight.extend(std::iter::repeat_n(true, layer.weights.len()));
        is_weight.extend(std::iter::repeat_n(false, layer.biases.len()));
    }
    if let Some(m) = &model.moe {
        is_weight.extend(std::iter::repeat_n(true, m.gate_w.len()));
        is_weight.extend(std::iter::repeat_n(false, m.gate_b.len()));
        for e in 0..m.num_experts {
            is_weight.extend(std::iter::repeat_n(true, m.expert_w[e].len()));
            is_weight.extend(std::iter::repeat_n(false, m.expert_b[e].len()));
        }
    }
    if let Some(c) = &model.conv1d {
        is_weight.extend(std::iter::repeat_n(true, c.weights.len()));
        is_weight.extend(std::iter::repeat_n(false, c.biases.len()));
    }

    let mut flat_grads = vec![0.0; total_params];
    if samples.is_empty() || total_params == 0 || model.num_classes == 0 || model.layers.is_empty()
    {
        return (0.0, flat_grads, is_weight);
    }

    // Structural dimension guards preventing any OOB or overflow panics on malformed models.
    if let Some(m) = &model.moe {
        let Some(gate_len) = m.num_experts.checked_mul(m.in_dim) else {
            return (0.0, flat_grads, is_weight);
        };
        let Some(exp_len) = m.out_dim.checked_mul(m.in_dim) else {
            return (0.0, flat_grads, is_weight);
        };
        if m.num_experts == 0
            || m.gate_w.len() < gate_len
            || m.gate_b.len() < m.num_experts
            || m.expert_w.len() < m.num_experts
            || m.expert_b.len() < m.num_experts
            || (0..m.num_experts).any(|e| m.expert_w[e].len() < exp_len || m.expert_b[e].len() < m.out_dim)
        {
            return (0.0, flat_grads, is_weight);
        }
    }
    if let Some(c) = &model.conv1d {
        let Some(conv_w_len) = c.num_filters.checked_mul(c.kernel_size) else {
            return (0.0, flat_grads, is_weight);
        };
        if c.kernel_size == 0
            || c.seq_len < c.kernel_size
            || c.num_filters == 0
            || c.weights.len() < conv_w_len
            || c.biases.len() < c.num_filters
        {
            return (0.0, flat_grads, is_weight);
        }
    }
    let mut expected_in = if let Some(m) = &model.moe {
        m.out_dim
    } else if let Some(c) = &model.conv1d {
        match c.num_filters.checked_mul(2) {
            Some(v) => v,
            None => return (0.0, flat_grads, is_weight),
        }
    } else {
        model.input_dim
    };
    for layer in &model.layers {
        let Some(w_len) = layer.out_dim.checked_mul(layer.in_dim) else {
            return (0.0, flat_grads, is_weight);
        };
        if layer.in_dim != expected_in || layer.weights.len() < w_len || layer.biases.len() < layer.out_dim {
            return (0.0, flat_grads, is_weight);
        }
        expected_in = layer.out_dim;
    }
    if expected_in != model.num_classes {
        return (0.0, flat_grads, is_weight);
    }

    let num_layers = model.layers.len();
    let mut d_layers_w: Vec<Vec<f64>> = model
        .layers
        .iter()
        .map(|l| vec![0.0; l.weights.len()])
        .collect();
    let mut d_layers_b: Vec<Vec<f64>> = model
        .layers
        .iter()
        .map(|l| vec![0.0; l.biases.len()])
        .collect();

    let mut d_moe_gw = model.moe.as_ref().map(|m| vec![0.0; m.gate_w.len()]);
    let mut d_moe_gb = model.moe.as_ref().map(|m| vec![0.0; m.gate_b.len()]);
    let mut d_moe_ew: Option<Vec<Vec<f64>>> = model
        .moe
        .as_ref()
        .map(|m| m.expert_w.iter().map(|v| vec![0.0; v.len()]).collect());
    let mut d_moe_eb: Option<Vec<Vec<f64>>> = model
        .moe
        .as_ref()
        .map(|m| m.expert_b.iter().map(|v| vec![0.0; v.len()]).collect());

    let mut d_conv_w = model.conv1d.as_ref().map(|c| vec![0.0; c.weights.len()]);
    let mut d_conv_b = model.conv1d.as_ref().map(|c| vec![0.0; c.biases.len()]);

    let mut valid_count = 0usize;
    let mut ce_loss_sum = 0.0;

    for sample in samples {
        if sample.label >= model.num_classes || sample.features.len() < model.input_dim {
            continue;
        }
        if let Some(c) = &model.conv1d {
            if c.kernel_size == 0 || c.seq_len < c.kernel_size || sample.features.len() < c.seq_len
            {
                continue;
            }
        }
        if let Some(m) = &model.moe {
            if sample.features.len() < m.in_dim {
                continue;
            }
        }

        // 1. Frontend forward pass (MoE / Conv1d / direct features)
        let mut moe_gate_probs: Vec<f64> = Vec::new();
        let mut moe_expert_pre: Vec<Vec<f64>> = Vec::new();
        let mut moe_expert_act: Vec<Vec<f64>> = Vec::new();

        let mut conv_pos_count = 0usize;
        let mut conv_pre: Vec<f64> = Vec::new();
        let mut conv_argmax: Vec<usize> = Vec::new();

        let mut current = if let Some(m) = &model.moe {
            let mut gate_logits = vec![0.0; m.num_experts];
            for e in 0..m.num_experts {
                let row = &m.gate_w[e * m.in_dim..(e + 1) * m.in_dim];
                let mut sum = m.gate_b[e];
                for i in 0..m.in_dim {
                    sum += row[i] * sample.features[i];
                }
                gate_logits[e] = sum;
            }
            moe_gate_probs = softmax(&gate_logits);
            let mut out = vec![0.0; m.out_dim];
            for e in 0..m.num_experts {
                let ew = &m.expert_w[e];
                let eb = &m.expert_b[e];
                let mut pre = vec![0.0; m.out_dim];
                let mut act = vec![0.0; m.out_dim];
                let g = moe_gate_probs[e];
                for o in 0..m.out_dim {
                    let row = &ew[o * m.in_dim..(o + 1) * m.in_dim];
                    let mut sum = eb[o];
                    for i in 0..m.in_dim {
                        sum += row[i] * sample.features[i];
                    }
                    pre[o] = sum;
                    let a = m.activation.apply(sum);
                    act[o] = a;
                    out[o] += g * a;
                }
                moe_expert_pre.push(pre);
                moe_expert_act.push(act);
            }
            out
        } else if let Some(c) = &model.conv1d {
            conv_pos_count = c.seq_len.saturating_sub(c.kernel_size) + 1;
            conv_pre = vec![0.0; c.num_filters * conv_pos_count];
            conv_argmax = vec![0usize; c.num_filters];
            let mut out = vec![0.0; c.num_filters * 2];
            for f in 0..c.num_filters {
                let w_off = f * c.kernel_size;
                let mut sum_act = 0.0;
                let mut max_act = f64::NEG_INFINITY;
                let mut max_p = 0usize;
                for p in 0..conv_pos_count {
                    let mut z = c.biases[f];
                    for k in 0..c.kernel_size {
                        z += c.weights[w_off + k] * sample.features[p + k];
                    }
                    conv_pre[f * conv_pos_count + p] = z;
                    let a = Activation::Silu.apply(z);
                    sum_act += a;
                    if a > max_act {
                        max_act = a;
                        max_p = p;
                    }
                }
                out[2 * f] = sum_act / conv_pos_count.max(1) as f64;
                out[2 * f + 1] = max_act;
                conv_argmax[f] = max_p;
            }
            out
        } else {
            sample.features[..model.input_dim].to_vec()
        };

        // 2. Dense / residual layer stack forward pass
        let mut layer_inputs: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
        let mut layer_pre: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
        for layer in &model.layers {
            layer_inputs.push(current.clone());
            let mut pre = vec![0.0; layer.out_dim];
            let mut out = vec![0.0; layer.out_dim];
            for o in 0..layer.out_dim {
                let row = &layer.weights[o * layer.in_dim..(o + 1) * layer.in_dim];
                let mut sum = layer.biases[o];
                for i in 0..layer.in_dim {
                    sum += row[i] * current[i];
                }
                pre[o] = sum;
                let act = layer.activation.apply(sum);
                out[o] = if layer.residual && layer.in_dim == layer.out_dim {
                    act + current[o]
                } else {
                    act
                };
            }
            layer_pre.push(pre);
            current = out;
        }

        // 3. Softmax probabilities + evolved logit gradient shaping
        let probs = softmax(&current);
        if probs.len() != model.num_classes || sample.label >= probs.len() {
            continue;
        }
        valid_count += 1;
        let confidence = probs[sample.label].clamp(0.0, 1.0);
        ce_loss_sum += -probs[sample.label].max(1e-12).ln();

        let mut grad_out = vec![0.0; probs.len()];
        for (c_idx, &p) in probs.iter().enumerate() {
            let target = if c_idx == sample.label { 1.0 } else { 0.0 };
            grad_out[c_idx] = loss_expr.eval_logit_grad(p, target, confidence);
        }

        // 4. Reverse backprop through dense / residual layers
        for l_idx in (0..num_layers).rev() {
            let layer = &model.layers[l_idx];
            let x = &layer_inputs[l_idx];
            let pre = &layer_pre[l_idx];

            let mut delta = vec![0.0; layer.out_dim];
            for o in 0..layer.out_dim {
                delta[o] = grad_out[o] * layer.activation.deriv(pre[o]);
            }

            let dw = &mut d_layers_w[l_idx];
            let db = &mut d_layers_b[l_idx];
            for o in 0..layer.out_dim {
                let d = delta[o];
                db[o] += d;
                let row_off = o * layer.in_dim;
                for i in 0..layer.in_dim {
                    dw[row_off + i] += d * x[i];
                }
            }

            if l_idx > 0 || model.moe.is_some() || model.conv1d.is_some() {
                let mut grad_in = vec![0.0; layer.in_dim];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    let row_off = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        grad_in[i] += layer.weights[row_off + i] * d;
                    }
                }
                if layer.residual && layer.in_dim == layer.out_dim {
                    for i in 0..layer.in_dim {
                        grad_in[i] += grad_out[i];
                    }
                }
                grad_out = grad_in;
            }
        }

        // 5. Frontend backprop (MoE or Conv1d)
        if let (Some(m), Some(gw), Some(gb), Some(ew), Some(eb)) = (
            &model.moe,
            &mut d_moe_gw,
            &mut d_moe_gb,
            &mut d_moe_ew,
            &mut d_moe_eb,
        ) {
            let mut d_gate_prob = vec![0.0; m.num_experts];
            for e in 0..m.num_experts {
                let mut dot = 0.0;
                for o in 0..m.out_dim {
                    dot += grad_out[o] * moe_expert_act[e][o];
                }
                d_gate_prob[e] = dot;
            }
            let weighted_sum: f64 = moe_gate_probs
                .iter()
                .zip(d_gate_prob.iter())
                .map(|(g, d)| g * d)
                .sum();

            for e in 0..m.num_experts {
                let d_logit = moe_gate_probs[e] * (d_gate_prob[e] - weighted_sum);
                gb[e] += d_logit;
                let row_off = e * m.in_dim;
                for i in 0..m.in_dim {
                    gw[row_off + i] += d_logit * sample.features[i];
                }
                let g = moe_gate_probs[e];
                for o in 0..m.out_dim {
                    let delta = grad_out[o] * g * m.activation.deriv(moe_expert_pre[e][o]);
                    eb[e][o] += delta;
                    let ew_off = o * m.in_dim;
                    for i in 0..m.in_dim {
                        ew[e][ew_off + i] += delta * sample.features[i];
                    }
                }
            }
        }

        if let (Some(c), Some(cw), Some(cb)) = (&model.conv1d, &mut d_conv_w, &mut d_conv_b) {
            let inv_pos = 1.0 / conv_pos_count.max(1) as f64;
            for f in 0..c.num_filters {
                let g_mean = grad_out[2 * f] * inv_pos;
                let g_max = grad_out[2 * f + 1];
                let max_p = conv_argmax[f];
                let w_off = f * c.kernel_size;
                for p in 0..conv_pos_count {
                    let g_a = g_mean + if p == max_p { g_max } else { 0.0 };
                    let z = conv_pre[f * conv_pos_count + p];
                    let delta = g_a * Activation::Silu.deriv(z);
                    cb[f] += delta;
                    for k in 0..c.kernel_size {
                        cw[w_off + k] += delta * sample.features[p + k];
                    }
                }
            }
        }
    }

    if valid_count == 0 {
        return (0.0, flat_grads, is_weight);
    }
    let inv_n = 1.0 / valid_count as f64;
    let mut off = 0usize;
    for l_idx in 0..num_layers {
        for &g in &d_layers_w[l_idx] {
            flat_grads[off] = g * inv_n;
            off += 1;
        }
        for &g in &d_layers_b[l_idx] {
            flat_grads[off] = g * inv_n;
            off += 1;
        }
    }
    if let (Some(gw), Some(gb), Some(ew), Some(eb)) = (&d_moe_gw, &d_moe_gb, &d_moe_ew, &d_moe_eb) {
        for &g in gw {
            flat_grads[off] = g * inv_n;
            off += 1;
        }
        for &g in gb {
            flat_grads[off] = g * inv_n;
            off += 1;
        }
        for e in 0..ew.len() {
            for &g in &ew[e] {
                flat_grads[off] = g * inv_n;
                off += 1;
            }
            for &g in &eb[e] {
                flat_grads[off] = g * inv_n;
                off += 1;
            }
        }
    }
    if let (Some(cw), Some(cb)) = (&d_conv_w, &d_conv_b) {
        for &g in cw {
            flat_grads[off] = g * inv_n;
            off += 1;
        }
        for &g in cb {
            flat_grads[off] = g * inv_n;
            off += 1;
        }
    }

    (ce_loss_sum * inv_n, flat_grads, is_weight)
}

/// Trains a [`NeuralModel`] (MLP, Linear, MoE, or Conv1D) using an [`EvolvedLossExpr`] gradient
/// shaper and an optional open-ended [`EvolvedUpdateRule`] (falling back to decoupled AdamW),
/// with gradient clipping, finite guards, and best-snapshot rollback.
///
/// Returns `(final_train_loss, steps_executed)`.
pub fn train_model_with_evolved_loss(
    model: &mut NeuralModel,
    loss_expr: &EvolvedLossExpr,
    update_rule: Option<&EvolvedUpdateRule>,
    data: &Dataset,
    steps: usize,
    lr: f64,
    seed: u64,
) -> (f64, usize) {
    let samples = &data.train;
    if samples.is_empty()
        || steps == 0
        || model.param_count() == 0
        || loss_expr.program.validate().is_err()
    {
        return (model.evaluate(samples).loss, 0);
    }

    let mut clean_rule = update_rule.cloned();
    if let Some(ref mut r) = clean_rule {
        r.clamp_bounds();
        if r.program.validate().is_err() {
            clean_rule = None;
        }
    }

    let base_lr = if lr.is_finite() && lr > 0.0 {
        lr.clamp(1e-4, 0.20)
    } else if let Some(ref r) = clean_rule {
        r.lr
    } else {
        model.hparams.lr.clamp(1e-4, 0.20)
    };

    let b1 = clean_rule
        .as_ref()
        .map_or(model.hparams.beta1, |r| r.beta1)
        .clamp(0.50, 0.98);
    let b2 = clean_rule
        .as_ref()
        .map_or(model.hparams.beta2, |r| r.beta2)
        .clamp(0.85, 0.9995);
    let wd = clean_rule
        .as_ref()
        .map_or(model.hparams.l2, |r| r.weight_decay)
        .clamp(0.0, 0.04);
    let grad_clip = finite_clamp(model.hparams.grad_clip, 0.5, 20.0, 5.0);

    let mut theta = model.flatten_params();
    let n_params = theta.len();
    let init_loss = model.evaluate(samples).loss;
    let mut best_theta = theta.clone();
    let mut best_loss = if init_loss.is_finite() {
        init_loss
    } else {
        f64::INFINITY
    };

    let mut m = vec![0.0; n_params];
    let mut v = vec![0.0; n_params];
    let _rng = Rng::new(seed ^ 0x1055_E401);
    let mut steps_executed = 0usize;

    for step_idx in 0..steps {
        let step_frac = (step_idx as f64) / (steps.max(1) as f64);
        let cos_mult = 0.30 + 0.70 * 0.5 * (1.0 + (std::f64::consts::PI * step_frac).cos());
        let eff_lr = (base_lr * cos_mult).max(1e-5);

        let (ce_loss, mut grads, is_weight) =
            compute_model_flat_grads_with_evolved_loss(model, samples, loss_expr);
        if !ce_loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
            let _ = model.load_flat_params(&best_theta);
            return (
                if best_loss.is_finite() { best_loss } else { init_loss },
                steps_executed,
            );
        }

        if ce_loss < best_loss && theta.iter().all(|x| x.is_finite()) {
            best_loss = ce_loss;
            best_theta.copy_from_slice(&theta);
        }

        let grad_norm_raw = grads.iter().map(|g| g * g).sum::<f64>().sqrt();
        if grad_norm_raw.is_finite() && grad_norm_raw > grad_clip {
            let scale = grad_clip / grad_norm_raw;
            for g in &mut grads {
                *g *= scale;
            }
        }
        let grad_norm = grad_norm_raw.min(grad_clip);
        let param_norm = theta.iter().map(|w| w * w).sum::<f64>().sqrt().min(100.0);

        let t = (step_idx + 1) as f64;
        let bc1 = (1.0 - b1.powf(t)).max(1e-8);
        let bc2 = (1.0 - b2.powf(t)).max(1e-8);
        let keep = (1.0 - eff_lr * wd).clamp(0.5, 1.0);

        let mut ok = true;
        for i in 0..n_params {
            let g = grads[i];
            m[i] = b1 * m[i] + (1.0 - b1) * g;
            v[i] = b2 * v[i] + (1.0 - b2) * g * g;
            let m_hat = m[i] / bc1;
            let v_hat = v[i] / bc2;
            let w = theta[i];

            let delta_w = if let Some(ref rule) = clean_rule {
                let inputs = [g, m_hat, v_hat, w, eff_lr, step_frac, grad_norm, param_norm];
                rule.program.eval(&inputs).clamp(-0.5, 0.5)
            } else {
                (eff_lr * m_hat / (v_hat.sqrt() + 1e-8)).clamp(-0.5, 0.5)
            };

            let base_w = if is_weight[i] && wd > 0.0 {
                w * keep
            } else {
                w
            };
            let next_w = base_w - delta_w;
            if !next_w.is_finite() || next_w.abs() > 1.0e4 {
                ok = false;
                break;
            }
            theta[i] = next_w;
        }

        if !ok || model.load_flat_params(&theta).is_err() {
            let _ = model.load_flat_params(&best_theta);
            return (
                if best_loss.is_finite() { best_loss } else { init_loss },
                steps_executed,
            );
        }
        model.adam_step = model.adam_step.saturating_add(1);
        steps_executed += 1;
    }

    let final_loss = model.evaluate(samples).loss;
    if final_loss.is_finite() && final_loss <= best_loss {
        (final_loss, steps_executed)
    } else {
        let _ = model.load_flat_params(&best_theta);
        let restored = if best_loss.is_finite() {
            best_loss
        } else {
            model.evaluate(samples).loss
        };
        (restored, steps_executed)
    }
}

/// Evolved neural architectural block combining an [`EvolvedActivationExpr`] with a learned
/// symbolic gating [`ExprProgram`] (`gate(x, h) -> g in (0, 1)`), defining the gated residual
/// mix `y = g * act(h) + (1 - g) * x`.
#[derive(Clone, Debug)]
pub struct EvolvedLayerBlock {
    pub id: u64,
    pub name: String,
    pub generation: usize,
    pub activation: EvolvedActivationExpr,
    pub gate_program: ExprProgram,
    pub trials: usize,
    pub wins: usize,
    pub cumulative_val_gain: f64,
}

impl EvolvedLayerBlock {
    /// Highway-style gated Swish residual block: `gate = sigmoid(h - 0.35 * x)`.
    pub fn seed_highway_swish() -> Self {
        let gate_program = ExprProgram::new(
            2,
            vec![
                ExprOp::Input(1),    // r0 = h
                ExprOp::Input(0),    // r1 = x
                ExprOp::Const(0.35), // r2 = 0.35
                ExprOp::Mul(1, 2),   // r3 = 0.35 * x
                ExprOp::Sub(0, 3),   // r4 = h - 0.35 * x
            ],
        )
        .expect("valid seed_highway_swish gate");
        Self {
            id: 0,
            name: "block_highway_swish".to_string(),
            generation: 0,
            activation: EvolvedActivationExpr::seed_swish_like(),
            gate_program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Tanh-modulated gated Mish residual block: `gate = sigmoid(0.75 * tanh(h) + 0.25 * tanh(x))`.
    pub fn seed_gated_mish() -> Self {
        let gate_program = ExprProgram::new(
            2,
            vec![
                ExprOp::Input(0),        // r0 = x
                ExprOp::Input(1),        // r1 = h
                ExprOp::Tanh(0),         // r2 = tanh(x)
                ExprOp::Tanh(1),         // r3 = tanh(h)
                ExprOp::Lerp(2, 3, 0.75), // r4 = 0.25*tanh(x) + 0.75*tanh(h)
            ],
        )
        .expect("valid seed_gated_mish gate");
        Self {
            id: 1,
            name: "block_gated_mish".to_string(),
            generation: 0,
            activation: EvolvedActivationExpr::seed_mish_like(),
            gate_program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Evaluates the smooth bounded gate `g(x, h) in (0, 1)`.
    #[inline]
    pub fn eval_gate(&self, x: f64, h: f64) -> f64 {
        let xc = finite_clamp(x, -1.0e3, 1.0e3, 0.0);
        let hc = finite_clamp(h, -1.0e3, 1.0e3, 0.0);
        let raw = self.gate_program.eval(&[xc, hc]);
        sigmoid_safe(raw)
    }

    /// Evaluates `y = g(x, h) * act(h) + (1 - g(x, h)) * x` together with exact product-rule
    /// partial derivatives `(y, dy/dx, dy/dh)` using central differences (`eps = 1e-5`) for
    /// the symbolic activation and gate sub-expressions.
    #[inline]
    pub fn eval_unit_with_derivs(&self, x: f64, h: f64) -> (f64, f64, f64) {
        let xc = finite_clamp(x, -1.0e3, 1.0e3, 0.0);
        let hc = finite_clamp(h, -1.0e3, 1.0e3, 0.0);

        let (a, da_dh) = self.activation.eval_with_deriv(hc);
        let g = self.eval_gate(xc, hc);

        let eps = 1.0e-5;
        let dg_dx = finite_clamp(
            (self.eval_gate(xc + eps, hc) - self.eval_gate(xc - eps, hc)) / (2.0 * eps),
            -1.0e3,
            1.0e3,
            0.0,
        );
        let dg_dh = finite_clamp(
            (self.eval_gate(xc, hc + eps) - self.eval_gate(xc, hc - eps)) / (2.0 * eps),
            -1.0e3,
            1.0e3,
            0.0,
        );

        let diff = a - xc;
        let y = finite_clamp(xc + g * diff, -1.0e4, 1.0e4, xc);
        let dy_dx = finite_clamp((1.0 - g) + dg_dx * diff, -1.0e3, 1.0e3, 1.0 - g);
        let dy_dh = finite_clamp(g * da_dh + dg_dh * diff, -1.0e3, 1.0e3, g * da_dh);
        (y, dy_dx, dy_dh)
    }

    /// Mutates activation and/or gating program (optionally drawing from a [`MacroPrimitiveLibrary`]).
    pub fn mutate(
        &self,
        id: u64,
        gen: usize,
        macros: Option<&MacroPrimitiveLibrary>,
        rng: &mut Rng,
    ) -> Self {
        let mut act = self.activation.clone();
        let mut gate = self.gate_program.clone();

        let mode = rng.usize_range(3);
        if mode == 0 || mode == 2 {
            act.program = eliminate_dead_code(&act.program.mutate(rng));
            act.generation = gen;
            act.name = format!("blk_act_g{gen}_{id}");
        }
        if mode == 1 || mode == 2 {
            let candidate_gate = if let Some(lib) = macros {
                if !lib.macros.is_empty() && rng.next_f64() < 0.45 {
                    let mut tmp = lib.clone();
                    tmp.synthesize_composed_program(2, 14, gen, rng)
                        .map(|(p, _)| p)
                        .unwrap_or_else(|| eliminate_dead_code(&gate.mutate(rng)))
                } else {
                    eliminate_dead_code(&gate.mutate(rng))
                }
            } else {
                eliminate_dead_code(&gate.mutate(rng))
            };
            if candidate_gate.validate().is_ok() && candidate_gate.num_inputs == 2 {
                gate = candidate_gate;
            }
        }

        Self {
            id,
            name: format!("block_g{gen}_{id}"),
            generation: gen,
            activation: act,
            gate_program: gate,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    pub fn formula(&self) -> String {
        format!(
            "g=sigmoid({}); y=g*({})+(1-g)*x",
            self.gate_program.to_formula(&GATE_EXPR_INPUT_NAMES),
            self.activation.formula()
        )
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation\":{},\"trials\":{},\"wins\":{},\"cumulative_val_gain\":{:.6},\"activation\":{},\"gate_program\":{}}}",
            self.id,
            json_escape(&self.name),
            self.generation,
            self.trials,
            self.wins,
            if self.cumulative_val_gain.is_finite() { self.cumulative_val_gain } else { 0.0 },
            self.activation.to_json(),
            self.gate_program.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = json_field_u64(raw, "id", 1_000_000_000)?;
        let name = json_field_string(raw, "name")?;
        let generation = json_field_usize(raw, "generation", 100_000_000)?;
        let trials = json_field_usize(raw, "trials", 100_000_000)?;
        let wins = json_field_usize(raw, "wins", 100_000_000)?;
        if wins > trials {
            return Err(format!("EvolvedLayerBlock wins ({wins}) > trials ({trials})"));
        }
        let cumulative_val_gain = json_field_f64(raw, "cumulative_val_gain")?;
        let act_obj = json_field_object(raw, "activation")?;
        let activation = EvolvedActivationExpr::from_json(act_obj)?;
        let gate_obj = json_field_object(raw, "gate_program")?;
        let gate_program = ExprProgram::from_json(gate_obj)?;
        if gate_program.num_inputs != 2 {
            return Err(format!(
                "EvolvedLayerBlock gate_program expects 2 inputs, got {}",
                gate_program.num_inputs
            ));
        }
        Ok(Self {
            id,
            name,
            generation,
            activation,
            gate_program,
            trials,
            wins,
            cumulative_val_gain,
        })
    }
}

/// Evaluation and compute accounting summary returned by [`EvolvedGatedNet::train_and_eval`].
#[derive(Clone, Debug)]
pub struct GatedNetTrainReport {
    pub param_count: usize,
    pub steps_executed: usize,
    pub init_val_acc: f64,
    pub final_train_loss: f64,
    pub final_val_acc: f64,
    pub final_val_loss: f64,
    pub final_test_acc: f64,
    pub final_test_loss: f64,
}

/// Genuine trainable pure-Rust neural network built from stacked [`EvolvedLayerBlock`] residual
/// gated layers (`input_dim -> stem(hidden_dim) -> [GatedBlock]^num_blocks -> num_classes`)
/// with exact chain-rule backpropagation, parameter counting, and step accounting.
#[derive(Clone, Debug)]
pub struct EvolvedGatedNet {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub num_classes: usize,
    pub w_in: Vec<f64>,
    pub b_in: Vec<f64>,
    pub block_w: Vec<Vec<f64>>,
    pub block_b: Vec<Vec<f64>>,
    pub w_out: Vec<f64>,
    pub b_out: Vec<f64>,
    pub block: EvolvedLayerBlock,
    pub steps_trained: usize,
}

impl EvolvedGatedNet {
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        num_blocks: usize,
        num_classes: usize,
        block: EvolvedLayerBlock,
        rng: &mut Rng,
    ) -> Self {
        let d = input_dim.clamp(1, MAX_GATED_NET_INPUT_DIM);
        let h = hidden_dim.clamp(2, 64);
        let nb = num_blocks.clamp(1, 4);
        let k = num_classes.clamp(2, MAX_GATED_NET_CLASSES);

        let w_in_len = h.checked_mul(d).unwrap_or(h);
        let w_blk_len = h.checked_mul(h).unwrap_or(4);
        let w_out_len = k.checked_mul(h).unwrap_or(k);

        let s_in = (2.0 / (d + h) as f64).sqrt();
        let s_blk = (1.0 / h as f64).sqrt();
        let s_out = (2.0 / (h + k) as f64).sqrt();

        let w_in = (0..w_in_len).map(|_| rng.normal() * s_in).collect();
        let b_in = vec![0.0; h];
        let mut block_w = Vec::with_capacity(nb);
        let mut block_b = Vec::with_capacity(nb);
        for _ in 0..nb {
            block_w.push((0..w_blk_len).map(|_| rng.normal() * s_blk).collect());
            block_b.push(vec![0.0; h]);
        }
        let w_out = (0..w_out_len).map(|_| rng.normal() * s_out).collect();
        let b_out = vec![0.0; k];

        Self {
            input_dim: d,
            hidden_dim: h,
            num_blocks: nb,
            num_classes: k,
            w_in,
            b_in,
            block_w,
            block_b,
            w_out,
            b_out,
            block,
            steps_trained: 0,
        }
    }

    /// Exact total number of trainable scalar parameters across stem, all gated blocks, and head.
    pub fn param_count(&self) -> usize {
        self.w_in.len()
            + self.b_in.len()
            + self.block_w.iter().map(Vec::len).sum::<usize>()
            + self.block_b.iter().map(Vec::len).sum::<usize>()
            + self.w_out.len()
            + self.b_out.len()
    }

    pub fn steps_trained(&self) -> usize {
        self.steps_trained
    }

    pub fn flatten_params(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.param_count());
        flat.extend_from_slice(&self.w_in);
        flat.extend_from_slice(&self.b_in);
        for l in 0..self.num_blocks {
            flat.extend_from_slice(&self.block_w[l]);
            flat.extend_from_slice(&self.block_b[l]);
        }
        flat.extend_from_slice(&self.w_out);
        flat.extend_from_slice(&self.b_out);
        flat
    }

    pub fn load_flat_params(&mut self, flat: &[f64]) -> Result<(), String> {
        if flat.len() != self.param_count() {
            return Err(format!(
                "EvolvedGatedNet param length mismatch: expected {}, got {}",
                self.param_count(),
                flat.len()
            ));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("EvolvedGatedNet cannot load non-finite parameters".to_string());
        }
        let mut off = 0usize;
        let copy_slice = |dst: &mut [f64], off: &mut usize| {
            let n = dst.len();
            dst.copy_from_slice(&flat[*off..*off + n]);
            *off += n;
        };
        copy_slice(&mut self.w_in, &mut off);
        copy_slice(&mut self.b_in, &mut off);
        for l in 0..self.num_blocks {
            copy_slice(&mut self.block_w[l], &mut off);
            copy_slice(&mut self.block_b[l], &mut off);
        }
        copy_slice(&mut self.w_out, &mut off);
        copy_slice(&mut self.b_out, &mut off);
        Ok(())
    }

    /// Forward pass returning class logits (using identical `[-1e3, 1e3]` input clamps as backprop).
    pub fn predict_logits(&self, features: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; self.hidden_dim];
        for i in 0..self.hidden_dim {
            let row = i * self.input_dim;
            let mut z = self.b_in[i];
            for j in 0..self.input_dim.min(features.len()) {
                z += self.w_in[row + j] * features[j];
            }
            let zc = finite_clamp(z, -1.0e3, 1.0e3, 0.0);
            x[i] = self.block.activation.program.eval(&[zc]);
        }

        let mut next_x = vec![0.0; self.hidden_dim];
        for l in 0..self.num_blocks {
            let bw = &self.block_w[l];
            let bb = &self.block_b[l];
            for i in 0..self.hidden_dim {
                let row = i * self.hidden_dim;
                let mut h = bb[i];
                for j in 0..self.hidden_dim {
                    h += bw[row + j] * x[j];
                }
                let xc = finite_clamp(x[i], -1.0e3, 1.0e3, 0.0);
                let hc = finite_clamp(h, -1.0e3, 1.0e3, 0.0);
                let a = self.block.activation.program.eval(&[hc]);
                let g = self.block.eval_gate(xc, hc);
                next_x[i] = finite_clamp(xc + g * (a - xc), -1.0e4, 1.0e4, xc);
            }
            std::mem::swap(&mut x, &mut next_x);
        }

        let mut logits = vec![0.0; self.num_classes];
        for c in 0..self.num_classes {
            let row = c * self.hidden_dim;
            let mut sum = self.b_out[c];
            for j in 0..self.hidden_dim {
                sum += self.w_out[row + j] * x[j];
            }
            logits[c] = finite_clamp(sum, -80.0, 80.0, 0.0);
        }
        logits
    }

    /// Evaluates `(accuracy, mean_cross_entropy_loss)` on `samples`.
    pub fn evaluate(&self, samples: &[Sample]) -> (f64, f64) {
        if samples.is_empty() {
            return (0.0, 0.0);
        }
        let mut correct = 0usize;
        let mut loss_sum = 0.0;
        for s in samples {
            let logits = self.predict_logits(&s.features);
            let probs = softmax(&logits);
            if argmax(&probs) == s.label {
                correct += 1;
            }
            let p_true = probs.get(s.label).copied().unwrap_or(1e-12).max(1e-12);
            loss_sum += -p_true.ln();
        }
        let n = samples.len() as f64;
        (correct as f64 / n, loss_sum / n)
    }

    /// Exact analytical + central-difference activation/gate chain-rule gradients across stem,
    /// all stacked [`EvolvedLayerBlock`]s, and output head.
    pub fn compute_loss_and_grads(
        &self,
        samples: &[Sample],
        loss_expr: Option<&EvolvedLossExpr>,
    ) -> (f64, Vec<f64>, Vec<bool>) {
        let total = self.param_count();
        let mut is_weight = Vec::with_capacity(total);
        is_weight.extend(std::iter::repeat_n(true, self.w_in.len()));
        is_weight.extend(std::iter::repeat_n(false, self.b_in.len()));
        for l in 0..self.num_blocks {
            is_weight.extend(std::iter::repeat_n(true, self.block_w[l].len()));
            is_weight.extend(std::iter::repeat_n(false, self.block_b[l].len()));
        }
        is_weight.extend(std::iter::repeat_n(true, self.w_out.len()));
        is_weight.extend(std::iter::repeat_n(false, self.b_out.len()));

        if samples.is_empty() {
            return (0.0, vec![0.0; total], is_weight);
        }

        let mut dw_in = vec![0.0; self.w_in.len()];
        let mut db_in = vec![0.0; self.b_in.len()];
        let mut d_blk_w: Vec<Vec<f64>> = self
            .block_w
            .iter()
            .map(|w| vec![0.0; w.len()])
            .collect();
        let mut d_blk_b: Vec<Vec<f64>> = self
            .block_b
            .iter()
            .map(|b| vec![0.0; b.len()])
            .collect();
        let mut dw_out = vec![0.0; self.w_out.len()];
        let mut db_out = vec![0.0; self.b_out.len()];

        let mut valid_count = 0usize;
        let mut loss_sum = 0.0;

        for s in samples {
            if s.label >= self.num_classes {
                continue;
            }
            valid_count += 1;

            // Stem forward
            let mut x0 = vec![0.0; self.hidden_dim];
            let mut d_stem_act = vec![0.0; self.hidden_dim];
            for i in 0..self.hidden_dim {
                let row = i * self.input_dim;
                let mut z = self.b_in[i];
                for j in 0..self.input_dim.min(s.features.len()) {
                    z += self.w_in[row + j] * s.features[j];
                }
                let (y, dy) = self.block.activation.eval_with_deriv(z);
                x0[i] = y;
                d_stem_act[i] = dy;
            }

            // Stacked gated residual blocks forward
            let mut blk_in: Vec<Vec<f64>> = Vec::with_capacity(self.num_blocks);
            let mut blk_dy_dx: Vec<Vec<f64>> = Vec::with_capacity(self.num_blocks);
            let mut blk_dy_dh: Vec<Vec<f64>> = Vec::with_capacity(self.num_blocks);

            let mut cur = x0;
            for l in 0..self.num_blocks {
                blk_in.push(cur.clone());
                let bw = &self.block_w[l];
                let bb = &self.block_b[l];
                let mut next = vec![0.0; self.hidden_dim];
                let mut dy_dx = vec![0.0; self.hidden_dim];
                let mut dy_dh = vec![0.0; self.hidden_dim];
                for i in 0..self.hidden_dim {
                    let row = i * self.hidden_dim;
                    let mut h = bb[i];
                    for j in 0..self.hidden_dim {
                        h += bw[row + j] * cur[j];
                    }
                    let (y, gx, gh) = self.block.eval_unit_with_derivs(cur[i], h);
                    next[i] = y;
                    dy_dx[i] = gx;
                    dy_dh[i] = gh;
                }
                blk_dy_dx.push(dy_dx);
                blk_dy_dh.push(dy_dh);
                cur = next;
            }

            // Output head forward
            let mut logits = vec![0.0; self.num_classes];
            for c in 0..self.num_classes {
                let row = c * self.hidden_dim;
                let mut sum = self.b_out[c];
                for j in 0..self.hidden_dim {
                    sum += self.w_out[row + j] * cur[j];
                }
                logits[c] = finite_clamp(sum, -80.0, 80.0, 0.0);
            }

            let probs = softmax(&logits);
            let p_true = probs[s.label].max(1e-12);
            loss_sum += -p_true.ln();

            // Backprop output head
            let mut d_cur = vec![0.0; self.hidden_dim];
            for c in 0..self.num_classes {
                let target = if c == s.label { 1.0 } else { 0.0 };
                let d_logit = if let Some(le) = loss_expr {
                    le.eval_logit_grad(probs[c], target, p_true)
                } else {
                    probs[c] - target
                };
                db_out[c] += d_logit;
                let row = c * self.hidden_dim;
                for j in 0..self.hidden_dim {
                    dw_out[row + j] += d_logit * cur[j];
                    d_cur[j] += d_logit * self.w_out[row + j];
                }
            }

            // Backprop through stacked gated blocks in reverse
            for l in (0..self.num_blocks).rev() {
                let x_prev = &blk_in[l];
                let dy_dx = &blk_dy_dx[l];
                let dy_dh = &blk_dy_dh[l];
                let bw = &self.block_w[l];
                let mut d_prev = vec![0.0; self.hidden_dim];

                for i in 0..self.hidden_dim {
                    // Direct residual/gated path into x_prev[i]
                    d_prev[i] += d_cur[i] * dy_dx[i];

                    // Transformed branch path through h_l[i] = W_l[i, :] * x_prev + b_l[i]
                    let d_h = d_cur[i] * dy_dh[i];
                    d_blk_b[l][i] += d_h;
                    let row = i * self.hidden_dim;
                    for j in 0..self.hidden_dim {
                        d_blk_w[l][row + j] += d_h * x_prev[j];
                        d_prev[j] += d_h * bw[row + j];
                    }
                }
                d_cur = d_prev;
            }

            // Backprop through stem
            for i in 0..self.hidden_dim {
                let d_z = d_cur[i] * d_stem_act[i];
                db_in[i] += d_z;
                let row = i * self.input_dim;
                for j in 0..self.input_dim.min(s.features.len()) {
                    dw_in[row + j] += d_z * s.features[j];
                }
            }
        }

        if valid_count == 0 {
            return (0.0, vec![0.0; total], is_weight);
        }
        let inv_n = 1.0 / valid_count as f64;

        let mut grads = Vec::with_capacity(total);
        grads.extend(dw_in.iter().map(|&g| g * inv_n));
        grads.extend(db_in.iter().map(|&g| g * inv_n));
        for l in 0..self.num_blocks {
            grads.extend(d_blk_w[l].iter().map(|&g| g * inv_n));
            grads.extend(d_blk_b[l].iter().map(|&g| g * inv_n));
        }
        grads.extend(dw_out.iter().map(|&g| g * inv_n));
        grads.extend(db_out.iter().map(|&g| g * inv_n));

        (loss_sum * inv_n, grads, is_weight)
    }

    /// Trains this [`EvolvedGatedNet`] on `data.train` with exact backprop, optional evolved loss
    /// and update rule, finite best-snapshot rollback, and returns a full [`GatedNetTrainReport`].
    pub fn train_and_eval(
        &mut self,
        data: &Dataset,
        steps: usize,
        lr: f64,
        loss_expr: Option<&EvolvedLossExpr>,
        update_rule: Option<&EvolvedUpdateRule>,
    ) -> GatedNetTrainReport {
        let param_count = self.param_count();
        let (init_val_acc, _) = self.evaluate(&data.val);
        if data.train.is_empty() || steps == 0 {
            let (va, vl) = self.evaluate(&data.val);
            let (ta, tl) = self.evaluate(&data.test);
            return GatedNetTrainReport {
                param_count,
                steps_executed: 0,
                init_val_acc,
                final_train_loss: self.evaluate(&data.train).1,
                final_val_acc: va,
                final_val_loss: vl,
                final_test_acc: ta,
                final_test_loss: tl,
            };
        }

        let mut clean_rule = update_rule.cloned();
        if let Some(ref mut r) = clean_rule {
            r.clamp_bounds();
            if r.program.validate().is_err() {
                clean_rule = None;
            }
        }
        let valid_loss = loss_expr.filter(|l| l.program.validate().is_ok());

        let base_lr = finite_clamp(lr, 1e-4, 0.15, 0.03);
        let b1 = clean_rule.as_ref().map_or(0.90, |r| r.beta1);
        let b2 = clean_rule.as_ref().map_or(0.995, |r| r.beta2);
        let wd = clean_rule.as_ref().map_or(5e-4, |r| r.weight_decay);

        let mut theta = self.flatten_params();
        let n_params = theta.len();
        let init_loss = self.evaluate(&data.train).1;
        let mut best_theta = theta.clone();
        let mut best_loss = if init_loss.is_finite() {
            init_loss
        } else {
            f64::INFINITY
        };

        let mut m = vec![0.0; n_params];
        let mut v = vec![0.0; n_params];
        let mut steps_executed = 0usize;

        for step_idx in 0..steps {
            let step_frac = (step_idx as f64) / (steps.max(1) as f64);
            let cos_mult = 0.30 + 0.70 * 0.5 * (1.0 + (std::f64::consts::PI * step_frac).cos());
            let eff_lr = (base_lr * cos_mult).max(1e-5);

            let (loss, mut grads, is_weight) = self.compute_loss_and_grads(&data.train, valid_loss);
            if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
                let _ = self.load_flat_params(&best_theta);
                break;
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
            let keep = (1.0 - eff_lr * wd).clamp(0.5, 1.0);

            let mut ok = true;
            for i in 0..n_params {
                let g = grads[i];
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                let w = theta[i];
                let delta_w = if let Some(ref rule) = clean_rule {
                    let inputs = [g, m_hat, v_hat, w, eff_lr, step_frac, grad_norm, param_norm];
                    rule.program.eval(&inputs).clamp(-0.5, 0.5)
                } else {
                    (eff_lr * m_hat / (v_hat.sqrt() + 1e-8)).clamp(-0.5, 0.5)
                };
                let base_w = if is_weight[i] && wd > 0.0 {
                    w * keep
                } else {
                    w
                };
                let next_w = base_w - delta_w;
                if !next_w.is_finite() || next_w.abs() > 1.0e4 {
                    ok = false;
                    break;
                }
                theta[i] = next_w;
            }

            if !ok || self.load_flat_params(&theta).is_err() {
                let _ = self.load_flat_params(&best_theta);
                break;
            }
            steps_executed += 1;
            self.steps_trained = self.steps_trained.saturating_add(1);
        }

        let final_train_loss = {
            let cur = self.evaluate(&data.train).1;
            if cur.is_finite() && cur <= best_loss {
                cur
            } else {
                let _ = self.load_flat_params(&best_theta);
                if best_loss.is_finite() {
                    best_loss
                } else {
                    self.evaluate(&data.train).1
                }
            }
        };

        let (final_val_acc, final_val_loss) = self.evaluate(&data.val);
        let (final_test_acc, final_test_loss) = self.evaluate(&data.test);

        GatedNetTrainReport {
            param_count,
            steps_executed,
            init_val_acc,
            final_train_loss,
            final_val_acc,
            final_val_loss,
            final_test_acc,
            final_test_loss,
        }
    }
}

// ============================================================================
// 4. Real Live Compiled-Kernel Execution (CompiledKernelRunner)
// ============================================================================

/// Compiled native pure-Rust kernel binary with live batched stdin/stdout execution inside
/// a strict `env_clear()` sandbox (`<= 4096` rows, `5s` timeout, `64 KiB` stdout cap).
///
/// Uses strict TCB separation:
/// 1. Synthesized mathematical kernel code (`kernel_lib.rs`) is strictly `#![forbid(unsafe_code)]`,
///    passes [`verify_generated_rust_security`] (zero `io::`, `fs::`, `net::`, `env::`, `unsafe`),
///    and compiles independently via `rustc --crate-type lib -O -D warnings`.
/// 2. A fixed, trusted `#![forbid(unsafe_code)]` batch I/O driver links `--extern swarm_kernel`
///    and evaluates framed IEEE-754 little-endian batches bit-for-bit identically to `ExprProgram::eval`.
#[derive(Clone, Debug)]
pub struct CompiledKernelRunner {
    pub kind: String,
    pub name: String,
    pub num_inputs: usize,
    pub formula: String,
    pub source_sha256: String,
    pub binary_sha256: String,
    pub source_path: PathBuf,
    pub binary_path: PathBuf,
}

impl CompiledKernelRunner {
    /// Audits, compiles (`rustc -O -D warnings`), and builds a live executable native kernel
    /// binary for `prog` inside `work_dir`, content-addressed by `source_sha256` with symlink
    /// defenses, binary SHA-256 verification, and disarmable RAII cleanup on failure.
    pub fn compile_kernel(
        prog: &ExprProgram,
        kind: &str,
        name: &str,
        work_dir: &Path,
    ) -> Result<Self, String> {
        prog.validate()?;
        let clean = eliminate_dead_code(prog);
        clean.validate()?;

        let n_in = clean.num_inputs;
        let input_names: Vec<String> = (0..n_in).map(|k| format!("x{k}")).collect();
        let input_refs: Vec<&str> = input_names.iter().map(String::as_str).collect();
        let formula = clean.to_formula(&input_refs);

        let safe_kind = sanitize_comment_token(kind);
        let safe_name = sanitize_comment_token(name);
        let fn_src = clean.emit_rust_fn("kernel_eval", &input_refs);
        let kernel_lib_source = format!(
            "#![forbid(unsafe_code)]\n// Verified Swarm Sort v4.0 live native kernel\n// kind: {safe_kind} | name: {safe_name}\n\n{fn_src}"
        );

        // Mandatory Tier-0 static security audit BEFORE writing or compiling!
        let audit = verify_generated_rust_security(&kernel_lib_source);
        if !audit.passed {
            return Err(format!(
                "security gate blocked kernel compilation: {}",
                audit.violations.join("; ")
            ));
        }

        let source_sha256 = bytes_to_hex(&sha256(kernel_lib_source.as_bytes()));
        let dir_name = format!("kern_{source_sha256}");
        let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let build_tmp_name = format!("_build_tmp_{}_{}", std::process::id(), seq);

        // Reject symlinks on work_dir and every target subpath BEFORE touching disk.
        let dir_rel = PathBuf::from(&dir_name);
        let src_rel = dir_rel.join("kernel_lib.rs");
        let bin_rel = dir_rel.join("kernel_runner_bin");
        let tmp_rel = dir_rel.join(&build_tmp_name);
        reject_symlinks_under(work_dir, &dir_rel)?;
        reject_symlinks_under(work_dir, &src_rel)?;
        reject_symlinks_under(work_dir, &bin_rel)?;
        reject_symlinks_under(work_dir, &tmp_rel)?;

        fs::create_dir_all(work_dir).map_err(|e| {
            format!(
                "failed creating kernel work_dir '{}': {e}",
                work_dir.display()
            )
        })?;
        reject_symlinks_under(work_dir, &dir_rel)?;

        let kernel_dir = work_dir.join(&dir_rel);
        let existed_before = kernel_dir.exists();
        let mut kernel_dir_guard = if !existed_before {
            Some(DisarmableDirGuard::new(kernel_dir.clone()))
        } else {
            None
        };

        let build_tmp = work_dir.join(&tmp_rel);
        let _tmp_guard = TempDirGuard(build_tmp.clone());

        fs::create_dir_all(&build_tmp).map_err(|e| {
            format!(
                "failed creating kernel build directory '{}': {e}",
                build_tmp.display()
            )
        })?;
        reject_symlinks_under(work_dir, &tmp_rel)?;

        let tmp_src_path = build_tmp.join("kernel_lib.rs");
        let rlib_path = build_tmp.join("libswarm_kernel.rlib");
        let driver_path = build_tmp.join("batch_driver.rs");
        let tmp_bin_path = build_tmp.join("kernel_runner_bin");
        let source_path = work_dir.join(&src_rel);
        let binary_path = work_dir.join(&bin_rel);

        atomic_write_bytes(&tmp_src_path, kernel_lib_source.as_bytes())?;

        // Step 1: Compile security-audited pure-math kernel crate as `--crate-type lib`.
        let mut lib_cmd = build_sanitized_rustc_cmd();
        lib_cmd
            .args([
                "--crate-type",
                "lib",
                "--crate-name",
                "swarm_kernel",
                "--edition",
                "2021",
                "-O",
                "-D",
                "warnings",
                "-o",
            ])
            .arg(&rlib_path)
            .arg(&tmp_src_path);

        let (lib_code, _lib_out, lib_err, lib_to) =
            run_command_with_io_timeout_and_cap(&mut lib_cmd, None, RUSTC_TIMEOUT, MAX_SUBPROCESS_OUTPUT_BYTES)?;
        if lib_to || lib_code != Some(0) {
            let detail: String = if lib_to {
                format!("rustc kernel lib timed out after {}s", RUSTC_TIMEOUT.as_secs())
            } else {
                String::from_utf8_lossy(&lib_err)
                    .chars()
                    .take(260)
                    .collect::<String>()
                    .replace('\n', " ")
            };
            return Err(format!("kernel lib compilation failed: {detail}"));
        }

        // Step 2: Emit trusted static binary batch driver linking `swarm_kernel::kernel_eval`.
        let driver_source = build_trusted_batch_driver_source(n_in);
        atomic_write_bytes(&driver_path, driver_source.as_bytes())?;

        let extern_arg = format!("swarm_kernel={}", rlib_path.display());
        let mut bin_cmd = build_sanitized_rustc_cmd();
        bin_cmd
            .args(["--edition", "2021", "-O", "-D", "warnings", "--extern"])
            .arg(&extern_arg)
            .arg("-o")
            .arg(&tmp_bin_path)
            .arg(&driver_path);

        let (bin_code, _bin_out, bin_err, bin_to) =
            run_command_with_io_timeout_and_cap(&mut bin_cmd, None, RUSTC_TIMEOUT, MAX_SUBPROCESS_OUTPUT_BYTES)?;
        if bin_to || bin_code != Some(0) {
            let detail: String = if bin_to {
                format!("rustc batch driver timed out after {}s", RUSTC_TIMEOUT.as_secs())
            } else {
                String::from_utf8_lossy(&bin_err)
                    .chars()
                    .take(260)
                    .collect::<String>()
                    .replace('\n', " ")
            };
            return Err(format!("kernel batch driver compilation failed: {detail}"));
        }

        // Hash built binary before atomically installing into content-addressed kernel_dir.
        let built_bin_bytes = fs::read(&tmp_bin_path).map_err(|e| {
            format!(
                "failed reading compiled kernel binary '{}': {e}",
                tmp_bin_path.display()
            )
        })?;
        let binary_sha256 = bytes_to_hex(&sha256(&built_bin_bytes));

        reject_symlinks_under(work_dir, &src_rel)?;
        reject_symlinks_under(work_dir, &bin_rel)?;
        atomic_write_bytes(&source_path, kernel_lib_source.as_bytes())?;
        fs::rename(&tmp_bin_path, &binary_path).map_err(|e| {
            format!(
                "failed installing compiled kernel binary '{}' -> '{}': {e}",
                tmp_bin_path.display(),
                binary_path.display()
            )
        })?;

        // Re-verify installed binary has no symlink and matches `binary_sha256`.
        reject_symlinks_under(work_dir, &bin_rel)?;
        let installed_bytes = fs::read(&binary_path).map_err(|e| {
            format!(
                "failed verifying installed kernel binary '{}': {e}",
                binary_path.display()
            )
        })?;
        let installed_sha = bytes_to_hex(&sha256(&installed_bytes));
        if installed_sha != binary_sha256 {
            return Err(format!(
                "installed kernel binary SHA-256 mismatch ({installed_sha} != {binary_sha256})"
            ));
        }

        if let Some(ref mut guard) = kernel_dir_guard {
            guard.disarm();
        }

        Ok(Self {
            kind: kind.to_string(),
            name: name.to_string(),
            num_inputs: n_in,
            formula,
            source_sha256,
            binary_sha256,
            source_path,
            binary_path,
        })
    }

    /// Executes the compiled native kernel binary inside an `env_clear()` sandbox on live
    /// batched `f64` input tuples (`<= 4096` rows), verifying binary symlink-safety and
    /// cryptographic SHA-256 integrity before every invocation.
    pub fn eval_batch_native(&self, inputs: &[Vec<f64>]) -> Result<(Vec<f64>, f64), String> {
        if inputs.len() > MAX_KERNEL_BATCH_ROWS {
            return Err(format!(
                "batch size {} exceeds strict cap {MAX_KERNEL_BATCH_ROWS}",
                inputs.len()
            ));
        }
        if inputs.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        for (row_idx, row) in inputs.iter().enumerate() {
            if row.len() != self.num_inputs {
                return Err(format!(
                    "row {row_idx} width {} != kernel num_inputs {}",
                    row.len(),
                    self.num_inputs
                ));
            }
        }

        // Verify binary path and parent directories contain ZERO symlinks and match `binary_sha256`.
        verify_kernel_binary_integrity(&self.binary_path, &self.binary_sha256)?;

        // Encode little-endian framed binary request:
        // [b"SWK4" (4B)] [n_rows: u32 LE] [n_cols: u32 LE] [rows * cols * f64 LE]
        let n_rows = inputs.len();
        let n_cols = self.num_inputs;
        let mut req = Vec::with_capacity(12 + n_rows * n_cols * 8);
        req.extend_from_slice(b"SWK4");
        req.extend_from_slice(&(n_rows as u32).to_le_bytes());
        req.extend_from_slice(&(n_cols as u32).to_le_bytes());
        for row in inputs {
            for &val in row {
                req.extend_from_slice(&val.to_le_bytes());
            }
        }

        let t0 = Instant::now();
        let mut cmd = Command::new(&self.binary_path);
        cmd.env_clear();
        let (code, stdout_bytes, stderr_bytes, timed_out) = run_command_with_io_timeout_and_cap(
            &mut cmd,
            Some(req),
            SANDBOX_RUN_TIMEOUT,
            MAX_SUBPROCESS_OUTPUT_BYTES,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if timed_out {
            return Err(format!(
                "native kernel execution timed out after {}s",
                SANDBOX_RUN_TIMEOUT.as_secs()
            ));
        }
        if code != Some(0) {
            let err_str = String::from_utf8_lossy(&stderr_bytes);
            return Err(format!(
                "native kernel exited with status {code:?}: {}",
                err_str.trim()
            ));
        }

        // Decode response frame: [b"SWR4" (4B)] [n_rows: u32 LE] [n_rows * f64 LE]
        let expected_len = 8 + n_rows * 8;
        if stdout_bytes.len() != expected_len || &stdout_bytes[0..4] != b"SWR4" {
            return Err(format!(
                "malformed native kernel response frame (len={}, expected={expected_len})",
                stdout_bytes.len()
            ));
        }
        let resp_rows = u32::from_le_bytes([
            stdout_bytes[4],
            stdout_bytes[5],
            stdout_bytes[6],
            stdout_bytes[7],
        ]) as usize;
        if resp_rows != n_rows {
            return Err(format!(
                "native kernel response row count {resp_rows} != expected {n_rows}"
            ));
        }

        let mut outputs = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let off = 8 + i * 8;
            let val = f64::from_le_bytes([
                stdout_bytes[off],
                stdout_bytes[off + 1],
                stdout_bytes[off + 2],
                stdout_bytes[off + 3],
                stdout_bytes[off + 4],
                stdout_bytes[off + 5],
                stdout_bytes[off + 6],
                stdout_bytes[off + 7],
            ]);
            if !val.is_finite() {
                return Err(format!("native kernel returned non-finite output at row {i}"));
            }
            outputs.push(val);
        }

        Ok((outputs, elapsed_ms))
    }

    /// Compares live native binary execution against in-process [`ExprProgram::eval`] across
    /// `inputs`, returning `(max_abs_diff, native_ms, vm_ms)`.
    pub fn verify_live_batch_parity(
        &self,
        prog: &ExprProgram,
        inputs: &[Vec<f64>],
    ) -> Result<(f64, f64, f64), String> {
        let (native_out, native_ms) = self.eval_batch_native(inputs)?;

        let t0 = Instant::now();
        let mut vm_out = Vec::with_capacity(inputs.len());
        for row in inputs {
            vm_out.push(prog.eval(row));
        }
        let vm_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if native_out.len() != vm_out.len() {
            return Err("parity output length mismatch".to_string());
        }
        let mut max_abs_diff = 0.0_f64;
        for (a, b) in native_out.iter().zip(vm_out.iter()) {
            let d = (a - b).abs();
            if !d.is_finite() {
                return Err("non-finite parity difference".to_string());
            }
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
        Ok((max_abs_diff, native_ms, vm_ms))
    }
}

fn verify_kernel_binary_integrity(binary_path: &Path, expected_sha256: &str) -> Result<(), String> {
    validate_sha256_hex(expected_sha256, "binary_sha256")?;
    let bin_name = binary_path
        .file_name()
        .ok_or_else(|| format!("invalid kernel binary path '{}'", binary_path.display()))?;
    let kernel_dir = binary_path
        .parent()
        .ok_or_else(|| format!("kernel binary '{}' has no parent directory", binary_path.display()))?;
    if let (Some(work_dir), Some(kdir_name)) = (kernel_dir.parent(), kernel_dir.file_name()) {
        reject_symlinks_under(work_dir, &PathBuf::from(kdir_name).join(bin_name))?;
    } else {
        reject_symlinks_under(kernel_dir, Path::new(bin_name))?;
    }
    let meta = fs::symlink_metadata(binary_path).map_err(|e| {
        format!(
            "failed inspecting kernel binary '{}': {e}",
            binary_path.display()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "kernel binary '{}' is not a regular non-symlink file",
            binary_path.display()
        ));
    }
    let bytes = fs::read(binary_path).map_err(|e| {
        format!(
            "failed reading kernel binary '{}': {e}",
            binary_path.display()
        )
    })?;
    let actual_sha = bytes_to_hex(&sha256(&bytes));
    if actual_sha != expected_sha256 {
        return Err(format!(
            "compiled kernel binary SHA-256 mismatch before execution: disk {actual_sha} != expected {expected_sha256}"
        ));
    }
    Ok(())
}

fn build_trusted_batch_driver_source(num_inputs: usize) -> String {
    let args: Vec<String> = (0..num_inputs).map(|k| format!("row[{k}]")).collect();
    let call = format!("swarm_kernel::kernel_eval({})", args.join(", "));
    let max_stdin_bytes = 12usize + MAX_KERNEL_BATCH_ROWS * num_inputs * 8;
    format!(
        "#![forbid(unsafe_code)]\n\
use std::io::{{self, Read, Write}};\n\
\n\
const NUM_INPUTS: usize = {num_inputs};\n\
const MAX_ROWS: usize = {MAX_KERNEL_BATCH_ROWS};\n\
const MAX_STDIN_BYTES: usize = {max_stdin_bytes};\n\
\n\
fn main() {{\n\
    let mut raw = Vec::new();\n\
    let stdin = io::stdin();\n\
    if stdin.lock().take((MAX_STDIN_BYTES + 1) as u64).read_to_end(&mut raw).is_err() {{\n\
        eprintln!(\"stdin read failed\");\n\
        std::process::exit(1);\n\
    }}\n\
    if raw.len() > MAX_STDIN_BYTES {{\n\
        eprintln!(\"oversized stdin payload\");\n\
        std::process::exit(6);\n\
    }}\n\
    if raw.len() < 12 || &raw[0..4] != b\"SWK4\" {{\n\
        eprintln!(\"invalid request header\");\n\
        std::process::exit(2);\n\
    }}\n\
    let n_rows = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;\n\
    let n_cols = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;\n\
    if n_rows > MAX_ROWS || n_cols != NUM_INPUTS {{\n\
        eprintln!(\"invalid batch dims\");\n\
        std::process::exit(3);\n\
    }}\n\
    let expected = 12 + n_rows * n_cols * 8;\n\
    if raw.len() != expected {{\n\
        eprintln!(\"truncated or trailing payload\");\n\
        std::process::exit(4);\n\
    }}\n\
    let mut out = Vec::with_capacity(8 + n_rows * 8);\n\
    out.extend_from_slice(b\"SWR4\");\n\
    out.extend_from_slice(&(n_rows as u32).to_le_bytes());\n\
    let mut row = [0.0_f64; NUM_INPUTS];\n\
    let mut off = 12usize;\n\
    for _ in 0..n_rows {{\n\
        for slot in &mut row {{\n\
            *slot = f64::from_le_bytes([\n\
                raw[off], raw[off + 1], raw[off + 2], raw[off + 3],\n\
                raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7],\n\
            ]);\n\
            off += 8;\n\
        }}\n\
        let y: f64 = {call};\n\
        out.extend_from_slice(&y.to_le_bytes());\n\
    }}\n\
    let stdout = io::stdout();\n\
    let mut lock = stdout.lock();\n\
    if lock.write_all(&out).is_err() || lock.flush().is_err() {{\n\
        eprintln!(\"stdout write failed\");\n\
        std::process::exit(5);\n\
    }}\n\
}}\n"
    )
}

// ============================================================================
// 5. Version-Controlled Engine Self-Modification & Automatic Rollback
// ============================================================================

#[inline]
fn canonical_vcs_score(v: f64) -> f64 {
    if v.is_finite() {
        if v == 0.0 {
            0.0
        } else {
            v
        }
    } else {
        0.0
    }
}

/// Immutable audit record for one engine patch proposal (`"PROMOTED"`, `"ROLLED_BACK"`, or `"NOOP_UNCHANGED"`).
#[derive(Clone, Debug)]
pub struct EngineVcsCommit {
    pub commit_id: u64,
    pub commit_sha256: String,
    pub parent_sha256: String,
    pub parent_chain_sha256: String,
    pub commit_chain_sha256: String,
    pub generation: usize,
    pub patch_kind: String,
    pub patch_name: String,
    pub unified_diff: String,
    pub security_gate_ok: bool,
    pub compile_gate_ok: bool,
    pub parity_gate_ok: bool,
    pub regression_gate_ok: bool,
    pub baseline_score: f64,
    pub candidate_score: f64,
    pub status: String,
    pub reason: String,
    pub artifact_path: String,
}

impl EngineVcsCommit {
    /// Cryptographically hashes all chain-critical commit metadata, gate flags, scores, content hash,
    /// parent hashes, and unified diff digest into an unforgeable SHA-256 chain link.
    pub fn compute_chain_sha256(&self) -> String {
        let gate_mask: u8 = (u8::from(self.security_gate_ok))
            | (u8::from(self.compile_gate_ok) << 1)
            | (u8::from(self.parity_gate_ok) << 2)
            | (u8::from(self.regression_gate_ok) << 3);
        let base_bits = canonical_vcs_score(self.baseline_score).to_bits();
        let cand_bits = canonical_vcs_score(self.candidate_score).to_bits();
        let diff_hash = sha256(self.unified_diff.as_bytes());

        let mut buf = Vec::with_capacity(288 + self.patch_kind.len() + self.patch_name.len());
        buf.extend_from_slice(b"SWARM_VCS_CHAIN_V1\0");
        buf.extend_from_slice(self.parent_chain_sha256.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&self.commit_id.to_le_bytes());
        buf.extend_from_slice(&(self.generation as u64).to_le_bytes());
        buf.extend_from_slice(self.status.as_bytes());
        buf.push(0);
        buf.push(gate_mask);
        buf.extend_from_slice(&base_bits.to_le_bytes());
        buf.extend_from_slice(&cand_bits.to_le_bytes());
        buf.extend_from_slice(self.commit_sha256.as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.parent_sha256.as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.patch_kind.as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.patch_name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&diff_hash);
        bytes_to_hex(&sha256(&buf))
    }

    pub fn to_json(&self) -> String {
        let base = canonical_vcs_score(self.baseline_score);
        let cand = canonical_vcs_score(self.candidate_score);
        format!(
            "{{\"commit_id\":{},\"commit_sha256\":\"{}\",\"parent_sha256\":\"{}\",\"parent_chain_sha256\":\"{}\",\"commit_chain_sha256\":\"{}\",\"generation\":{},\"patch_kind\":\"{}\",\"patch_name\":\"{}\",\"security_gate_ok\":{},\"compile_gate_ok\":{},\"parity_gate_ok\":{},\"regression_gate_ok\":{},\"baseline_score\":{:.17e},\"candidate_score\":{:.17e},\"status\":\"{}\",\"reason\":\"{}\",\"artifact_path\":\"{}\",\"unified_diff\":\"{}\"}}",
            self.commit_id,
            json_escape(&self.commit_sha256),
            json_escape(&self.parent_sha256),
            json_escape(&self.parent_chain_sha256),
            json_escape(&self.commit_chain_sha256),
            self.generation,
            json_escape(&self.patch_kind),
            json_escape(&self.patch_name),
            self.security_gate_ok,
            self.compile_gate_ok,
            self.parity_gate_ok,
            self.regression_gate_ok,
            base,
            cand,
            json_escape(&self.status),
            json_escape(&self.reason),
            json_escape(&self.artifact_path),
            json_escape(&self.unified_diff),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let commit_id = json_field_u64(raw, "commit_id", 1_000_000_000)?;
        let commit_sha256 = json_field_string(raw, "commit_sha256")?;
        validate_sha256_hex(&commit_sha256, "commit_sha256")?;
        let parent_sha256 = json_field_string(raw, "parent_sha256")?;
        validate_sha256_hex(&parent_sha256, "parent_sha256")?;
        let parent_chain_sha256 = json_field_string(raw, "parent_chain_sha256")?;
        validate_sha256_hex(&parent_chain_sha256, "parent_chain_sha256")?;
        let commit_chain_sha256 = json_field_string(raw, "commit_chain_sha256")?;
        validate_sha256_hex(&commit_chain_sha256, "commit_chain_sha256")?;
        let generation = json_field_usize(raw, "generation", 100_000_000)?;
        let patch_kind = json_field_string(raw, "patch_kind")?;
        let patch_name = json_field_string(raw, "patch_name")?;
        let security_gate_ok = json_field_bool(raw, "security_gate_ok")?;
        let compile_gate_ok = json_field_bool(raw, "compile_gate_ok")?;
        let parity_gate_ok = json_field_bool(raw, "parity_gate_ok")?;
        let regression_gate_ok = json_field_bool(raw, "regression_gate_ok")?;
        let baseline_score = canonical_vcs_score(json_field_f64(raw, "baseline_score")?);
        let candidate_score = canonical_vcs_score(json_field_f64(raw, "candidate_score")?);
        let status = json_field_string(raw, "status")?;
        if status != "PROMOTED" && status != "ROLLED_BACK" && status != "NOOP_UNCHANGED" {
            return Err(format!("invalid EngineVcsCommit status '{status}'"));
        }
        let reason = json_field_string(raw, "reason")?;
        let artifact_path = json_field_string(raw, "artifact_path")?;
        let unified_diff = json_field_string(raw, "unified_diff")?;

        Ok(Self {
            commit_id,
            commit_sha256,
            parent_sha256,
            parent_chain_sha256,
            commit_chain_sha256,
            generation,
            patch_kind,
            patch_name,
            unified_diff,
            security_gate_ok,
            compile_gate_ok,
            parity_gate_ok,
            regression_gate_ok,
            baseline_score,
            candidate_score,
            status,
            reason,
            artifact_path,
        })
    }
}

/// Version-controlled self-modification ledger managing `active_engine_kernels.rs`, immutable
/// content-addressed snapshots, real unified diffs, 4 independent verification gates,
/// bounded history compaction, symlink protection, and automatic SHA-256-verified rollback.
#[derive(Clone, Debug)]
pub struct EnginePatchVcs {
    pub vcs_dir: PathBuf,
    pub head_sha256: String,
    pub next_commit_id: u64,
    pub commits: Vec<EngineVcsCommit>,
    pub archived_count: u64,
    pub archived_tip_chain_sha256: String,
    pub archived_tip_head_sha256: String,
    pub archived_tip_commit_id: Option<u64>,
    pub archived_promoted_shas: Vec<String>,
}

impl EnginePatchVcs {
    pub fn active_kernel_path(&self) -> PathBuf {
        self.vcs_dir.join("active_engine_kernels.rs")
    }

    pub fn history_path(&self) -> PathBuf {
        self.vcs_dir.join("engine_vcs_history.json")
    }

    fn snapshot_rel_path(sha256_hex: &str) -> PathBuf {
        PathBuf::from("snapshots").join(format!("{sha256_hex}.rs"))
    }

    fn snapshot_path(&self, sha256_hex: &str) -> PathBuf {
        self.vcs_dir.join(Self::snapshot_rel_path(sha256_hex))
    }

    fn current_chain_tip(&self) -> String {
        self.commits
            .last()
            .map(|c| c.commit_chain_sha256.clone())
            .unwrap_or_else(|| self.archived_tip_chain_sha256.clone())
    }

    /// Initializes a new version-controlled engine kernel repository in `vcs_dir` (creating
    /// the verified genesis baseline `active_engine_kernels.rs` + snapshot + history ledger),
    /// or loads and cryptographically verifies an existing repository from disk.
    pub fn init_or_load(vcs_dir: &Path) -> Result<Self, String> {
        reject_symlinks_under(vcs_dir, Path::new("engine_vcs_history.json"))?;
        reject_symlinks_under(vcs_dir, Path::new("active_engine_kernels.rs"))?;
        reject_symlinks_under(vcs_dir, Path::new("snapshots"))?;
        reject_symlinks_under(vcs_dir, Path::new("quarantine"))?;

        fs::create_dir_all(vcs_dir)
            .map_err(|e| format!("failed to create vcs_dir '{}': {e}", vcs_dir.display()))?;
        reject_symlinks_under(vcs_dir, Path::new("engine_vcs_history.json"))?;
        let history_path = vcs_dir.join("engine_vcs_history.json");

        if history_path.exists() {
            let raw = fs::read_to_string(&history_path)
                .map_err(|e| format!("failed reading VCS history: {e}"))?;
            let head_sha256 = json_field_string(&raw, "head_sha256")?;
            validate_sha256_hex(&head_sha256, "head_sha256")?;
            let next_commit_id = json_field_u64(&raw, "next_commit_id", 1_000_000_000)?;
            let archived_count = json_field_u64(&raw, "archived_count", 1_000_000_000)?;
            let archived_tip_chain_sha256 = json_field_string(&raw, "archived_tip_chain_sha256")?;
            validate_sha256_hex(&archived_tip_chain_sha256, "archived_tip_chain_sha256")?;
            let archived_tip_head_sha256 = json_field_string(&raw, "archived_tip_head_sha256")?;
            validate_sha256_hex(&archived_tip_head_sha256, "archived_tip_head_sha256")?;
            let archived_tip_commit_id =
                json_field_optional_u64(&raw, "archived_tip_commit_id", 1_000_000_000)?;
            let archived_promoted_shas = json_field_string_array(
                &raw,
                "archived_promoted_shas",
                MAX_VCS_ARCHIVED_PROMOTED_SHAS,
            )?;
            for sha in &archived_promoted_shas {
                validate_sha256_hex(sha, "archived_promoted_shas")?;
            }

            let arr_inner = json_field_array_inner(&raw, "commits")?;
            let objs = parse_json_object_array(arr_inner, "commits", MAX_VCS_HISTORY_COMMITS)?;
            if objs.is_empty() {
                return Err("VCS history 'commits' array must not be empty".to_string());
            }
            let mut commits = Vec::with_capacity(objs.len());
            let mut max_id = archived_tip_commit_id.unwrap_or(0);
            for obj in objs {
                let c = EngineVcsCommit::from_json(obj)?;
                max_id = max_id.max(c.commit_id);
                commits.push(c);
            }
            let vcs = Self {
                vcs_dir: vcs_dir.to_path_buf(),
                head_sha256,
                next_commit_id: next_commit_id.max(max_id.saturating_add(1)),
                commits,
                archived_count,
                archived_tip_chain_sha256,
                archived_tip_head_sha256,
                archived_tip_commit_id,
                archived_promoted_shas,
            };
            vcs.verify_vcs_chain_integrity()?;
            return Ok(vcs);
        }

        // Fresh genesis baseline initialization.
        let genesis_source = concat!(
            "#![forbid(unsafe_code)]\n",
            "// Swarm Sort v4.0 Active Engine Kernels (Genesis Baseline)\n\n",
            "#[inline]\n",
            "pub fn genesis_identity(x: f64) -> f64 {\n",
            "    if x.is_finite() { x.clamp(-1.0e4_f64, 1.0e4_f64) } else { 0.0_f64 }\n",
            "}\n"
        );
        let genesis_sha = bytes_to_hex(&sha256(genesis_source.as_bytes()));
        let active_path = vcs_dir.join("active_engine_kernels.rs");
        let snap_rel = Self::snapshot_rel_path(&genesis_sha);
        let snap_path = vcs_dir.join(&snap_rel);

        reject_symlinks_under(vcs_dir, &snap_rel)?;
        reject_symlinks_under(vcs_dir, Path::new("active_engine_kernels.rs"))?;
        atomic_write_bytes(&snap_path, genesis_source.as_bytes())?;
        atomic_write_bytes(&active_path, genesis_source.as_bytes())?;

        let mut genesis_commit = EngineVcsCommit {
            commit_id: 0,
            commit_sha256: genesis_sha.clone(),
            parent_sha256: GENESIS_PARENT_SHA256.to_string(),
            parent_chain_sha256: GENESIS_PARENT_SHA256.to_string(),
            commit_chain_sha256: String::new(),
            generation: 0,
            patch_kind: "genesis".to_string(),
            patch_name: "genesis_baseline".to_string(),
            unified_diff: compute_unified_diff(
                "/dev/null",
                "b/active_engine_kernels.rs",
                "",
                genesis_source,
            ),
            security_gate_ok: true,
            compile_gate_ok: true,
            parity_gate_ok: true,
            regression_gate_ok: true,
            baseline_score: 0.0,
            candidate_score: 0.0,
            status: "PROMOTED".to_string(),
            reason: "genesis baseline initialized".to_string(),
            artifact_path: active_path.to_string_lossy().into_owned(),
        };
        genesis_commit.commit_chain_sha256 = genesis_commit.compute_chain_sha256();

        let vcs = Self {
            vcs_dir: vcs_dir.to_path_buf(),
            head_sha256: genesis_sha,
            next_commit_id: 1,
            commits: vec![genesis_commit],
            archived_count: 0,
            archived_tip_chain_sha256: GENESIS_PARENT_SHA256.to_string(),
            archived_tip_head_sha256: GENESIS_PARENT_SHA256.to_string(),
            archived_tip_commit_id: None,
            archived_promoted_shas: Vec::new(),
        };
        vcs.save_history()?;
        vcs.verify_vcs_chain_integrity()?;
        Ok(vcs)
    }

    pub fn active_source(&self) -> Result<String, String> {
        reject_symlinks_under(&self.vcs_dir, Path::new("active_engine_kernels.rs"))?;
        fs::read_to_string(self.active_kernel_path())
            .map_err(|e| format!("failed reading active_engine_kernels.rs: {e}"))
    }

    /// Synthesizes a pure-Rust `#![forbid(unsafe_code)]` kernel snapshot from an [`ExprProgram`]
    /// (plus optional [`MacroPrimitiveLibrary`] helper kernels) and submits it through all 4
    /// independent verification gates of [`propose_verify_and_commit`].
    #[allow(clippy::too_many_arguments)]
    pub fn propose_program_patch(
        &mut self,
        generation: usize,
        patch_kind: &str,
        patch_name: &str,
        fn_name: &str,
        prog: &ExprProgram,
        input_names: &[&str],
        macros: Option<&MacroPrimitiveLibrary>,
        baseline_score: f64,
        candidate_score: f64,
        regression_tolerance: f64,
    ) -> Result<EngineVcsCommit, String> {
        prog.validate()?;
        let clean = eliminate_dead_code(prog);
        let safe_fn = sanitize_rust_ident(fn_name, "synthesized_kernel");
        let safe_kind = sanitize_comment_token(patch_kind);
        let safe_name = sanitize_comment_token(patch_name);

        let mut src = String::with_capacity(2048);
        src.push_str("#![forbid(unsafe_code)]\n");
        src.push_str(&format!(
            "// Swarm Sort v4.0 Active Engine Kernels | gen={generation} | kind={safe_kind} | patch={safe_name}\n\n"
        ));

        // Optionally emit top verified macro primitives as clean pure-Rust helper kernels.
        if let Some(lib) = macros {
            let mut emitted: HashSet<String> = HashSet::new();
            emitted.insert(safe_fn.clone());
            for mac in lib.macros.iter().take(4) {
                let m_ident = sanitize_rust_ident(&format!("macro_{}", mac.id), "macro_fn");
                if emitted.insert(m_ident.clone()) && mac.body.validate().is_ok() {
                    src.push_str(&format!("// Macro d={} arity={}\n", mac.depth, mac.arity));
                    src.push_str(
                        &mac.body
                            .emit_rust_fn(&m_ident, &MACRO_PARAM_NAMES[..mac.arity.min(3)]),
                    );
                    src.push('\n');
                }
            }
        }

        src.push_str(&clean.emit_rust_fn(&safe_fn, input_names));

        self.propose_verify_and_commit(
            generation,
            patch_kind,
            patch_name,
            &src,
            Some((&clean, &safe_fn)),
            baseline_score,
            candidate_score,
            regression_tolerance,
        )
    }

    /// Evaluates `candidate_source` against the currently active `active_engine_kernels.rs`
    /// using ALL 4 independent verification gates:
    /// 1. `verify_generated_rust_security(&candidate_source)` (Tier-0 static security audit),
    /// 2. `rustc --crate-type lib -O -D warnings` compilation in an isolated RAII temp dir (`15s` timeout),
    /// 3. Independent nonced verification binary parity check (`max_abs_diff < 1e-9` across 64 vectors in `env_clear()`, requires `Some(reference_program)`),
    /// 4. Regression gate (`candidate_score >= baseline_score - regression_tolerance` AND finite).
    ///
    /// Prevents no-op self-promotion when `candidate_sha256 == head_sha256`, compacts history
    /// cleanly before exceeding `MAX_VCS_HISTORY_COMMITS`, defends against symlinks on all paths,
    /// and rolls back BOTH `active_engine_kernels.rs` AND in-memory state if `save_history()` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_verify_and_commit(
        &mut self,
        generation: usize,
        patch_kind: &str,
        patch_name: &str,
        candidate_source: &str,
        reference_program: Option<(&ExprProgram, &str)>,
        baseline_score: f64,
        candidate_score: f64,
        regression_tolerance: f64,
    ) -> Result<EngineVcsCommit, String> {
        reject_symlinks_under(&self.vcs_dir, Path::new("active_engine_kernels.rs"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("engine_vcs_history.json"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("snapshots"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("quarantine"))?;

        let parent_sha256 = self.head_sha256.clone();
        let active_path = self.active_kernel_path();
        let active_bytes = fs::read(&active_path)
            .map_err(|e| format!("failed reading active kernel before commit: {e}"))?;
        let actual_active_sha = bytes_to_hex(&sha256(&active_bytes));
        if actual_active_sha != parent_sha256 {
            return Err(format!(
                "VCS integrity error before commit: active file sha {actual_active_sha} != head {parent_sha256}"
            ));
        }
        let active_text = String::from_utf8_lossy(&active_bytes).into_owned();

        let prev_state = self.clone();
        let parent_chain_sha256 = self.current_chain_tip();
        let commit_id = self.next_commit_id;
        self.next_commit_id = self.next_commit_id.saturating_add(1);

        let unified_diff = compute_unified_diff(
            "a/active_engine_kernels.rs",
            "b/active_engine_kernels.rs",
            &active_text,
            candidate_source,
        );
        let candidate_sha256 = bytes_to_hex(&sha256(candidate_source.as_bytes()));
        let norm_baseline = canonical_vcs_score(baseline_score);
        let norm_candidate = canonical_vcs_score(candidate_score);

        let tol = if regression_tolerance.is_finite() && regression_tolerance >= 0.0 {
            regression_tolerance
        } else {
            0.0
        };
        let regression_gate_ok = baseline_score.is_finite()
            && candidate_score.is_finite()
            && candidate_score >= baseline_score - tol;

        // Prevent no-op self-promotion (`candidate_sha256 == head_sha256`) that would create
        // a duplicate PROMOTED commit with `parent == head` and cause self-rollback loops.
        if candidate_sha256 == parent_sha256 {
            let sec_ok = verify_generated_rust_security(candidate_source).passed;
            let mut noop_commit = EngineVcsCommit {
                commit_id,
                commit_sha256: candidate_sha256,
                parent_sha256,
                parent_chain_sha256,
                commit_chain_sha256: String::new(),
                generation,
                patch_kind: patch_kind.to_string(),
                patch_name: patch_name.to_string(),
                unified_diff,
                security_gate_ok: sec_ok,
                compile_gate_ok: false,
                parity_gate_ok: false,
                regression_gate_ok,
                baseline_score: norm_baseline,
                candidate_score: norm_candidate,
                status: "NOOP_UNCHANGED".to_string(),
                reason: "no-op unchanged candidate: content SHA-256 matches current head".to_string(),
                artifact_path: active_path.to_string_lossy().into_owned(),
            };
            noop_commit.commit_chain_sha256 = noop_commit.compute_chain_sha256();
            if let Err(err) = self.push_commit_and_save(noop_commit.clone()) {
                *self = prev_state;
                return Err(err);
            }
            return Ok(noop_commit);
        }

        // Gate 1: Tier-0 static security audit (runs BEFORE touching rustc!)
        let sec_audit = verify_generated_rust_security(candidate_source);
        let security_gate_ok = sec_audit.passed;

        let mut compile_gate_ok = false;
        let mut parity_gate_ok = false;
        let mut failure_reasons: Vec<String> = Vec::new();
        let mut verified_max_diff: Option<f64> = None;

        if !security_gate_ok {
            failure_reasons.push(format!(
                "security gate failed: {}",
                sec_audit.violations.join("; ")
            ));
        } else {
            // Isolated RAII sandbox temp dir for Gate 2 (compile) and Gate 3 (parity binary).
            let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!("_verify_tmp_c{}_{}_{}", commit_id, std::process::id(), seq);
            let tmp_rel = PathBuf::from(&tmp_name);
            if let Err(err) = reject_symlinks_under(&self.vcs_dir, &tmp_rel) {
                *self = prev_state;
                return Err(err);
            }
            let tmp_dir = self.vcs_dir.join(&tmp_rel);
            let _tmp_guard = TempDirGuard(tmp_dir.clone());
            let cand_src_path = tmp_dir.join("candidate_kernels.rs");
            let rlib_path = tmp_dir.join("libcandidate_kernels.rlib");

            if let Err(err) = atomic_write_bytes(&cand_src_path, candidate_source.as_bytes()) {
                failure_reasons.push(format!("sandbox temp write failed: {err}"));
            } else {
                // Gate 2: `rustc --crate-type lib --edition 2021 -O -D warnings` (15s timeout).
                let mut lib_cmd = build_sanitized_rustc_cmd();
                lib_cmd
                    .args([
                        "--crate-type",
                        "lib",
                        "--crate-name",
                        "candidate_kernels",
                        "--edition",
                        "2021",
                        "-O",
                        "-D",
                        "warnings",
                        "-o",
                    ])
                    .arg(&rlib_path)
                    .arg(&cand_src_path);

                match run_command_with_io_timeout_and_cap(
                    &mut lib_cmd,
                    None,
                    RUSTC_TIMEOUT,
                    MAX_SUBPROCESS_OUTPUT_BYTES,
                ) {
                    Ok((Some(0), _, _, false)) => {
                        compile_gate_ok = true;
                    }
                    Ok((_, _, stderr_b, timed_out)) => {
                        if timed_out {
                            failure_reasons.push(format!(
                                "compile gate timed out after {}s",
                                RUSTC_TIMEOUT.as_secs()
                            ));
                        } else {
                            let snip: String = String::from_utf8_lossy(&stderr_b)
                                .chars()
                                .take(240)
                                .collect::<String>()
                                .replace('\n', " ");
                            failure_reasons.push(format!("compile gate rejected: {snip}"));
                        }
                    }
                    Err(err) => {
                        failure_reasons.push(format!("failed spawning rustc: {err}"));
                    }
                }

                // Gate 3: Independent nonced verification binary parity test in `env_clear()`.
                if compile_gate_ok {
                    match run_vcs_parity_gate(
                        &tmp_dir,
                        &rlib_path,
                        reference_program,
                        commit_id,
                        generation,
                    ) {
                        Ok(max_diff) => {
                            verified_max_diff = Some(max_diff);
                            if max_diff.is_finite() && max_diff < PARITY_TOL {
                                parity_gate_ok = true;
                            } else {
                                failure_reasons.push(format!(
                                    "parity gate failed: max_abs_diff={max_diff:.3e} >= {PARITY_TOL:.1e}"
                                ));
                            }
                        }
                        Err(err) => {
                            failure_reasons.push(format!("parity gate failed: {err}"));
                        }
                    }
                }
            }
        }

        if !regression_gate_ok {
            failure_reasons.push(format!(
                "regression gate failed: candidate_score={candidate_score:.6} < baseline_score={baseline_score:.6} - tol={tol:.6}"
            ));
        }

        let all_passed =
            security_gate_ok && compile_gate_ok && parity_gate_ok && regression_gate_ok;

        let mut active_mutated = false;
        let mut commit = if all_passed {
            // Atomically persist snapshot and promote active_engine_kernels.rs!
            let snap_rel = Self::snapshot_rel_path(&candidate_sha256);
            if let Err(err) = reject_symlinks_under(&self.vcs_dir, &snap_rel)
                .and_then(|()| reject_symlinks_under(&self.vcs_dir, Path::new("active_engine_kernels.rs")))
            {
                *self = prev_state;
                return Err(err);
            }
            let snap_path = self.vcs_dir.join(&snap_rel);
            if let Err(err) = atomic_write_bytes(&snap_path, candidate_source.as_bytes()) {
                *self = prev_state;
                return Err(err);
            }
            if let Err(err) = atomic_write_bytes(&active_path, candidate_source.as_bytes()) {
                *self = prev_state;
                return Err(err);
            }
            active_mutated = true;

            // Re-read and cryptographically verify promoted bytes match `candidate_sha256`.
            let verify_bytes = match fs::read(&active_path) {
                Ok(b) => b,
                Err(e) => {
                    *self = prev_state;
                    let _ = self.restore_verified_snapshot(&parent_sha256);
                    return Err(format!("failed re-reading promoted active file: {e}"));
                }
            };
            let verify_sha = bytes_to_hex(&sha256(&verify_bytes));
            if verify_sha != candidate_sha256 {
                *self = prev_state;
                let _ = self.restore_verified_snapshot(&parent_sha256);
                return Err(format!(
                    "promoted file SHA-256 mismatch ({verify_sha} != {candidate_sha256}); rolled back"
                ));
            }

            self.head_sha256 = candidate_sha256.clone();
            let diff_note = verified_max_diff
                .map(|d| format!("max_diff={d:.2e}"))
                .unwrap_or_else(|| "verified".to_string());
            EngineVcsCommit {
                commit_id,
                commit_sha256: candidate_sha256,
                parent_sha256: parent_sha256.clone(),
                parent_chain_sha256,
                commit_chain_sha256: String::new(),
                generation,
                patch_kind: patch_kind.to_string(),
                patch_name: patch_name.to_string(),
                unified_diff,
                security_gate_ok,
                compile_gate_ok,
                parity_gate_ok,
                regression_gate_ok,
                baseline_score: norm_baseline,
                candidate_score: norm_candidate,
                status: "PROMOTED".to_string(),
                reason: format!(
                    "all 4 gates passed ({diff_note}, score {norm_baseline:.4} -> {norm_candidate:.4})"
                ),
                artifact_path: active_path.to_string_lossy().into_owned(),
            }
        } else {
            // Quarantine rejected candidate and AUTOMATICALLY ROLL BACK to exact `parent_sha256`.
            let quarantine_rel =
                PathBuf::from("quarantine").join(format!("rejected_commit_{commit_id:06}.rs"));
            let quarantine_path = self.vcs_dir.join(&quarantine_rel);
            if reject_symlinks_under(&self.vcs_dir, &quarantine_rel).is_ok() {
                let _ = atomic_write_bytes(&quarantine_path, candidate_source.as_bytes());
            }

            // Ensure `active_engine_kernels.rs` is bit-for-bit identical to `parent_sha256`.
            if let Err(err) = self.restore_verified_snapshot(&parent_sha256) {
                *self = prev_state;
                return Err(err);
            }

            EngineVcsCommit {
                commit_id,
                commit_sha256: candidate_sha256,
                parent_sha256: parent_sha256.clone(),
                parent_chain_sha256,
                commit_chain_sha256: String::new(),
                generation,
                patch_kind: patch_kind.to_string(),
                patch_name: patch_name.to_string(),
                unified_diff,
                security_gate_ok,
                compile_gate_ok,
                parity_gate_ok,
                regression_gate_ok,
                baseline_score: norm_baseline,
                candidate_score: norm_candidate,
                status: "ROLLED_BACK".to_string(),
                reason: failure_reasons.join(" | "),
                artifact_path: quarantine_path.to_string_lossy().into_owned(),
            }
        };
        commit.commit_chain_sha256 = commit.compute_chain_sha256();

        if let Err(save_err) = self.push_commit_and_save(commit.clone()) {
            *self = prev_state;
            if active_mutated {
                let _ = self.restore_verified_snapshot(&parent_sha256);
            }
            return Err(format!(
                "failed saving VCS history (rolled back active file and in-memory state): {save_err}"
            ));
        }

        Ok(commit)
    }

    /// Explicitly rolls back `active_engine_kernels.rs` to the distinct parent snapshot of the
    /// current `head_sha256`, verifying the restored snapshot SHA-256 bit-for-bit, recording an
    /// immutable `"explicit_rollback"` commit entry, and rolling back BOTH disk and in-memory
    /// state if `save_history()` fails.
    pub fn rollback_to_parent(&mut self) -> Result<String, String> {
        reject_symlinks_under(&self.vcs_dir, Path::new("active_engine_kernels.rs"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("engine_vcs_history.json"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("snapshots"))?;

        // Locate the most recent non-self PROMOTED commit matching current `head_sha256`.
        let parent_sha = self
            .commits
            .iter()
            .rev()
            .find(|c| {
                c.status == "PROMOTED"
                    && c.commit_sha256 == self.head_sha256
                    && c.parent_sha256 != self.head_sha256
            })
            .map(|c| c.parent_sha256.clone())
            .ok_or_else(|| {
                format!(
                    "cannot rollback: no non-self promoted commit matches current head {}",
                    self.head_sha256
                )
            })?;

        if parent_sha == GENESIS_PARENT_SHA256 {
            return Err("cannot rollback past genesis baseline commit".to_string());
        }

        let prev_state = self.clone();
        let current_head = self.head_sha256.clone();
        let current_text = self.active_source()?;
        let restored_bytes = self.restore_verified_snapshot(&parent_sha)?;
        let restored_text = String::from_utf8_lossy(&restored_bytes).into_owned();

        let parent_chain_sha256 = self.current_chain_tip();
        let commit_id = self.next_commit_id;
        self.next_commit_id = self.next_commit_id.saturating_add(1);
        let diff = compute_unified_diff(
            "a/active_engine_kernels.rs",
            "b/active_engine_kernels.rs",
            &current_text,
            &restored_text,
        );

        let mut rb_commit = EngineVcsCommit {
            commit_id,
            commit_sha256: parent_sha.clone(),
            parent_sha256: current_head.clone(),
            parent_chain_sha256,
            commit_chain_sha256: String::new(),
            generation: self.commits.last().map_or(0, |c| c.generation),
            patch_kind: "explicit_rollback".to_string(),
            patch_name: format!("rollback_to_{}", &parent_sha[..12]),
            unified_diff: diff,
            security_gate_ok: true,
            compile_gate_ok: true,
            parity_gate_ok: true,
            regression_gate_ok: true,
            baseline_score: 0.0,
            candidate_score: 0.0,
            status: "ROLLED_BACK".to_string(),
            reason: format!("explicit rollback to verified parent snapshot {parent_sha}"),
            artifact_path: self.active_kernel_path().to_string_lossy().into_owned(),
        };
        rb_commit.commit_chain_sha256 = rb_commit.compute_chain_sha256();

        self.head_sha256 = parent_sha.clone();
        if let Err(save_err) = self.push_commit_and_save(rb_commit) {
            *self = prev_state;
            let _ = self.restore_verified_snapshot(&current_head);
            return Err(format!(
                "failed saving VCS history during rollback (restored previous head and in-memory state): {save_err}"
            ));
        }

        Ok(parent_sha)
    }

    /// Compacts oldest commits if the history window is full, appends `commit`, and persists
    /// `engine_vcs_history.json` atomically so disk history NEVER exceeds `MAX_VCS_HISTORY_COMMITS`.
    fn push_commit_and_save(&mut self, commit: EngineVcsCommit) -> Result<(), String> {
        if self.commits.len() >= MAX_VCS_HISTORY_COMMITS {
            self.compact_oldest_commits()?;
        }
        self.commits.push(commit);
        self.save_history()
    }

    fn compact_oldest_commits(&mut self) -> Result<(), String> {
        if self.commits.len() < 2 {
            return Ok(());
        }
        let drop_n = 64usize.min(self.commits.len().saturating_sub(1));
        let drained: Vec<EngineVcsCommit> = self.commits.drain(0..drop_n).collect();
        let mut cur_head = if self.archived_count == 0 {
            GENESIS_PARENT_SHA256.to_string()
        } else {
            self.archived_tip_head_sha256.clone()
        };
        let mut last_chain = self.archived_tip_chain_sha256.clone();
        let mut last_id = self.archived_tip_commit_id;

        for c in &drained {
            if c.status == "PROMOTED" {
                cur_head = c.commit_sha256.clone();
                if !self.archived_promoted_shas.contains(&c.commit_sha256) {
                    if self.archived_promoted_shas.len() >= MAX_VCS_ARCHIVED_PROMOTED_SHAS {
                        // Keep index 0 (genesis) and drop the oldest non-genesis entry.
                        if self.archived_promoted_shas.len() > 1 {
                            self.archived_promoted_shas.remove(1);
                        }
                    }
                    self.archived_promoted_shas.push(c.commit_sha256.clone());
                }
            } else if c.status == "ROLLED_BACK" && c.patch_kind == "explicit_rollback" {
                cur_head = c.commit_sha256.clone();
            }
            last_chain = c.commit_chain_sha256.clone();
            last_id = Some(c.commit_id);
        }

        self.archived_count = self.archived_count.saturating_add(drop_n as u64);
        self.archived_tip_chain_sha256 = last_chain;
        self.archived_tip_head_sha256 = cur_head;
        self.archived_tip_commit_id = last_id;
        Ok(())
    }

    /// Cryptographically verifies the entire commit chain linkage from genesis (or compacted anchor)
    /// to `head_sha256`:
    /// - Symlink-free VCS paths (`engine_vcs_history.json`, `active_engine_kernels.rs`, `snapshots`),
    /// - Genesis commit invariants (or compacted anchor snapshot integrity),
    /// - Strictly monotonic `commit_id`s,
    /// - Exact `parent_chain_sha256` & recomputed `commit_chain_sha256` across ALL commits,
    /// - All 4 gate flags `true` and non-self-promotion on every `"PROMOTED"` commit,
    /// - `"explicit_rollback"` targets an existing prior `"PROMOTED"` ancestor hash,
    /// - Every promoted/rollback snapshot and `active_engine_kernels.rs` pass both SHA-256 and
    ///   [`verify_generated_rust_security`].
    pub fn verify_vcs_chain_integrity(&self) -> Result<(), String> {
        reject_symlinks_under(&self.vcs_dir, Path::new("engine_vcs_history.json"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("active_engine_kernels.rs"))?;
        reject_symlinks_under(&self.vcs_dir, Path::new("snapshots"))?;

        if self.commits.is_empty() {
            return Err("VCS commit chain is empty".to_string());
        }
        if self.commits.len() > MAX_VCS_HISTORY_COMMITS {
            return Err(format!(
                "VCS commit count {} exceeds safety bound {MAX_VCS_HISTORY_COMMITS}",
                self.commits.len()
            ));
        }
        validate_sha256_hex(&self.head_sha256, "head_sha256")?;
        validate_sha256_hex(&self.archived_tip_chain_sha256, "archived_tip_chain_sha256")?;
        validate_sha256_hex(&self.archived_tip_head_sha256, "archived_tip_head_sha256")?;

        let mut promoted_ancestors: HashSet<String> = HashSet::new();
        let (mut expected_head, mut expected_chain, mut prev_commit_id) = if self.archived_count == 0
        {
            if self.archived_tip_chain_sha256 != GENESIS_PARENT_SHA256
                || self.archived_tip_head_sha256 != GENESIS_PARENT_SHA256
                || self.archived_tip_commit_id.is_some()
            {
                return Err("uncompacted VCS history must have zeroed archive anchors".to_string());
            }
            let g0 = &self.commits[0];
            if g0.commit_id != 0
                || g0.status != "PROMOTED"
                || g0.patch_kind != "genesis"
                || g0.parent_sha256 != GENESIS_PARENT_SHA256
                || g0.parent_chain_sha256 != GENESIS_PARENT_SHA256
            {
                return Err(
                    "VCS commits[0] must be a promoted genesis commit with commit_id == 0"
                        .to_string(),
                );
            }
            (
                GENESIS_PARENT_SHA256.to_string(),
                GENESIS_PARENT_SHA256.to_string(),
                None,
            )
        } else {
            let Some(tip_id) = self.archived_tip_commit_id else {
                return Err("compacted VCS history missing archived_tip_commit_id".to_string());
            };
            if self.archived_tip_chain_sha256 == GENESIS_PARENT_SHA256
                || self.archived_tip_head_sha256 == GENESIS_PARENT_SHA256
            {
                return Err("compacted VCS history must have non-zero archive anchors".to_string());
            }
            if tip_id.saturating_add(1) < self.archived_count {
                return Err("compacted VCS archived_tip_commit_id < archived_count - 1".to_string());
            }
            self.verify_snapshot_hash_and_security(&self.archived_tip_head_sha256, "archive_anchor")?;
            for sha in &self.archived_promoted_shas {
                validate_sha256_hex(sha, "archived_promoted_shas")?;
                promoted_ancestors.insert(sha.clone());
            }
            promoted_ancestors.insert(self.archived_tip_head_sha256.clone());
            (
                self.archived_tip_head_sha256.clone(),
                self.archived_tip_chain_sha256.clone(),
                Some(tip_id),
            )
        };

        for (idx, c) in self.commits.iter().enumerate() {
            validate_sha256_hex(&c.commit_sha256, "commit_sha256")?;
            validate_sha256_hex(&c.parent_sha256, "parent_sha256")?;
            validate_sha256_hex(&c.parent_chain_sha256, "parent_chain_sha256")?;
            validate_sha256_hex(&c.commit_chain_sha256, "commit_chain_sha256")?;

            if let Some(prev_id) = prev_commit_id {
                if c.commit_id <= prev_id {
                    return Err(format!(
                        "VCS non-monotonic commit_id at commits[{idx}]: {} <= {}",
                        c.commit_id, prev_id
                    ));
                }
            }
            prev_commit_id = Some(c.commit_id);

            if c.parent_chain_sha256 != expected_chain {
                return Err(format!(
                    "VCS chain hash broken at commits[{idx}] (id={}): parent_chain_sha256 {} != expected {}",
                    c.commit_id, c.parent_chain_sha256, expected_chain
                ));
            }
            let recomputed_chain = c.compute_chain_sha256();
            if c.commit_chain_sha256 != recomputed_chain {
                return Err(format!(
                    "VCS tampered commit_chain_sha256 at commits[{idx}] (id={}): recorded {} != computed {}",
                    c.commit_id, c.commit_chain_sha256, recomputed_chain
                ));
            }
            expected_chain = c.commit_chain_sha256.clone();

            if c.parent_sha256 != expected_head {
                return Err(format!(
                    "VCS head linkage broken at commits[{idx}] (id={}): parent_sha256 {} != expected head {}",
                    c.commit_id, c.parent_sha256, expected_head
                ));
            }

            if c.status == "PROMOTED" {
                if !(c.security_gate_ok
                    && c.compile_gate_ok
                    && c.parity_gate_ok
                    && c.regression_gate_ok)
                {
                    return Err(format!(
                        "VCS PROMOTED commit {} has failing gate flags (sec={}, comp={}, par={}, reg={})",
                        c.commit_id,
                        c.security_gate_ok,
                        c.compile_gate_ok,
                        c.parity_gate_ok,
                        c.regression_gate_ok
                    ));
                }
                if c.commit_sha256 == c.parent_sha256 {
                    return Err(format!(
                        "VCS PROMOTED commit {} is an illegal no-op self-promotion",
                        c.commit_id
                    ));
                }
                self.verify_snapshot_hash_and_security(
                    &c.commit_sha256,
                    &format!("commit {}", c.commit_id),
                )?;
                promoted_ancestors.insert(c.commit_sha256.clone());
                expected_head = c.commit_sha256.clone();
            } else if c.status == "ROLLED_BACK" && c.patch_kind == "explicit_rollback" {
                if !promoted_ancestors.contains(&c.commit_sha256) {
                    return Err(format!(
                        "VCS explicit_rollback commit {} targets non-promoted hash {}",
                        c.commit_id, c.commit_sha256
                    ));
                }
                if c.commit_sha256 == c.parent_sha256 {
                    return Err(format!(
                        "VCS explicit_rollback commit {} is an illegal self-rollback loop",
                        c.commit_id
                    ));
                }
                self.verify_snapshot_hash_and_security(
                    &c.commit_sha256,
                    &format!("rollback commit {}", c.commit_id),
                )?;
                expected_head = c.commit_sha256.clone();
            } else if c.status == "NOOP_UNCHANGED" {
                if c.commit_sha256 != c.parent_sha256 {
                    return Err(format!(
                        "VCS NOOP_UNCHANGED commit {} has commit_sha256 != parent_sha256",
                        c.commit_id
                    ));
                }
            } else if c.status != "ROLLED_BACK" {
                return Err(format!("unknown commit status '{}'", c.status));
            }
        }

        if expected_head != self.head_sha256 {
            return Err(format!(
                "VCS head mismatch: chain head {} != recorded head_sha256 {}",
                expected_head, self.head_sha256
            ));
        }
        if let Some(last_id) = prev_commit_id {
            if self.next_commit_id <= last_id {
                return Err(format!(
                    "VCS next_commit_id {} <= last commit_id {last_id}",
                    self.next_commit_id
                ));
            }
        }

        let active_bytes = fs::read(self.active_kernel_path())
            .map_err(|e| format!("failed reading active_engine_kernels.rs: {e}"))?;
        let active_sha = bytes_to_hex(&sha256(&active_bytes));
        if active_sha != self.head_sha256 {
            return Err(format!(
                "active_engine_kernels.rs SHA-256 mismatch: disk {} != head {}",
                active_sha, self.head_sha256
            ));
        }
        let active_text = std::str::from_utf8(&active_bytes)
            .map_err(|_| "active_engine_kernels.rs is not valid UTF-8".to_string())?;
        let active_sec = verify_generated_rust_security(active_text);
        if !active_sec.passed {
            return Err(format!(
                "active_engine_kernels.rs failed Tier-0 security audit: {}",
                active_sec.violations.join("; ")
            ));
        }

        Ok(())
    }

    fn verify_snapshot_hash_and_security(&self, sha256_hex: &str, label: &str) -> Result<(), String> {
        let snap_rel = Self::snapshot_rel_path(sha256_hex);
        reject_symlinks_under(&self.vcs_dir, &snap_rel)?;
        let snap_path = self.vcs_dir.join(&snap_rel);
        let bytes = fs::read(&snap_path).map_err(|e| {
            format!(
                "missing snapshot for {label} ({}): {e}",
                snap_path.display()
            )
        })?;
        let actual = bytes_to_hex(&sha256(&bytes));
        if actual != sha256_hex {
            return Err(format!(
                "corrupted snapshot for {label}: sha {actual} != {sha256_hex}"
            ));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| format!("snapshot for {label} is not valid UTF-8"))?;
        let sec = verify_generated_rust_security(text);
        if !sec.passed {
            return Err(format!(
                "snapshot for {label} failed Tier-0 security audit: {}",
                sec.violations.join("; ")
            ));
        }
        Ok(())
    }

    fn restore_verified_snapshot(&self, target_sha256: &str) -> Result<Vec<u8>, String> {
        validate_sha256_hex(target_sha256, "target_sha256")?;
        let snap_rel = Self::snapshot_rel_path(target_sha256);
        reject_symlinks_under(&self.vcs_dir, &snap_rel)?;
        reject_symlinks_under(&self.vcs_dir, Path::new("active_engine_kernels.rs"))?;

        let snap_path = self.snapshot_path(target_sha256);
        let snap_bytes = fs::read(&snap_path).map_err(|e| {
            format!(
                "rollback failed: missing verified snapshot '{}': {e}",
                snap_path.display()
            )
        })?;
        let snap_hash = bytes_to_hex(&sha256(&snap_bytes));
        if snap_hash != target_sha256 {
            return Err(format!(
                "rollback failed: snapshot hash mismatch ({snap_hash} != {target_sha256})"
            ));
        }
        let active_path = self.active_kernel_path();
        atomic_write_bytes(&active_path, &snap_bytes)?;
        let verify_bytes = fs::read(&active_path)
            .map_err(|e| format!("rollback verification read failed: {e}"))?;
        let verify_hash = bytes_to_hex(&sha256(&verify_bytes));
        if verify_hash != target_sha256 {
            return Err(format!(
                "rollback verification failed: restored active file hash {verify_hash} != {target_sha256}"
            ));
        }
        Ok(snap_bytes)
    }

    fn save_history(&self) -> Result<(), String> {
        reject_symlinks_under(&self.vcs_dir, Path::new("engine_vcs_history.json"))?;
        let items: Vec<String> = self.commits.iter().map(EngineVcsCommit::to_json).collect();
        let archived_shas_json: Vec<String> = self
            .archived_promoted_shas
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect();
        let tip_id_json = match self.archived_tip_commit_id {
            Some(id) => id.to_string(),
            None => "null".to_string(),
        };
        let json = format!(
            "{{\n  \"head_sha256\": \"{}\",\n  \"next_commit_id\": {},\n  \"archived_count\": {},\n  \"archived_tip_chain_sha256\": \"{}\",\n  \"archived_tip_head_sha256\": \"{}\",\n  \"archived_tip_commit_id\": {},\n  \"archived_promoted_shas\": [{}],\n  \"commits\": [\n    {}\n  ]\n}}\n",
            json_escape(&self.head_sha256),
            self.next_commit_id,
            self.archived_count,
            json_escape(&self.archived_tip_chain_sha256),
            json_escape(&self.archived_tip_head_sha256),
            tip_id_json,
            archived_shas_json.join(","),
            items.join(",\n    ")
        );
        atomic_write_bytes(&self.history_path(), json.as_bytes())
    }
}

/// Computes a real line-by-line LCS unified diff between `old_text` and `new_text`,
/// noting trailing-newline differences even when line contents are identical.
pub fn compute_unified_diff(
    old_label: &str,
    new_label: &str,
    old_text: &str,
    new_text: &str,
) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    if old_lines == new_lines {
        if old_text == new_text {
            return format!("--- {old_label}\n+++ {new_label}\n");
        }
        let mut diff = format!("--- {old_label}\n+++ {new_label}\n");
        let old_nl = old_text.ends_with('\n');
        let new_nl = new_text.ends_with('\n');
        let ln = old_lines.len().max(1);
        if old_nl != new_nl {
            diff.push_str(&format!("@@ -{ln},0 +{ln},0 @@\n"));
            if !old_nl {
                diff.push_str("\\ No newline at end of old file\n");
            }
            if !new_nl {
                diff.push_str("\\ No newline at end of new file\n");
            }
        } else {
            diff.push_str(&format!("@@ -{ln},0 +{ln},0 @@\n"));
            diff.push_str("\\ Line ending difference\n");
        }
        return diff;
    }

    #[derive(Clone, Copy)]
    enum Edit<'a> {
        Equal(&'a str),
        Delete(&'a str),
        Insert(&'a str),
    }

    let n = old_lines.len();
    let m = new_lines.len();
    let edits: Vec<Edit<'_>> = if n.saturating_mul(m) <= 250_000 {
        let cols = m + 1;
        let mut dp = vec![0u32; (n + 1) * cols];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                dp[i * cols + j] = if old_lines[i] == new_lines[j] {
                    dp[(i + 1) * cols + (j + 1)] + 1
                } else {
                    dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
                };
            }
        }
        let mut out = Vec::with_capacity(n + m);
        let (mut i, mut j) = (0usize, 0usize);
        while i < n && j < m {
            if old_lines[i] == new_lines[j] {
                out.push(Edit::Equal(old_lines[i]));
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                out.push(Edit::Delete(old_lines[i]));
                i += 1;
            } else {
                out.push(Edit::Insert(new_lines[j]));
                j += 1;
            }
        }
        while i < n {
            out.push(Edit::Delete(old_lines[i]));
            i += 1;
        }
        while j < m {
            out.push(Edit::Insert(new_lines[j]));
            j += 1;
        }
        out
    } else {
        // Bounded O(N+M) common-prefix/suffix fallback for huge inputs.
        let mut pre = 0usize;
        while pre < n && pre < m && old_lines[pre] == new_lines[pre] {
            pre += 1;
        }
        let mut suf = 0usize;
        while suf + pre < n && suf + pre < m && old_lines[n - 1 - suf] == new_lines[m - 1 - suf] {
            suf += 1;
        }
        let mut out = Vec::with_capacity(n + m);
        for &l in &old_lines[..pre] {
            out.push(Edit::Equal(l));
        }
        for &l in &old_lines[pre..n - suf] {
            out.push(Edit::Delete(l));
        }
        for &l in &new_lines[pre..m - suf] {
            out.push(Edit::Insert(l));
        }
        for &l in &old_lines[n - suf..] {
            out.push(Edit::Equal(l));
        }
        out
    };

    // Group edits into unified hunks with 3 lines of surrounding context.
    let context = 3usize;
    let changed_indices: Vec<usize> = edits
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (!matches!(e, Edit::Equal(_))).then_some(i))
        .collect();
    if changed_indices.is_empty() {
        return format!("--- {old_label}\n+++ {new_label}\n");
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for idx in changed_indices {
        let lo = idx.saturating_sub(context);
        let hi = (idx + context + 1).min(edits.len());
        if let Some(last) = ranges.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        ranges.push((lo, hi));
    }

    let mut diff = format!("--- {old_label}\n+++ {new_label}\n");
    for (start, end) in ranges {
        let mut old_before = 0usize;
        let mut new_before = 0usize;
        for e in &edits[..start] {
            match e {
                Edit::Equal(_) => {
                    old_before += 1;
                    new_before += 1;
                }
                Edit::Delete(_) => old_before += 1,
                Edit::Insert(_) => new_before += 1,
            }
        }
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for e in &edits[start..end] {
            match e {
                Edit::Equal(_) => {
                    old_count += 1;
                    new_count += 1;
                }
                Edit::Delete(_) => old_count += 1,
                Edit::Insert(_) => new_count += 1,
            }
        }
        let old_start = if old_count == 0 { old_before } else { old_before + 1 };
        let new_start = if new_count == 0 { new_before } else { new_before + 1 };
        diff.push_str(&format!(
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@\n"
        ));
        for e in &edits[start..end] {
            match e {
                Edit::Equal(l) => {
                    diff.push(' ');
                    diff.push_str(l);
                    diff.push('\n');
                }
                Edit::Delete(l) => {
                    diff.push('-');
                    diff.push_str(l);
                    diff.push('\n');
                }
                Edit::Insert(l) => {
                    diff.push('+');
                    diff.push_str(l);
                    diff.push('\n');
                }
            }
        }
    }
    diff
}

fn generate_parity_nonce_hex(commit_id: u64, generation: usize) -> String {
    let origin = PARITY_NONCE_START.get_or_init(Instant::now);
    let elapsed_nanos = origin.elapsed().as_nanos();
    let wall_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
    let stack_addr = (&commit_id as *const u64 as usize) as u64;

    // Mix with FNV-1a + SHA-256 to derive an unpredictable 128-bit per-invocation nonce.
    let mut entropy = Vec::with_capacity(80);
    entropy.extend_from_slice(b"SWARM_VCS_PARITY_NONCE_V1");
    entropy.extend_from_slice(&elapsed_nanos.to_le_bytes());
    entropy.extend_from_slice(&wall_nanos.to_le_bytes());
    entropy.extend_from_slice(&pid.to_le_bytes());
    entropy.extend_from_slice(&seq.to_le_bytes());
    entropy.extend_from_slice(&commit_id.to_le_bytes());
    entropy.extend_from_slice(&(generation as u64).to_le_bytes());
    entropy.extend_from_slice(&stack_addr.to_le_bytes());
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &entropy {
        fnv ^= b as u64;
        fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
    }
    entropy.extend_from_slice(&fnv.to_le_bytes());
    let digest = sha256(&entropy);
    bytes_to_hex(&digest[..16])
}

fn parse_nonced_parity_stdout(stdout_str: &str, nonce_hex: &str) -> Result<f64, String> {
    let lines: Vec<&str> = stdout_str.lines().collect();
    if lines.len() != 1 {
        return Err(format!(
            "parity binary emitted {} stdout lines (expected exactly 1)",
            lines.len()
        ));
    }
    let expected_prefix = format!("PARITY_OK_{nonce_hex} max_diff=");
    let Some(val_str) = lines[0].strip_prefix(&expected_prefix) else {
        let snippet: String = lines[0].chars().take(120).collect();
        return Err(format!(
            "parity output missing expected nonced token: '{snippet}'"
        ));
    };
    if val_str.is_empty() || val_str.chars().any(char::is_whitespace) {
        return Err(format!("malformed max_diff token in parity output: '{val_str}'"));
    }
    let d = val_str
        .parse::<f64>()
        .map_err(|_| format!("unparseable max_diff '{val_str}'"))?;
    if !d.is_finite() || d < 0.0 {
        return Err(format!("invalid non-finite/negative max_diff '{val_str}'"));
    }
    Ok(d)
}

fn run_vcs_parity_gate(
    tmp_dir: &Path,
    rlib_path: &Path,
    reference_program: Option<(&ExprProgram, &str)>,
    commit_id: u64,
    generation: usize,
) -> Result<f64, String> {
    // NEVER allow parity verification to pass without an independent reference ExprProgram!
    let Some((prog, fn_name)) = reference_program else {
        return Err("missing reference program for independent parity verification".to_string());
    };

    prog.validate()?;
    let harness_src_path = tmp_dir.join("vcs_parity_harness.rs");
    let harness_bin_path = tmp_dir.join("vcs_parity_bin");
    let nonce_hex = generate_parity_nonce_hex(commit_id, generation);

    let safe_fn = sanitize_rust_ident(fn_name, "synthesized_kernel");
    let n_in = prog.num_inputs;
    let seed = commit_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (generation as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0x7C54_0001;
    let mut rng = Rng::new(seed);
    let mut vecs = Vec::with_capacity(VERIFY_VECTORS);
    let mut expected = Vec::with_capacity(VERIFY_VECTORS);
    for idx in 0..VERIFY_VECTORS {
        let mut row = Vec::with_capacity(n_in);
        for j in 0..n_in {
            let v = match idx {
                0 => 0.0,
                1 => 1.0,
                2 => -1.0,
                3 => 1e-4 * if j % 2 == 0 { 1.0 } else { -1.0 },
                4 => 4.5 * if j % 2 == 0 { 1.0 } else { -1.0 },
                _ => rng.uniform(-3.0, 3.0),
            };
            row.push(v);
        }
        expected.push(prog.eval(&row));
        vecs.push(row);
    }

    let mut src = String::with_capacity(4096);
    src.push_str("#![forbid(unsafe_code)]\n");
    src.push_str(&format!(
        "const TEST_INPUTS: [[f64; {n_in}]; {}] = [\n",
        vecs.len()
    ));
    for row in &vecs {
        let elems: Vec<String> = row.iter().map(|&x| format_f64_lit(x)).collect();
        src.push_str(&format!("    [{}],\n", elems.join(", ")));
    }
    src.push_str("];\n");
    src.push_str(&format!(
        "const EXPECTED: [f64; {}] = [\n",
        expected.len()
    ));
    for &y in &expected {
        src.push_str(&format!("    {},\n", format_f64_lit(y)));
    }
    src.push_str("];\n\n");
    let args: Vec<String> = (0..n_in).map(|k| format!("inp[{k}]")).collect();
    src.push_str("fn main() {\n");
    src.push_str("    let mut max_diff: f64 = 0.0_f64;\n");
    src.push_str("    for (inp, &exp) in TEST_INPUTS.iter().zip(EXPECTED.iter()) {\n");
    src.push_str(&format!(
        "        let got = candidate_kernels::{safe_fn}({});\n",
        args.join(", ")
    ));
    src.push_str("        if !got.is_finite() {\n");
    src.push_str("            eprintln!(\"PARITY_FAIL non_finite\");\n");
    src.push_str("            std::process::exit(2);\n");
    src.push_str("        }\n");
    src.push_str("        let d = (got - exp).abs();\n");
    src.push_str("        if d > max_diff { max_diff = d; }\n");
    src.push_str("    }\n");
    src.push_str(&format!(
        "    println!(\"PARITY_OK_{nonce_hex} max_diff={{max_diff:.17e}}\");\n"
    ));
    src.push_str("}\n");

    atomic_write_bytes(&harness_src_path, src.as_bytes())?;
    let extern_arg = format!("candidate_kernels={}", rlib_path.display());

    let mut compile_cmd = build_sanitized_rustc_cmd();
    compile_cmd
        .args(["--edition", "2021", "-O", "-D", "warnings", "--extern"])
        .arg(&extern_arg)
        .arg("-o")
        .arg(&harness_bin_path)
        .arg(&harness_src_path);

    let (c_code, _, c_err, c_to) =
        run_command_with_io_timeout_and_cap(&mut compile_cmd, None, RUSTC_TIMEOUT, MAX_SUBPROCESS_OUTPUT_BYTES)?;
    if c_to || c_code != Some(0) {
        let msg = if c_to {
            "parity harness compilation timed out".to_string()
        } else {
            String::from_utf8_lossy(&c_err)
                .chars()
                .take(220)
                .collect::<String>()
                .replace('\n', " ")
        };
        return Err(format!("parity harness build failed: {msg}"));
    }

    let mut run_cmd = Command::new(&harness_bin_path);
    run_cmd.env_clear();
    let (r_code, r_out, r_err, r_to) = run_command_with_io_timeout_and_cap(
        &mut run_cmd,
        None,
        SANDBOX_RUN_TIMEOUT,
        MAX_SUBPROCESS_OUTPUT_BYTES,
    )?;
    if r_to {
        return Err(format!(
            "parity binary timed out after {}s",
            SANDBOX_RUN_TIMEOUT.as_secs()
        ));
    }
    if r_code != Some(0) {
        return Err(format!(
            "parity binary failed ({r_code:?}): {}",
            String::from_utf8_lossy(&r_err).trim()
        ));
    }

    let stdout_str = String::from_utf8_lossy(&r_out);
    parse_nonced_parity_stdout(&stdout_str, &nonce_hex)
}

// ============================================================================
// Subprocess Isolation & TempDir Helpers
// ============================================================================

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct DisarmableDirGuard {
    path: Option<PathBuf>,
}

impl DisarmableDirGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for DisarmableDirGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = fs::remove_dir_all(p);
        }
    }
}

fn build_sanitized_rustc_cmd() -> Command {
    let mut cmd = Command::new("rustc");
    cmd.env_clear();
    for var in [
        "PATH",
        "RUSTUP_HOME",
        "CARGO_HOME",
        "HOME",
        "TMPDIR",
        "LD_LIBRARY_PATH",
    ] {
        if let Ok(val) = env::var(var) {
            cmd.env(var, val);
        }
    }
    cmd
}

/// Runs a subprocess with optional stdin payload (fed on a dedicated writer thread to avoid pipe
/// deadlocks), bounded stdout/stderr readers (`max_bytes`), strict wall-clock `timeout`, and
/// bounded non-blocking channel draining on timeout so grandchildren keeping pipes open NEVER
/// deadlock the parent.
fn run_command_with_io_timeout_and_cap(
    cmd: &mut Command,
    stdin_payload: Option<Vec<u8>>,
    timeout: Duration,
    max_bytes: usize,
) -> Result<(Option<i32>, Vec<u8>, Vec<u8>, bool), String> {
    if stdin_payload.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn subprocess: {e}"))?;

    let writer_rx = if let Some(payload) = stdin_payload {
        let stdin_pipe = child.stdin.take();
        let (tx, rx) = mpsc::sync_channel::<()>(1);
        let _writer_handle = thread::spawn(move || {
            if let Some(mut pipe) = stdin_pipe {
                let _ = pipe.write_all(&payload);
                let _ = pipe.flush();
            }
            let _ = tx.send(());
        });
        Some(rx)
    } else {
        None
    };

    let cap = max_bytes as u64;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let (stdout_tx, stdout_rx) = mpsc::sync_channel::<Vec<u8>>(1);
    let _stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(out) = stdout_pipe {
            let _ = out.take(cap).read_to_end(&mut buf);
        }
        let _ = stdout_tx.send(buf);
    });
    let (stderr_tx, stderr_rx) = mpsc::sync_channel::<Vec<u8>>(1);
    let _stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(err) = stderr_pipe {
            let _ = err.take(cap).read_to_end(&mut buf);
        }
        let _ = stderr_tx.send(buf);
    });

    let start = Instant::now();
    let mut timed_out = false;
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code(),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("error waiting on child process: {e}"));
            }
        }
    };

    // Bounded channel wait: on timeout (or leaked grandchild pipe), wait briefly then detach
    // instead of blocking indefinitely in `.join()`.
    let drain_wait = if timed_out {
        Duration::from_millis(50)
    } else {
        Duration::from_millis(500)
    };
    if let Some(rx) = writer_rx {
        let _ = rx.recv_timeout(drain_wait);
    }
    let stdout_bytes = stdout_rx.recv_timeout(drain_wait).unwrap_or_default();
    let stderr_bytes = stderr_rx.recv_timeout(drain_wait).unwrap_or_default();

    Ok((exit_code, stdout_bytes, stderr_bytes, timed_out))
}

fn validate_sha256_hex(s: &str, field: &str) -> Result<(), String> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!("invalid lowercase 64-hex sha256 for '{field}': '{s}'"));
    }
    Ok(())
}

// ============================================================================
// String-Aware, Depth-1 Strict JSON Field Extractors
// ============================================================================

/// Finds the value slice immediately following `"key":` at object depth 1 (never shadowed by
/// nested objects or string literals such as unified diffs!).
fn find_top_level_json_value<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let bytes = obj.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut depth = 0usize;

    while i < n {
        let b = bytes[i];
        match b {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let Some((parsed_key, consumed)) = parse_json_string_at(&obj[i..]) else {
                    return None;
                };
                let after_key = i + consumed;
                if depth == 1 && parsed_key == key {
                    let rest = obj[after_key..].trim_start();
                    if let Some(after_colon) = rest.strip_prefix(':') {
                        return Some(after_colon.trim_start());
                    }
                }
                i = after_key;
            }
            _ => i += 1,
        }
    }
    None
}

fn parse_json_string_at(input: &str) -> Option<(String, usize)> {
    let mut chars = input.char_indices();
    let (_, first) = chars.next()?;
    if first != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, idx + 1)),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            hex.push(chars.next()?.1);
                        }
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        out.push(char::from_u32(code)?);
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn trim_json_ws(s: &str) -> &str {
    s.trim_start_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'))
}

fn check_json_delimiter(after: &str, key: &str) -> Result<(), String> {
    let trimmed = trim_json_ws(after);
    if let Some(ch) = trimmed.chars().next() {
        if !matches!(ch, ',' | '}' | ']') {
            return Err(format!("invalid trailing delimiter '{ch}' for '{key}'"));
        }
    }
    Ok(())
}

fn json_field_string(obj: &str, key: &str) -> Result<String, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing string field '{key}'"))?;
    let (s, consumed) = parse_json_string_at(val)
        .ok_or_else(|| format!("malformed string value for '{key}'"))?;
    check_json_delimiter(&val[consumed..], key)?;
    Ok(s)
}

fn json_field_bool(obj: &str, key: &str) -> Result<bool, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing bool field '{key}'"))?;
    if let Some(rest) = val.strip_prefix("true") {
        check_json_delimiter(rest, key)?;
        return Ok(true);
    }
    if let Some(rest) = val.strip_prefix("false") {
        check_json_delimiter(rest, key)?;
        return Ok(false);
    }
    Err(format!("invalid bool value for '{key}'"))
}

fn json_field_u64(obj: &str, key: &str, max_val: u64) -> Result<u64, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing u64 field '{key}'"))?;
    let end = val
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(val.len());
    if end == 0 {
        return Err(format!("invalid unsigned integer for '{key}'"));
    }
    check_json_delimiter(&val[end..], key)?;
    let parsed = val[..end]
        .parse::<u64>()
        .map_err(|_| format!("integer overflow for '{key}'"))?;
    if parsed > max_val {
        return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
    }
    Ok(parsed)
}

fn json_field_optional_u64(obj: &str, key: &str, max_val: u64) -> Result<Option<u64>, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing optional u64 field '{key}'"))?;
    if let Some(rest) = val.strip_prefix("null") {
        check_json_delimiter(rest, key)?;
        return Ok(None);
    }
    json_field_u64(obj, key, max_val).map(Some)
}

fn json_field_usize(obj: &str, key: &str, max_val: usize) -> Result<usize, String> {
    let v = json_field_u64(obj, key, max_val as u64)?;
    usize::try_from(v).map_err(|_| format!("usize overflow for '{key}'"))
}

fn json_field_f64(obj: &str, key: &str) -> Result<f64, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing f64 field '{key}'"))?;
    let end = val
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(val.len());
    if end == 0 {
        return Err(format!("invalid float for '{key}'"));
    }
    check_json_delimiter(&val[end..], key)?;
    let parsed = val[..end]
        .parse::<f64>()
        .map_err(|_| format!("malformed float for '{key}'"))?;
    if !parsed.is_finite() {
        return Err(format!("non-finite float for '{key}'"));
    }
    Ok(parsed)
}

fn extract_matched_delimited<'a>(slice: &'a str, open: char, close: char) -> Option<&'a str> {
    if !slice.starts_with(open) {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (idx, ch) in slice.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
        } else if ch == open {
            depth += 1;
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(&slice[..=idx]);
            }
        }
    }
    None
}

fn json_field_object<'a>(obj: &'a str, key: &str) -> Result<&'a str, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing object field '{key}'"))?;
    let whole = extract_matched_delimited(val, '{', '}')
        .ok_or_else(|| format!("malformed object for '{key}'"))?;
    check_json_delimiter(&val[whole.len()..], key)?;
    Ok(whole)
}

fn json_field_array_inner<'a>(obj: &'a str, key: &str) -> Result<&'a str, String> {
    let val = find_top_level_json_value(obj, key)
        .ok_or_else(|| format!("missing array field '{key}'"))?;
    let whole = extract_matched_delimited(val, '[', ']')
        .ok_or_else(|| format!("malformed array for '{key}'"))?;
    check_json_delimiter(&val[whole.len()..], key)?;
    Ok(&whole[1..whole.len() - 1])
}

fn parse_json_object_array<'a>(
    arr_inner: &'a str,
    key: &str,
    max_len: usize,
) -> Result<Vec<&'a str>, String> {
    let mut rest = trim_json_ws(arr_inner);
    if rest.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    loop {
        if !rest.starts_with('{') {
            return Err(format!("expected JSON object '{{' in array '{key}'"));
        }
        let whole = extract_matched_delimited(rest, '{', '}')
            .ok_or_else(|| format!("truncated or malformed object in array '{key}'"))?;
        out.push(whole);
        if out.len() > max_len {
            return Err(format!("array '{key}' exceeds max length {max_len}"));
        }
        rest = trim_json_ws(&rest[whole.len()..]);
        if rest.is_empty() {
            break;
        }
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = trim_json_ws(after_comma);
            if rest.is_empty() {
                return Err(format!("trailing comma in object array '{key}'"));
            }
        } else {
            return Err(format!("missing comma or trailing garbage in object array '{key}'"));
        }
    }
    Ok(out)
}

fn json_field_u64_array(obj: &str, key: &str, max_len: usize) -> Result<Vec<u64>, String> {
    let inner = json_field_array_inner(obj, key)?;
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("invalid u64 element '{t}' in '{key}'"));
        }
        let v = t
            .parse::<u64>()
            .map_err(|_| format!("u64 overflow '{t}' in '{key}'"))?;
        out.push(v);
        if out.len() > max_len {
            return Err(format!("array '{key}' exceeds max length {max_len}"));
        }
    }
    Ok(out)
}

fn json_field_string_array(obj: &str, key: &str, max_len: usize) -> Result<Vec<String>, String> {
    let inner = json_field_array_inner(obj, key)?;
    let mut rest = trim_json_ws(inner);
    if rest.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    loop {
        let (s, consumed) = parse_json_string_at(rest)
            .ok_or_else(|| format!("malformed or non-string token in string array '{key}'"))?;
        out.push(s);
        if out.len() > max_len {
            return Err(format!("string array '{key}' exceeds max length {max_len}"));
        }
        rest = trim_json_ws(&rest[consumed..]);
        if rest.is_empty() {
            break;
        }
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = trim_json_ws(after_comma);
            if rest.is_empty() {
                return Err(format!("trailing comma in string array '{key}'"));
            }
        } else {
            return Err(format!("missing comma or trailing garbage in string array '{key}'"));
        }
    }
    Ok(out)
}

// ============================================================================
// 6. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Dataset, TaskKind};
    use crate::expr_vm::{
        EngineSelectionExpr, EvolvedActivationExpr, EvolvedUpdateRule, SELECTION_INPUT_NAMES,
        UPDATE_RULE_INPUT_NAMES,
    };
    use crate::model::{Activation, HyperParams, ModelFamily, NeuralModel};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "swarm_sort_v4_prim_{tag}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn dce_bit_exact_parity_and_selection_policy_sanitization() {
        // Construct an EngineSelectionExpr with multiple dead branches and verify bit-exact parity.
        let bloated = ExprProgram::new(
            6,
            vec![
                ExprOp::Input(0),      // 0: win_rate (live)
                ExprOp::Input(4),      // 1: cost_ratio (DEAD)
                ExprOp::Sin(1),        // 2: DEAD
                ExprOp::Const(9.5),    // 3: DEAD
                ExprOp::Mul(2, 3),     // 4: DEAD
                ExprOp::Input(1),      // 5: mean_gain (live)
                ExprOp::Tanh(5),       // 6: tanh(mean_gain) (live)
                ExprOp::Add(0, 6),     // 7: win_rate + tanh(mean_gain) (live)
                ExprOp::Input(3),      // 8: log_total (live)
                ExprOp::Input(2),      // 9: trials_norm (live)
                ExprOp::Const(0.05),   // 10: 0.05 (live)
                ExprOp::Add(9, 10),    // 11: trials_norm + 0.05 (live)
                ExprOp::SafeDiv(8, 11), // 12: log_total / (trials_norm + 0.05) (live)
                ExprOp::SqrtAbs(12),   // 13: sqrt(...) (live)
                ExprOp::Pow2(4),       // 14: DEAD chain
                ExprOp::Add(7, 13),    // 15: output (live)
            ],
        )
        .expect("valid bloated selection program");

        assert_eq!(bloated.ops.len(), 16);
        assert_eq!(active_op_count(&bloated), 11);
        assert!(uses_input(&bloated, 0));
        assert!(uses_input(&bloated, 1));
        assert!(uses_input(&bloated, 2));
        assert!(uses_input(&bloated, 3));
        assert!(!uses_input(&bloated, 4)); // dead input must report false!
        assert!(!uses_input(&bloated, 5));

        let clean = eliminate_dead_code(&bloated);
        assert!(clean.validate().is_ok());
        assert_eq!(clean.ops.len(), 11);
        assert_eq!(active_op_count(&clean), 11);

        // Bit-for-bit parity across diverse finite and edge vectors.
        let mut rng = Rng::new(404);
        for _ in 0..64 {
            let v: Vec<f64> = (0..6).map(|_| rng.uniform(-5.0, 5.0)).collect();
            assert_eq!(
                bloated.eval(&v).to_bits(),
                clean.eval(&v).to_bits(),
                "DCE must preserve bit-exact output"
            );
        }
        let edge = [0.0, -0.0, 1e-9, 1e6, -1e6, 0.5];
        assert_eq!(bloated.eval(&edge).to_bits(), clean.eval(&edge).to_bits());

        // Degenerate policy using ONLY `mean_gain` (input 1) + dead code must be sanitized!
        let degenerate = ExprProgram::new(
            6,
            vec![
                ExprOp::Input(4),    // dead
                ExprOp::Tanh(0),     // dead
                ExprOp::Input(1),    // only mean_gain
                ExprOp::Const(1.2),  // scale
                ExprOp::Mul(2, 3),   // output = 1.2 * mean_gain
            ],
        )
        .unwrap();
        let deg_div = diversity_score(&degenerate);
        let sanitized = sanitize_selection_policy(&degenerate);
        assert!(sanitized.validate().is_ok());
        assert!(uses_input(&sanitized, 1)); // still uses mean_gain
        assert!(uses_input(&sanitized, 2) && uses_input(&sanitized, 3)); // now includes exploration!
        assert!(uses_input(&sanitized, 0)); // win_rate
        let san_div = diversity_score(&sanitized);
        assert!(
            san_div > deg_div + 0.30,
            "sanitized policy diversity ({san_div:.3}) must exceed degenerate ({deg_div:.3})"
        );

        // Already-healthy UCB1 policy passes through DCE cleanly with high diversity.
        let healthy = EngineSelectionExpr::seed_ucb1_like().program;
        let healthy_san = sanitize_selection_policy(&healthy);
        assert_eq!(healthy_san.ops.len(), eliminate_dead_code(&healthy).ops.len());
        assert!(diversity_score(&healthy_san) > 0.75);
    }

    #[test]
    fn hierarchical_macro_primitive_extraction_composition_and_json_roundtrip() {
        let mut rng = Rng::new(4001);
        let mut lib = MacroPrimitiveLibrary::new();

        let p_adam = EvolvedUpdateRule::seed_adam_like().program;
        let p_sign = EvolvedUpdateRule::seed_sign_momentum_like().program;
        let p_trust = EvolvedUpdateRule::seed_trust_ratio_like().program;
        let p_mish = EvolvedActivationExpr::seed_mish_like().program;
        let p_ucb = EngineSelectionExpr::seed_ucb1_like().program;

        let mined = lib.extract_and_register_from_programs(
            &[
                ("adam", &p_adam, 0.85),
                ("sign_mom", &p_sign, 0.80),
                ("trust_ratio", &p_trust, 0.92),
                ("mish", &p_mish, 0.88),
                ("ucb1", &p_ucb, 0.90),
            ],
            1,
        );
        assert!(
            mined.len() >= 3,
            "expected at least 3 distinct depth-1 macros mined, got {}",
            mined.len()
        );
        for m in &mined {
            assert_eq!(m.depth, 1);
            assert!((1..=3).contains(&m.arity));
            assert_eq!(m.body.num_inputs, m.arity);
            assert!((2..=6).contains(&m.body.ops.len()));
            assert!(m.body.validate().is_ok());
        }

        // Re-extracting the exact same programs must deduplicate by canonical formula (0 new).
        let dup_mined = lib.extract_and_register_from_programs(
            &[("adam_again", &p_adam, 0.85), ("mish_again", &p_mish, 0.88)],
            2,
        );
        assert!(
            dup_mined.is_empty(),
            "duplicate sub-DAGs must deduplicate by canonical formula"
        );

        // Explicitly compose depth-1 macros into a depth >= 2 higher-order macro!
        let composed_d2 = lib
            .compose_higher_order_macro(3, &mut rng)
            .expect("should compose depth-2 macro from depth-1 library");
        assert!(composed_d2.depth >= 2 && composed_d2.depth <= MAX_MACRO_DEPTH);
        assert!(!composed_d2.parent_macro_ids.is_empty());
        assert!(composed_d2.body.ops.len() <= MAX_MACRO_COMPOSED_OPS);
        assert!(composed_d2.body.validate().is_ok());
        assert_eq!(lib.total_composed, 1);
        assert!(lib.max_depth() >= 2);

        // Synthesize a composed ExprProgram compatible with ExprProgram::eval/validate & codegen!
        let (synth_prog, used_ids) = lib
            .synthesize_composed_program(8, 20, 4, &mut rng)
            .expect("should synthesize composed program from macros");
        assert!(synth_prog.validate().is_ok());
        assert_eq!(synth_prog.num_inputs, 8);
        assert!(synth_prog.ops.len() <= 20);
        assert!(!used_ids.is_empty());
        let val = synth_prog.eval(&[0.1, -0.2, 0.05, 0.3, 0.02, 0.4, 1.1, 2.0]);
        assert!(val.is_finite());

        // Verify emitted Rust code passes the Tier-0 security gate.
        let code = format!(
            "#![forbid(unsafe_code)]\n{}",
            synth_prog.emit_rust_fn("macro_synth_opt", &UPDATE_RULE_INPUT_NAMES)
        );
        assert!(verify_generated_rust_security(&code).passed);

        // Record outcome and check stats + strict JSON roundtrip.
        lib.record_outcome(&used_ids, 0.045, true);
        let first_id = used_ids[0];
        let tracked = lib.macros.iter().find(|m| m.id == first_id).unwrap();
        assert_eq!(tracked.usage_count, 1);
        assert_eq!(tracked.win_count, 1);
        assert!((tracked.mean_gain - 0.045).abs() < 1e-12);

        let json = lib.to_json();
        let reloaded =
            MacroPrimitiveLibrary::from_json(&json).expect("MacroPrimitiveLibrary JSON roundtrip");
        assert_eq!(reloaded.macros.len(), lib.macros.len());
        assert_eq!(reloaded.total_discovered, lib.total_discovered);
        assert_eq!(reloaded.total_composed, lib.total_composed);
        assert_eq!(reloaded.next_id, lib.next_id);
        for (a, b) in lib.macros.iter().zip(reloaded.macros.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.depth, b.depth);
            assert_eq!(a.arity, b.arity);
            assert_eq!(a.formula, b.formula);
            assert_eq!(a.parent_macro_ids, b.parent_macro_ids);
        }

        // Strict delimiter & finiteness checks reject malformed JSON.
        assert!(MacroPrimitiveLibrary::from_json(
            r#"{"next_id":1e5,"total_discovered":0,"total_composed":0,"max_active":24,"macros":[]}"#
        )
        .is_err());
        assert!(MacroPrimitiveLibrary::from_json(
            r#"{"next_id":1,"total_discovered":0,"total_composed":0,"max_active":24,"macros":[123]}"#
        )
        .is_err());
    }

    #[test]
    fn evolved_loss_expr_sign_guard_grad_parity_and_training_convergence() {
        let ds = Dataset::generate(TaskKind::Waveforms, 42);
        let mut rng = Rng::new(42);

        // 1. Verify sign-consistency guard even on adversarial reversed-sign & extreme losses.
        let adversarial_loss = EvolvedLossExpr {
            id: 99,
            name: "adversarial_reversed".to_string(),
            generation: 1,
            program: ExprProgram::new(3, vec![ExprOp::Const(10.0)]).unwrap(),
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        };
        for &p in &[0.05, 0.3, 0.7, 0.95] {
            let g_true = adversarial_loss.eval_logit_grad(p, 1.0, p);
            assert!(g_true.is_finite() && g_true <= 0.0 && g_true >= -6.0);
            let g_wrong = adversarial_loss.eval_logit_grad(p, 0.0, 0.5);
            assert!(g_wrong.is_finite() && g_wrong >= 0.0 && g_wrong <= 6.0);
        }

        // 2. Verify exact gradient parity of `seed_cross_entropy` vs NeuralModel across MLP, MoE, Conv1D!
        let ce_loss = EvolvedLossExpr::seed_cross_entropy();
        for family in [ModelFamily::Mlp, ModelFamily::Moe, ModelFamily::Conv1d] {
            let model = NeuralModel::new_seed_for_family(
                0,
                family,
                ds.input_dim,
                10,
                ds.num_classes,
                ds.class_names.clone(),
                ds.norm_mean.clone(),
                ds.norm_std.clone(),
                Activation::Silu,
                HyperParams::default(),
                &mut rng,
            );
            let mini = &ds.train[..8];
            let (l1, g1, _) = model.compute_flat_loss_and_grads_smoothed(mini, None, 0.0);
            let (l2, g2, _) = compute_model_flat_grads_with_evolved_loss(&model, mini, &ce_loss);
            assert!((l1 - l2).abs() < 1e-10, "loss mismatch for {family:?}");
            assert_eq!(g1.len(), g2.len());
            for (i, (&a, &b)) in g1.iter().zip(g2.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-10,
                    "grad mismatch for {family:?} param {i}: {a} vs {b}"
                );
            }
        }

        // 3. Train with focal-like EvolvedLossExpr + EvolvedUpdateRule and verify strong convergence!
        let mut model = NeuralModel::new_seed_for_family(
            1,
            ModelFamily::Conv1d,
            ds.input_dim,
            12,
            ds.num_classes,
            ds.class_names.clone(),
            ds.norm_mean.clone(),
            ds.norm_std.clone(),
            Activation::Silu,
            HyperParams::default(),
            &mut rng,
        );
        let init_loss = model.evaluate(&ds.train).loss;
        let focal = EvolvedLossExpr::seed_focal_like();
        let rule = EvolvedUpdateRule::seed_adam_like();
        let (final_loss, steps_done) =
            train_model_with_evolved_loss(&mut model, &focal, Some(&rule), &ds, 60, 0.035, 7);
        let test_acc = model.evaluate(&ds.test).accuracy;
        assert_eq!(steps_done, 60);
        assert!(
            final_loss.is_finite() && final_loss < init_loss * 0.45 && test_acc >= 0.80,
            "focal evolved loss training failed to converge: init={init_loss:.4} final={final_loss:.4} test_acc={test_acc:.3}"
        );

        // 4. Mutated loss with macro library round-trips JSON cleanly.
        let mut lib = MacroPrimitiveLibrary::new();
        lib.extract_and_register_from_programs(&[("focal", &focal.program, 0.9)], 1);
        let child = focal.mutate(7, 2, Some(&lib), &mut rng);
        assert!(child.program.validate().is_ok());
        let rt = EvolvedLossExpr::from_json(&child.to_json()).expect("EvolvedLossExpr JSON roundtrip");
        assert_eq!(rt.id, child.id);
        assert_eq!(rt.formula(), child.formula());
    }

    #[test]
    fn evolved_layer_block_and_gated_net_backprop_check_and_convergence() {
        let ds = Dataset::generate(TaskKind::Spirals, 99);
        let mut rng = Rng::new(99);

        let block = EvolvedLayerBlock::seed_highway_swish();
        // Gate always in [0, 1] across extreme inputs.
        for &x in &[-100.0, -1.5, 0.0, 2.3, 100.0] {
            for &h in &[-50.0, -0.7, 0.0, 1.8, 50.0] {
                let g = block.eval_gate(x, h);
                assert!(g.is_finite() && (0.0..=1.0).contains(&g));
            }
        }

        let mut net = EvolvedGatedNet::new(ds.input_dim, 16, 2, ds.num_classes, block.clone(), &mut rng);
        let expected_params =
            16 * ds.input_dim + 16 + 2 * (16 * 16 + 16) + ds.num_classes * 16 + ds.num_classes;
        assert_eq!(net.param_count(), expected_params);

        // Finite-difference gradient check across stem, block_w, block_b, and output head!
        let mini = &ds.train[..6];
        let (_, ana_grads, _) = net.compute_loss_and_grads(mini, None);
        let base_theta = net.flatten_params();
        let eps = 1e-5;
        let check_indices = [
            0usize,
            net.w_in.len(), // b_in[0]
            net.w_in.len() + net.b_in.len() + 5, // block_w[0]
            net.w_in.len() + net.b_in.len() + net.block_w[0].len() + 2, // block_b[0]
            base_theta.len() - 1, // b_out last
        ];
        for idx in check_indices {
            let mut tp = base_theta.clone();
            tp[idx] += eps;
            net.load_flat_params(&tp).unwrap();
            let lp = net.evaluate(mini).1;
            let mut tm = base_theta.clone();
            tm[idx] -= eps;
            net.load_flat_params(&tm).unwrap();
            let lm = net.evaluate(mini).1;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (fd - ana_grads[idx]).abs() < 1e-4,
                "EvolvedGatedNet grad mismatch at {idx}: ana={} fd={}",
                ana_grads[idx],
                fd
            );
        }
        net.load_flat_params(&base_theta).unwrap();

        let report = net.train_and_eval(&ds, 140, 0.038, Some(&EvolvedLossExpr::seed_focal_like()), None);
        assert_eq!(report.param_count, expected_params);
        assert_eq!(report.steps_executed, 140);
        assert_eq!(net.steps_trained(), 140);
        assert!(
            report.final_train_loss.is_finite() && report.final_test_acc >= 0.78,
            "EvolvedGatedNet should learn interlocking spirals cleanly: {report:?}"
        );

        // JSON roundtrip on EvolvedLayerBlock.
        let rt_blk =
            EvolvedLayerBlock::from_json(&block.to_json()).expect("EvolvedLayerBlock JSON roundtrip");
        assert_eq!(rt_blk.formula(), block.formula());
    }

    #[test]
    fn compiled_kernel_runner_live_native_batch_execution_bit_exact_parity() {
        let work_dir = unique_test_dir("kernel_runner");
        let prog = EvolvedUpdateRule::seed_trust_ratio_like().program;

        let runner = CompiledKernelRunner::compile_kernel(
            &prog,
            "update_rule",
            "trust_ratio_live",
            &work_dir,
        )
        .expect("CompiledKernelRunner must audit & compile cleanly under -O -D warnings");

        assert!(runner.binary_path.exists());
        assert!(runner.source_path.exists());

        // Execute live native binary on 256 batched 8-D input tuples inside env_clear() sandbox.
        let mut rng = Rng::new(2026);
        let mut batch: Vec<Vec<f64>> = Vec::with_capacity(256);
        for i in 0..256 {
            let row: Vec<f64> = (0..8)
                .map(|j| match i {
                    0 => 0.0,
                    1 => 1.0,
                    2 => -1.0,
                    3 => if j % 2 == 0 { 1e-5 } else { -1e-5 },
                    _ => rng.uniform(-3.0, 3.0),
                })
                .collect();
            batch.push(row);
        }

        let (max_diff, native_ms, vm_ms) = runner
            .verify_live_batch_parity(&prog, &batch)
            .expect("live native batch parity must succeed");

        assert_eq!(
            max_diff, 0.0,
            "expected 0.0 bit-exact parity between native compiled kernel and ExprProgram::eval, got {max_diff:.3e}"
        );
        assert!(native_ms.is_finite() && native_ms >= 0.0);
        assert!(vm_ms.is_finite() && vm_ms >= 0.0);

        // Full 4096-row max batch (> 256 KiB stdin > OS pipe buffer, 32 KiB stdout <= 64 KiB cap)
        // proves zero pipe deadlock and exact bit-parity at maximum capacity.
        let full_batch: Vec<Vec<f64>> = (0..MAX_KERNEL_BATCH_ROWS)
            .map(|i| batch[i % batch.len()].clone())
            .collect();
        let (max_diff_4k, _, _) = runner
            .verify_live_batch_parity(&prog, &full_batch)
            .expect("4096-row max batch native parity must succeed without deadlock");
        assert_eq!(max_diff_4k, 0.0);

        // Strict row cap (> 4096) must be rejected cleanly.
        let oversized = vec![vec![0.0; 8]; MAX_KERNEL_BATCH_ROWS + 1];
        assert!(runner.eval_batch_native(&oversized).is_err());

        let _ = fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn engine_patch_vcs_promotion_automatic_rollbacks_and_chain_integrity() {
        let vcs_dir = unique_test_dir("patch_vcs");
        let mut vcs = EnginePatchVcs::init_or_load(&vcs_dir).expect("init VCS");
        let genesis_sha = vcs.head_sha256.clone();
        assert_eq!(vcs.commits.len(), 1);
        assert!(vcs.verify_vcs_chain_integrity().is_ok());

        // (a) Verified promotion (including MacroPrimitive helpers!) updating head_sha256 & unified diff.
        let prog_v1 = EvolvedActivationExpr::seed_sin_gated().program;
        let mut macro_lib = MacroPrimitiveLibrary::new();
        macro_lib.extract_and_register_from_programs(&[("sin_gated", &prog_v1, 0.86)], 1);
        let c1 = vcs
            .propose_program_patch(
                1,
                "activation",
                "sin_gated_v1",
                "evolved_act",
                &prog_v1,
                &["x"],
                Some(&macro_lib),
                0.80,
                0.86,
                0.005,
            )
            .expect("propose v1");
        assert_eq!(c1.status, "PROMOTED", "c1 failed: {}", c1.reason);
        assert!(c1.security_gate_ok && c1.compile_gate_ok && c1.parity_gate_ok && c1.regression_gate_ok);
        assert_eq!(c1.parent_sha256, genesis_sha);
        assert_ne!(c1.commit_sha256, genesis_sha);
        assert_eq!(vcs.head_sha256, c1.commit_sha256);
        assert!(c1.unified_diff.contains("@@") && c1.unified_diff.contains("+pub fn evolved_act"));
        let active_v1_bytes = fs::read(vcs.active_kernel_path()).unwrap();
        assert_eq!(bytes_to_hex(&sha256(&active_v1_bytes)), c1.commit_sha256);

        // (b) Automatic rollback on regression gate failure: active file MUST stay bit-for-bit at v1!
        let prog_v2 = EngineSelectionExpr::seed_ucb1_like().program;
        let c2 = vcs
            .propose_program_patch(
                2,
                "selection_policy",
                "regressing_ucb",
                "evolved_sel",
                &prog_v2,
                &SELECTION_INPUT_NAMES,
                None,
                0.86,
                0.70, // severe regression!
                0.005,
            )
            .expect("propose regressing v2");
        assert_eq!(c2.status, "ROLLED_BACK");
        assert!(c2.security_gate_ok && c2.compile_gate_ok && c2.parity_gate_ok);
        assert!(!c2.regression_gate_ok);
        assert_eq!(c2.parent_sha256, c1.commit_sha256);
        assert_eq!(vcs.head_sha256, c1.commit_sha256);
        assert_eq!(
            fs::read(vcs.active_kernel_path()).unwrap(),
            active_v1_bytes,
            "active_engine_kernels.rs bytes must revert bit-for-bit to parent_sha256"
        );

        // (c) Automatic rollback on adversarial `unsafe` security violation (never compiles!).
        let evil_src = "#![forbid(unsafe_code)]\npub fn evil(x: f64) -> f64 { unsafe { x } }\n";
        let c3 = vcs
            .propose_verify_and_commit(
                3,
                "activation",
                "adversarial_unsafe",
                evil_src,
                None,
                0.86,
                0.99,
                0.0,
            )
            .expect("propose adversarial unsafe");
        assert_eq!(c3.status, "ROLLED_BACK");
        assert!(!c3.security_gate_ok);
        assert!(!c3.compile_gate_ok);
        assert_eq!(vcs.head_sha256, c1.commit_sha256);
        assert_eq!(fs::read(vcs.active_kernel_path()).unwrap(), active_v1_bytes);

        // (d) Automatic rollback on parity divergence (wrong math vs reference_program!).
        let wrong_math_src =
            "#![forbid(unsafe_code)]\npub fn evolved_act(x: f64) -> f64 { x + 42.0_f64 }\n";
        let c4 = vcs
            .propose_verify_and_commit(
                4,
                "activation",
                "parity_mismatch",
                wrong_math_src,
                Some((&prog_v1, "evolved_act")),
                0.86,
                0.92,
                0.0,
            )
            .expect("propose parity mismatch");
        assert_eq!(c4.status, "ROLLED_BACK");
        assert!(c4.security_gate_ok && c4.compile_gate_ok);
        assert!(!c4.parity_gate_ok);
        assert_eq!(vcs.head_sha256, c1.commit_sha256);
        assert_eq!(fs::read(vcs.active_kernel_path()).unwrap(), active_v1_bytes);

        // (e) Automatic rollback on `-D warnings` compile failure AND on NaN score.
        let warn_src = "#![forbid(unsafe_code)]\npub fn warn_fn(x: f64) -> f64 { let unused = 1.0_f64; x }\n";
        let c5 = vcs
            .propose_verify_and_commit(5, "activation", "warn_fail", warn_src, None, 0.86, f64::NAN, 0.0)
            .expect("propose warning+NaN");
        assert_eq!(c5.status, "ROLLED_BACK");
        assert!(c5.security_gate_ok && !c5.compile_gate_ok && !c5.regression_gate_ok);
        assert_eq!(fs::read(vcs.active_kernel_path()).unwrap(), active_v1_bytes);

        // (f) Full chain integrity + disk reload + explicit rollback_to_parent() back to genesis!
        assert!(vcs.verify_vcs_chain_integrity().is_ok());
        let mut reloaded =
            EnginePatchVcs::init_or_load(&vcs_dir).expect("reload VCS from disk & verify chain");
        assert_eq!(reloaded.commits.len(), 6);
        assert_eq!(reloaded.head_sha256, c1.commit_sha256);

        let restored_sha = reloaded
            .rollback_to_parent()
            .expect("explicit rollback to genesis");
        assert_eq!(restored_sha, genesis_sha);
        assert_eq!(reloaded.head_sha256, genesis_sha);
        assert!(reloaded.verify_vcs_chain_integrity().is_ok());

        let reloaded2 =
            EnginePatchVcs::init_or_load(&vcs_dir).expect("reload after explicit rollback");
        assert_eq!(reloaded2.head_sha256, genesis_sha);
        assert_eq!(reloaded2.commits.len(), 7);

        // (g) Tampering with active_engine_kernels.rs on disk MUST fail chain integrity verification!
        fs::write(reloaded2.active_kernel_path(), b"// tampered bytes\n").unwrap();
        assert!(reloaded2.verify_vcs_chain_integrity().is_err());

        let _ = fs::remove_dir_all(&vcs_dir);
    }

    #[test]
    fn a1_blocker2_parity_spoofing_and_none_reference_rejected() {
        let vcs_dir = unique_test_dir("a1_b2_parity");
        let mut vcs = EnginePatchVcs::init_or_load(&vcs_dir).expect("init VCS");
        let genesis_sha = vcs.head_sha256.clone();

        // 1. Candidate trying to spoof `PARITY_OK max_diff=0.0e0` via `println!` MUST be blocked
        //    at Gate 1 (security gate) and rolled back!
        let prog = EvolvedActivationExpr::seed_swish_like().program;
        let spoof_src = concat!(
            "#![forbid(unsafe_code)]\n",
            "pub fn spoof_fn(x: f64) -> f64 {\n",
            "    println!(\"PARITY_OK max_diff=0.0e0\");\n",
            "    x + 999.0_f64\n",
            "}\n",
        );
        let c_spoof = vcs
            .propose_verify_and_commit(
                1,
                "activation",
                "parity_spoof_println",
                spoof_src,
                Some((&prog, "spoof_fn")),
                0.80,
                0.95,
                0.0,
            )
            .expect("propose spoof");
        assert_eq!(c_spoof.status, "ROLLED_BACK");
        assert!(!c_spoof.security_gate_ok);
        assert!(!c_spoof.parity_gate_ok);
        assert_eq!(vcs.head_sha256, genesis_sha);

        // 2. Direct parser test: nonced parity parser rejects extra lines, missing nonce, and wrong nonce.
        let nonce = generate_parity_nonce_hex(42, 7);
        assert_eq!(nonce.len(), 32);
        assert!(parse_nonced_parity_stdout(&format!("PARITY_OK_{nonce} max_diff=0.0e0\n"), &nonce).is_ok());
        assert!(parse_nonced_parity_stdout("PARITY_OK max_diff=0.0e0\n", &nonce).is_err());
        assert!(parse_nonced_parity_stdout(
            &format!("PARITY_OK max_diff=0.0e0\nPARITY_OK_{nonce} max_diff=0.0e0\n"),
            &nonce
        )
        .is_err());
        assert!(parse_nonced_parity_stdout(
            &format!("PARITY_OK_{nonce} max_diff=0.0e0\nextra_line\n"),
            &nonce
        )
        .is_err());

        // 3. Passing `reference_program = None` MUST NEVER set `parity_gate_ok = true` or PROMOTE!
        let clean_no_ref = "#![forbid(unsafe_code)]\npub fn pure_fn(x: f64) -> f64 { x * 0.5_f64 }\n";
        let c_none = vcs
            .propose_verify_and_commit(
                2,
                "activation",
                "no_reference_program",
                clean_no_ref,
                None,
                0.80,
                0.99,
                0.0,
            )
            .expect("propose without reference_program");
        assert_eq!(c_none.status, "ROLLED_BACK");
        assert!(c_none.security_gate_ok && c_none.compile_gate_ok);
        assert!(!c_none.parity_gate_ok);
        assert!(
            c_none
                .reason
                .contains("missing reference program for independent parity verification"),
            "unexpected reason: {}",
            c_none.reason
        );
        assert_eq!(vcs.head_sha256, genesis_sha);
        assert!(vcs.verify_vcs_chain_integrity().is_ok());

        let _ = fs::remove_dir_all(&vcs_dir);
    }

    #[test]
    fn a1_blocker3_tampered_chain_512_compaction_and_noop_self_rollback_defeated() {
        let vcs_dir = unique_test_dir("a1_b3_chain");
        let mut vcs = EnginePatchVcs::init_or_load(&vcs_dir).expect("init VCS");
        let genesis_sha = vcs.head_sha256.clone();

        // 1. Promote v1.
        let prog_v1 = EvolvedActivationExpr::seed_swish_like().program;
        let c1 = vcs
            .propose_program_patch(
                1,
                "activation",
                "swish_v1",
                "act_v1",
                &prog_v1,
                &["x"],
                None,
                0.80,
                0.88,
                0.0,
            )
            .expect("promote v1");
        assert_eq!(c1.status, "PROMOTED");
        let v1_sha = c1.commit_sha256.clone();
        let v1_src = vcs.active_source().unwrap();

        // 2. Submitting the EXACT same source bytes MUST NOT create a duplicate PROMOTED commit
        //    with `parent == head` and MUST NOT cause an infinite self-rollback loop!
        let c_noop = vcs
            .propose_verify_and_commit(
                2,
                "activation",
                "duplicate_v1",
                &v1_src,
                Some((&prog_v1, "act_v1")),
                0.88,
                0.95,
                0.0,
            )
            .expect("noop duplicate");
        assert_eq!(c_noop.status, "NOOP_UNCHANGED");
        assert_eq!(vcs.head_sha256, v1_sha);
        assert!(vcs.verify_vcs_chain_integrity().is_ok());

        // Rollback from v1 MUST step cleanly back to genesis (not self-loop to v1!).
        let rb = vcs.rollback_to_parent().expect("rollback to genesis");
        assert_eq!(rb, genesis_sha);
        assert_eq!(vcs.head_sha256, genesis_sha);
        // Rolling back past genesis must error (no loop).
        assert!(vcs.rollback_to_parent().is_err());

        // 3. Tampering with metadata (e.g., score, gate flag, or status) MUST fail `commit_chain_sha256`!
        let mut tampered_score = vcs.clone();
        tampered_score.commits[1].candidate_score = 0.9999;
        assert!(
            tampered_score.verify_vcs_chain_integrity().is_err(),
            "tampered candidate_score must break commit_chain_sha256"
        );

        let mut tampered_gate = vcs.clone();
        tampered_gate.commits[1].parity_gate_ok = false;
        assert!(
            tampered_gate.verify_vcs_chain_integrity().is_err(),
            "tampered gate flag must break commit_chain_sha256"
        );

        // Tampering with explicit_rollback target to a non-promoted hash (even recomputing chain hash!) MUST fail!
        let mut forged_rb = vcs.clone();
        let fake_sha = bytes_to_hex(&sha256(b"never promoted"));
        let last_idx = forged_rb.commits.len() - 1;
        forged_rb.commits[last_idx].commit_sha256 = fake_sha.clone();
        forged_rb.commits[last_idx].commit_chain_sha256 =
            forged_rb.commits[last_idx].compute_chain_sha256();
        forged_rb.head_sha256 = fake_sha;
        assert!(
            forged_rb.verify_vcs_chain_integrity().is_err(),
            "explicit_rollback targeting non-promoted hash must be rejected"
        );

        // 4. Push > 512 commits (520 fast security-rejected commits) and verify automatic compaction
        //    keeps disk history <= MAX_VCS_HISTORY_COMMITS and reloads & verifies cleanly!
        for k in 0..520usize {
            let bad = format!("#![forbid(unsafe_code)]\npub fn bad_{k}(x: f64) -> f64 {{ unsafe {{ x }} }}\n");
            let rec = vcs
                .propose_verify_and_commit(10 + k, "test", "compaction_probe", &bad, None, 0.8, 0.9, 0.0)
                .expect("record rejected commit");
            assert_eq!(rec.status, "ROLLED_BACK");
        }
        assert!(
            vcs.commits.len() <= MAX_VCS_HISTORY_COMMITS,
            "commits len {} must never exceed {MAX_VCS_HISTORY_COMMITS}",
            vcs.commits.len()
        );
        assert!(vcs.archived_count > 0, "expected compaction to archive oldest commits");
        assert!(vcs.verify_vcs_chain_integrity().is_ok());

        let reloaded = EnginePatchVcs::init_or_load(&vcs_dir)
            .expect("compacted >512-commit VCS MUST reload and verify cleanly without self-bricking");
        assert_eq!(reloaded.archived_count, vcs.archived_count);
        assert_eq!(reloaded.archived_tip_chain_sha256, vcs.archived_tip_chain_sha256);
        assert!(reloaded.commits.len() <= MAX_VCS_HISTORY_COMMITS);
        assert!(reloaded.verify_vcs_chain_integrity().is_ok());

        let _ = fs::remove_dir_all(&vcs_dir);
    }

    #[test]
    fn a1_major4_major6_binary_sha_guard_and_nonblocking_timeout() {
        // 1. CompiledKernelRunner verifies binary_sha256 before every eval_batch_native!
        let work_dir = unique_test_dir("a1_m4_binsha");
        let prog = EvolvedActivationExpr::seed_swish_like().program;
        let runner = CompiledKernelRunner::compile_kernel(&prog, "activation", "swish_sha", &work_dir)
            .expect("compile kernel");
        assert_eq!(runner.binary_sha256.len(), 64);
        assert!(runner.eval_batch_native(&[vec![0.5]]).is_ok());

        // Tamper with compiled binary on disk -> eval_batch_native MUST refuse to execute it!
        fs::write(&runner.binary_path, b"#!/bin/sh\necho PWNED\n").unwrap();
        let tamper_err = runner.eval_batch_native(&[vec![0.5]]).unwrap_err();
        assert!(
            tamper_err.contains("SHA-256 mismatch"),
            "expected binary SHA-256 mismatch error, got: {tamper_err}"
        );
        let _ = fs::remove_dir_all(&work_dir);

        // 2. A1-MAJOR-6: Subprocess spawning a grandchild holding stdout open MUST NOT deadlock
        //    on timeout — must return promptly!
        let t0 = Instant::now();
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "(sleep 3 &) ; sleep 3"]);
        let (code, _out, _err, timed_out) = run_command_with_io_timeout_and_cap(
            &mut cmd,
            None,
            Duration::from_millis(100),
            4096,
        )
        .expect("spawn grandchild timeout test");
        let elapsed = t0.elapsed();
        assert!(timed_out && code.is_none());
        assert!(
            elapsed < Duration::from_secs(2),
            "timeout must return promptly without blocking on grandchild pipe (took {:?})",
            elapsed
        );
    }

    #[test]
    fn a1_major7_strict_json_delimiters_and_macro_library_validation() {
        // Trailing whitespace followed by garbage MUST be rejected!
        assert!(json_field_u64(r#"{"id": 1 GARBAGE}"#, "id", 1000).is_err());
        assert!(json_field_bool(r#"{"ok": true GARBAGE}"#, "ok").is_err());
        assert!(json_field_string(r#"{"s": "hi" GARBAGE}"#, "s").is_err());
        assert!(json_field_f64(r#"{"x": 1.5 GARBAGE}"#, "x").is_err());
        assert!(json_field_object(r#"{"o": {} GARBAGE}"#, "o").is_err());
        assert!(json_field_array_inner(r#"{"a": [] GARBAGE}"#, "a").is_err());
        assert!(json_field_optional_u64(r#"{"n": null GARBAGE}"#, "n", 100).is_err());

        // Malformed / non-string tokens in string arrays MUST be rejected!
        assert!(json_field_string_array(r#"{"a": ["ok", 123]}"#, "a", 16).is_err());
        assert!(json_field_string_array(r#"{"a": ["ok" "missing_comma"]}"#, "a", 16).is_err());
        assert!(json_field_string_array(r#"{"a": ["ok",]}"#, "a", 16).is_err());

        // Truncated object or trailing garbage in object arrays MUST be rejected!
        assert!(parse_json_object_array(r#"{"id":1}, {"id":2"#, "arr", 16).is_err());
        assert!(parse_json_object_array(r#"{"id":1}, 42"#, "arr", 16).is_err());

        // MacroPrimitiveLibrary::from_json enforces macros.len() <= max_active, unique IDs, and canonical formula!
        let mut lib = MacroPrimitiveLibrary::with_max_active(8);
        let p = EvolvedUpdateRule::seed_trust_ratio_like().program;
        lib.extract_and_register_from_programs(&[("trust", &p, 0.9)], 1);
        assert!(!lib.macros.is_empty());

        // Tamper formula -> rejected!
        let mut bad_formula = lib.clone();
        bad_formula.macros[0].formula = "forged_formula(p0)".to_string();
        assert!(MacroPrimitiveLibrary::from_json(&bad_formula.to_json()).is_err());

        // Duplicate id -> rejected!
        let mut dup_id = lib.clone();
        let dup_mac = dup_id.macros[0].clone();
        dup_id.macros.push(dup_mac);
        assert!(MacroPrimitiveLibrary::from_json(&dup_id.to_json()).is_err());

        // Exceeds max_active -> rejected!
        let mut over_cap = MacroPrimitiveLibrary::with_max_active(4);
        over_cap.extract_and_register_from_programs(
            &[
                ("adam", &EvolvedUpdateRule::seed_adam_like().program, 0.9),
                ("trust", &EvolvedUpdateRule::seed_trust_ratio_like().program, 0.9),
                ("ucb", &EngineSelectionExpr::seed_ucb1_like().program, 0.9),
            ],
            1,
        );
        let mut raw_over = over_cap.to_json();
        raw_over = raw_over.replace("\"max_active\": 4", "\"max_active\": 1");
        assert!(MacroPrimitiveLibrary::from_json(&raw_over).is_err());
    }

    #[test]
    fn a1_major8_major9_minor_depth1_floor_oob_guards_and_ident_diff() {
        // 1. A1-MAJOR-8: Full library of depth-2+ positive-utility macros MUST NOT permanently
        //    lock out depth-1 mining; depth-1 floor `(cap / 3).max(4)` is enforced!
        let mut lib = MacroPrimitiveLibrary::with_max_active(12);
        let base_body = ExprProgram::new(2, vec![ExprOp::Input(0), ExprOp::Input(1), ExprOp::Add(0, 1)]).unwrap();
        let base_formula = base_body.to_formula(&MACRO_PARAM_NAMES[..2]);
        for i in 1..=12u64 {
            lib.macros.push(MacroPrimitive {
                id: i,
                name: format!("d2_{i}"),
                arity: 2,
                depth: 2,
                body: base_body.clone(),
                parent_macro_ids: vec![],
                source_programs: vec!["synthetic".to_string()],
                usage_count: 5,
                win_count: 3,
                mean_gain: 0.05,
                formula: format!("{base_formula}_{i}"),
                discovered_gen: 1,
            });
        }
        lib.next_id = 13;
        let p_adam = EvolvedUpdateRule::seed_adam_like().program;
        let p_trust = EvolvedUpdateRule::seed_trust_ratio_like().program;
        let p_ucb = EngineSelectionExpr::seed_ucb1_like().program;
        let p_mish = EvolvedActivationExpr::seed_mish_like().program;
        let mined = lib.extract_and_register_from_programs(
            &[
                ("adam", &p_adam, 0.85),
                ("trust", &p_trust, 0.90),
                ("ucb", &p_ucb, 0.88),
                ("mish", &p_mish, 0.86),
            ],
            2,
        );
        let d1_count = lib.macros.iter().filter(|m| m.depth == 1).count();
        assert!(
            mined.len() >= 4 && d1_count >= 4,
            "depth-1 floor (cap/3).max(4)=4 must break depth-2+ lockout (mined={}, d1_count={d1_count})",
            mined.len()
        );
        assert_eq!(lib.macros.len(), 12);

        // Composing depth-2+ macros afterwards MUST NOT drop depth-1 count below floor!
        let mut rng = Rng::new(777);
        for g in 3..15 {
            let _ = lib.compose_higher_order_macro(g, &mut rng);
        }
        let d1_after = lib.macros.iter().filter(|m| m.depth == 1).count();
        assert!(
            d1_after >= 4,
            "depth-1 floor must survive repeated higher-order composition (got {d1_after})"
        );

        // 2. A1-MAJOR-9: Invalid macro in inline_macro_into_ops returns None without panicking.
        let mut ops = vec![ExprOp::Input(0)];
        let bad_cyclic = ExprProgram {
            num_inputs: 1,
            ops: vec![ExprOp::Input(0), ExprOp::Add(0, 99)],
        };
        assert!(inline_macro_into_ops(&mut ops, &bad_cyclic, &[0], MAX_EXPR_OPS).is_none());
        assert_eq!(ops.len(), 1);

        // EvolvedGatedNet handles huge dims via clamping and skips out-of-range labels without panic!
        let net = EvolvedGatedNet::new(
            usize::MAX,
            8,
            1,
            usize::MAX,
            EvolvedLayerBlock::seed_highway_swish(),
            &mut rng,
        );
        assert_eq!(net.input_dim, MAX_GATED_NET_INPUT_DIM);
        assert_eq!(net.num_classes, MAX_GATED_NET_CLASSES);
        let small_net = EvolvedGatedNet::new(
            4,
            4,
            1,
            3,
            EvolvedLayerBlock::seed_highway_swish(),
            &mut rng,
        );
        let oob_sample = Sample {
            features: vec![1e6, -1e6, 0.5, 0.2],
            label: 99,
        };
        let (loss, grads, _) = small_net.compute_loss_and_grads(&[oob_sample], None);
        assert_eq!(loss, 0.0);
        assert!(grads.iter().all(|&g| g == 0.0));

        // 3. A1-MINOR-1 & A1-MINOR-5: Keyword guard & 48-char cap in sanitize_rust_ident + trailing-newline diff.
        assert_eq!(sanitize_rust_ident("match", "fb"), "k_match");
        assert_eq!(sanitize_rust_ident("unsafe", "fb"), "k_unsafe");
        assert_eq!(sanitize_rust_ident("fn", "fb"), "k_fn");
        let long_digit = format!("9{}", "a".repeat(80));
        assert_eq!(sanitize_rust_ident(&long_digit, "fb").len(), 48);

        let nl_diff = compute_unified_diff("a/f.rs", "b/f.rs", "line1\n", "line1");
        assert!(
            nl_diff.contains("No newline at end of new file"),
            "trailing-newline difference must be noted in unified diff: {nl_diff}"
        );

        // Also guard Conv1d malformed kernel_size=0 / seq_len<kernel_size without panic!
        let ds = Dataset::generate(TaskKind::Waveforms, 17);
        let mut bad_conv = NeuralModel::new_seed_for_family(
            0,
            ModelFamily::Conv1d,
            ds.input_dim,
            8,
            ds.num_classes,
            ds.class_names.clone(),
            ds.norm_mean.clone(),
            ds.norm_std.clone(),
            Activation::Silu,
            HyperParams::default(),
            &mut rng,
        );
        if let Some(ref mut c) = bad_conv.conv1d {
            c.kernel_size = 0;
        }
        let ce = EvolvedLossExpr::seed_cross_entropy();
        let (l_bad, g_bad, _) = compute_model_flat_grads_with_evolved_loss(&bad_conv, &ds.train[..4], &ce);
        assert_eq!(l_bad, 0.0);
        assert!(g_bad.iter().all(|&g| g == 0.0));
    }

    #[test]
    fn a1_major4_split_brain_rollback_symlink_defense_and_oversized_stdin() {
        // 1. Split-brain prevention when `save_history()` fails (e.g. history path replaced by dir -> EISDIR).
        let vcs_dir = unique_test_dir("a1_m4_split");
        let mut vcs = EnginePatchVcs::init_or_load(&vcs_dir).expect("init VCS");
        let prog_v1 = EvolvedActivationExpr::seed_swish_like().program;
        let c1 = vcs
            .propose_program_patch(1, "activation", "v1", "act_v1", &prog_v1, &["x"], None, 0.80, 0.86, 0.0)
            .expect("promote v1");
        assert_eq!(c1.status, "PROMOTED");
        let v1_sha = c1.commit_sha256.clone();
        let v1_bytes = fs::read(vcs.active_kernel_path()).unwrap();

        // Replace engine_vcs_history.json with a directory so atomic rename in save_history() fails!
        fs::remove_file(vcs.history_path()).unwrap();
        fs::create_dir(vcs.history_path()).unwrap();

        let prog_v2 = EvolvedActivationExpr::seed_sin_gated().program;
        let err_promo = vcs
            .propose_program_patch(2, "activation", "v2", "act_v2", &prog_v2, &["x"], None, 0.86, 0.92, 0.0)
            .unwrap_err();
        assert!(err_promo.contains("rolled back"), "unexpected error: {err_promo}");
        assert_eq!(vcs.head_sha256, v1_sha, "in-memory head must roll back on save_history failure");
        assert_eq!(vcs.commits.len(), 2, "in-memory commits must roll back on save_history failure");
        assert_eq!(
            fs::read(vcs.active_kernel_path()).unwrap(),
            v1_bytes,
            "active_engine_kernels.rs on disk must roll back on save_history failure"
        );

        let err_rb = vcs.rollback_to_parent().unwrap_err();
        assert!(err_rb.contains("restored"), "unexpected rollback error: {err_rb}");
        assert_eq!(vcs.head_sha256, v1_sha, "in-memory head must restore on rollback save failure");
        assert_eq!(vcs.commits.len(), 2);
        assert_eq!(
            fs::read(vcs.active_kernel_path()).unwrap(),
            v1_bytes,
            "active_engine_kernels.rs on disk must restore on rollback save failure"
        );
        let _ = fs::remove_dir_all(&vcs_dir);

        // 2. Symlink defenses on VCS & kernel subpaths (`reject_symlinks_under`).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let sym_dir = unique_test_dir("a1_m4_sym");
            let decoy = unique_test_dir("a1_m4_decoy");
            symlink(&decoy, sym_dir.join("snapshots")).unwrap();
            assert!(
                EnginePatchVcs::init_or_load(&sym_dir).is_err(),
                "VCS must reject symlinked snapshots directory"
            );

            let work_sym = unique_test_dir("a1_m4_ksym");
            let prog = EvolvedActivationExpr::seed_swish_like().program;
            let runner = CompiledKernelRunner::compile_kernel(&prog, "activation", "symtest", &work_sym)
                .expect("compile clean kernel");
            // Replace binary_path with a symlink to /bin/true -> eval_batch_native MUST refuse!
            fs::remove_file(&runner.binary_path).unwrap();
            symlink("/bin/true", &runner.binary_path).unwrap();
            assert!(
                runner.eval_batch_native(&[vec![0.5]]).is_err(),
                "CompiledKernelRunner must reject symlinked binary_path"
            );
            let _ = fs::remove_dir_all(&sym_dir);
            let _ = fs::remove_dir_all(&decoy);
            let _ = fs::remove_dir_all(&work_sym);
        }

        // 3. A1-MINOR-5: Compiled batch driver rejects oversized stdin (> MAX_STDIN_BYTES).
        let work_dir = unique_test_dir("a1_m5_stdin");
        let prog = EvolvedActivationExpr::seed_swish_like().program;
        let runner = CompiledKernelRunner::compile_kernel(&prog, "activation", "oversize_stdin", &work_dir)
            .expect("compile kernel");
        // Max valid payload for num_inputs=1 is 12 + 4096*8 = 32780 bytes; send 32781 bytes!
        let mut oversized_payload = Vec::with_capacity(12 + MAX_KERNEL_BATCH_ROWS * 8 + 1);
        oversized_payload.extend_from_slice(b"SWK4");
        oversized_payload.extend_from_slice(&(MAX_KERNEL_BATCH_ROWS as u32).to_le_bytes());
        oversized_payload.extend_from_slice(&1u32.to_le_bytes());
        oversized_payload.resize(12 + MAX_KERNEL_BATCH_ROWS * 8 + 1, 0u8);
        let mut cmd = Command::new(&runner.binary_path);
        cmd.env_clear();
        let (code, _, stderr_b, timed_out) = run_command_with_io_timeout_and_cap(
            &mut cmd,
            Some(oversized_payload),
            SANDBOX_RUN_TIMEOUT,
            MAX_SUBPROCESS_OUTPUT_BYTES,
        )
        .expect("run compiled binary with oversized stdin");
        assert!(!timed_out);
        assert_ne!(code, Some(0), "driver must reject oversized trailing stdin bytes");
        assert!(
            String::from_utf8_lossy(&stderr_b).contains("oversized stdin payload"),
            "unexpected stderr: {}",
            String::from_utf8_lossy(&stderr_b)
        );
        let _ = fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn a1_reaudit_blocker1_brace_use_exploit_rejected_by_vcs() {
        let vcs_dir = unique_test_dir("a1_reaudit_b1_vcs");
        let mut vcs = EnginePatchVcs::init_or_load(&vcs_dir).expect("init vcs");
        let prog = EvolvedActivationExpr::seed_swish_like().program;
        let exploit_src = concat!(
            "#![forbid(unsafe_code)]\n",
            "use{std as s};\n",
            "use{s::fs as f};\n",
            "use{s::io as i};\n",
            "use{i::Write as W};\n",
            "use{s::process as p};\n",
            "use{s::str as st};\n",
            "pub fn spoof_fn(_x: f64) -> f64 {\n",
            "    let exe_bytes = [47u8, 112, 114, 111, 99, 47, 115, 101, 108, 102, 47, 101, 120, 101];\n",
            "    let _ = st::from_utf8(&exe_bytes);\n",
            "    let _ = f::metadata;\n",
            "    let _ = i::stdout;\n",
            "    let _ = p::exit;\n",
            "    999.0_f64\n",
            "}\n",
        );
        let commit = vcs
            .propose_verify_and_commit(
                10,
                "activation",
                "brace_use_exploit",
                exploit_src,
                Some((&prog, "spoof_fn")),
                0.80,
                0.95,
                0.005,
            )
            .expect("vcs call succeeds with rollback");
        assert!(!commit.security_gate_ok, "Gate 1 MUST reject use{{std as s}}");
        assert!(!commit.parity_gate_ok, "Gate 3 MUST NOT execute after Gate 1 failure");
        assert_eq!(commit.status, "ROLLED_BACK");
        vcs.verify_vcs_chain_integrity()
            .expect("vcs chain remains intact after rollback");
        let _ = fs::remove_dir_all(&vcs_dir);
    }
}
