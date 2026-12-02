//! Open-Ended Symbolic Expression-Tree / Register-VM Genetic Programming (`v3.0.0`).
//!
//! Eliminates restriction to closed predefined enums by compiling arbitrary acyclic
//! mathematical register-VM programs (`<= 24` SSA instructions, strictly finite &
//! zero-division safe) into three evolvable engine-level artifacts:
//! 1. [`EvolvedUpdateRule`]: open-ended synthesized neural optimizer equations over 8 inputs.
//! 2. [`EvolvedActivationExpr`] & [`EvolvedActivationNet`]: open-ended differentiable
//!    neural activations with exact analytical backpropagation in a standalone 2-hidden-layer MLP.
//! 3. [`EngineSelectionExpr`]: self-evolving evolutionary parent/operator selection policy.

use crate::dataset::Sample;
use crate::model::{
    extract_json_bracket_section, extract_json_f64_array, extract_json_string_array,
    split_top_level_objects, NeuralModel,
};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, json_escape};
use crate::rng::Rng;

pub const MAX_EXPR_OPS: usize = 24;
pub const MAX_EXPR_INPUTS: usize = 32;
pub const MAX_ARCHIVE_CAPACITY: usize = 16;
const MAX_ARCHIVE_JSON_ITEMS: usize = 64;
const REG_CLAMP_LIMIT: f64 = 1.0e4;

pub const UPDATE_RULE_INPUT_NAMES: [&str; 8] = [
    "g",
    "m",
    "v",
    "w",
    "lr",
    "step_frac",
    "grad_norm",
    "param_norm",
];

pub const ACTIVATION_INPUT_NAMES: [&str; 1] = ["x"];

pub const SELECTION_INPUT_NAMES: [&str; 6] = [
    "win_rate",
    "mean_gain",
    "trials_norm",
    "log_total",
    "cost_ratio",
    "recency",
];

#[inline]
fn clamp_reg(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(-REG_CLAMP_LIMIT, REG_CLAMP_LIMIT)
    } else {
        0.0
    }
}

#[inline]
fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Register-based SSA instruction for strictly acyclic mathematical DAG programs.
///
/// Each instruction at index `idx` writes to register `r[idx]` and may only read
/// earlier registers `< idx` (guaranteed O(L) acyclic evaluation, zero loops/panics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExprOp {
    Input(usize),
    Const(f64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    SafeDiv(usize, usize),
    Neg(usize),
    Abs(usize),
    Sign(usize),
    Tanh(usize),
    Sigmoid(usize),
    Sin(usize),
    SqrtAbs(usize),
    Softplus(usize),
    Pow2(usize),
    Clip(usize, f64),
    Max(usize, usize),
    Min(usize, usize),
    Lerp(usize, usize, f64),
}

impl ExprOp {
    /// Clamps any embedded float constant into its strictly finite safe domain.
    pub fn sanitized(self) -> Self {
        match self {
            Self::Const(c) => Self::Const(finite_clamp(c, -10.0, 10.0, 0.0)),
            Self::Clip(a, b) => Self::Clip(a, finite_clamp(b.abs(), 0.05, 10.0, 1.0)),
            Self::Lerp(a, b, t) => Self::Lerp(a, b, finite_clamp(t, 0.0, 1.0, 0.5)),
            other => other,
        }
    }

    /// Returns register indices read by this instruction (empty for `Input`/`Const`).
    fn reg_refs(&self) -> (Option<usize>, Option<usize>) {
        match *self {
            Self::Input(_) | Self::Const(_) => (None, None),
            Self::Neg(a)
            | Self::Abs(a)
            | Self::Sign(a)
            | Self::Tanh(a)
            | Self::Sigmoid(a)
            | Self::Sin(a)
            | Self::SqrtAbs(a)
            | Self::Softplus(a)
            | Self::Pow2(a)
            | Self::Clip(a, _) => (Some(a), None),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::SafeDiv(a, b)
            | Self::Max(a, b)
            | Self::Min(a, b)
            | Self::Lerp(a, b, _) => (Some(a), Some(b)),
        }
    }

    fn remap_regs<F: FnMut(usize) -> usize>(self, mut f: F) -> Self {
        match self {
            Self::Input(k) => Self::Input(k),
            Self::Const(c) => Self::Const(c),
            Self::Add(a, b) => Self::Add(f(a), f(b)),
            Self::Sub(a, b) => Self::Sub(f(a), f(b)),
            Self::Mul(a, b) => Self::Mul(f(a), f(b)),
            Self::SafeDiv(a, b) => Self::SafeDiv(f(a), f(b)),
            Self::Neg(a) => Self::Neg(f(a)),
            Self::Abs(a) => Self::Abs(f(a)),
            Self::Sign(a) => Self::Sign(f(a)),
            Self::Tanh(a) => Self::Tanh(f(a)),
            Self::Sigmoid(a) => Self::Sigmoid(f(a)),
            Self::Sin(a) => Self::Sin(f(a)),
            Self::SqrtAbs(a) => Self::SqrtAbs(f(a)),
            Self::Softplus(a) => Self::Softplus(f(a)),
            Self::Pow2(a) => Self::Pow2(f(a)),
            Self::Clip(a, bound) => Self::Clip(f(a), bound),
            Self::Max(a, b) => Self::Max(f(a), f(b)),
            Self::Min(a, b) => Self::Min(f(a), f(b)),
            Self::Lerp(a, b, t) => Self::Lerp(f(a), f(b), t),
        }
    }

    /// Serializes this op into a compact unambiguous token with full IEEE-754 precision.
    pub fn to_token(&self) -> String {
        match *self {
            Self::Input(k) => format!("input({k})"),
            Self::Const(c) => format!("const({c:.17e})"),
            Self::Add(a, b) => format!("add({a},{b})"),
            Self::Sub(a, b) => format!("sub({a},{b})"),
            Self::Mul(a, b) => format!("mul({a},{b})"),
            Self::SafeDiv(a, b) => format!("safediv({a},{b})"),
            Self::Neg(a) => format!("neg({a})"),
            Self::Abs(a) => format!("abs({a})"),
            Self::Sign(a) => format!("sign({a})"),
            Self::Tanh(a) => format!("tanh({a})"),
            Self::Sigmoid(a) => format!("sigmoid({a})"),
            Self::Sin(a) => format!("sin({a})"),
            Self::SqrtAbs(a) => format!("sqrtabs({a})"),
            Self::Softplus(a) => format!("softplus({a})"),
            Self::Pow2(a) => format!("pow2({a})"),
            Self::Clip(a, bound) => format!("clip({a},{bound:.17e})"),
            Self::Max(a, b) => format!("max({a},{b})"),
            Self::Min(a, b) => format!("min({a},{b})"),
            Self::Lerp(a, b, t) => format!("lerp({a},{b},{t:.17e})"),
        }
    }

    /// Parses a serialized op token produced by [`to_token`].
    pub fn from_token(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let open = s
            .find('(')
            .ok_or_else(|| format!("malformed expr op token '{s}'"))?;
        if !s.ends_with(')') {
            return Err(format!("missing closing ')' in expr op token '{s}'"));
        }
        let op = &s[..open];
        let args_str = &s[open + 1..s.len() - 1];
        let parts: Vec<&str> = args_str.split(',').map(|p| p.trim()).collect();

        let parse_u = |p: &str| -> Result<usize, String> {
            p.parse::<usize>()
                .map_err(|_| format!("invalid register/input index '{p}' in '{s}'"))
        };
        let parse_f = |p: &str| -> Result<f64, String> {
            let v = p
                .parse::<f64>()
                .map_err(|_| format!("invalid float '{p}' in '{s}'"))?;
            if !v.is_finite() {
                return Err(format!("non-finite float '{p}' in '{s}'"));
            }
            Ok(v)
        };

        let parsed = match op {
            "input" if parts.len() == 1 => Self::Input(parse_u(parts[0])?),
            "const" if parts.len() == 1 => Self::Const(parse_f(parts[0])?),
            "add" if parts.len() == 2 => Self::Add(parse_u(parts[0])?, parse_u(parts[1])?),
            "sub" if parts.len() == 2 => Self::Sub(parse_u(parts[0])?, parse_u(parts[1])?),
            "mul" if parts.len() == 2 => Self::Mul(parse_u(parts[0])?, parse_u(parts[1])?),
            "safediv" if parts.len() == 2 => Self::SafeDiv(parse_u(parts[0])?, parse_u(parts[1])?),
            "neg" if parts.len() == 1 => Self::Neg(parse_u(parts[0])?),
            "abs" if parts.len() == 1 => Self::Abs(parse_u(parts[0])?),
            "sign" if parts.len() == 1 => Self::Sign(parse_u(parts[0])?),
            "tanh" if parts.len() == 1 => Self::Tanh(parse_u(parts[0])?),
            "sigmoid" if parts.len() == 1 => Self::Sigmoid(parse_u(parts[0])?),
            "sin" if parts.len() == 1 => Self::Sin(parse_u(parts[0])?),
            "sqrtabs" if parts.len() == 1 => Self::SqrtAbs(parse_u(parts[0])?),
            "softplus" if parts.len() == 1 => Self::Softplus(parse_u(parts[0])?),
            "pow2" if parts.len() == 1 => Self::Pow2(parse_u(parts[0])?),
            "clip" if parts.len() == 2 => Self::Clip(parse_u(parts[0])?, parse_f(parts[1])?),
            "max" if parts.len() == 2 => Self::Max(parse_u(parts[0])?, parse_u(parts[1])?),
            "min" if parts.len() == 2 => Self::Min(parse_u(parts[0])?, parse_u(parts[1])?),
            "lerp" if parts.len() == 3 => {
                Self::Lerp(parse_u(parts[0])?, parse_u(parts[1])?, parse_f(parts[2])?)
            }
            _ => return Err(format!("unknown or wrong-arity expr op '{s}'")),
        };
        Ok(parsed)
    }
}

/// Acyclic register-VM mathematical expression program (`1..=24` SSA instructions).
#[derive(Clone, Debug, PartialEq)]
pub struct ExprProgram {
    pub num_inputs: usize,
    pub ops: Vec<ExprOp>,
}

impl ExprProgram {
    /// Constructs a validated `ExprProgram`, returning `Err` on any acyclic or finiteness violation.
    pub fn new(num_inputs: usize, ops: Vec<ExprOp>) -> Result<Self, String> {
        let prog = Self { num_inputs, ops };
        prog.validate()?;
        Ok(prog)
    }

    /// Strictly validates bounds (`1..=24` ops), acyclicity (every operand `< idx`),
    /// input index bounds, and finite clamped constants.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_inputs == 0 || self.num_inputs > MAX_EXPR_INPUTS {
            return Err(format!(
                "invalid num_inputs {} (must be in 1..={MAX_EXPR_INPUTS})",
                self.num_inputs
            ));
        }
        if self.ops.is_empty() || self.ops.len() > MAX_EXPR_OPS {
            return Err(format!(
                "invalid ops length {} (must be in 1..={MAX_EXPR_OPS})",
                self.ops.len()
            ));
        }
        for (idx, op) in self.ops.iter().enumerate() {
            match *op {
                ExprOp::Input(k) => {
                    if k >= self.num_inputs {
                        return Err(format!(
                            "op[{idx}] Input({k}) out of bounds for num_inputs={}",
                            self.num_inputs
                        ));
                    }
                }
                ExprOp::Const(c) => {
                    if !c.is_finite() || !(-10.0..=10.0).contains(&c) {
                        return Err(format!("op[{idx}] Const({c}) out of [-10, 10] or non-finite"));
                    }
                }
                ExprOp::Clip(a, b) => {
                    if a >= idx {
                        return Err(format!("op[{idx}] Clip reg {a} >= {idx} (cyclic)"));
                    }
                    if !b.is_finite() || !(0.05..=10.0).contains(&b) {
                        return Err(format!("op[{idx}] Clip bound {b} out of [0.05, 10]"));
                    }
                }
                ExprOp::Lerp(a, b, t) => {
                    if a >= idx || b >= idx {
                        return Err(format!("op[{idx}] Lerp regs ({a},{b}) >= {idx} (cyclic)"));
                    }
                    if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                        return Err(format!("op[{idx}] Lerp weight {t} out of [0, 1]"));
                    }
                }
                other => {
                    let (ra, rb) = other.reg_refs();
                    if let Some(a) = ra {
                        if a >= idx {
                            return Err(format!("op[{idx}] operand {a} >= {idx} (cyclic)"));
                        }
                    }
                    if let Some(b) = rb {
                        if b >= idx {
                            return Err(format!("op[{idx}] operand {b} >= {idx} (cyclic)"));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates the expression DAG in O(L) time with zero heap allocations and strict finiteness.
    #[inline]
    pub fn eval(&self, inputs: &[f64]) -> f64 {
        let len = self.ops.len().min(MAX_EXPR_OPS);
        if len == 0 {
            return 0.0;
        }
        let mut regs = [0.0f64; MAX_EXPR_OPS];
        for i in 0..len {
            let val = match self.ops[i] {
                ExprOp::Input(k) => inputs.get(k).copied().unwrap_or(0.0),
                ExprOp::Const(c) => c,
                ExprOp::Add(a, b) => regs[a.min(i.saturating_sub(1))] + regs[b.min(i.saturating_sub(1))],
                ExprOp::Sub(a, b) => regs[a.min(i.saturating_sub(1))] - regs[b.min(i.saturating_sub(1))],
                ExprOp::Mul(a, b) => regs[a.min(i.saturating_sub(1))] * regs[b.min(i.saturating_sub(1))],
                ExprOp::SafeDiv(a, b) => {
                    let av = regs[a.min(i.saturating_sub(1))];
                    let bv = regs[b.min(i.saturating_sub(1))];
                    let s = if bv < 0.0 { -1.0 } else { 1.0 };
                    (av / (bv.abs() + 1.0e-6)) * s
                }
                ExprOp::Neg(a) => -regs[a.min(i.saturating_sub(1))],
                ExprOp::Abs(a) => regs[a.min(i.saturating_sub(1))].abs(),
                ExprOp::Sign(a) => (10.0 * regs[a.min(i.saturating_sub(1))]).tanh(),
                ExprOp::Tanh(a) => regs[a.min(i.saturating_sub(1))].tanh(),
                ExprOp::Sigmoid(a) => {
                    let x = regs[a.min(i.saturating_sub(1))].clamp(-30.0, 30.0);
                    1.0 / (1.0 + (-x).exp())
                }
                ExprOp::Sin(a) => regs[a.min(i.saturating_sub(1))].sin(),
                ExprOp::SqrtAbs(a) => (regs[a.min(i.saturating_sub(1))].abs() + 1.0e-8).sqrt(),
                ExprOp::Softplus(a) => {
                    let x = regs[a.min(i.saturating_sub(1))].clamp(-20.0, 20.0);
                    (1.0 + x.exp()).ln()
                }
                ExprOp::Pow2(a) => {
                    let x = regs[a.min(i.saturating_sub(1))];
                    x * x
                }
                ExprOp::Clip(a, bound) => {
                    let b = bound.abs().clamp(0.05, 10.0);
                    regs[a.min(i.saturating_sub(1))].clamp(-b, b)
                }
                ExprOp::Max(a, b) => {
                    regs[a.min(i.saturating_sub(1))].max(regs[b.min(i.saturating_sub(1))])
                }
                ExprOp::Min(a, b) => {
                    regs[a.min(i.saturating_sub(1))].min(regs[b.min(i.saturating_sub(1))])
                }
                ExprOp::Lerp(a, b, t) => {
                    let t = t.clamp(0.0, 1.0);
                    let av = regs[a.min(i.saturating_sub(1))];
                    let bv = regs[b.min(i.saturating_sub(1))];
                    (1.0 - t) * av + t * bv
                }
            };
            regs[i] = clamp_reg(val);
        }
        regs[len - 1]
    }

    /// Evaluates a 1D activation expression `f(x)` together with its smooth central-difference
    /// derivative `df/dx = (f(x+h) - f(x-h)) / (2h)` (`h = 1e-5`), strictly finite and clamped.
    #[inline]
    pub fn eval_1d_with_deriv(&self, x: f64) -> (f64, f64) {
        let xc = if x.is_finite() {
            x.clamp(-1.0e3, 1.0e3)
        } else {
            0.0
        };
        let y = self.eval(&[xc]);
        let h = 1.0e-5;
        let yp = self.eval(&[xc + h]);
        let ym = self.eval(&[xc - h]);
        let dy_raw = (yp - ym) / (2.0 * h);
        let dy = if dy_raw.is_finite() {
            dy_raw.clamp(-1.0e3, 1.0e3)
        } else {
            0.0
        };
        (y, dy)
    }

    /// Formats a clean human-readable algebraic equation (sharing DAG sub-expressions to
    /// prevent exponential string growth).
    pub fn to_formula(&self, input_names: &[&str]) -> String {
        if self.ops.is_empty() {
            return "0.0".to_string();
        }
        let n = self.ops.len();
        let mut uses = vec![0usize; n];
        for op in &self.ops {
            let (ra, rb) = op.reg_refs();
            if let Some(a) = ra {
                if a < n {
                    uses[a] += 1;
                }
            }
            if let Some(b) = rb {
                if b < n {
                    uses[b] += 1;
                }
            }
        }

        let mut exprs: Vec<String> = Vec::with_capacity(n);
        let mut bindings: Vec<String> = Vec::new();
        let get_expr = |exprs: &[String], idx: usize| -> String {
            exprs
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("invalid_r{idx}"))
        };
        for (i, op) in self.ops.iter().enumerate() {
            let rendered = match *op {
                ExprOp::Input(k) => input_names
                    .get(k)
                    .map(|s| (*s).to_string())
                    .unwrap_or_else(|| format!("x{k}")),
                ExprOp::Const(c) => format!("{c:.4}"),
                ExprOp::Add(a, b) => format!("({} + {})", get_expr(&exprs, a), get_expr(&exprs, b)),
                ExprOp::Sub(a, b) => format!("({} - {})", get_expr(&exprs, a), get_expr(&exprs, b)),
                ExprOp::Mul(a, b) => format!("({} * {})", get_expr(&exprs, a), get_expr(&exprs, b)),
                ExprOp::SafeDiv(a, b) => {
                    format!("({} /_s {})", get_expr(&exprs, a), get_expr(&exprs, b))
                }
                ExprOp::Neg(a) => format!("(-{})", get_expr(&exprs, a)),
                ExprOp::Abs(a) => format!("abs({})", get_expr(&exprs, a)),
                ExprOp::Sign(a) => format!("sign({})", get_expr(&exprs, a)),
                ExprOp::Tanh(a) => format!("tanh({})", get_expr(&exprs, a)),
                ExprOp::Sigmoid(a) => format!("sigmoid({})", get_expr(&exprs, a)),
                ExprOp::Sin(a) => format!("sin({})", get_expr(&exprs, a)),
                ExprOp::SqrtAbs(a) => format!("sqrt(|{}|)", get_expr(&exprs, a)),
                ExprOp::Softplus(a) => format!("softplus({})", get_expr(&exprs, a)),
                ExprOp::Pow2(a) => format!("({})^2", get_expr(&exprs, a)),
                ExprOp::Clip(a, bound) => format!("clip({}, {:.3})", get_expr(&exprs, a), bound),
                ExprOp::Max(a, b) => format!("max({}, {})", get_expr(&exprs, a), get_expr(&exprs, b)),
                ExprOp::Min(a, b) => format!("min({}, {})", get_expr(&exprs, a), get_expr(&exprs, b)),
                ExprOp::Lerp(a, b, t) => format!(
                    "lerp({}, {}, {:.3})",
                    get_expr(&exprs, a),
                    get_expr(&exprs, b),
                    t
                ),
            };
            if i + 1 < n && (uses[i] > 1 || rendered.len() > 64) {
                let alias = format!("t{i}");
                bindings.push(format!("{alias} = {rendered}"));
                exprs.push(alias);
            } else {
                exprs.push(rendered);
            }
        }

        let final_expr = exprs.last().cloned().unwrap_or_else(|| "0.0".to_string());
        if bindings.is_empty() {
            final_expr
        } else {
            format!("let {}; {}", bindings.join("; "), final_expr)
        }
    }

    /// Generates clean, warning-free, `#![forbid(unsafe_code)]`-compatible pure Rust function
    /// source code whose arithmetic semantics match [`ExprProgram::eval`] bit-for-bit.
    pub fn emit_rust_fn(&self, fn_name: &str, input_names: &[&str]) -> String {
        let safe_fn = sanitize_rust_ident(fn_name, "synthesized_fn");
        let mut params = Vec::with_capacity(self.num_inputs);
        let mut param_names = Vec::with_capacity(self.num_inputs);
        for k in 0..self.num_inputs {
            let fallback = format!("x{k}");
            let pname = input_names
                .get(k)
                .map(|s| sanitize_rust_ident(s, &fallback))
                .unwrap_or(fallback);
            params.push(format!("{pname}: f64"));
            param_names.push(pname);
        }

        let n = self.ops.len();
        let mut input_used = vec![false; self.num_inputs];
        let mut reg_used = vec![false; n];
        if n > 0 {
            reg_used[n - 1] = true;
        }
        for (i, op) in self.ops.iter().enumerate() {
            if let ExprOp::Input(k) = *op {
                if k < self.num_inputs {
                    input_used[k] = true;
                }
            }
            let (ra, rb) = op.reg_refs();
            if let Some(a) = ra {
                if a < i {
                    reg_used[a] = true;
                }
            }
            if let Some(b) = rb {
                if b < i {
                    reg_used[b] = true;
                }
            }
        }

        let mut code = String::with_capacity(512 + n * 80);
        code.push_str("#[inline]\n");
        code.push_str(&format!("pub fn {safe_fn}({}) -> f64 {{\n", params.join(", ")));
        code.push_str("    #[inline]\n");
        code.push_str("    fn clamp_reg(v: f64) -> f64 {\n");
        code.push_str("        if v.is_finite() { v.clamp(-1.0e4_f64, 1.0e4_f64) } else { 0.0_f64 }\n");
        code.push_str("    }\n");

        // Silence unused parameters cleanly so `-D warnings` passes with zero warnings.
        for (k, pname) in param_names.iter().enumerate() {
            if !input_used[k] {
                code.push_str(&format!("    let _ = {pname};\n"));
            }
        }

        if n == 0 {
            code.push_str("    0.0_f64\n}\n");
            return code;
        }

        for (i, op) in self.ops.iter().enumerate() {
            let reg = |idx: usize| -> String {
                if idx < i {
                    format!("r{idx}")
                } else {
                    "0.0_f64".to_string()
                }
            };
            let rhs = match *op {
                ExprOp::Input(k) => {
                    if param_names.is_empty() {
                        "0.0_f64".to_string()
                    } else {
                        param_names[k.min(param_names.len() - 1)].clone()
                    }
                }
                ExprOp::Const(c) => format_rust_f64_bare(c),
                ExprOp::Add(a, b) => format!("{} + {}", reg(a), reg(b)),
                ExprOp::Sub(a, b) => format!("{} - {}", reg(a), reg(b)),
                ExprOp::Mul(a, b) => format!("{} * {}", reg(a), reg(b)),
                ExprOp::SafeDiv(a, b) => {
                    let ra = reg(a);
                    let rb = reg(b);
                    format!(
                        "{{ let s = if {rb} < 0.0_f64 {{ -1.0_f64 }} else {{ 1.0_f64 }}; ({ra} / ({rb}.abs() + 1.0e-6_f64)) * s }}"
                    )
                }
                ExprOp::Neg(a) => format!("-{}", reg(a)),
                ExprOp::Abs(a) => format!("{}.abs()", reg(a)),
                ExprOp::Sign(a) => format!("(10.0_f64 * {}).tanh()", reg(a)),
                ExprOp::Tanh(a) => format!("{}.tanh()", reg(a)),
                ExprOp::Sigmoid(a) => {
                    format!(
                        "1.0_f64 / (1.0_f64 + (-{}.clamp(-30.0_f64, 30.0_f64)).exp())",
                        reg(a)
                    )
                }
                ExprOp::Sin(a) => format!("{}.sin()", reg(a)),
                ExprOp::SqrtAbs(a) => format!("({}.abs() + 1.0e-8_f64).sqrt()", reg(a)),
                ExprOp::Softplus(a) => {
                    format!(
                        "(1.0_f64 + {}.clamp(-20.0_f64, 20.0_f64).exp()).ln()",
                        reg(a)
                    )
                }
                ExprOp::Pow2(a) => {
                    let ra = reg(a);
                    format!("{ra} * {ra}")
                }
                ExprOp::Clip(a, bound) => {
                    let b = format_rust_f64(bound.abs().clamp(0.05, 10.0));
                    format!("{}.clamp(-{b}, {b})", reg(a))
                }
                ExprOp::Max(a, b) => format!("{}.max({})", reg(a), reg(b)),
                ExprOp::Min(a, b) => format!("{}.min({})", reg(a), reg(b)),
                ExprOp::Lerp(a, b, t) => {
                    let tf = format_rust_f64(t.clamp(0.0, 1.0));
                    format!("(1.0_f64 - {tf}) * {} + {tf} * {}", reg(a), reg(b))
                }
            };
            let prefix = if reg_used[i] { "" } else { "_" };
            code.push_str(&format!("    let {prefix}r{i}: f64 = clamp_reg({rhs});\n"));
        }

        code.push_str(&format!("    r{}\n}}\n", n - 1));
        code
    }

    /// Structural and parametric DAG mutation guaranteed to yield a valid acyclic [`ExprProgram`].
    pub fn mutate(&self, rng: &mut Rng) -> Self {
        let mut child = self.clone();
        child.repair_invariants(rng);
        let n_muts = 1 + rng.usize_range(2);

        for _ in 0..n_muts {
            let choice = rng.usize_range(5);
            match choice {
                // 0: Constant / parameter perturbation
                0 => {
                    let mut touched = false;
                    let start = rng.usize_range(child.ops.len());
                    for off in 0..child.ops.len() {
                        let idx = (start + off) % child.ops.len();
                        match child.ops[idx] {
                            ExprOp::Const(c) => {
                                let delta = rng.normal() * 0.35;
                                child.ops[idx] =
                                    ExprOp::Const(finite_clamp(c + delta, -10.0, 10.0, 0.0));
                                touched = true;
                                break;
                            }
                            ExprOp::Clip(a, b) => {
                                let nb = b * (rng.uniform(-0.35, 0.35)).exp();
                                child.ops[idx] =
                                    ExprOp::Clip(a, finite_clamp(nb, 0.05, 10.0, 1.0));
                                touched = true;
                                break;
                            }
                            ExprOp::Lerp(a, b, t) => {
                                let nt = finite_clamp(t + rng.uniform(-0.2, 0.2), 0.0, 1.0, 0.5);
                                child.ops[idx] = ExprOp::Lerp(a, b, nt);
                                touched = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if !touched && child.ops.len() < MAX_EXPR_OPS {
                        let last = child.ops.len() - 1;
                        let c_idx = child.ops.len();
                        child.ops.push(ExprOp::Const(
                            finite_clamp(rng.uniform(0.6, 1.4), -10.0, 10.0, 1.0),
                        ));
                        if child.ops.len() < MAX_EXPR_OPS {
                            child.ops.push(ExprOp::Mul(last, c_idx));
                        }
                    }
                }
                // 1: Op-kind replacement (preserving register arity & acyclicity)
                1 => {
                    let idx = rng.usize_range(child.ops.len());
                    child.ops[idx] = replace_op_kind(child.ops[idx], idx, child.num_inputs, rng);
                }
                // 2: Operand rewiring (strictly < idx)
                2 => {
                    if child.ops.len() >= 2 {
                        let idx = 1 + rng.usize_range(child.ops.len() - 1);
                        let new_a = rng.usize_range(idx);
                        let new_b = rng.usize_range(idx);
                        child.ops[idx] = match child.ops[idx] {
                            ExprOp::Input(_) => ExprOp::Input(rng.usize_range(child.num_inputs)),
                            ExprOp::Const(c) => {
                                ExprOp::Const(finite_clamp(c + rng.uniform(-0.5, 0.5), -10.0, 10.0, 0.0))
                            }
                            ExprOp::Add(_, b) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::Add(new_a, b)
                                } else {
                                    ExprOp::Add(b.min(idx - 1), new_b)
                                }
                            }
                            ExprOp::Sub(a, b) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::Sub(new_a, b)
                                } else {
                                    ExprOp::Sub(a, new_b)
                                }
                            }
                            ExprOp::Mul(a, b) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::Mul(new_a, b)
                                } else {
                                    ExprOp::Mul(a, new_b)
                                }
                            }
                            ExprOp::SafeDiv(a, b) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::SafeDiv(new_a, b)
                                } else {
                                    ExprOp::SafeDiv(a, new_b)
                                }
                            }
                            ExprOp::Max(a, b) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::Max(new_a, b)
                                } else {
                                    ExprOp::Max(a, new_b)
                                }
                            }
                            ExprOp::Min(a, b) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::Min(new_a, b)
                                } else {
                                    ExprOp::Min(a, new_b)
                                }
                            }
                            ExprOp::Lerp(a, b, t) => {
                                if rng.next_u64() % 2 == 0 {
                                    ExprOp::Lerp(new_a, b, t)
                                } else {
                                    ExprOp::Lerp(a, new_b, t)
                                }
                            }
                            ExprOp::Neg(_) => ExprOp::Neg(new_a),
                            ExprOp::Abs(_) => ExprOp::Abs(new_a),
                            ExprOp::Sign(_) => ExprOp::Sign(new_a),
                            ExprOp::Tanh(_) => ExprOp::Tanh(new_a),
                            ExprOp::Sigmoid(_) => ExprOp::Sigmoid(new_a),
                            ExprOp::Sin(_) => ExprOp::Sin(new_a),
                            ExprOp::SqrtAbs(_) => ExprOp::SqrtAbs(new_a),
                            ExprOp::Softplus(_) => ExprOp::Softplus(new_a),
                            ExprOp::Pow2(_) => ExprOp::Pow2(new_a),
                            ExprOp::Clip(_, bound) => ExprOp::Clip(new_a, bound),
                        };
                    }
                }
                // 3: Structural instruction insertion (active in output path!)
                3 => {
                    if child.ops.len() < MAX_EXPR_OPS {
                        let append_tail = rng.next_f64() < 0.55;
                        if append_tail {
                            let idx = child.ops.len();
                            let new_op = random_op_at(idx, child.num_inputs, rng);
                            child.ops.push(new_op);
                        } else {
                            let pos = 1 + rng.usize_range(child.ops.len());
                            let new_op = random_op_at(pos, child.num_inputs, rng);
                            child.ops.insert(pos, new_op);
                            for j in (pos + 1)..child.ops.len() {
                                child.ops[j] = child.ops[j]
                                    .remap_regs(|r| if r >= pos { r + 1 } else { r });
                            }
                            // Wire a downstream op to consume the newly inserted register.
                            if pos + 1 < child.ops.len() {
                                let target = pos + 1 + rng.usize_range(child.ops.len() - pos - 1);
                                let mut replaced_one = false;
                                child.ops[target] = child.ops[target].remap_regs(|r| {
                                    if !replaced_one {
                                        replaced_one = true;
                                        pos
                                    } else {
                                        r
                                    }
                                });
                            }
                        }
                    }
                }
                // 4: Structural instruction deletion (with safe register remapping)
                _ => {
                    if child.ops.len() > 2 {
                        let pos = 1 + rng.usize_range(child.ops.len() - 1);
                        let fallback_reg = child.ops[pos].reg_refs().0.unwrap_or(0);
                        child.ops.remove(pos);
                        for j in pos..child.ops.len() {
                            child.ops[j] = child.ops[j].remap_regs(|r| {
                                if r == pos {
                                    fallback_reg.min(j - 1)
                                } else if r > pos {
                                    r - 1
                                } else {
                                    r
                                }
                            });
                        }
                    }
                }
            }
            child.repair_invariants(rng);
        }

        child
    }

    /// Recombines two expression DAGs via either sub-DAG blending or prefix/suffix splicing.
    pub fn crossover(&self, other: &Self, rng: &mut Rng) -> Self {
        let num_inputs = self.num_inputs.max(1).min(MAX_EXPR_INPUTS);
        if self.ops.is_empty() {
            let mut c = other.clone();
            c.num_inputs = num_inputs;
            c.repair_invariants(rng);
            return c;
        }
        if other.ops.is_empty() {
            let mut c = self.clone();
            c.num_inputs = num_inputs;
            c.repair_invariants(rng);
            return c;
        }

        // Strategy A: Blend outputs of both DAGs when combined ops fit within MAX_EXPR_OPS.
        if self.ops.len() + other.ops.len() + 1 <= MAX_EXPR_OPS && rng.next_f64() < 0.45 {
            let mut ops = self.ops.clone();
            let out_a = ops.len() - 1;
            let offset = ops.len();
            for op in &other.ops {
                let shifted = match *op {
                    ExprOp::Input(k) => ExprOp::Input(k % num_inputs),
                    other_op => other_op.remap_regs(|r| r + offset),
                };
                ops.push(shifted);
            }
            let out_b = ops.len() - 1;
            let combiner = match rng.usize_range(3) {
                0 => ExprOp::Lerp(out_a, out_b, rng.uniform(0.25, 0.75)),
                1 => ExprOp::Add(out_a, out_b),
                _ => ExprOp::Mul(out_a, out_b),
            };
            ops.push(combiner);
            let mut child = Self { num_inputs, ops };
            child.repair_invariants(rng);
            return child;
        }

        // Strategy B: Prefix from `self` + remapped suffix from `other`.
        let cut_a = (1 + rng.usize_range(self.ops.len())).min(MAX_EXPR_OPS - 1);
        let mut ops: Vec<ExprOp> = self.ops[..cut_a].to_vec();
        let cut_b = rng.usize_range(other.ops.len());
        let rem_cap = MAX_EXPR_OPS.saturating_sub(ops.len());

        for (step, op) in other.ops[cut_b..].iter().take(rem_cap).enumerate() {
            let cur_idx = ops.len();
            let orig_idx = cut_b + step;
            let mapped = match *op {
                ExprOp::Input(k) => ExprOp::Input(k % num_inputs),
                other_op => other_op.remap_regs(|r| {
                    if r >= cut_b {
                        let mapped_r = cut_a + (r - cut_b);
                        mapped_r.min(cur_idx.saturating_sub(1))
                    } else if orig_idx > 0 {
                        r % cur_idx.max(1)
                    } else {
                        0
                    }
                }),
            };
            ops.push(mapped);
        }

        let mut child = Self { num_inputs, ops };
        child.repair_invariants(rng);
        child
    }

    fn repair_invariants(&mut self, rng: &mut Rng) {
        self.num_inputs = self.num_inputs.clamp(1, MAX_EXPR_INPUTS);
        if self.ops.is_empty() {
            self.ops.push(ExprOp::Input(0));
        }
        self.ops.truncate(MAX_EXPR_OPS);

        // Instruction 0 cannot read any register, so force Input or Const.
        if !matches!(self.ops[0], ExprOp::Input(_) | ExprOp::Const(_)) {
            self.ops[0] = ExprOp::Input(0);
        }

        for idx in 0..self.ops.len() {
            let op = self.ops[idx].sanitized();
            self.ops[idx] = match op {
                ExprOp::Input(k) => ExprOp::Input(k % self.num_inputs),
                ExprOp::Const(c) => ExprOp::Const(finite_clamp(c, -10.0, 10.0, 0.0)),
                other if idx == 0 => {
                    let _ = other;
                    ExprOp::Input(rng.usize_range(self.num_inputs))
                }
                other => other.remap_regs(|r| if r < idx { r } else { r % idx }),
            };
        }
    }

    pub fn to_json(&self) -> String {
        let tokens: Vec<String> = self
            .ops
            .iter()
            .map(|op| format!("\"{}\"", json_escape(&op.to_token())))
            .collect();
        format!(
            "{{\"num_inputs\":{},\"ops\":[{}]}}",
            self.num_inputs,
            tokens.join(",")
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let num_inputs = extract_json_usize_bounded(raw, "num_inputs", MAX_EXPR_INPUTS)?;
        let tokens = extract_json_string_array(raw, "\"ops\"")
            .ok_or_else(|| "missing 'ops' array in ExprProgram".to_string())?;
        if tokens.is_empty() || tokens.len() > MAX_EXPR_OPS {
            return Err(format!(
                "ExprProgram ops count {} outside 1..={MAX_EXPR_OPS}",
                tokens.len()
            ));
        }
        let mut ops = Vec::with_capacity(tokens.len());
        for tok in &tokens {
            ops.push(ExprOp::from_token(tok)?);
        }
        Self::new(num_inputs, ops)
    }
}

fn random_op_at(idx: usize, num_inputs: usize, rng: &mut Rng) -> ExprOp {
    if idx == 0 {
        return if rng.next_f64() < 0.8 {
            ExprOp::Input(rng.usize_range(num_inputs))
        } else {
            ExprOp::Const(finite_clamp(rng.uniform(-2.0, 2.0), -10.0, 10.0, 0.5))
        };
    }
    let a = if rng.next_f64() < 0.65 {
        idx - 1
    } else {
        rng.usize_range(idx)
    };
    let b = rng.usize_range(idx);
    match rng.usize_range(19) {
        0 => ExprOp::Input(rng.usize_range(num_inputs)),
        1 => ExprOp::Const(finite_clamp(rng.uniform(-2.0, 2.0), -10.0, 10.0, 0.5)),
        2 => ExprOp::Add(a, b),
        3 => ExprOp::Sub(a, b),
        4 => ExprOp::Mul(a, b),
        5 => ExprOp::SafeDiv(a, b),
        6 => ExprOp::Neg(a),
        7 => ExprOp::Abs(a),
        8 => ExprOp::Sign(a),
        9 => ExprOp::Tanh(a),
        10 => ExprOp::Sigmoid(a),
        11 => ExprOp::Sin(a),
        12 => ExprOp::SqrtAbs(a),
        13 => ExprOp::Softplus(a),
        14 => ExprOp::Pow2(a),
        15 => ExprOp::Clip(a, rng.uniform(0.25, 3.0)),
        16 => ExprOp::Max(a, b),
        17 => ExprOp::Min(a, b),
        _ => ExprOp::Lerp(a, b, rng.uniform(0.1, 0.9)),
    }
    .sanitized()
}

fn replace_op_kind(op: ExprOp, idx: usize, num_inputs: usize, rng: &mut Rng) -> ExprOp {
    if idx == 0 {
        return match op {
            ExprOp::Input(_) => {
                if rng.next_f64() < 0.75 {
                    ExprOp::Input(rng.usize_range(num_inputs))
                } else {
                    ExprOp::Const(finite_clamp(rng.uniform(-2.0, 2.0), -10.0, 10.0, 1.0))
                }
            }
            _ => ExprOp::Input(rng.usize_range(num_inputs)),
        };
    }
    match op {
        ExprOp::Input(_) | ExprOp::Const(_) => random_op_at(idx, num_inputs, rng),
        ExprOp::Add(a, b)
        | ExprOp::Sub(a, b)
        | ExprOp::Mul(a, b)
        | ExprOp::SafeDiv(a, b)
        | ExprOp::Max(a, b)
        | ExprOp::Min(a, b)
        | ExprOp::Lerp(a, b, _) => match rng.usize_range(7) {
            0 => ExprOp::Add(a, b),
            1 => ExprOp::Sub(a, b),
            2 => ExprOp::Mul(a, b),
            3 => ExprOp::SafeDiv(a, b),
            4 => ExprOp::Max(a, b),
            5 => ExprOp::Min(a, b),
            _ => ExprOp::Lerp(a, b, rng.uniform(0.1, 0.9)),
        },
        ExprOp::Neg(a)
        | ExprOp::Abs(a)
        | ExprOp::Sign(a)
        | ExprOp::Tanh(a)
        | ExprOp::Sigmoid(a)
        | ExprOp::Sin(a)
        | ExprOp::SqrtAbs(a)
        | ExprOp::Softplus(a)
        | ExprOp::Pow2(a)
        | ExprOp::Clip(a, _) => match rng.usize_range(10) {
            0 => ExprOp::Neg(a),
            1 => ExprOp::Abs(a),
            2 => ExprOp::Sign(a),
            3 => ExprOp::Tanh(a),
            4 => ExprOp::Sigmoid(a),
            5 => ExprOp::Sin(a),
            6 => ExprOp::SqrtAbs(a),
            7 => ExprOp::Softplus(a),
            8 => ExprOp::Pow2(a),
            _ => ExprOp::Clip(a, rng.uniform(0.25, 3.0)),
        },
    }
    .sanitized()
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
    if first.is_ascii_digit() {
        format!("f_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn format_rust_f64_bare(v: f64) -> String {
    let clean = if v.is_finite() { v } else { 0.0 };
    format!("{clean:.17e}_f64")
}

fn format_rust_f64(v: f64) -> String {
    let clean = if v.is_finite() { v } else { 0.0 };
    if clean < 0.0 {
        format!("({clean:.17e}_f64)")
    } else {
        format!("{clean:.17e}_f64")
    }
}

// ============================================================================
// Artifact 1: Open-Ended Synthesized Optimizer Equation (`EvolvedUpdateRule`)
// ============================================================================

/// Open-ended symbolic optimizer rule operating over the 8-register input tuple
/// `["g", "m", "v", "w", "lr", "step_frac", "grad_norm", "param_norm"] -> delta_w`.
#[derive(Clone, Debug)]
pub struct EvolvedUpdateRule {
    pub id: usize,
    pub name: String,
    pub generation: usize,
    pub parent_id: Option<usize>,
    pub beta1: f64,
    pub beta2: f64,
    pub lr: f64,
    pub weight_decay: f64,
    pub label_smoothing: f64,
    pub program: ExprProgram,
    pub trials: usize,
    pub wins_vs_adam: usize,
    pub cumulative_val_gain: f64,
}

impl EvolvedUpdateRule {
    /// Clean algebraic Adam-like rule: `lr * (m / sqrt(|v| + 1e-8))`.
    pub fn seed_adam_like() -> Self {
        let program = ExprProgram::new(
            8,
            vec![
                ExprOp::Input(1),       // r0 = m
                ExprOp::Input(2),       // r1 = v
                ExprOp::SqrtAbs(1),     // r2 = sqrt(|v| + 1e-8)
                ExprOp::SafeDiv(0, 2),  // r3 = m / sqrt(|v|)
                ExprOp::Input(4),       // r4 = lr
                ExprOp::Mul(4, 3),      // r5 = lr * m / sqrt(|v|)
            ],
        )
        .expect("valid seed_adam_like ExprProgram");
        Self {
            id: 0,
            name: "expr_adam_like".to_string(),
            generation: 0,
            parent_id: None,
            beta1: 0.90,
            beta2: 0.995,
            lr: 0.036,
            weight_decay: 5e-4,
            label_smoothing: 0.02,
            program,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Clean algebraic Sign-Momentum / Lion-like rule: `lr * 0.35 * tanh(10 * lerp(m, g, 0.25))`.
    pub fn seed_sign_momentum_like() -> Self {
        let program = ExprProgram::new(
            8,
            vec![
                ExprOp::Input(1),             // r0 = m
                ExprOp::Input(0),             // r1 = g
                ExprOp::Lerp(0, 1, 0.25),     // r2 = 0.75*m + 0.25*g
                ExprOp::Sign(2),              // r3 = tanh(10 * r2)
                ExprOp::Const(0.35),          // r4 = 0.35
                ExprOp::Mul(3, 4),            // r5 = 0.35 * sign(r2)
                ExprOp::Input(4),             // r6 = lr
                ExprOp::Mul(6, 5),            // r7 = lr * 0.35 * sign(r2)
            ],
        )
        .expect("valid seed_sign_momentum_like ExprProgram");
        Self {
            id: 1,
            name: "expr_sign_momentum".to_string(),
            generation: 0,
            parent_id: Some(0),
            beta1: 0.90,
            beta2: 0.99,
            lr: 0.025,
            weight_decay: 1e-3,
            label_smoothing: 0.02,
            program,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Clean algebraic Trust-Ratio rule:
    /// `lr * (m / sqrt(|v|)) * min(1.0, (param_norm + 0.25) / (grad_norm + 0.25))`.
    pub fn seed_trust_ratio_like() -> Self {
        let program = ExprProgram::new(
            8,
            vec![
                ExprOp::Input(1),       // r0 = m
                ExprOp::Input(2),       // r1 = v
                ExprOp::SqrtAbs(1),     // r2 = sqrt(|v|)
                ExprOp::SafeDiv(0, 2),  // r3 = m / sqrt(|v|)
                ExprOp::Input(7),       // r4 = param_norm
                ExprOp::Input(6),       // r5 = grad_norm
                ExprOp::Const(0.25),    // r6 = 0.25
                ExprOp::Add(4, 6),      // r7 = param_norm + 0.25
                ExprOp::Add(5, 6),      // r8 = grad_norm + 0.25
                ExprOp::SafeDiv(7, 8),  // r9 = (param_norm+0.25)/(grad_norm+0.25)
                ExprOp::Const(1.0),     // r10 = 1.0
                ExprOp::Min(10, 9),     // r11 = min(1.0, trust)
                ExprOp::Mul(3, 11),     // r12 = adam_step * trust
                ExprOp::Input(4),       // r13 = lr
                ExprOp::Mul(13, 12),    // r14 = lr * adam_step * trust
            ],
        )
        .expect("valid seed_trust_ratio_like ExprProgram");
        Self {
            id: 2,
            name: "expr_trust_ratio".to_string(),
            generation: 0,
            parent_id: Some(0),
            beta1: 0.90,
            beta2: 0.995,
            lr: 0.038,
            weight_decay: 8e-4,
            label_smoothing: 0.02,
            program,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
        }
    }

    pub fn clamp_bounds(&mut self) {
        self.beta1 = finite_clamp(self.beta1, 0.50, 0.98, 0.90);
        self.beta2 = finite_clamp(self.beta2, 0.85, 0.9995, 0.995);
        self.lr = finite_clamp(self.lr, 5e-4, 0.12, 0.028);
        self.weight_decay = finite_clamp(self.weight_decay, 0.0, 0.04, 5e-4);
        self.label_smoothing = finite_clamp(self.label_smoothing, 0.0, 0.20, 0.02);
        if !self.cumulative_val_gain.is_finite() {
            self.cumulative_val_gain = 0.0;
        }
        if self.wins_vs_adam > self.trials {
            self.wins_vs_adam = self.trials;
        }
    }

    pub fn formula(&self) -> String {
        self.program.to_formula(&UPDATE_RULE_INPUT_NAMES)
    }

    pub fn deployment_confidence(&self) -> f64 {
        let denom = (self.trials as f64) + 4.0;
        let shrunk_gain = self.cumulative_val_gain / denom;
        let shrunk_win = (self.wins_vs_adam as f64) / denom;
        let s = shrunk_gain * 3.0 + shrunk_win * 0.65;
        if s.is_finite() { s } else { -1.0 }
    }

    pub fn to_json(&self) -> String {
        let parent_str = match self.parent_id {
            Some(pid) => pid.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation\":{},\"parent_id\":{},\"beta1\":{:.6},\"beta2\":{:.6},\"lr\":{:.6},\"weight_decay\":{:.6},\"label_smoothing\":{:.6},\"trials\":{},\"wins_vs_adam\":{},\"cumulative_val_gain\":{:.6},\"program\":{}}}",
            self.id,
            json_escape(&self.name),
            self.generation,
            parent_str,
            self.beta1,
            self.beta2,
            self.lr,
            self.weight_decay,
            self.label_smoothing,
            self.trials,
            self.wins_vs_adam,
            self.cumulative_val_gain,
            self.program.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_usize_bounded(raw, "id", 1_000_000_000)?;
        let name = extract_json_string_for_key(raw, "name")
            .ok_or_else(|| "missing 'name' in EvolvedUpdateRule".to_string())?;
        let generation = extract_json_usize_bounded(raw, "generation", 100_000_000)?;
        let parent_id = extract_json_optional_usize(raw, "parent_id", 1_000_000_000)?;
        let beta1 = extract_finite_f64(raw, "beta1")?;
        let beta2 = extract_finite_f64(raw, "beta2")?;
        let lr = extract_finite_f64(raw, "lr")?;
        let weight_decay = extract_finite_f64(raw, "weight_decay")?;
        let label_smoothing = extract_finite_f64(raw, "label_smoothing")?;
        let trials = extract_json_usize_bounded(raw, "trials", 100_000_000)?;
        let wins_vs_adam = extract_json_usize_bounded(raw, "wins_vs_adam", 100_000_000)?;
        let cumulative_val_gain = extract_finite_f64(raw, "cumulative_val_gain")?;
        let prog_sec = extract_json_bracket_section(raw, "\"program\"", '{', '}')
            .ok_or_else(|| "missing 'program' in EvolvedUpdateRule".to_string())?;
        let program = ExprProgram::from_json(&format!("{{{prog_sec}}}"))?;
        if program.num_inputs != UPDATE_RULE_INPUT_NAMES.len() {
            return Err(format!(
                "EvolvedUpdateRule program expects {} inputs, got {}",
                UPDATE_RULE_INPUT_NAMES.len(),
                program.num_inputs
            ));
        }

        let mut rule = Self {
            id,
            name,
            generation,
            parent_id,
            beta1,
            beta2,
            lr,
            weight_decay,
            label_smoothing,
            program,
            trials,
            wins_vs_adam,
            cumulative_val_gain,
        };
        rule.clamp_bounds();
        Ok(rule)
    }
}

/// Trains `model` using an arbitrary open-ended [`ExprProgram`] update rule, with exact
/// analytical gradients via [`NeuralModel::compute_flat_loss_and_grads_smoothed`], optional
/// EWC quadratic penalties, safe `[-0.5, 0.5]` step clipping, and strict finite best-snapshot rollback.
pub fn train_model_with_expr_rule(
    model: &mut NeuralModel,
    samples: &[Sample],
    steps: usize,
    rule: &EvolvedUpdateRule,
    ewc: Option<&[(&[f64], &[f64], f64)]>,
    seed: u64,
) -> f64 {
    if samples.is_empty() || steps == 0 || model.param_count() == 0 {
        return model.evaluate(samples).loss;
    }

    let mut clean_rule = rule.clone();
    clean_rule.clamp_bounds();
    if clean_rule.program.validate().is_err() {
        return model.evaluate(samples).loss;
    }

    let initial_theta = model.flatten_params();
    let n_params = initial_theta.len();
    let init_loss = model.evaluate(samples).loss;
    let mut best_theta = initial_theta.clone();
    let mut best_loss = if init_loss.is_finite() {
        init_loss
    } else {
        f64::INFINITY
    };

    let mut theta = initial_theta;
    let mut m = vec![0.0; n_params];
    let mut v = vec![0.0; n_params];
    let _rng = Rng::new(seed ^ 0xE797_0001);

    let b1 = clean_rule.beta1;
    let b2 = clean_rule.beta2;

    for step_idx in 0..steps {
        let step_frac = (step_idx as f64) / (steps.max(1) as f64);
        // Gentle cosine annealing factor on effective lr fed into the expression register.
        let cos_mult = 0.30 + 0.70 * 0.5 * (1.0 + (std::f64::consts::PI * step_frac).cos());
        let eff_lr = (clean_rule.lr * cos_mult).max(1e-5);

        let (data_loss, mut flat_grads, is_weight) =
            model.compute_flat_loss_and_grads_smoothed(samples, None, clean_rule.label_smoothing);
        if !data_loss.is_finite() || !flat_grads.iter().all(|g| g.is_finite()) {
            let _ = model.load_flat_params(&best_theta);
            return if best_loss.is_finite() { best_loss } else { init_loss };
        }

        // Optional EWC quadratic gradient regularization.
        if let Some(anchors) = ewc {
            for &(anchor, fisher, lambda) in anchors {
                if anchor.len() == n_params
                    && fisher.len() == n_params
                    && lambda.is_finite()
                    && lambda > 0.0
                {
                    for i in 0..n_params {
                        let f_i = if fisher[i].is_finite() && fisher[i] > 0.0 {
                            fisher[i]
                        } else {
                            0.0
                        };
                        flat_grads[i] += lambda * f_i * (theta[i] - anchor[i]);
                    }
                }
            }
        }

        if data_loss < best_loss && theta.iter().all(|x| x.is_finite()) {
            best_loss = data_loss;
            best_theta.copy_from_slice(&theta);
        }

        // Global L2 gradient clipping at 5.0 and norm computation for expression inputs.
        let grad_norm_raw = flat_grads.iter().map(|g| g * g).sum::<f64>().sqrt();
        if grad_norm_raw.is_finite() && grad_norm_raw > 5.0 {
            let scale = 5.0 / grad_norm_raw;
            for g in &mut flat_grads {
                *g *= scale;
            }
        }
        let grad_norm = grad_norm_raw.min(5.0);
        let param_norm = theta.iter().map(|w| w * w).sum::<f64>().sqrt().min(100.0);

        let t = (step_idx + 1) as f64;
        let bc1 = (1.0 - b1.powf(t)).max(1e-8);
        let bc2 = (1.0 - b2.powf(t)).max(1e-8);
        let keep = (1.0 - eff_lr * clean_rule.weight_decay).clamp(0.5, 1.0);

        let mut all_finite = true;
        for i in 0..n_params {
            let g = flat_grads[i];
            m[i] = b1 * m[i] + (1.0 - b1) * g;
            v[i] = b2 * v[i] + (1.0 - b2) * g * g;
            let m_hat = m[i] / bc1;
            let v_hat = v[i] / bc2;
            let w = theta[i];

            let inputs = [g, m_hat, v_hat, w, eff_lr, step_frac, grad_norm, param_norm];
            let delta_w = clean_rule.program.eval(&inputs).clamp(-0.5, 0.5);

            let base_w = if is_weight[i] && clean_rule.weight_decay > 0.0 {
                w * keep
            } else {
                w
            };
            let next_w = base_w - delta_w;
            if !next_w.is_finite() || next_w.abs() > 1.0e4 {
                all_finite = false;
                break;
            }
            theta[i] = next_w;
        }

        if !all_finite || model.load_flat_params(&theta).is_err() {
            let _ = model.load_flat_params(&best_theta);
            return if best_loss.is_finite() { best_loss } else { init_loss };
        }
        model.adam_step = model.adam_step.saturating_add(1);
    }

    let final_loss = model.evaluate(samples).loss;
    if final_loss.is_finite() && final_loss <= best_loss {
        final_loss
    } else {
        let _ = model.load_flat_params(&best_theta);
        if best_loss.is_finite() {
            best_loss
        } else {
            model.evaluate(samples).loss
        }
    }
}

// ============================================================================
// Artifact 2: Open-Ended Differentiable Neural Activation + Standalone MLP
// ============================================================================

/// Open-ended differentiable 1D activation function `f(x)` represented as an [`ExprProgram`].
#[derive(Clone, Debug)]
pub struct EvolvedActivationExpr {
    pub id: usize,
    pub name: String,
    pub generation: usize,
    pub parent_id: Option<usize>,
    pub program: ExprProgram,
    pub trials: usize,
    pub wins: usize,
    pub cumulative_val_gain: f64,
}

impl EvolvedActivationExpr {
    /// Swish-like smooth gated activation: `x * sigmoid(x)`.
    pub fn seed_swish_like() -> Self {
        let program = ExprProgram::new(
            1,
            vec![ExprOp::Input(0), ExprOp::Sigmoid(0), ExprOp::Mul(0, 1)],
        )
        .expect("valid seed_swish_like");
        Self {
            id: 0,
            name: "act_swish_expr".to_string(),
            generation: 0,
            parent_id: None,
            program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Mish-like activation: `x * tanh(softplus(x))`.
    pub fn seed_mish_like() -> Self {
        let program = ExprProgram::new(
            1,
            vec![
                ExprOp::Input(0),
                ExprOp::Softplus(0),
                ExprOp::Tanh(1),
                ExprOp::Mul(0, 2),
            ],
        )
        .expect("valid seed_mish_like");
        Self {
            id: 1,
            name: "act_mish_expr".to_string(),
            generation: 0,
            parent_id: Some(0),
            program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Novel periodic-gated smooth activation: `x * sigmoid(x) + 0.15 * sin(x)`.
    pub fn seed_sin_gated() -> Self {
        let program = ExprProgram::new(
            1,
            vec![
                ExprOp::Input(0),
                ExprOp::Sigmoid(0),
                ExprOp::Mul(0, 1),
                ExprOp::Sin(0),
                ExprOp::Const(0.15),
                ExprOp::Mul(3, 4),
                ExprOp::Add(2, 5),
            ],
        )
        .expect("valid seed_sin_gated");
        Self {
            id: 2,
            name: "act_sin_gated_expr".to_string(),
            generation: 0,
            parent_id: Some(0),
            program,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    pub fn formula(&self) -> String {
        self.program.to_formula(&ACTIVATION_INPUT_NAMES)
    }

    #[inline]
    pub fn eval_with_deriv(&self, x: f64) -> (f64, f64) {
        self.program.eval_1d_with_deriv(x)
    }

    pub fn deployment_confidence(&self) -> f64 {
        let denom = (self.trials as f64) + 4.0;
        let shrunk_gain = self.cumulative_val_gain / denom;
        let shrunk_win = (self.wins as f64) / denom;
        let s = shrunk_gain * 3.0 + shrunk_win * 0.65;
        if s.is_finite() { s } else { -1.0 }
    }

    pub fn to_json(&self) -> String {
        let parent_str = match self.parent_id {
            Some(pid) => pid.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation\":{},\"parent_id\":{},\"trials\":{},\"wins\":{},\"cumulative_val_gain\":{:.6},\"program\":{}}}",
            self.id,
            json_escape(&self.name),
            self.generation,
            parent_str,
            self.trials,
            self.wins,
            if self.cumulative_val_gain.is_finite() { self.cumulative_val_gain } else { 0.0 },
            self.program.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_usize_bounded(raw, "id", 1_000_000_000)?;
        let name = extract_json_string_for_key(raw, "name")
            .ok_or_else(|| "missing 'name' in EvolvedActivationExpr".to_string())?;
        let generation = extract_json_usize_bounded(raw, "generation", 100_000_000)?;
        let parent_id = extract_json_optional_usize(raw, "parent_id", 1_000_000_000)?;
        let trials = extract_json_usize_bounded(raw, "trials", 100_000_000)?;
        let wins = extract_json_usize_bounded(raw, "wins", 100_000_000)?.min(trials);
        let cumulative_val_gain = extract_finite_f64(raw, "cumulative_val_gain")?;
        let prog_sec = extract_json_bracket_section(raw, "\"program\"", '{', '}')
            .ok_or_else(|| "missing 'program' in EvolvedActivationExpr".to_string())?;
        let program = ExprProgram::from_json(&format!("{{{prog_sec}}}"))?;
        if program.num_inputs != 1 {
            return Err(format!(
                "EvolvedActivationExpr program expects 1 input, got {}",
                program.num_inputs
            ));
        }
        Ok(Self {
            id,
            name,
            generation,
            parent_id,
            program,
            trials,
            wins,
            cumulative_val_gain,
        })
    }
}

/// Real trainable pure-Rust 2-hidden-layer MLP (`in_dim -> h1(EvolvedAct) -> h2(EvolvedAct) -> num_classes`)
/// using analytical backpropagation with any synthesized [`EvolvedActivationExpr`].
#[derive(Clone, Debug)]
pub struct EvolvedActivationNet {
    pub input_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub num_classes: usize,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
    pub w3: Vec<f64>,
    pub b3: Vec<f64>,
    pub activation: EvolvedActivationExpr,
}

impl EvolvedActivationNet {
    pub fn new(
        input_dim: usize,
        h1: usize,
        h2: usize,
        num_classes: usize,
        activation: EvolvedActivationExpr,
        rng: &mut Rng,
    ) -> Self {
        let d = input_dim.max(1);
        let u1 = h1.clamp(2, 64);
        let u2 = h2.clamp(2, 64);
        let k = num_classes.max(2);

        let s1 = (2.0 / (d + u1) as f64).sqrt();
        let s2 = (2.0 / (u1 + u2) as f64).sqrt();
        let s3 = (2.0 / (u2 + k) as f64).sqrt();

        let w1 = (0..u1 * d).map(|_| rng.normal() * s1).collect();
        let b1 = vec![0.0; u1];
        let w2 = (0..u2 * u1).map(|_| rng.normal() * s2).collect();
        let b2 = vec![0.0; u2];
        let w3 = (0..k * u2).map(|_| rng.normal() * s3).collect();
        let b3 = vec![0.0; k];

        Self {
            input_dim: d,
            h1: u1,
            h2: u2,
            num_classes: k,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            activation,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len() + self.w3.len() + self.b3.len()
    }

    pub fn flatten_params(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.param_count());
        flat.extend_from_slice(&self.w1);
        flat.extend_from_slice(&self.b1);
        flat.extend_from_slice(&self.w2);
        flat.extend_from_slice(&self.b2);
        flat.extend_from_slice(&self.w3);
        flat.extend_from_slice(&self.b3);
        flat
    }

    pub fn load_flat_params(&mut self, flat: &[f64]) -> Result<(), String> {
        if flat.len() != self.param_count() {
            return Err(format!(
                "EvolvedActivationNet param length mismatch: expected {}, got {}",
                self.param_count(),
                flat.len()
            ));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("EvolvedActivationNet cannot load non-finite parameters".to_string());
        }
        let mut off = 0;
        let copy_slice = |dst: &mut [f64], off: &mut usize| {
            let n = dst.len();
            dst.copy_from_slice(&flat[*off..*off + n]);
            *off += n;
        };
        copy_slice(&mut self.w1, &mut off);
        copy_slice(&mut self.b1, &mut off);
        copy_slice(&mut self.w2, &mut off);
        copy_slice(&mut self.b2, &mut off);
        copy_slice(&mut self.w3, &mut off);
        copy_slice(&mut self.b3, &mut off);
        Ok(())
    }

    /// Forward pass returning raw class logits.
    pub fn predict_logits(&self, features: &[f64]) -> Vec<f64> {
        let mut a1 = vec![0.0; self.h1];
        for i in 0..self.h1 {
            let row = i * self.input_dim;
            let mut sum = self.b1[i];
            for j in 0..self.input_dim.min(features.len()) {
                sum += self.w1[row + j] * features[j];
            }
            a1[i] = self.activation.program.eval(&[sum]);
        }

        let mut a2 = vec![0.0; self.h2];
        for i in 0..self.h2 {
            let row = i * self.h1;
            let mut sum = self.b2[i];
            for j in 0..self.h1 {
                sum += self.w2[row + j] * a1[j];
            }
            a2[i] = self.activation.program.eval(&[sum]);
        }

        let mut logits = vec![0.0; self.num_classes];
        for c in 0..self.num_classes {
            let row = c * self.h2;
            let mut sum = self.b3[c];
            for j in 0..self.h2 {
                sum += self.w3[row + j] * a2[j];
            }
            logits[c] = if sum.is_finite() { sum.clamp(-80.0, 80.0) } else { 0.0 };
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
            let probs = softmax_vec(&logits);
            let pred = argmax_slice(&probs);
            if pred == s.label {
                correct += 1;
            }
            let p_true = probs.get(s.label).copied().unwrap_or(1e-12).max(1e-12);
            loss_sum += -p_true.ln();
        }
        let n = samples.len() as f64;
        (correct as f64 / n, loss_sum / n)
    }

    fn compute_loss_and_grads(
        &self,
        samples: &[Sample],
        label_smoothing: f64,
    ) -> (f64, Vec<f64>, Vec<bool>) {
        let total = self.param_count();
        let mut is_weight = Vec::with_capacity(total);
        is_weight.extend(std::iter::repeat_n(true, self.w1.len()));
        is_weight.extend(std::iter::repeat_n(false, self.b1.len()));
        is_weight.extend(std::iter::repeat_n(true, self.w2.len()));
        is_weight.extend(std::iter::repeat_n(false, self.b2.len()));
        is_weight.extend(std::iter::repeat_n(true, self.w3.len()));
        is_weight.extend(std::iter::repeat_n(false, self.b3.len()));

        if samples.is_empty() {
            return (0.0, vec![0.0; total], is_weight);
        }

        let mut dw1 = vec![0.0; self.w1.len()];
        let mut db1 = vec![0.0; self.b1.len()];
        let mut dw2 = vec![0.0; self.w2.len()];
        let mut db2 = vec![0.0; self.b2.len()];
        let mut dw3 = vec![0.0; self.w3.len()];
        let mut db3 = vec![0.0; self.b3.len()];

        let eps = finite_clamp(label_smoothing, 0.0, 0.20, 0.0);
        let k_f = self.num_classes as f64;
        let smooth_other = eps / k_f;
        let smooth_true = (1.0 - eps) + smooth_other;

        let mut a1 = vec![0.0; self.h1];
        let mut d1_act = vec![0.0; self.h1];
        let mut a2 = vec![0.0; self.h2];
        let mut d2_act = vec![0.0; self.h2];
        let mut logits = vec![0.0; self.num_classes];
        let mut d_a2 = vec![0.0; self.h2];
        let mut d_a1 = vec![0.0; self.h1];

        let mut loss_sum = 0.0;
        let inv_n = 1.0 / (samples.len() as f64);

        for s in samples {
            // Forward layer 1
            for i in 0..self.h1 {
                let row = i * self.input_dim;
                let mut z = self.b1[i];
                for j in 0..self.input_dim.min(s.features.len()) {
                    z += self.w1[row + j] * s.features[j];
                }
                let (y, dy) = self.activation.eval_with_deriv(z);
                a1[i] = y;
                d1_act[i] = dy;
            }

            // Forward layer 2
            for i in 0..self.h2 {
                let row = i * self.h1;
                let mut z = self.b2[i];
                for j in 0..self.h1 {
                    z += self.w2[row + j] * a1[j];
                }
                let (y, dy) = self.activation.eval_with_deriv(z);
                a2[i] = y;
                d2_act[i] = dy;
            }

            // Forward output head
            for c in 0..self.num_classes {
                let row = c * self.h2;
                let mut z = self.b3[c];
                for j in 0..self.h2 {
                    z += self.w3[row + j] * a2[j];
                }
                logits[c] = if z.is_finite() { z.clamp(-80.0, 80.0) } else { 0.0 };
            }

            let probs = softmax_vec(&logits);
            for (c, &p) in probs.iter().enumerate() {
                let target = if c == s.label {
                    smooth_true
                } else {
                    smooth_other
                };
                loss_sum += -target * p.max(1e-12).ln();
            }

            // Backprop output head
            for v in &mut d_a2 {
                *v = 0.0;
            }
            for c in 0..self.num_classes {
                let target = if c == s.label {
                    smooth_true
                } else {
                    smooth_other
                };
                let d_logit = (probs[c] - target) * inv_n;
                db3[c] += d_logit;
                let row = c * self.h2;
                for j in 0..self.h2 {
                    dw3[row + j] += d_logit * a2[j];
                    d_a2[j] += d_logit * self.w3[row + j];
                }
            }

            // Backprop layer 2
            for v in &mut d_a1 {
                *v = 0.0;
            }
            for i in 0..self.h2 {
                let d_z2 = d_a2[i] * d2_act[i];
                db2[i] += d_z2;
                let row = i * self.h1;
                for j in 0..self.h1 {
                    dw2[row + j] += d_z2 * a1[j];
                    d_a1[j] += d_z2 * self.w2[row + j];
                }
            }

            // Backprop layer 1
            for i in 0..self.h1 {
                let d_z1 = d_a1[i] * d1_act[i];
                db1[i] += d_z1;
                let row = i * self.input_dim;
                for j in 0..self.input_dim.min(s.features.len()) {
                    dw1[row + j] += d_z1 * s.features[j];
                }
            }
        }

        let mut grads = Vec::with_capacity(total);
        grads.extend_from_slice(&dw1);
        grads.extend_from_slice(&db1);
        grads.extend_from_slice(&dw2);
        grads.extend_from_slice(&db2);
        grads.extend_from_slice(&dw3);
        grads.extend_from_slice(&db3);
        (loss_sum * inv_n, grads, is_weight)
    }

    /// Trains with analytical backprop + AdamW and best-snapshot finite rollback.
    pub fn train_adam(&mut self, samples: &[Sample], steps: usize, lr: f64, weight_decay: f64) -> f64 {
        let mut rule = EvolvedUpdateRule::seed_adam_like();
        rule.lr = finite_clamp(lr, 1e-4, 0.12, 0.025);
        rule.weight_decay = finite_clamp(weight_decay, 0.0, 0.04, 5e-4);
        rule.label_smoothing = 0.01;
        self.train_with_expr_rule(samples, steps, &rule)
    }

    /// Trains with analytical backprop + an open-ended [`EvolvedUpdateRule`] and rollback safety.
    pub fn train_with_expr_rule(
        &mut self,
        samples: &[Sample],
        steps: usize,
        rule: &EvolvedUpdateRule,
    ) -> f64 {
        if samples.is_empty() || steps == 0 {
            return self.evaluate(samples).1;
        }
        let mut clean_rule = rule.clone();
        clean_rule.clamp_bounds();
        if clean_rule.program.validate().is_err() {
            return self.evaluate(samples).1;
        }

        let mut theta = self.flatten_params();
        let n_params = theta.len();
        let init_loss = self.evaluate(samples).1;
        let mut best_theta = theta.clone();
        let mut best_loss = if init_loss.is_finite() {
            init_loss
        } else {
            f64::INFINITY
        };

        let mut m = vec![0.0; n_params];
        let mut v = vec![0.0; n_params];
        let b1 = clean_rule.beta1;
        let b2 = clean_rule.beta2;

        for step_idx in 0..steps {
            let step_frac = (step_idx as f64) / (steps.max(1) as f64);
            let cos_mult = 0.30 + 0.70 * 0.5 * (1.0 + (std::f64::consts::PI * step_frac).cos());
            let eff_lr = (clean_rule.lr * cos_mult).max(1e-5);

            let (loss, mut grads, is_weight) =
                self.compute_loss_and_grads(samples, clean_rule.label_smoothing);
            if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
                let _ = self.load_flat_params(&best_theta);
                return if best_loss.is_finite() { best_loss } else { init_loss };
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
            let keep = (1.0 - eff_lr * clean_rule.weight_decay).clamp(0.5, 1.0);

            let mut ok = true;
            for i in 0..n_params {
                let g = grads[i];
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                let inputs = [
                    g,
                    m[i] / bc1,
                    v[i] / bc2,
                    theta[i],
                    eff_lr,
                    step_frac,
                    grad_norm,
                    param_norm,
                ];
                let delta_w = clean_rule.program.eval(&inputs).clamp(-0.5, 0.5);
                let base_w = if is_weight[i] && clean_rule.weight_decay > 0.0 {
                    theta[i] * keep
                } else {
                    theta[i]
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
                return if best_loss.is_finite() { best_loss } else { init_loss };
            }
        }

        let final_loss = self.evaluate(samples).1;
        if final_loss.is_finite() && final_loss <= best_loss {
            final_loss
        } else {
            let _ = self.load_flat_params(&best_theta);
            if best_loss.is_finite() {
                best_loss
            } else {
                self.evaluate(samples).1
            }
        }
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"input_dim\":{},\"h1\":{},\"h2\":{},\"num_classes\":{},\"w1\":[{}],\"b1\":[{}],\"w2\":[{}],\"b2\":[{}],\"w3\":[{}],\"b3\":[{}],\"activation\":{}}}",
            self.input_dim,
            self.h1,
            self.h2,
            self.num_classes,
            fmt_f64_slice(&self.w1),
            fmt_f64_slice(&self.b1),
            fmt_f64_slice(&self.w2),
            fmt_f64_slice(&self.b2),
            fmt_f64_slice(&self.w3),
            fmt_f64_slice(&self.b3),
            self.activation.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let input_dim = extract_json_usize_bounded(raw, "input_dim", 256)?;
        let h1 = extract_json_usize_bounded(raw, "h1", 128)?;
        let h2 = extract_json_usize_bounded(raw, "h2", 128)?;
        let num_classes = extract_json_usize_bounded(raw, "num_classes", 64)?;
        if input_dim == 0 || h1 == 0 || h2 == 0 || num_classes < 2 {
            return Err("invalid EvolvedActivationNet dimensions".to_string());
        }

        let w1 = extract_json_f64_array(raw, "\"w1\"")
            .ok_or_else(|| "missing 'w1' in EvolvedActivationNet".to_string())?;
        let b1 = extract_json_f64_array(raw, "\"b1\"")
            .ok_or_else(|| "missing 'b1' in EvolvedActivationNet".to_string())?;
        let w2 = extract_json_f64_array(raw, "\"w2\"")
            .ok_or_else(|| "missing 'w2' in EvolvedActivationNet".to_string())?;
        let b2 = extract_json_f64_array(raw, "\"b2\"")
            .ok_or_else(|| "missing 'b2' in EvolvedActivationNet".to_string())?;
        let w3 = extract_json_f64_array(raw, "\"w3\"")
            .ok_or_else(|| "missing 'w3' in EvolvedActivationNet".to_string())?;
        let b3 = extract_json_f64_array(raw, "\"b3\"")
            .ok_or_else(|| "missing 'b3' in EvolvedActivationNet".to_string())?;

        if w1.len() != h1 * input_dim
            || b1.len() != h1
            || w2.len() != h2 * h1
            || b2.len() != h2
            || w3.len() != num_classes * h2
            || b3.len() != num_classes
        {
            return Err("EvolvedActivationNet weight tensor shape mismatch".to_string());
        }

        let act_sec = extract_json_bracket_section(raw, "\"activation\"", '{', '}')
            .ok_or_else(|| "missing 'activation' in EvolvedActivationNet".to_string())?;
        let activation = EvolvedActivationExpr::from_json(&format!("{{{act_sec}}}"))?;

        Ok(Self {
            input_dim,
            h1,
            h2,
            num_classes,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            activation,
        })
    }
}

// ============================================================================
// Artifact 3: Self-Improving Evolutionary Engine Policy (`EngineSelectionExpr`)
// ============================================================================

/// Self-evolving evolutionary parent/operator selection equation over 6 inputs:
/// `["win_rate", "mean_gain", "trials_norm", "log_total", "cost_ratio", "recency"] -> priority`.
#[derive(Clone, Debug)]
pub struct EngineSelectionExpr {
    pub id: usize,
    pub name: String,
    pub generation: usize,
    pub parent_id: Option<usize>,
    pub program: ExprProgram,
    pub trials: usize,
    pub wins: usize,
    pub cumulative_velocity: f64,
}

impl EngineSelectionExpr {
    /// Seeded UCB1-like priority equation:
    /// `0.55*win_rate + 0.45*tanh(5*mean_gain) + 1.15*sqrt(|log_total / (trials_norm + 0.05)|) - 0.08*cost_ratio + 0.05*recency`.
    pub fn seed_ucb1_like() -> Self {
        let program = ExprProgram::new(
            6,
            vec![
                ExprOp::Input(0),      // r0 = win_rate
                ExprOp::Const(0.55),   // r1 = 0.55
                ExprOp::Mul(0, 1),     // r2 = 0.55 * win_rate
                ExprOp::Input(1),      // r3 = mean_gain
                ExprOp::Const(5.0),    // r4 = 5.0
                ExprOp::Mul(3, 4),     // r5 = 5 * mean_gain
                ExprOp::Tanh(5),       // r6 = tanh(5 * mean_gain)
                ExprOp::Const(0.45),   // r7 = 0.45
                ExprOp::Mul(6, 7),     // r8 = 0.45 * tanh(5*mean_gain)
                ExprOp::Add(2, 8),     // r9 = exploit
                ExprOp::Input(3),      // r10 = log_total
                ExprOp::Input(2),      // r11 = trials_norm
                ExprOp::Const(0.05),   // r12 = 0.05
                ExprOp::Add(11, 12),   // r13 = trials_norm + 0.05
                ExprOp::SafeDiv(10, 13), // r14 = log_total / (trials_norm + 0.05)
                ExprOp::SqrtAbs(14),   // r15 = sqrt(...)
                ExprOp::Const(1.15),   // r16 = 1.15
                ExprOp::Mul(15, 16),   // r17 = explore
                ExprOp::Add(9, 17),    // r18 = exploit + explore
                ExprOp::Input(4),      // r19 = cost_ratio
                ExprOp::Const(0.08),   // r20 = 0.08
                ExprOp::Mul(19, 20),   // r21 = 0.08 * cost_ratio
                ExprOp::Sub(18, 21),   // r22 = ucb - cost_pen
            ],
        )
        .expect("valid seed_ucb1_like");
        Self {
            id: 0,
            name: "select_ucb1_expr".to_string(),
            generation: 0,
            parent_id: None,
            program,
            trials: 0,
            wins: 0,
            cumulative_velocity: 0.0,
        }
    }

    /// Recency-boosted Thompson/UCB hybrid policy emphasizing recent momentum.
    pub fn seed_recency_momentum() -> Self {
        let program = ExprProgram::new(
            6,
            vec![
                ExprOp::Input(0),      // r0 = win_rate
                ExprOp::Input(1),      // r1 = mean_gain
                ExprOp::Tanh(1),       // r2 = tanh(mean_gain)
                ExprOp::Add(0, 2),     // r3 = win_rate + tanh(mean_gain)
                ExprOp::Input(5),      // r4 = recency
                ExprOp::Const(0.35),   // r5 = 0.35
                ExprOp::Mul(4, 5),     // r6 = 0.35 * recency
                ExprOp::Add(3, 6),     // r7 = base + recency_boost
                ExprOp::Input(3),      // r8 = log_total
                ExprOp::Input(2),      // r9 = trials_norm
                ExprOp::Const(0.1),    // r10 = 0.1
                ExprOp::Add(9, 10),    // r11 = trials_norm + 0.1
                ExprOp::SafeDiv(8, 11),// r12
                ExprOp::SqrtAbs(12),   // r13 = explore
                ExprOp::Add(7, 13),    // r14
                ExprOp::Input(4),      // r15 = cost_ratio
                ExprOp::Const(0.05),   // r16 = 0.05
                ExprOp::Mul(15, 16),   // r17
                ExprOp::Sub(14, 17),   // r18
            ],
        )
        .expect("valid seed_recency_momentum");
        Self {
            id: 1,
            name: "select_recency_momentum".to_string(),
            generation: 0,
            parent_id: Some(0),
            program,
            trials: 0,
            wins: 0,
            cumulative_velocity: 0.0,
        }
    }

    pub fn formula(&self) -> String {
        self.program.to_formula(&SELECTION_INPUT_NAMES)
    }

    /// Evaluates the evolved selection policy priority score directly from normalized telemetry.
    #[inline]
    pub fn score(
        &self,
        win_rate: f64,
        mean_gain: f64,
        trials_norm: f64,
        log_total: f64,
        cost_ratio: f64,
        recency: f64,
    ) -> f64 {
        let inputs = [
            finite_clamp(win_rate, 0.0, 1.0, 0.0),
            finite_clamp(mean_gain, -1.0, 1.0, 0.0),
            finite_clamp(trials_norm, 0.0, 10.0, 0.0),
            finite_clamp(log_total, 0.0, 20.0, 0.0),
            finite_clamp(cost_ratio, 0.0, 10.0, 1.0),
            finite_clamp(recency, 0.0, 1.0, 0.5),
        ];
        self.program.eval(&inputs)
    }

    /// Convenience scorer translating raw trial counters into the 6 policy inputs.
    pub fn score_candidate(
        &self,
        trials: usize,
        wins: usize,
        cumulative_gain: f64,
        total_trials: usize,
        cost_ratio: f64,
        recency: f64,
    ) -> f64 {
        if trials == 0 {
            return 3.0 + finite_clamp(recency, 0.0, 1.0, 0.5) * 0.25;
        }
        let n = trials as f64;
        let win_rate = (wins as f64) / n;
        let mean_gain = (cumulative_gain / n).clamp(-1.0, 1.0);
        let trials_norm = n / (total_trials.max(1) as f64);
        let log_total = (total_trials.max(1) as f64).ln().max(0.0);
        self.score(win_rate, mean_gain, trials_norm, log_total, cost_ratio, recency)
    }

    pub fn deployment_confidence(&self) -> f64 {
        let denom = (self.trials as f64) + 3.0;
        let shrunk_vel = self.cumulative_velocity / denom;
        let shrunk_win = (self.wins as f64) / denom;
        let s = shrunk_vel * 3.0 + shrunk_win * 0.65;
        if s.is_finite() { s } else { -1.0 }
    }

    pub fn to_json(&self) -> String {
        let parent_str = match self.parent_id {
            Some(pid) => pid.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":{},\"name\":\"{}\",\"generation\":{},\"parent_id\":{},\"trials\":{},\"wins\":{},\"cumulative_velocity\":{:.6},\"program\":{}}}",
            self.id,
            json_escape(&self.name),
            self.generation,
            parent_str,
            self.trials,
            self.wins,
            if self.cumulative_velocity.is_finite() { self.cumulative_velocity } else { 0.0 },
            self.program.to_json(),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_usize_bounded(raw, "id", 1_000_000_000)?;
        let name = extract_json_string_for_key(raw, "name")
            .ok_or_else(|| "missing 'name' in EngineSelectionExpr".to_string())?;
        let generation = extract_json_usize_bounded(raw, "generation", 100_000_000)?;
        let parent_id = extract_json_optional_usize(raw, "parent_id", 1_000_000_000)?;
        let trials = extract_json_usize_bounded(raw, "trials", 100_000_000)?;
        let wins = extract_json_usize_bounded(raw, "wins", 100_000_000)?.min(trials);
        let cumulative_velocity = extract_finite_f64(raw, "cumulative_velocity")?;
        let prog_sec = extract_json_bracket_section(raw, "\"program\"", '{', '}')
            .ok_or_else(|| "missing 'program' in EngineSelectionExpr".to_string())?;
        let program = ExprProgram::from_json(&format!("{{{prog_sec}}}"))?;
        if program.num_inputs != SELECTION_INPUT_NAMES.len() {
            return Err(format!(
                "EngineSelectionExpr program expects {} inputs, got {}",
                SELECTION_INPUT_NAMES.len(),
                program.num_inputs
            ));
        }
        Ok(Self {
            id,
            name,
            generation,
            parent_id,
            program,
            trials,
            wins,
            cumulative_velocity,
        })
    }
}

// ============================================================================
// Persistent Open-Ended Symbolic Engine Archive (`ExprEngineArchive`)
// ============================================================================

/// Persistent archive holding open-ended evolved optimizer equations, differentiable
/// activations, and self-improving evolutionary engine selection policies (each capped `<= 16`).
#[derive(Clone, Debug)]
pub struct ExprEngineArchive {
    pub update_rules: Vec<EvolvedUpdateRule>,
    pub activations: Vec<EvolvedActivationExpr>,
    pub selection_policies: Vec<EngineSelectionExpr>,
    pub max_capacity: usize,
    pub next_rule_id: usize,
    pub next_act_id: usize,
    pub next_policy_id: usize,
    pub total_rules_invented: usize,
    pub total_acts_invented: usize,
    pub total_policies_invented: usize,
}

impl ExprEngineArchive {
    pub fn new_seeded() -> Self {
        Self {
            update_rules: vec![
                EvolvedUpdateRule::seed_adam_like(),
                EvolvedUpdateRule::seed_sign_momentum_like(),
                EvolvedUpdateRule::seed_trust_ratio_like(),
            ],
            activations: vec![
                EvolvedActivationExpr::seed_swish_like(),
                EvolvedActivationExpr::seed_mish_like(),
                EvolvedActivationExpr::seed_sin_gated(),
            ],
            selection_policies: vec![
                EngineSelectionExpr::seed_ucb1_like(),
                EngineSelectionExpr::seed_recency_momentum(),
            ],
            max_capacity: MAX_ARCHIVE_CAPACITY,
            next_rule_id: 3,
            next_act_id: 3,
            next_policy_id: 2,
            total_rules_invented: 0,
            total_acts_invented: 0,
            total_policies_invented: 0,
        }
    }

    pub fn best_update_rule(&self) -> EvolvedUpdateRule {
        let multi: Vec<&EvolvedUpdateRule> =
            self.update_rules.iter().filter(|r| r.trials >= 2).collect();
        let pool: Vec<&EvolvedUpdateRule> = if !multi.is_empty() {
            multi
        } else {
            self.update_rules.iter().collect()
        };
        pool.into_iter()
            .max_by(|a, b| {
                a.deployment_confidence()
                    .partial_cmp(&b.deployment_confidence())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
            .unwrap_or_else(EvolvedUpdateRule::seed_adam_like)
    }

    pub fn best_activation(&self) -> EvolvedActivationExpr {
        let multi: Vec<&EvolvedActivationExpr> =
            self.activations.iter().filter(|a| a.trials >= 2).collect();
        let pool: Vec<&EvolvedActivationExpr> = if !multi.is_empty() {
            multi
        } else {
            self.activations.iter().collect()
        };
        pool.into_iter()
            .max_by(|a, b| {
                a.deployment_confidence()
                    .partial_cmp(&b.deployment_confidence())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
            .unwrap_or_else(EvolvedActivationExpr::seed_swish_like)
    }

    pub fn best_selection_policy(&self) -> EngineSelectionExpr {
        let multi: Vec<&EngineSelectionExpr> = self
            .selection_policies
            .iter()
            .filter(|p| p.trials >= 2)
            .collect();
        let pool: Vec<&EngineSelectionExpr> = if !multi.is_empty() {
            multi
        } else {
            self.selection_policies.iter().collect()
        };
        pool.into_iter()
            .max_by(|a, b| {
                a.deployment_confidence()
                    .partial_cmp(&b.deployment_confidence())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
            .unwrap_or_else(EngineSelectionExpr::seed_ucb1_like)
    }

    /// Selects a parent update rule using the archive's own best evolved [`EngineSelectionExpr`].
    pub fn select_update_rule(&self, current_generation: usize, rng: &mut Rng) -> EvolvedUpdateRule {
        if self.update_rules.is_empty() {
            return EvolvedUpdateRule::seed_adam_like();
        }
        let policy = self.best_selection_policy();
        let total: usize = self
            .update_rules
            .iter()
            .fold(0usize, |acc, r| acc.saturating_add(r.trials));
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (i, r) in self.update_rules.iter().enumerate() {
            let recency = if current_generation == 0 {
                1.0
            } else {
                (r.generation as f64 / current_generation as f64).clamp(0.0, 1.0)
            };
            let cost_ratio = (r.program.ops.len() as f64) / 8.0;
            let sc = policy.score_candidate(
                r.trials,
                r.wins_vs_adam,
                r.cumulative_val_gain,
                total,
                cost_ratio,
                recency,
            ) + rng.uniform(0.0, 1e-3);
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        self.update_rules[best_idx].clone()
    }

    /// Invents a brand-new symbolic [`EvolvedUpdateRule`] via self-selected parent crossover & DAG mutation.
    pub fn invent_update_rule(&mut self, generation: usize, rng: &mut Rng) -> EvolvedUpdateRule {
        let p1 = self.select_update_rule(generation, rng);
        let prog = if self.update_rules.len() >= 2 && rng.next_f64() < 0.50 {
            let p2 = &self.update_rules[rng.usize_range(self.update_rules.len())];
            p1.program.crossover(&p2.program, rng).mutate(rng)
        } else {
            p1.program.mutate(rng)
        };

        let id = self.next_rule_id;
        self.next_rule_id = self.next_rule_id.saturating_add(1);
        let mut child = EvolvedUpdateRule {
            id,
            name: format!("expr_opt_g{generation}_{id}"),
            generation,
            parent_id: Some(p1.id),
            beta1: p1.beta1 + rng.uniform(-0.05, 0.04),
            beta2: p1.beta2 + rng.uniform(-0.015, 0.008),
            lr: p1.lr * (rng.uniform(-0.35, 0.35)).exp(),
            weight_decay: (p1.weight_decay.max(1e-5)) * (rng.uniform(-0.8, 0.8)).exp(),
            label_smoothing: if rng.next_f64() < 0.3 {
                0.0
            } else {
                p1.label_smoothing + rng.uniform(-0.02, 0.02)
            },
            program: prog,
            trials: 0,
            wins_vs_adam: 0,
            cumulative_val_gain: 0.0,
        };
        child.clamp_bounds();
        child
    }

    /// Invents a brand-new differentiable [`EvolvedActivationExpr`] outside closed activation enums.
    pub fn invent_activation(&mut self, generation: usize, rng: &mut Rng) -> EvolvedActivationExpr {
        let p1 = if self.activations.is_empty() {
            EvolvedActivationExpr::seed_swish_like()
        } else {
            let idx = rng.usize_range(self.activations.len());
            self.activations[idx].clone()
        };
        let prog = if self.activations.len() >= 2 && rng.next_f64() < 0.45 {
            let p2 = &self.activations[rng.usize_range(self.activations.len())];
            p1.program.crossover(&p2.program, rng).mutate(rng)
        } else {
            p1.program.mutate(rng)
        };

        let id = self.next_act_id;
        self.next_act_id = self.next_act_id.saturating_add(1);
        EvolvedActivationExpr {
            id,
            name: format!("expr_act_g{generation}_{id}"),
            generation,
            parent_id: Some(p1.id),
            program: prog,
            trials: 0,
            wins: 0,
            cumulative_val_gain: 0.0,
        }
    }

    /// Invents a brand-new self-evolving [`EngineSelectionExpr`] policy.
    pub fn invent_selection_policy(
        &mut self,
        generation: usize,
        rng: &mut Rng,
    ) -> EngineSelectionExpr {
        let p1 = if self.selection_policies.is_empty() {
            EngineSelectionExpr::seed_ucb1_like()
        } else {
            let idx = rng.usize_range(self.selection_policies.len());
            self.selection_policies[idx].clone()
        };
        let prog = if self.selection_policies.len() >= 2 && rng.next_f64() < 0.45 {
            let p2 = &self.selection_policies[rng.usize_range(self.selection_policies.len())];
            p1.program.crossover(&p2.program, rng).mutate(rng)
        } else {
            p1.program.mutate(rng)
        };

        let id = self.next_policy_id;
        self.next_policy_id = self.next_policy_id.saturating_add(1);
        EngineSelectionExpr {
            id,
            name: format!("expr_sel_g{generation}_{id}"),
            generation,
            parent_id: Some(p1.id),
            program: prog,
            trials: 0,
            wins: 0,
            cumulative_velocity: 0.0,
        }
    }

    /// Records empirical outcome for an update rule, admits novel winners, and enforces cap `<= 16`.
    pub fn record_update_rule(
        &mut self,
        mut rule: EvolvedUpdateRule,
        beat_adam: bool,
        val_gain: f64,
    ) -> bool {
        let gain = if val_gain.is_finite() { val_gain } else { 0.0 };
        if let Some(existing) = self.update_rules.iter_mut().find(|r| r.id == rule.id) {
            existing.trials = existing.trials.saturating_add(1);
            if beat_adam {
                existing.wins_vs_adam = existing.wins_vs_adam.saturating_add(1);
            }
            existing.cumulative_val_gain += gain;
            existing.clamp_bounds();
            return beat_adam;
        }

        if rule.program.validate().is_err() {
            return false;
        }
        let formula = rule.formula();
        if let Some(dup) = self.update_rules.iter_mut().find(|r| r.formula() == formula) {
            dup.trials = dup.trials.saturating_add(1);
            if beat_adam {
                dup.wins_vs_adam = dup.wins_vs_adam.saturating_add(1);
            }
            dup.cumulative_val_gain += gain;
            dup.clamp_bounds();
            return false;
        }

        let cap = self.max_capacity.clamp(4, MAX_ARCHIVE_CAPACITY);
        let should_admit = beat_adam || gain > 1e-4 || (self.update_rules.len() < cap && gain >= -0.02);
        if !should_admit {
            return false;
        }

        rule.clamp_bounds();
        rule.trials = 1;
        rule.wins_vs_adam = usize::from(beat_adam);
        rule.cumulative_val_gain = gain;
        if rule.id >= self.next_rule_id {
            self.next_rule_id = rule.id.saturating_add(1);
        }
        self.update_rules.push(rule);
        self.total_rules_invented = self.total_rules_invented.saturating_add(1);

        while self.update_rules.len() > cap {
            if let Some(victim) = self
                .update_rules
                .iter()
                .enumerate()
                .filter(|(_, r)| r.id != 0)
                .min_by(|(_, a), (_, b)| {
                    a.deployment_confidence()
                        .partial_cmp(&b.deployment_confidence())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx)
            {
                self.update_rules.remove(victim);
            } else {
                break;
            }
        }
        true
    }

    /// Records empirical outcome for a synthesized activation, admits winners, and enforces cap `<= 16`.
    pub fn record_activation(
        &mut self,
        mut act: EvolvedActivationExpr,
        won: bool,
        val_gain: f64,
    ) -> bool {
        let gain = if val_gain.is_finite() { val_gain } else { 0.0 };
        if let Some(existing) = self.activations.iter_mut().find(|a| a.id == act.id) {
            existing.trials = existing.trials.saturating_add(1);
            if won {
                existing.wins = existing.wins.saturating_add(1);
            }
            existing.cumulative_val_gain += gain;
            return won;
        }

        if act.program.validate().is_err() || act.program.num_inputs != 1 {
            return false;
        }
        let formula = act.formula();
        if let Some(dup) = self.activations.iter_mut().find(|a| a.formula() == formula) {
            dup.trials = dup.trials.saturating_add(1);
            if won {
                dup.wins = dup.wins.saturating_add(1);
            }
            dup.cumulative_val_gain += gain;
            return false;
        }

        let cap = self.max_capacity.clamp(4, MAX_ARCHIVE_CAPACITY);
        let should_admit = won || gain > 1e-4 || (self.activations.len() < cap && gain >= -0.02);
        if !should_admit {
            return false;
        }

        act.trials = 1;
        act.wins = usize::from(won);
        act.cumulative_val_gain = gain;
        if act.id >= self.next_act_id {
            self.next_act_id = act.id.saturating_add(1);
        }
        self.activations.push(act);
        self.total_acts_invented = self.total_acts_invented.saturating_add(1);

        while self.activations.len() > cap {
            if let Some(victim) = self
                .activations
                .iter()
                .enumerate()
                .filter(|(_, a)| a.id != 0)
                .min_by(|(_, a), (_, b)| {
                    a.deployment_confidence()
                        .partial_cmp(&b.deployment_confidence())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx)
            {
                self.activations.remove(victim);
            } else {
                break;
            }
        }
        true
    }

    /// Records empirical inner-validation promotion velocity for an [`EngineSelectionExpr`].
    pub fn record_selection_policy(
        &mut self,
        mut policy: EngineSelectionExpr,
        won: bool,
        velocity_gain: f64,
    ) -> bool {
        let vel = if velocity_gain.is_finite() {
            velocity_gain
        } else {
            0.0
        };
        if let Some(existing) = self.selection_policies.iter_mut().find(|p| p.id == policy.id) {
            existing.trials = existing.trials.saturating_add(1);
            if won {
                existing.wins = existing.wins.saturating_add(1);
            }
            existing.cumulative_velocity += vel;
            return won;
        }

        if policy.program.validate().is_err() || policy.program.num_inputs != SELECTION_INPUT_NAMES.len() {
            return false;
        }
        let formula = policy.formula();
        if let Some(dup) = self
            .selection_policies
            .iter_mut()
            .find(|p| p.formula() == formula)
        {
            dup.trials = dup.trials.saturating_add(1);
            if won {
                dup.wins = dup.wins.saturating_add(1);
            }
            dup.cumulative_velocity += vel;
            return false;
        }

        let cap = self.max_capacity.clamp(4, MAX_ARCHIVE_CAPACITY);
        let should_admit = won || vel > 1e-4 || (self.selection_policies.len() < cap && vel >= -0.02);
        if !should_admit {
            return false;
        }

        policy.trials = 1;
        policy.wins = usize::from(won);
        policy.cumulative_velocity = vel;
        if policy.id >= self.next_policy_id {
            self.next_policy_id = policy.id.saturating_add(1);
        }
        self.selection_policies.push(policy);
        self.total_policies_invented = self.total_policies_invented.saturating_add(1);

        while self.selection_policies.len() > cap {
            if let Some(victim) = self
                .selection_policies
                .iter()
                .enumerate()
                .filter(|(_, p)| p.id != 0)
                .min_by(|(_, a), (_, b)| {
                    a.deployment_confidence()
                        .partial_cmp(&b.deployment_confidence())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx)
            {
                self.selection_policies.remove(victim);
            } else {
                break;
            }
        }
        true
    }

    pub fn to_json(&self) -> String {
        let rules: Vec<String> = self.update_rules.iter().map(|r| r.to_json()).collect();
        let acts: Vec<String> = self.activations.iter().map(|a| a.to_json()).collect();
        let pols: Vec<String> = self.selection_policies.iter().map(|p| p.to_json()).collect();
        format!(
            "{{\n  \"max_capacity\": {},\n  \"next_rule_id\": {},\n  \"next_act_id\": {},\n  \"next_policy_id\": {},\n  \"total_rules_invented\": {},\n  \"total_acts_invented\": {},\n  \"total_policies_invented\": {},\n  \"update_rules\": [\n    {}\n  ],\n  \"activations\": [\n    {}\n  ],\n  \"selection_policies\": [\n    {}\n  ]\n}}",
            self.max_capacity.clamp(4, MAX_ARCHIVE_CAPACITY),
            self.next_rule_id,
            self.next_act_id,
            self.next_policy_id,
            self.total_rules_invented,
            self.total_acts_invented,
            self.total_policies_invented,
            rules.join(",\n    "),
            acts.join(",\n    "),
            pols.join(",\n    "),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let max_capacity =
            extract_json_usize_bounded(raw, "max_capacity", MAX_ARCHIVE_JSON_ITEMS)?
                .clamp(4, MAX_ARCHIVE_CAPACITY);
        let next_rule_id = extract_json_usize_bounded(raw, "next_rule_id", 1_000_000_000)?;
        let next_act_id = extract_json_usize_bounded(raw, "next_act_id", 1_000_000_000)?;
        let next_policy_id = extract_json_usize_bounded(raw, "next_policy_id", 1_000_000_000)?;
        let total_rules_invented =
            extract_json_usize_bounded(raw, "total_rules_invented", 100_000_000)?;
        let total_acts_invented =
            extract_json_usize_bounded(raw, "total_acts_invented", 100_000_000)?;
        let total_policies_invented =
            extract_json_usize_bounded(raw, "total_policies_invented", 100_000_000)?;

        let rule_sec = extract_json_bracket_section(raw, "\"update_rules\"", '[', ']')
            .ok_or_else(|| "missing 'update_rules' array in ExprEngineArchive".to_string())?;
        let rule_objs = split_top_level_objects(rule_sec);
        if rule_objs.is_empty() || rule_objs.len() > MAX_ARCHIVE_CAPACITY {
            return Err(format!(
                "invalid update_rules count {} in ExprEngineArchive (allowed 1..={MAX_ARCHIVE_CAPACITY})",
                rule_objs.len()
            ));
        }
        let mut update_rules = Vec::with_capacity(rule_objs.len());
        let mut max_r_id = 0usize;
        for obj in rule_objs {
            let r = EvolvedUpdateRule::from_json(obj)?;
            max_r_id = max_r_id.max(r.id);
            update_rules.push(r);
        }

        let act_sec = extract_json_bracket_section(raw, "\"activations\"", '[', ']')
            .ok_or_else(|| "missing 'activations' array in ExprEngineArchive".to_string())?;
        let act_objs = split_top_level_objects(act_sec);
        if act_objs.is_empty() || act_objs.len() > MAX_ARCHIVE_CAPACITY {
            return Err(format!(
                "invalid activations count {} in ExprEngineArchive (allowed 1..={MAX_ARCHIVE_CAPACITY})",
                act_objs.len()
            ));
        }
        let mut activations = Vec::with_capacity(act_objs.len());
        let mut max_a_id = 0usize;
        for obj in act_objs {
            let a = EvolvedActivationExpr::from_json(obj)?;
            max_a_id = max_a_id.max(a.id);
            activations.push(a);
        }

        let pol_sec = extract_json_bracket_section(raw, "\"selection_policies\"", '[', ']')
            .ok_or_else(|| "missing 'selection_policies' array in ExprEngineArchive".to_string())?;
        let pol_objs = split_top_level_objects(pol_sec);
        if pol_objs.is_empty() || pol_objs.len() > MAX_ARCHIVE_CAPACITY {
            return Err(format!(
                "invalid selection_policies count {} in ExprEngineArchive (allowed 1..={MAX_ARCHIVE_CAPACITY})",
                pol_objs.len()
            ));
        }
        let mut selection_policies = Vec::with_capacity(pol_objs.len());
        let mut max_p_id = 0usize;
        for obj in pol_objs {
            let p = EngineSelectionExpr::from_json(obj)?;
            max_p_id = max_p_id.max(p.id);
            selection_policies.push(p);
        }

        Ok(Self {
            update_rules,
            activations,
            selection_policies,
            max_capacity,
            next_rule_id: next_rule_id.max(max_r_id.saturating_add(1)),
            next_act_id: next_act_id.max(max_a_id.saturating_add(1)),
            next_policy_id: next_policy_id.max(max_p_id.saturating_add(1)),
            total_rules_invented,
            total_acts_invented,
            total_policies_invented,
        })
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn softmax_vec(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let mut exps: Vec<f64> = logits
        .iter()
        .map(|&l| (l - max_l).clamp(-60.0, 0.0).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-12);
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

fn argmax_slice(vals: &[f64]) -> usize {
    let mut best_i = 0;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn fmt_f64_slice(vals: &[f64]) -> String {
    vals.iter()
        .map(|&v| {
            let clean = if v.is_finite() { v } else { 0.0 };
            format!("{clean:.8}")
        })
        .collect::<Vec<_>>()
        .join(",")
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

fn extract_json_optional_usize(
    json: &str,
    key: &str,
    max_val: usize,
) -> Result<Option<usize>, String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(after_null) = val.strip_prefix("null") {
                if let Some(next_ch) = after_null.chars().next() {
                    if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                        return Err(format!("invalid null token for '{key}'"));
                    }
                }
                return Ok(None);
            }
            let end = val
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(val.len());
            if end == 0 {
                return Err(format!("invalid optional usize for '{key}'"));
            }
            if let Some(next_ch) = val[end..].chars().next() {
                if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                    return Err(format!("non-integer token for optional usize '{key}'"));
                }
            }
            let parsed = val[..end]
                .parse::<usize>()
                .map_err(|_| format!("overflow for optional usize '{key}'"))?;
            if parsed > max_val {
                return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
            }
            return Ok(Some(parsed));
        }
        search_from = abs;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Dataset, TaskKind};
    use crate::model::{Activation, HyperParams};

    #[test]
    fn expr_program_invariants_mutation_crossover_and_json_roundtrip() {
        let mut rng = Rng::new(2026);
        let base = EvolvedUpdateRule::seed_trust_ratio_like().program;
        assert!(base.validate().is_ok());

        // Cyclic program must fail validation.
        let cyclic = ExprProgram {
            num_inputs: 2,
            ops: vec![ExprOp::Input(0), ExprOp::Add(0, 1)],
        };
        assert!(cyclic.validate().is_err());

        // Oversized program (> 24 ops) must fail validation.
        let oversized = ExprProgram {
            num_inputs: 1,
            ops: vec![ExprOp::Input(0); MAX_EXPR_OPS + 1],
        };
        assert!(oversized.validate().is_err());

        // Mutate & crossover 50 generations and verify invariants & finiteness on extreme inputs.
        let mut cur = base.clone();
        let extreme_inputs = [1e9, -1e9, 0.0, f64::NAN, f64::INFINITY, -0.0, 1e-12, 42.0];
        for _ in 0..50 {
            let m = cur.mutate(&mut rng);
            assert!(m.validate().is_ok());
            assert!(m.ops.len() <= MAX_EXPR_OPS);
            let out = m.eval(&extreme_inputs);
            assert!(out.is_finite() && out.abs() <= REG_CLAMP_LIMIT);

            let c = m.crossover(&base, &mut rng);
            assert!(c.validate().is_ok());
            assert!(c.eval(&extreme_inputs).is_finite());

            let rt = ExprProgram::from_json(&c.to_json()).expect("ExprProgram JSON roundtrip");
            assert_eq!(rt.ops.len(), c.ops.len());
            let test_vec = [0.2, -0.4, 0.09, 0.5, 0.02, 0.3, 1.2, 2.5];
            assert!((rt.eval(&test_vec) - c.eval(&test_vec)).abs() < 1e-12);
            cur = c;
        }
    }

    #[test]
    fn eval_1d_with_deriv_matches_analytic_derivatives() {
        // Test Swish: f(x) = x * sigmoid(x), f'(x) = sig(x) + x * sig(x) * (1 - sig(x))
        let swish = EvolvedActivationExpr::seed_swish_like();
        for &x in &[-3.0, -1.2, -0.3, 0.0, 0.5, 1.7, 3.5] {
            let (y, dy) = swish.eval_with_deriv(x);
            let sig = 1.0 / (1.0 + (-x).exp());
            let expected_y = x * sig;
            let expected_dy = sig + x * sig * (1.0 - sig);
            assert!((y - expected_y).abs() < 1e-10, "y mismatch at x={x}");
            assert!(
                (dy - expected_dy).abs() < 1e-7,
                "dy mismatch at x={x}: got {dy}, expected {expected_dy}"
            );
        }

        // Test novel sin-gated activation derivative against independent wider finite difference.
        let sin_act = EvolvedActivationExpr::seed_sin_gated();
        for &x in &[-2.1, -0.4, 0.8, 2.3] {
            let (_, dy) = sin_act.eval_with_deriv(x);
            let h = 2e-5;
            let num_dy = (sin_act.program.eval(&[x + h]) - sin_act.program.eval(&[x - h])) / (2.0 * h);
            assert!((dy - num_dy).abs() < 1e-6);
        }
    }

    #[test]
    fn train_model_with_expr_rule_reduces_loss_with_seeded_and_mutated_rules() {
        let ds = Dataset::generate(TaskKind::Waveforms, 77);
        let mut rng = Rng::new(77);

        let base_model = NeuralModel::new_seed(
            0,
            ds.input_dim,
            16,
            ds.num_classes,
            Activation::Silu,
            HyperParams::default(),
            &mut rng,
        );
        let init_loss = base_model.evaluate(&ds.train).loss;

        // 1. Seeded Trust-Ratio ExprProgram reduces loss dramatically.
        let mut m1 = base_model.clone();
        let trust_rule = EvolvedUpdateRule::seed_trust_ratio_like();
        let final_loss1 = train_model_with_expr_rule(&mut m1, &ds.train, 55, &trust_rule, None, 11);
        let final_acc1 = m1.evaluate(&ds.test).accuracy;
        assert!(final_loss1.is_finite());
        assert!(
            final_loss1 < init_loss * 0.40 && final_acc1 >= 0.80,
            "expected trust-ratio ExprRule to drop loss cleanly: init={init_loss:.4}, final={final_loss1:.4}, test_acc={:.1}%",
            final_acc1 * 100.0
        );

        // 2. Arbitrary mutated ExprProgram remains strictly finite and never worsens past init_loss.
        let mut arch = ExprEngineArchive::new_seeded();
        for gen in 1..=6 {
            let cand = arch.invent_update_rule(gen, &mut rng);
            let mut mc = base_model.clone();
            let loss_c = train_model_with_expr_rule(&mut mc, &ds.train, 16, &cand, None, 100 + gen as u64);
            assert!(loss_c.is_finite());
            assert!(
                loss_c <= init_loss + 1e-6,
                "rollback guard must ensure mutated ExprRule never explodes loss"
            );
        }
    }

    #[test]
    fn evolved_activation_net_learns_nonlinear_task_and_roundtrips_json() {
        let ds = Dataset::generate(TaskKind::Spirals, 42);
        let mut rng = Rng::new(42);
        // Synthesize a novel activation outside {ReLU, Tanh, GELU, SiLU}.
        let act = EvolvedActivationExpr::seed_sin_gated();
        let mut net = EvolvedActivationNet::new(ds.input_dim, 20, 16, ds.num_classes, act, &mut rng);

        // Verify analytical backprop matches central finite-difference parameter gradients.
        let mini = &ds.train[..8];
        let (_, analytic_grads, _) = net.compute_loss_and_grads(mini, 0.0);
        let base_theta = net.flatten_params();
        let eps = 1e-5;
        for idx in [0usize, 7, 25, base_theta.len() - 1] {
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
                (fd - analytic_grads[idx]).abs() < 1e-4,
                "backprop mismatch at param {idx}: analytic={}, fd={}",
                analytic_grads[idx],
                fd
            );
        }
        net.load_flat_params(&base_theta).unwrap();

        let (init_acc, init_loss) = net.evaluate(&ds.test);
        let mut rule = EvolvedUpdateRule::seed_adam_like();
        rule.lr = 0.042;
        let train_loss = net.train_with_expr_rule(&ds.train, 200, &rule);
        let (final_acc, final_loss) = net.evaluate(&ds.test);

        assert!(train_loss.is_finite() && final_loss.is_finite());
        assert!(
            final_loss < init_loss * 0.45 && final_acc >= 0.80 && final_acc > init_acc + 0.35,
            "EvolvedActivationNet should solve spirals cleanly: init=({:.3},{:.3}) final=({:.3},{:.3})",
            init_acc,
            init_loss,
            final_acc,
            final_loss
        );

        let reloaded = EvolvedActivationNet::from_json(&net.to_json())
            .expect("EvolvedActivationNet JSON roundtrip");
        let (rt_acc, rt_loss) = reloaded.evaluate(&ds.test);
        assert!((rt_acc - final_acc).abs() < 1e-9);
        assert!((rt_loss - final_loss).abs() < 1e-5);
    }

    #[test]
    fn engine_selection_expr_and_archive_json_roundtrip() {
        let mut rng = Rng::new(1337);
        let mut arch = ExprEngineArchive::new_seeded();

        let sel = arch.best_selection_policy();
        let high_score = sel.score_candidate(10, 9, 0.45, 40, 1.0, 0.9);
        let low_score = sel.score_candidate(10, 1, -0.20, 40, 2.0, 0.1);
        assert!(
            high_score > low_score,
            "EngineSelectionExpr must rank high-performing candidates above poor ones ({high_score} vs {low_score})"
        );

        // Invent and record new artifacts across all 3 open-ended categories.
        for g in 1..=5 {
            let r = arch.invent_update_rule(g, &mut rng);
            arch.record_update_rule(r, true, 0.03 * g as f64);

            let a = arch.invent_activation(g, &mut rng);
            arch.record_activation(a, true, 0.02 * g as f64);

            let p = arch.invent_selection_policy(g, &mut rng);
            arch.record_selection_policy(p, true, 0.015 * g as f64);
        }

        assert!(arch.update_rules.len() <= MAX_ARCHIVE_CAPACITY);
        assert!(arch.activations.len() <= MAX_ARCHIVE_CAPACITY);
        assert!(arch.selection_policies.len() <= MAX_ARCHIVE_CAPACITY);

        let json = arch.to_json();
        let reloaded = ExprEngineArchive::from_json(&json).expect("ExprEngineArchive JSON roundtrip");
        assert_eq!(reloaded.update_rules.len(), arch.update_rules.len());
        assert_eq!(reloaded.activations.len(), arch.activations.len());
        assert_eq!(reloaded.selection_policies.len(), arch.selection_policies.len());
        assert_eq!(reloaded.best_update_rule().id, arch.best_update_rule().id);
        assert_eq!(reloaded.best_activation().id, arch.best_activation().id);
        assert_eq!(
            reloaded.best_selection_policy().id,
            arch.best_selection_policy().id
        );
    }

    #[test]
    fn json_integer_and_optional_usize_reject_malformed_delimiters_and_oversize_archives() {
        // BLOCKING-5: strict trailing delimiter checks on integer & optional null tokens.
        assert!(extract_json_usize_bounded(r#"{"v":1e30}"#, "v", 1_000_000).is_err());
        assert!(extract_json_usize_bounded(r#"{"v":5.9}"#, "v", 1_000_000).is_err());
        assert!(extract_json_usize_bounded(r#"{"v":-1}"#, "v", 1_000_000).is_err());
        assert_eq!(extract_json_usize_bounded(r#"{"v":42}"#, "v", 1_000_000).unwrap(), 42);

        assert!(extract_json_optional_usize(r#"{"p":1e30}"#, "p", 1_000_000).is_err());
        assert!(extract_json_optional_usize(r#"{"p":5.9}"#, "p", 1_000_000).is_err());
        assert!(extract_json_optional_usize(r#"{"p":-1}"#, "p", 1_000_000).is_err());
        assert!(extract_json_optional_usize(r#"{"p":null_garbage}"#, "p", 1_000_000).is_err());
        assert_eq!(extract_json_optional_usize(r#"{"p":null}"#, "p", 1_000_000).unwrap(), None);
        assert_eq!(
            extract_json_optional_usize(r#"{"p":null, "q":1}"#, "p", 1_000_000).unwrap(),
            None
        );
        assert_eq!(
            extract_json_optional_usize(r#"{"p":7}"#, "p", 1_000_000).unwrap(),
            Some(7)
        );

        // BLOCKING-4: defensive bounds in to_formula & emit_rust_fn never panic on cyclic or 0-input programs.
        let cyclic = ExprProgram {
            num_inputs: 0,
            ops: vec![ExprOp::Input(0), ExprOp::Add(0, 1), ExprOp::Mul(1, 99)],
        };
        let formula = cyclic.to_formula(&[]);
        assert!(!formula.is_empty());
        let code = cyclic.emit_rust_fn("bad_fn", &[]);
        assert!(code.contains("pub fn bad_fn() -> f64"));

        // BLOCKING-1: negative Const emitted bare without enclosing parens.
        let neg_prog = ExprProgram::new(1, vec![ExprOp::Const(-0.25)]).unwrap();
        let neg_code = neg_prog.emit_rust_fn("neg_const", &["x"]);
        assert!(
            neg_code.contains("clamp_reg(-2.50000000000000000e-1_f64)"),
            "negative Const must emit bare literal inside clamp_reg: {neg_code}"
        );
        assert!(
            !neg_code.contains("clamp_reg((-"),
            "negative Const must NOT emit double parens: {neg_code}"
        );

        // NB-7: ExprEngineArchive::from_json rejects oversize (> MAX_ARCHIVE_CAPACITY) arrays.
        let base_rule = EvolvedUpdateRule::seed_adam_like().to_json();
        let base_act = EvolvedActivationExpr::seed_swish_like().to_json();
        let base_pol = EngineSelectionExpr::seed_ucb1_like().to_json();
        let too_many_rules: Vec<String> = (0..=MAX_ARCHIVE_CAPACITY)
            .map(|_| base_rule.clone())
            .collect();
        let oversize_json = format!(
            "{{\"max_capacity\":16,\"next_rule_id\":1,\"next_act_id\":1,\"next_policy_id\":1,\"total_rules_invented\":0,\"total_acts_invented\":0,\"total_policies_invented\":0,\"update_rules\":[{}],\"activations\":[{}],\"selection_policies\":[{}]}}",
            too_many_rules.join(","),
            base_act,
            base_pol
        );
        assert!(
            ExprEngineArchive::from_json(&oversize_json).is_err(),
            "oversize update_rules array (> MAX_ARCHIVE_CAPACITY) must be rejected"
        );
    }
}
