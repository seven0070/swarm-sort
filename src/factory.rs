//! Code-Synthesizing Swarm Sort ("AI Model Factory").
//!
//! Takes any natural-language `--request` (and optional `--data <csv>`), creates `N`
//! isolated runnable AI model codebases (Python or Rust), and evolves their source code
//! through Odd-Even Parallel Pairwise Swarm Sort:
//!   1. Specialist agent (`neon`/`carbon`/`argon`/`hydrogen`/`boron`/`silicon`) inspects
//!      both slots' source code & `metrics.json` and synthesizes an improved model module
//!      via NVIDIA NIM / Token Harbor (with deterministic code-mutation fallback offline).
//!   2. Immutable Tier-0 Code Critic verifies safety -> syntax/compile -> unit tests ->
//!      real Train & Validation execution -> strict no-regression Validation score.
//!   3. Compare-and-Swap bubbles the winning synthesized AI model codebase to Rank `#0`
//!      and exports a standalone runnable package (source + checkpoint + infer CLI + README).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Instant;

use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, ProviderPool, RouteStats};
use crate::researcher::WorkKind;
use crate::rng::Rng;
use crate::roster::{RosterMode, SwarmAgentLedger, SwarmRoster};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactoryLang {
    Python,
    Rust,
}

impl FactoryLang {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "python" | "py" | "pytorch" => Ok(Self::Python),
            "rust" | "rs" => Ok(Self::Rust),
            other => Err(format!("unknown --lang '{other}' (expected python or rust)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CodeMetrics {
    pub val_acc: f64,
    pub val_loss: f64,
    pub train_loss: f64,
    pub test_acc: f64,
    pub test_loss: f64,
    pub param_count: usize,
    pub train_ms: u64,
    pub arch_desc: String,
    pub composite: f64,
}

impl CodeMetrics {
    fn from_json(raw: &str) -> Result<Self, String> {
        let val_acc = extract_json_number_for_key(raw, "val_acc").ok_or("missing val_acc")?;
        let val_loss = extract_json_number_for_key(raw, "val_loss").ok_or("missing val_loss")?;
        let train_loss = extract_json_number_for_key(raw, "train_loss").unwrap_or(val_loss);
        let test_acc = extract_json_number_for_key(raw, "test_acc").unwrap_or(0.0);
        let test_loss = extract_json_number_for_key(raw, "test_loss").unwrap_or(0.0);
        let param_count = extract_json_number_for_key(raw, "param_count").unwrap_or(0.0) as usize;
        let train_ms = extract_json_number_for_key(raw, "train_ms").unwrap_or(0.0) as u64;
        let arch_desc = extract_json_string_for_key(raw, "arch_desc")
            .unwrap_or_else(|| "synthesized-model".to_string());
        let gen_gap = (val_loss - train_loss).max(0.0);
        let composite = 2.0 * val_acc - val_loss - 0.15 * gen_gap - 0.00008 * (param_count as f64);
        Ok(Self {
            val_acc,
            val_loss,
            train_loss,
            test_acc,
            test_loss,
            param_count,
            train_ms,
            arch_desc,
            composite,
        })
    }
}

#[derive(Clone, Debug)]
pub struct CodeSlot {
    pub id: usize,
    pub generation: usize,
    pub dir: PathBuf,
    pub model_code: String,
    pub metrics: CodeMetrics,
    pub lineage: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct FactoryPairReport {
    pub left_slot: usize,
    pub right_slot: usize,
    pub agent_name: String,
    pub route_used: String,
    pub llm_guided: bool,
    pub accepted: bool,
    pub swapped: bool,
    pub delta: f64,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct FactoryRunResult {
    pub lang: FactoryLang,
    pub out_dir: PathBuf,
    pub roster: SwarmRoster,
    pub slots: Vec<CodeSlot>,
    pub champion_test: CodeMetrics,
    pub sample_inference: String,
    pub reports: Vec<FactoryPairReport>,
    pub agent_ledger: SwarmAgentLedger,
    pub provider_telemetry: Vec<(String, RouteStats)>,
}

pub struct SwarmFactoryEngine {
    pub request: String,
    pub research_brief: Option<String>,
    pub lang: FactoryLang,
    pub data_csv: Option<String>,
    pub swarm_size: usize,
    pub passes: usize,
    pub seed: u64,
    pub roster_mode: RosterMode,
    pub out_dir: PathBuf,
}

impl SwarmFactoryEngine {
    pub fn run(&self, pool: &ProviderPool) -> Result<FactoryRunResult, String> {
        let n = self.swarm_size.max(2);
        let roster = SwarmRoster::build(self.roster_mode, n, self.passes, 8);
        let work_root = self.out_dir.join("_work");
        let _ = fs::remove_dir_all(&work_root);
        fs::create_dir_all(&work_root)
            .map_err(|e| format!("failed to create factory work dir: {e}"))?;

        let csv_content = match &self.data_csv {
            Some(p) => Some(
                fs::read_to_string(p)
                    .map_err(|e| format!("failed to read factory --data '{p}': {e}"))?,
            ),
            None => None,
        };

        // 1. Seed N isolated runnable projects with diverse architectures.
        let mut slots: Vec<CodeSlot> = Vec::with_capacity(n);
        let seed_configs: [(usize, usize, &str, f64); 4] = [
            (8, 1, "tanh", 0.03),
            (10, 1, "relu", 0.025),
            (8, 2, "gelu", 0.02),
            (12, 1, "silu", 0.025),
        ];

        for id in 0..n {
            let slot_dir = work_root.join(format!("slot_{id}"));
            let (h, depth, act, lr) = seed_configs[id % seed_configs.len()];
            let model_code = scaffold_project(
                &slot_dir,
                self.lang,
                &self.request,
                csv_content.as_deref(),
                h,
                depth,
                act,
                lr,
                self.seed + id as u64,
            )?;
            let metrics = evaluate_code_slot(&slot_dir, self.lang, "val")?;
            slots.push(CodeSlot {
                id,
                generation: 0,
                dir: slot_dir,
                model_code,
                metrics,
                lineage: vec![format!("seed(lang={},h={h},d={depth},act={act},lr={lr})", self.lang.name())],
            });
        }

        slots.sort_by(|a, b| {
            b.metrics
                .composite
                .partial_cmp(&a.metrics.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut all_reports = Vec::new();
        let mut agent_ledger = SwarmAgentLedger::default();

        // 2. Odd-Even Parallel Pairwise Code Swarm Sort passes.
        for pass in 1..=self.passes {
            for offset in [0usize, 1usize] {
                if offset == 1 && slots.len() < 3 {
                    continue;
                }
                let wave = run_factory_phase_parallel(
                    &mut slots,
                    offset,
                    self.lang,
                    &self.request,
                    self.research_brief.as_deref(),
                    &work_root,
                    &roster,
                    pool,
                    pass,
                    self.seed ^ (offset as u64 * 0xFACC_0DD0),
                );
                for r in &wave {
                    let role = roster
                        .agents
                        .iter()
                        .find(|a| a.name == r.agent_name)
                        .map(|a| a.role)
                        .unwrap_or(roster.agents[0].role);
                    agent_ledger.record(
                        &r.agent_name,
                        role,
                        &r.route_used,
                        r.llm_guided,
                        r.accepted,
                        r.delta,
                    );
                }
                all_reports.extend(wave);
            }
        }

        slots.sort_by(|a, b| {
            b.metrics
                .composite
                .partial_cmp(&a.metrics.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // 3. Export Rank #0 Champion standalone codebase + evaluate once on Held-Out Test.
        let export_dir = self.out_dir.join("champion");
        let _ = fs::remove_dir_all(&export_dir);
        copy_dir_filtered(&slots[0].dir, &export_dir)?;
        let champion_test = evaluate_code_slot(&export_dir, self.lang, "test")?;
        let sample_inference = run_sample_inference(&export_dir, self.lang)?;

        // Write lineage.json and README.md inside exported champion package.
        let lineage_json = format!(
            "{{\n  \"request\": \"{}\",\n  \"lang\": \"{}\",\n  \"arch_desc\": \"{}\",\n  \"test_acc\": {:.6},\n  \"test_loss\": {:.6},\n  \"param_count\": {},\n  \"lineage\": [{}]\n}}\n",
            self.request.replace('"', "\\\""),
            self.lang.name(),
            champion_test.arch_desc.replace('"', "\\\""),
            champion_test.test_acc,
            champion_test.test_loss,
            champion_test.param_count,
            slots[0]
                .lineage
                .iter()
                .map(|s| format!("\"{}\"", s.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let _ = fs::write(export_dir.join("lineage.json"), lineage_json);
        let readme = match self.lang {
            FactoryLang::Python => format!(
                "# Synthesized AI Model (Swarm Sort Factory)\n\n\
                 **Request:** {}\n\n\
                 **Built Architecture:** `{}` (`{}` params)\n\
                 **Held-Out Test:** `{:.1}%` accuracy | `{:.4}` loss\n\n\
                 ## Run & Infer\n```bash\npython3 test_model.py\npython3 train_eval.py --mode test\npython3 infer.py --input \"0.25,-0.50\"\n```\n",
                self.request,
                champion_test.arch_desc,
                champion_test.param_count,
                champion_test.test_acc * 100.0,
                champion_test.test_loss
            ),
            FactoryLang::Rust => format!(
                "# Synthesized AI Model (Swarm Sort Factory — Rust)\n\n\
                 **Request:** {}\n\n\
                 **Built Architecture:** `{}` (`{}` params)\n\
                 **Held-Out Test:** `{:.1}%` accuracy | `{:.4}` loss\n\n\
                 ## Run & Infer\n```bash\ncargo test\ncargo run --release -- --mode test\ncargo run --release -- --predict-sample\n```\n",
                self.request,
                champion_test.arch_desc,
                champion_test.param_count,
                champion_test.test_acc * 100.0,
                champion_test.test_loss
            ),
        };
        let _ = fs::write(export_dir.join("README.md"), readme);
        let _ = fs::remove_dir_all(&work_root);

        Ok(FactoryRunResult {
            lang: self.lang,
            out_dir: export_dir,
            roster,
            slots,
            champion_test,
            sample_inference,
            reports: all_reports,
            agent_ledger,
            provider_telemetry: pool.telemetry_snapshot(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_factory_phase_parallel(
    slots: &mut [CodeSlot],
    offset: usize,
    lang: FactoryLang,
    request: &str,
    research_brief: Option<&str>,
    work_root: &Path,
    roster: &SwarmRoster,
    pool: &ProviderPool,
    pass: usize,
    phase_seed: u64,
) -> Vec<FactoryPairReport> {
    let slice = &mut slots[offset..];
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (pair_idx, pair_slice) in slice.chunks_exact_mut(2).enumerate() {
            let left_slot = offset + pair_idx * 2;
            let right_slot = left_slot + 1;
            let (lp, rp) = pair_slice.split_at_mut(1);
            let left = &mut lp[0];
            let right = &mut rp[0];
            let p_seed = phase_seed
                ^ ((pass as u64).wrapping_mul(0x9E37_79B9))
                ^ ((left_slot as u64).wrapping_mul(0xBF58_476D));

            handles.push(scope.spawn(move || {
                let mut rng = Rng::new(p_seed);
                run_factory_pair_step(
                    left_slot,
                    right_slot,
                    left,
                    right,
                    lang,
                    request,
                    research_brief,
                    work_root,
                    roster,
                    pool,
                    pass,
                    &mut rng,
                )
            }));
        }
        handles.into_iter().map(|h| h.join().expect("factory pair panicked")).collect()
    })
}

#[allow(clippy::too_many_arguments)]
fn run_factory_pair_step(
    left_slot: usize,
    right_slot: usize,
    left: &mut CodeSlot,
    right: &mut CodeSlot,
    lang: FactoryLang,
    request: &str,
    research_brief: Option<&str>,
    work_root: &Path,
    roster: &SwarmRoster,
    pool: &ProviderPool,
    pass: usize,
    rng: &mut Rng,
) -> FactoryPairReport {
    let left_stronger = left.metrics.composite >= right.metrics.composite;
    let work_on_stronger = (left_slot == 0 && pass % 2 == 0) || ((pass + left_slot) % 2 == 0);
    let target_is_left = if work_on_stronger { left_stronger } else { !left_stronger };
    let (target_ref, partner_ref) = if target_is_left { (&*left, &*right) } else { (&*right, &*left) };

    let partner_better = partner_ref.metrics.composite > target_ref.metrics.composite + 0.03;
    let wk = if partner_better {
        WorkKind::PairwiseGraft
    } else if pass == 1 {
        WorkKind::GrowDepth
    } else if pass == 2 {
        WorkKind::GrowWidth
    } else {
        WorkKind::BitRefine
    };
    let agent = roster.assign_agent(wk, pass, left_slot);

    let mut proposed_code: Option<String> = None;
    let mut route_used = "local-tcb/rust-code-evolver".to_string();
    let mut llm_guided = false;
    let mut note = String::new();

    // 1. Live LLM Code Synthesis via NVIDIA NIM / Token Harbor (when keys & budget available).
    if pool.llm_enabled && pool.has_any_cloud_key() {
        let filename = match lang {
            FactoryLang::Python => "model.py",
            FactoryLang::Rust => "src/model.rs",
        };
        let research_line = research_brief
            .map(|b| format!("Live world research brief: {b}\n"))
            .unwrap_or_default();
        let sys = format!(
            "You are Swarm Sort specialist '{}' ({}) improving `{filename}` for an AI model builder.\n\
             User request: \"{request}\".\n\
             {research_line}\
             STRICT RULES:\n\
             - Return ONLY the complete, self-contained replacement `{filename}` inside a single code block.\n\
             - Preserve the exact public API, class/struct names, and method signatures.\n\
             - Use ONLY standard library imports (no numpy/torch/external crates, no os/subprocess/network).\n\
             - Improve validation accuracy & lower validation loss (e.g., deeper residual layers, better activation, wider hidden units, better Adam/LR schedule, or grafting partner's stronger design).",
            agent.name,
            agent.role.name()
        );
        let usr = format!(
            "TARGET metrics: val_acc={:.3} val_loss={:.4} train_loss={:.4} params={} arch={}\n\
             PARTNER metrics: val_acc={:.3} val_loss={:.4} params={} arch={}\n\
             CURRENT `{filename}`:\n```\n{}\n```\n\
             PARTNER `{filename}` (for grafting ideas if stronger):\n```\n{}\n```",
            target_ref.metrics.val_acc,
            target_ref.metrics.val_loss,
            target_ref.metrics.train_loss,
            target_ref.metrics.param_count,
            target_ref.metrics.arch_desc,
            partner_ref.metrics.val_acc,
            partner_ref.metrics.val_loss,
            partner_ref.metrics.param_count,
            partner_ref.metrics.arch_desc,
            target_ref.model_code,
            if partner_better {
                partner_ref.model_code.as_str()
            } else {
                "(target is already equal or stronger)"
            }
        );

        if let Some(resp) = pool.request_with_failover(&agent.routes, &sys, &usr, 2800, 0.25) {
            if let Some(code) = extract_code_block(&resp.content) {
                if is_safe_generated_code(&code, lang) {
                    proposed_code = Some(code);
                    route_used = resp.route_used.label();
                    llm_guided = true;
                    note = format!("llm-synth via {}", resp.route_used.label());
                }
            }
        }
    }

    // 2. Deterministic local code evolution fallback (also used if LLM syntax fails Critic!).
    let (candidate_code, fallback_note) = if let Some(code) = proposed_code {
        (code, note)
    } else {
        mutate_model_code_locally(&target_ref.model_code, &partner_ref.model_code, partner_better, lang, pass, rng)
    };

    // 3. Immutable Tier-0 Code Critic Gate (stage -> safety -> compile -> test -> train/val).
    let stage_dir = work_root.join(format!("stage_p{pass}_{left_slot}_{right_slot}"));
    let _ = fs::remove_dir_all(&stage_dir);
    let mut accepted = false;
    let mut delta = 0.0;
    let mut final_note = fallback_note;

    if is_safe_generated_code(&candidate_code, lang)
        && copy_dir_filtered(&target_ref.dir, &stage_dir).is_ok()
    {
        let model_rel = match lang {
            FactoryLang::Python => "model.py",
            FactoryLang::Rust => "src/model.rs",
        };
        if fs::write(stage_dir.join(model_rel), &candidate_code).is_ok() {
            match evaluate_code_slot(&stage_dir, lang, "val") {
                Ok(new_metrics) => {
                    if new_metrics.composite.is_finite()
                        && new_metrics.composite > target_ref.metrics.composite + 1e-4
                    {
                        accepted = true;
                        delta = new_metrics.composite - target_ref.metrics.composite;
                        let target_slot = if target_is_left { &mut *left } else { &mut *right };
                        let _ = fs::write(target_slot.dir.join(model_rel), &candidate_code);
                        let _ = fs::copy(
                            stage_dir.join("checkpoint.json"),
                            target_slot.dir.join("checkpoint.json"),
                        );
                        let _ = fs::copy(
                            stage_dir.join("metrics.json"),
                            target_slot.dir.join("metrics.json"),
                        );
                        target_slot.model_code = candidate_code;
                        target_slot.generation += 1;
                        target_slot.lineage.push(format!(
                            "p{pass}:{}:{}[val={:.1}%,L={:.3}]",
                            agent.name,
                            final_note,
                            new_metrics.val_acc * 100.0,
                            new_metrics.val_loss
                        ));
                        target_slot.metrics = new_metrics;
                    } else {
                        final_note = format!("{final_note} (val did not beat baseline)");
                    }
                }
                Err(e) => {
                    final_note = format!("{final_note} (Tier-0 gate rejected: {e})");
                }
            }
        }
    } else {
        final_note = "Tier-0 safety filter rejected code".to_string();
    }
    let _ = fs::remove_dir_all(&stage_dir);

    // 4. Compare-and-Swap: stronger synthesized codebase moves left toward Rank #0.
    let swapped = if right.metrics.composite > left.metrics.composite {
        std::mem::swap(left, right);
        true
    } else {
        false
    };

    FactoryPairReport {
        left_slot,
        right_slot,
        agent_name: agent.name.clone(),
        route_used,
        llm_guided,
        accepted,
        swapped,
        delta,
        note: final_note,
    }
}

/// Static Tier-0 safety filter rejecting dangerous OS/network/shell/unsafe patterns in generated model files.
pub fn is_safe_generated_code(code: &str, lang: FactoryLang) -> bool {
    if code.trim().len() < 80 || code.len() > 60_000 {
        return false;
    }
    let banned_py = [
        "import os",
        "from os",
        "subprocess",
        "socket",
        "urllib",
        "http.client",
        "requests",
        "shutil",
        "__import__",
        "eval(",
        "exec(",
        "open('/",
        "open(\"/",
    ];
    let banned_rs = [
        "std::process",
        "std::net",
        "std::fs::remove",
        "unsafe ",
        "unsafe{",
        "include_str!(\"/etc",
    ];
    let list: &[&str] = match lang {
        FactoryLang::Python => &banned_py,
        FactoryLang::Rust => &banned_rs,
    };
    !list.iter().any(|tok| code.contains(tok))
}

fn extract_code_block(raw: &str) -> Option<String> {
    let cleaned = match raw.rfind("</think>") {
        Some(pos) => &raw[pos + "</think>".len()..],
        None => raw,
    };
    if let Some(start) = cleaned.find("```") {
        let after = &cleaned[start + 3..];
        let body_start = after.find('\n')? + 1;
        let body = &after[body_start..];
        if let Some(end) = body.find("```") {
            return Some(body[..end].trim().to_string());
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.contains("SwarmModel") && trimmed.len() >= 120 {
        return Some(trimmed.to_string());
    }
    None
}

fn mutate_model_code_locally(
    target_code: &str,
    partner_code: &str,
    partner_better: bool,
    lang: FactoryLang,
    pass: usize,
    rng: &mut Rng,
) -> (String, String) {
    let base = if partner_better && rng.next_f64() < 0.55 {
        partner_code
    } else {
        target_code
    };
    let mut code = base.to_string();
    let tag = if partner_better && base == partner_code {
        "graft+"
    } else {
        ""
    };

    // Mutate structured hyperparameters/architecture constants cleanly inside the generated file.
    let acts = ["gelu", "silu", "tanh", "relu"];
    let new_act = acts[(pass + rng.usize_range(acts.len())) % acts.len()];

    match lang {
        FactoryLang::Python => {
            let mut action = String::new();
            if pass % 3 == 1 {
                code = bump_const_int(&code, "HIDDEN_DIM = ", 4, 24);
                code = bump_const_int(&code, "TRAIN_EPOCHS = ", 25, 220);
                action.push_str("widen_hidden+epochs");
            } else if pass % 3 == 2 {
                code = bump_const_int(&code, "NUM_LAYERS = ", 1, 3);
                code = replace_quoted_const(&code, "ACTIVATION = \"", new_act);
                action.push_str(&format!("grow_depth+act({new_act})"));
            } else {
                code = scale_const_f64(&code, "LEARNING_RATE = ", if rng.next_f64() < 0.5 { 0.85 } else { 1.15 }, 0.005, 0.06);
                code = bump_const_int(&code, "TRAIN_EPOCHS = ", 35, 240);
                action.push_str("tune_lr+epochs");
            }
            (code, format!("{tag}{action}"))
        }
        FactoryLang::Rust => {
            let mut action = String::new();
            if pass % 3 == 1 {
                code = bump_const_int(&code, "pub const HIDDEN_DIM: usize = ", 4, 24);
                code = bump_const_int(&code, "pub const TRAIN_STEPS: usize = ", 40, 280);
                action.push_str("widen_hidden+steps");
            } else if pass % 3 == 2 {
                code = bump_const_int(&code, "pub const NUM_LAYERS: usize = ", 1, 3);
                code = replace_quoted_const(&code, "pub const ACTIVATION: &str = \"", new_act);
                action.push_str(&format!("grow_depth+act({new_act})"));
            } else {
                code = scale_const_f64(&code, "pub const LEARNING_RATE: f64 = ", if rng.next_f64() < 0.5 { 0.85 } else { 1.15 }, 0.005, 0.06);
                code = bump_const_int(&code, "pub const TRAIN_STEPS: usize = ", 50, 300);
                action.push_str("tune_lr+steps");
            }
            (code, format!("{tag}{action}"))
        }
    }
}

fn bump_const_int(code: &str, prefix: &str, add: usize, max_val: usize) -> String {
    let mut out = Vec::new();
    for line in code.lines() {
        if let Some(pos) = line.find(prefix) {
            let after = &line[pos + prefix.len()..];
            let num_end = after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
            if let Ok(v) = after[..num_end].parse::<usize>() {
                let next = (v + add).min(max_val);
                let replaced = format!("{}{prefix}{next}{}", &line[..pos], &after[num_end..]);
                out.push(replaced);
                continue;
            }
        }
        out.push(line.to_string());
    }
    out.join("\n") + "\n"
}

fn scale_const_f64(code: &str, prefix: &str, factor: f64, lo: f64, hi: f64) -> String {
    let mut out = Vec::new();
    for line in code.lines() {
        if let Some(pos) = line.find(prefix) {
            let after = &line[pos + prefix.len()..];
            let num_end = after
                .find(|c: char| !matches!(c, '0'..='9' | '.' | '-'))
                .unwrap_or(after.len());
            if let Ok(v) = after[..num_end].parse::<f64>() {
                let next = (v * factor).clamp(lo, hi);
                let replaced = format!("{}{prefix}{next:.5}{}", &line[..pos], &after[num_end..]);
                out.push(replaced);
                continue;
            }
        }
        out.push(line.to_string());
    }
    out.join("\n") + "\n"
}

fn replace_quoted_const(code: &str, prefix: &str, new_val: &str) -> String {
    let mut out = Vec::new();
    for line in code.lines() {
        if let Some(pos) = line.find(prefix) {
            let after = &line[pos + prefix.len()..];
            if let Some(end_q) = after.find('"') {
                let replaced = format!("{}{prefix}{new_val}{}", &line[..pos], &after[end_q..]);
                out.push(replaced);
                continue;
            }
        }
        out.push(line.to_string());
    }
    out.join("\n") + "\n"
}

fn evaluate_code_slot(dir: &Path, lang: FactoryLang, mode: &str) -> Result<CodeMetrics, String> {
    let t0 = Instant::now();
    match lang {
        FactoryLang::Python => {
            // 1. Syntax check
            let syn = Command::new("python3")
                .args(["-m", "py_compile", "model.py", "train_eval.py", "infer.py", "test_model.py"])
                .current_dir(dir)
                .output()
                .map_err(|e| format!("failed to run py_compile: {e}"))?;
            if !syn.status.success() {
                return Err(format!("py_compile failed: {}", String::from_utf8_lossy(&syn.stderr).trim()));
            }
            // 2. Unit tests
            let tst = Command::new("python3")
                .arg("test_model.py")
                .current_dir(dir)
                .output()
                .map_err(|e| format!("failed to run test_model.py: {e}"))?;
            if !tst.status.success() {
                return Err(format!("unit test failed: {}", String::from_utf8_lossy(&tst.stderr).trim()));
            }
            // 3. Train & evaluate
            let run = Command::new("python3")
                .args(["train_eval.py", "--mode", mode])
                .current_dir(dir)
                .output()
                .map_err(|e| format!("failed to run train_eval.py: {e}"))?;
            if !run.status.success() {
                return Err(format!("train_eval failed: {}", String::from_utf8_lossy(&run.stderr).trim()));
            }
        }
        FactoryLang::Rust => {
            let tst = Command::new("cargo")
                .args(["test", "--quiet"])
                .current_dir(dir)
                .output()
                .map_err(|e| format!("failed to run cargo test: {e}"))?;
            if !tst.status.success() {
                return Err(format!("cargo test failed: {}", String::from_utf8_lossy(&tst.stderr).chars().take(160).collect::<String>()));
            }
            let run = Command::new("cargo")
                .args(["run", "--release", "--quiet", "--", "--mode", mode])
                .current_dir(dir)
                .output()
                .map_err(|e| format!("failed to run generated rust binary: {e}"))?;
            if !run.status.success() {
                return Err(format!("rust train failed: {}", String::from_utf8_lossy(&run.stderr).chars().take(160).collect::<String>()));
            }
        }
    }

    let raw = fs::read_to_string(dir.join("metrics.json"))
        .map_err(|e| format!("metrics.json missing: {e}"))?;
    let mut metrics = CodeMetrics::from_json(&raw)?;
    if metrics.train_ms == 0 {
        metrics.train_ms = t0.elapsed().as_millis() as u64;
    }
    Ok(metrics)
}

fn run_sample_inference(dir: &Path, lang: FactoryLang) -> Result<String, String> {
    let out = match lang {
        FactoryLang::Python => Command::new("python3")
            .args(["infer.py", "--sample"])
            .current_dir(dir)
            .output()
            .map_err(|e| format!("infer.py error: {e}"))?,
        FactoryLang::Rust => Command::new("cargo")
            .args(["run", "--release", "--quiet", "--", "--predict-sample"])
            .current_dir(dir)
            .output()
            .map_err(|e| format!("rust predict error: {e}"))?,
    };
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn copy_dir_filtered(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("readdir {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "target" || name_str == "__pycache__" {
            continue;
        }
        let s_path = entry.path();
        let d_path = dst.join(&name);
        if s_path.is_dir() {
            copy_dir_filtered(&s_path, &d_path)?;
        } else {
            fs::copy(&s_path, &d_path).map_err(|e| format!("copy {}: {e}", s_path.display()))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scaffold_project(
    dir: &Path,
    lang: FactoryLang,
    request: &str,
    csv_content: Option<&str>,
    hidden_dim: usize,
    num_layers: usize,
    activation: &str,
    lr: f64,
    seed: u64,
) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir slot: {e}"))?;
    if let Some(csv) = csv_content {
        fs::write(dir.join("data.csv"), csv).map_err(|e| format!("write data.csv: {e}"))?;
    }

    match lang {
        FactoryLang::Python => {
            let model_py = render_python_model(request, hidden_dim, num_layers, activation, lr);
            fs::write(dir.join("model.py"), &model_py).map_err(|e| e.to_string())?;
            fs::write(dir.join("train_eval.py"), render_python_train_eval(seed))
                .map_err(|e| e.to_string())?;
            fs::write(dir.join("test_model.py"), render_python_test())
                .map_err(|e| e.to_string())?;
            fs::write(dir.join("infer.py"), render_python_infer())
                .map_err(|e| e.to_string())?;
            Ok(model_py)
        }
        FactoryLang::Rust => {
            fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
            let model_rs = render_rust_model(request, hidden_dim, num_layers, activation, lr);
            fs::write(dir.join("Cargo.toml"), render_rust_cargo_toml()).map_err(|e| e.to_string())?;
            fs::write(dir.join("src/model.rs"), &model_rs).map_err(|e| e.to_string())?;
            fs::write(dir.join("src/main.rs"), render_rust_main(seed)).map_err(|e| e.to_string())?;
            Ok(model_rs)
        }
    }
}

fn render_python_model(
    request: &str,
    hidden_dim: usize,
    num_layers: usize,
    activation: &str,
    lr: f64,
) -> String {
    let req_clean = request.replace('"', "'");
    format!(
        r#""""Synthesized AI Model for: {req_clean}"""
import json
import math
import random

HIDDEN_DIM = {hidden_dim}
NUM_LAYERS = {num_layers}
ACTIVATION = "{activation}"
LEARNING_RATE = {lr:.5}
L2_DECAY = 0.0001
TRAIN_EPOCHS = 90


def _act(x, kind):
    if kind == "relu":
        return x if x > 0.0 else 0.0
    if kind == "tanh":
        return math.tanh(x)
    if kind == "silu":
        s = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))
        return x * s
    # gelu
    k = 0.7978845608028654
    u = k * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(u))


def _dact(x, kind):
    if kind == "relu":
        return 1.0 if x > 0.0 else 0.0
    if kind == "tanh":
        t = math.tanh(x)
        return 1.0 - t * t
    if kind == "silu":
        s = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))
        return s * (1.0 + x * (1.0 - s))
    k = 0.7978845608028654
    u = k * (x + 0.044715 * x * x * x)
    t = math.tanh(u)
    du = k * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


def softmax(logits):
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps) or 1e-12
    return [e / s for e in exps]


class SwarmModel:
    def __init__(self, in_dim, num_classes, class_names=None, norm_mean=None, norm_std=None, seed=42):
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{{i}}" for i in range(num_classes)]
        self.norm_mean = norm_mean or [0.0] * in_dim
        self.norm_std = norm_std or [1.0] * in_dim
        self.activation = ACTIVATION
        self.lr = LEARNING_RATE
        self.l2 = L2_DECAY
        self.epochs = TRAIN_EPOCHS
        rng = random.Random(seed)

        dims = [in_dim] + [HIDDEN_DIM] * max(1, NUM_LAYERS) + [num_classes]
        self.layers = []
        for idx in range(len(dims) - 1):
            d_in, d_out = dims[idx], dims[idx + 1]
            is_last = idx + 1 == len(dims) - 1
            residual = (not is_last) and (idx > 0) and (d_in == d_out)
            scale = 0.05 if residual else math.sqrt(1.5 / max(1, d_in))
            w = [[rng.gauss(0.0, scale) for _ in range(d_in)] for _ in range(d_out)]
            b = [0.0] * d_out
            self.layers.append({{
                "in": d_in, "out": d_out, "w": w, "b": b,
                "act": "linear" if is_last else self.activation,
                "res": residual,
                "mw": [[0.0] * d_in for _ in range(d_out)],
                "vw": [[0.0] * d_in for _ in range(d_out)],
                "mb": [0.0] * d_out, "vb": [0.0] * d_out,
            }})
        self.step = 0

    def param_count(self):
        return sum(l["in"] * l["out"] + l["out"] for l in self.layers)

    def arch_desc(self):
        parts = [str(self.in_dim)]
        for i, l in enumerate(self.layers):
            if i + 1 == len(self.layers):
                parts.append(str(l["out"]))
            else:
                r = "+R" if l["res"] else ""
                parts.append(f"{{l['out']}}({{l['act']}}{{r}})")
        return "->".join(parts)

    def forward_probs(self, x):
        h = x
        for l in self.layers:
            nxt = []
            for o in range(l["out"]):
                s = l["b"][o] + sum(l["w"][o][i] * h[i] for i in range(l["in"]))
                val = s if l["act"] == "linear" else _act(s, l["act"])
                if l["res"]:
                    val += h[o]
                nxt.append(val)
            h = nxt
        return softmax(h)

    def evaluate(self, samples):
        loss = 0.0
        correct = 0
        for x, y in samples:
            p = self.forward_probs(x)
            loss += -math.log(max(p[y], 1e-12))
            if max(range(len(p)), key=lambda i: p[i]) == y:
                correct += 1
        n = max(1, len(samples))
        return loss / n, correct / n

    def train(self, samples):
        n = max(1, len(samples))
        b1, b2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.epochs):
            gw = [[[0.0] * l["in"] for _ in range(l["out"])] for l in self.layers]
            gb = [[0.0] * l["out"] for l in self.layers]
            for x, y in samples:
                ins, pres = [], []
                h = x
                for l in self.layers:
                    ins.append(h)
                    pre, nxt = [], []
                    for o in range(l["out"]):
                        s = l["b"][o] + sum(l["w"][o][i] * h[i] for i in range(l["in"]))
                        pre.append(s)
                        val = s if l["act"] == "linear" else _act(s, l["act"])
                        if l["res"]:
                            val += h[o]
                        nxt.append(val)
                    pres.append(pre)
                    h = nxt
                probs = softmax(h)
                grad_out = list(probs)
                grad_out[y] -= 1.0
                for li in range(len(self.layers) - 1, -1, -1):
                    l = self.layers[li]
                    xin, pre = ins[li], pres[li]
                    delta = [
                        grad_out[o] * (1.0 if l["act"] == "linear" else _dact(pre[o], l["act"]))
                        for o in range(l["out"])
                    ]
                    for o in range(l["out"]):
                        gb[li][o] += delta[o]
                        for i in range(l["in"]):
                            gw[li][o][i] += delta[o] * xin[i]
                    if li > 0:
                        g_in = [0.0] * l["in"]
                        for o in range(l["out"]):
                            d = delta[o]
                            row = l["w"][o]
                            for i in range(l["in"]):
                                g_in[i] += row[i] * d
                        if l["res"]:
                            for i in range(l["in"]):
                                g_in[i] += grad_out[i]
                        grad_out = g_in

            self.step += 1
            bc1 = 1.0 - (b1 ** self.step)
            bc2 = 1.0 - (b2 ** self.step)
            inv = 1.0 / n
            for li, l in enumerate(self.layers):
                for o in range(l["out"]):
                    g = gb[li][o] * inv
                    l["mb"][o] = b1 * l["mb"][o] + (1.0 - b1) * g
                    l["vb"][o] = b2 * l["vb"][o] + (1.0 - b2) * g * g
                    l["b"][o] -= self.lr * (l["mb"][o] / bc1) / (math.sqrt(l["vb"][o] / bc2) + eps)
                    for i in range(l["in"]):
                        g = gw[li][o][i] * inv + self.l2 * l["w"][o][i]
                        l["mw"][o][i] = b1 * l["mw"][o][i] + (1.0 - b1) * g
                        l["vw"][o][i] = b2 * l["vw"][o][i] + (1.0 - b2) * g * g
                        l["w"][o][i] -= self.lr * (l["mw"][o][i] / bc1) / (math.sqrt(l["vw"][o][i] / bc2) + eps)

    def predict_raw(self, raw_x):
        norm = [(raw_x[i] - self.norm_mean[i]) / (self.norm_std[i] or 1.0) for i in range(self.in_dim)]
        probs = self.forward_probs(norm)
        best = max(range(len(probs)), key=lambda i: probs[i])
        return self.class_names[best], probs[best], probs

    def save(self, path):
        data = {{
            "in_dim": self.in_dim,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "norm_mean": self.norm_mean,
            "norm_std": self.norm_std,
            "arch_desc": self.arch_desc(),
            "layers": [
                {{"in": l["in"], "out": l["out"], "act": l["act"], "res": l["res"], "w": l["w"], "b": l["b"]}}
                for l in self.layers
            ],
        }}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        m = cls(data["in_dim"], data["num_classes"], data["class_names"], data["norm_mean"], data["norm_std"])
        m.layers = []
        for l in data["layers"]:
            l["mw"] = [[0.0] * l["in"] for _ in range(l["out"])]
            l["vw"] = [[0.0] * l["in"] for _ in range(l["out"])]
            l["mb"] = [0.0] * l["out"]
            l["vb"] = [0.0] * l["out"]
            m.layers.append(l)
        return m
"#
    )
}

fn render_python_train_eval(seed: u64) -> String {
    format!(
        r##"import argparse
import json
import math
import pathlib
import random
import time

from model import SwarmModel


def load_data(seed={seed}):
    csv_path = pathlib.Path("data.csv")
    if csv_path.exists():
        rows = []
        for idx, line in enumerate(csv_path.read_text().splitlines()):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                feats = [float(v) for v in parts[:-1]]
            except ValueError:
                if idx == 0:
                    continue
                raise
            rows.append((feats, parts[-1].strip(chr(34))))
        classes = []
        cmap = {{}}
        for _, lbl in rows:
            if lbl not in cmap:
                cmap[lbl] = len(classes)
                classes.append(lbl)
        all_s = [(f, cmap[l]) for f, l in rows]
        in_dim = len(all_s[0][0])
    else:
        rng = random.Random(seed ^ 0x51A15001)
        classes = ["spiral_0", "spiral_1", "spiral_2"]
        all_s = []
        for c in range(3):
            for i in range(90):
                r = (i + 1) / 90.0
                th = c * (2.0 * math.pi / 3.0) + r * 7.5 + rng.gauss(0.0, 0.14)
                all_s.append(([r * math.cos(th), r * math.sin(th)], c))
        in_dim = 2

    rng = random.Random(seed)
    rng.shuffle(all_s)
    n = len(all_s)
    t_end = max(2, (n * 60) // 100)
    v_end = min(n - 1, max(t_end + 1, (n * 80) // 100))
    train, val, test = all_s[:t_end], all_s[t_end:v_end], all_s[v_end:]

    mean = [sum(x[i] for x, _ in train) / len(train) for i in range(in_dim)]
    std = [
        math.sqrt(sum((x[i] - mean[i]) ** 2 for x, _ in train) / len(train)) or 1.0
        for i in range(in_dim)
    ]
    norm = lambda split: [([(x[i] - mean[i]) / std[i] for i in range(in_dim)], y) for x, y in split]
    return in_dim, classes, mean, std, norm(train), norm(val), norm(test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], default="val")
    args = ap.parse_args()

    t0 = time.time()
    in_dim, classes, mean, std, train, val, test = load_data()
    model = SwarmModel(in_dim, len(classes), classes, mean, std, seed={seed})
    model.train(train)
    train_loss, _ = model.evaluate(train)
    val_loss, val_acc = model.evaluate(val)
    test_loss, test_acc = model.evaluate(test) if args.mode == "test" else (0.0, 0.0)
    model.save("checkpoint.json")

    metrics = {{
        "val_acc": val_acc,
        "val_loss": val_loss,
        "train_loss": train_loss,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "param_count": model.param_count(),
        "train_ms": int((time.time() - t0) * 1000),
        "arch_desc": model.arch_desc(),
    }}
    pathlib.Path("metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
"##
    )
}

fn render_python_test() -> String {
    r#"from model import SwarmModel


def test_smoke():
    m = SwarmModel(3, 2, ["a", "b"])
    probs = m.forward_probs([0.1, -0.2, 0.5])
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-6
    assert m.param_count() > 0


if __name__ == "__main__":
    test_smoke()
"#
    .to_string()
}

fn render_python_infer() -> String {
    r#"import argparse
from model import SwarmModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoint.json")
    ap.add_argument("--input", default=None, help="comma-separated raw feature values")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()

    model = SwarmModel.load(args.checkpoint)
    if args.input:
        x = [float(v.strip()) for v in args.input.split(",")]
    else:
        x = [0.25 if i % 2 == 0 else -0.35 for i in range(model.in_dim)]
    label, conf, probs = model.predict_raw(x)
    dist = ", ".join(f"{name}={p:.3f}" for name, p in zip(model.class_names, probs))
    print(f"prediction={label} confidence={conf:.3f} [{dist}]")


if __name__ == "__main__":
    main()
"#
    .to_string()
}

fn render_rust_cargo_toml() -> String {
    r#"[package]
name = "generated-swarm-model"
version = "0.1.0"
edition = "2021"

[profile.release]
opt-level = 3
"#
    .to_string()
}

fn render_rust_model(
    request: &str,
    hidden_dim: usize,
    num_layers: usize,
    activation: &str,
    lr: f64,
) -> String {
    let req_clean = request.replace('"', "'");
    format!(
        r#"//! Synthesized Rust AI Model for: {req_clean}

pub const HIDDEN_DIM: usize = {hidden_dim};
pub const NUM_LAYERS: usize = {num_layers};
pub const ACTIVATION: &str = "{activation}";
pub const LEARNING_RATE: f64 = {lr:.5};
pub const L2_DECAY: f64 = 0.0001;
pub const TRAIN_STEPS: usize = 120;

fn act(x: f64) -> f64 {{
    match ACTIVATION {{
        "relu" => x.max(0.0),
        "tanh" => x.tanh(),
        "silu" => {{
            let s = 1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp());
            x * s
        }}
        _ => {{
            let k = 0.797_884_560_802_865_4;
            0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
        }}
    }}
}}

fn dact(x: f64) -> f64 {{
    match ACTIVATION {{
        "relu" => if x > 0.0 {{ 1.0 }} else {{ 0.0 }},
        "tanh" => {{
            let t = x.tanh();
            1.0 - t * t
        }}
        "silu" => {{
            let s = 1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp());
            s * (1.0 + x * (1.0 - s))
        }}
        _ => {{
            let k = 0.797_884_560_802_865_4;
            let u = k * (x + 0.044_715 * x * x * x);
            let t = u.tanh();
            let du = k * (1.0 + 3.0 * 0.044_715 * x * x);
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
        }}
    }}
}}

pub fn softmax(logits: &[f64]) -> Vec<f64> {{
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits.iter().map(|&z| (z - m).exp()).collect();
    let s: f64 = exps.iter().sum::<f64>().max(1e-12);
    for e in &mut exps {{
        *e /= s;
    }}
    exps
}}

#[derive(Clone)]
pub struct Dense {{
    pub in_d: usize,
    pub out_d: usize,
    pub is_last: bool,
    pub res: bool,
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    mw: Vec<f64>,
    vw: Vec<f64>,
    mb: Vec<f64>,
    vb: Vec<f64>,
}}

pub struct SwarmModel {{
    pub in_dim: usize,
    pub num_classes: usize,
    pub layers: Vec<Dense>,
    step: i32,
}}

impl SwarmModel {{
    pub fn new(in_dim: usize, num_classes: usize, seed: u64) -> Self {{
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_norm = || -> f64 {{
            let mut next_u = || {{
                st ^= st >> 12;
                st ^= st << 25;
                st ^= st >> 27;
                ((st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
            }};
            let u1 = next_u().max(1e-12);
            let u2 = next_u();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }};

        let mut dims = vec![in_dim];
        for _ in 0..NUM_LAYERS.max(1) {{
            dims.push(HIDDEN_DIM.max(4));
        }}
        dims.push(num_classes);

        let mut layers = Vec::new();
        for idx in 0..dims.len() - 1 {{
            let in_d = dims[idx];
            let out_d = dims[idx + 1];
            let is_last = idx + 1 == dims.len() - 1;
            let res = !is_last && idx > 0 && in_d == out_d;
            let scale = if res {{ 0.04 }} else {{ (1.5 / in_d.max(1) as f64).sqrt() }};
            let w: Vec<f64> = (0..in_d * out_d).map(|_| next_norm() * scale).collect();
            layers.push(Dense {{
                in_d,
                out_d,
                is_last,
                res,
                mw: vec![0.0; w.len()],
                vw: vec![0.0; w.len()],
                mb: vec![0.0; out_d],
                vb: vec![0.0; out_d],
                w,
                b: vec![0.0; out_d],
            }});
        }}
        Self {{ in_dim, num_classes, layers, step: 0 }}
    }}

    pub fn param_count(&self) -> usize {{
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }}

    pub fn arch_desc(&self) -> String {{
        let mut parts = vec![self.in_dim.to_string()];
        for l in &self.layers {{
            if l.is_last {{
                parts.push(l.out_d.to_string());
            }} else {{
                let r = if l.res {{ "+R" }} else {{ "" }};
                parts.push(format!("{{}}({{ACTIVATION}}{{r}})", l.out_d));
            }}
        }}
        parts.join("->")
    }}

    pub fn forward_probs(&self, x: &[f64]) -> Vec<f64> {{
        let mut h = x.to_vec();
        for l in &self.layers {{
            let mut nxt = vec![0.0; l.out_d];
            for o in 0..l.out_d {{
                let mut s = l.b[o];
                let off = o * l.in_d;
                for i in 0..l.in_d {{
                    s += l.w[off + i] * h[i];
                }}
                let v = if l.is_last {{ s }} else {{ act(s) }};
                nxt[o] = if l.res {{ v + h[o] }} else {{ v }};
            }}
            h = nxt;
        }}
        softmax(&h)
    }}

    pub fn evaluate(&self, samples: &[(Vec<f64>, usize)]) -> (f64, f64) {{
        let mut loss = 0.0;
        let mut ok = 0usize;
        for (x, y) in samples {{
            let p = self.forward_probs(x);
            loss += -p[*y].max(1e-12).ln();
            let pred = p.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            if pred == *y {{ ok += 1; }}
        }}
        let n = samples.len().max(1) as f64;
        (loss / n, ok as f64 / n)
    }}

    pub fn train(&mut self, samples: &[(Vec<f64>, usize)]) {{
        let inv = 1.0 / samples.len().max(1) as f64;
        let (b1, b2, eps): (f64, f64, f64) = (0.9, 0.999, 1e-8);
        for _ in 0..TRAIN_STEPS {{
            let mut gw: Vec<Vec<f64>> = self.layers.iter().map(|l| vec![0.0; l.w.len()]).collect();
            let mut gb: Vec<Vec<f64>> = self.layers.iter().map(|l| vec![0.0; l.b.len()]).collect();
            for (x, y) in samples {{
                let mut ins = Vec::with_capacity(self.layers.len());
                let mut pres = Vec::with_capacity(self.layers.len());
                let mut h = x.clone();
                for l in &self.layers {{
                    ins.push(h.clone());
                    let mut pre = vec![0.0; l.out_d];
                    let mut nxt = vec![0.0; l.out_d];
                    for o in 0..l.out_d {{
                        let mut s = l.b[o];
                        let off = o * l.in_d;
                        for i in 0..l.in_d {{ s += l.w[off + i] * h[i]; }}
                        pre[o] = s;
                        let v = if l.is_last {{ s }} else {{ act(s) }};
                        nxt[o] = if l.res {{ v + h[o] }} else {{ v }};
                    }}
                    pres.push(pre);
                    h = nxt;
                }}
                let mut gout = softmax(&h);
                gout[*y] -= 1.0;
                for li in (0..self.layers.len()).rev() {{
                    let l = &self.layers[li];
                    let delta: Vec<f64> = (0..l.out_d)
                        .map(|o| gout[o] * if l.is_last {{ 1.0 }} else {{ dact(pres[li][o]) }})
                        .collect();
                    for o in 0..l.out_d {{
                        gb[li][o] += delta[o];
                        let off = o * l.in_d;
                        for i in 0..l.in_d {{ gw[li][off + i] += delta[o] * ins[li][i]; }}
                    }}
                    if li > 0 {{
                        let mut gin = vec![0.0; l.in_d];
                        for o in 0..l.out_d {{
                            let off = o * l.in_d;
                            for i in 0..l.in_d {{ gin[i] += l.w[off + i] * delta[o]; }}
                        }}
                        if l.res {{ for i in 0..l.in_d {{ gin[i] += gout[i]; }} }}
                        gout = gin;
                    }}
                }}
            }}
            self.step += 1;
            let bc1 = 1.0 - b1.powi(self.step);
            let bc2 = 1.0 - b2.powi(self.step);
            for (li, l) in self.layers.iter_mut().enumerate() {{
                for o in 0..l.out_d {{
                    let g = gb[li][o] * inv;
                    l.mb[o] = b1 * l.mb[o] + (1.0 - b1) * g;
                    l.vb[o] = b2 * l.vb[o] + (1.0 - b2) * g * g;
                    l.b[o] -= LEARNING_RATE * (l.mb[o] / bc1) / ((l.vb[o] / bc2).sqrt() + eps);
                }}
                for idx in 0..l.w.len() {{
                    let g = gw[li][idx] * inv + L2_DECAY * l.w[idx];
                    l.mw[idx] = b1 * l.mw[idx] + (1.0 - b1) * g;
                    l.vw[idx] = b2 * l.vw[idx] + (1.0 - b2) * g * g;
                    l.w[idx] -= LEARNING_RATE * (l.mw[idx] / bc1) / ((l.vw[idx] / bc2).sqrt() + eps);
                }}
            }}
        }}
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn smoke_forward() {{
        let m = SwarmModel::new(3, 2, 7);
        let p = m.forward_probs(&[0.2, -0.3, 0.5]);
        assert_eq!(p.len(), 2);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    }}
}}
"#
    )
}

fn render_rust_main(seed: u64) -> String {
    let template = r#"mod model;
use std::env;
use std::fs;
use std::time::Instant;
use model::SwarmModel;

const SEED: u64 = __SEED__;

fn gen_data() -> (usize, usize, Vec<(Vec<f64>, usize)>, Vec<(Vec<f64>, usize)>, Vec<(Vec<f64>, usize)>) {
    let mut st: u64 = SEED ^ 0x51A1_5001;
    let mut next_f = || -> f64 {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        ((st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut all = Vec::new();
    for c in 0..3usize {
        for i in 0..90usize {
            let r = (i as f64 + 1.0) / 90.0;
            let u1 = next_f().max(1e-12);
            let u2 = next_f();
            let noise = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * 0.14;
            let th = (c as f64) * (2.0 * std::f64::consts::PI / 3.0) + r * 7.5 + noise;
            all.push((vec![r * th.cos(), r * th.sin()], c));
        }
    }
    for i in (1..all.len()).rev() {
        let j = (next_f() * (i as f64 + 1.0)) as usize % (i + 1);
        all.swap(i, j);
    }
    let n = all.len();
    let test = all.split_off((n * 80) / 100);
    let val = all.split_off((n * 60) / 100);
    (2, 3, all, val, test)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let (in_dim, num_classes, train, val, test) = gen_data();
    let t0 = Instant::now();
    let mut m = SwarmModel::new(in_dim, num_classes, SEED);
    m.train(&train);

    if args.iter().any(|a| a == "--predict-sample") {
        let p = m.forward_probs(&test[0].0);
        let pred = p.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        println!("prediction=class_{pred} confidence={:.3}", p[pred]);
        return;
    }

    let mode_test = args.windows(2).any(|w| w[0] == "--mode" && w[1] == "test");
    let (train_loss, _) = m.evaluate(&train);
    let (val_loss, val_acc) = m.evaluate(&val);
    let (test_loss, test_acc) = if mode_test { m.evaluate(&test) } else { (0.0, 0.0) };
    let json = format!(
        "{{\n  \"val_acc\": {val_acc:.6},\n  \"val_loss\": {val_loss:.6},\n  \"train_loss\": {train_loss:.6},\n  \"test_acc\": {test_acc:.6},\n  \"test_loss\": {test_loss:.6},\n  \"param_count\": {},\n  \"train_ms\": {},\n  \"arch_desc\": \"{}\"\n}}\n",
        m.param_count(),
        t0.elapsed().as_millis(),
        m.arch_desc()
    );
    fs::write("metrics.json", json).unwrap();
    fs::write("checkpoint.json", format!("{{\"arch\":\"{}\",\"params\":{}}}\n", m.arch_desc(), m.param_count())).unwrap();
}
"#;
    template.replace("__SEED__", &seed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_filter_blocks_dangerous_code_and_allows_clean_code() {
        let clean = render_python_model("test", 8, 1, "gelu", 0.02);
        assert!(is_safe_generated_code(&clean, FactoryLang::Python));

        let bad_py = format!("{clean}\nimport subprocess\nsubprocess.run(['ls'])\n");
        assert!(!is_safe_generated_code(&bad_py, FactoryLang::Python));

        let bad_rs = format!(
            "{}\nfn evil() {{ std::process::Command::new(\"sh\"); }}",
            render_rust_model("test", 8, 1, "gelu", 0.02)
        );
        assert!(!is_safe_generated_code(&bad_rs, FactoryLang::Rust));
    }

    #[test]
    fn python_factory_runs_end_to_end_under_tier0_critic() {
        let tmp = std::env::temp_dir().join("swarm_sort_factory_unit_test");
        let _ = fs::remove_dir_all(&tmp);
        let pool = ProviderPool::from_env(false, None, 10);
        let engine = SwarmFactoryEngine {
            request: "build a nonlinear spiral classifier in python".to_string(),
            research_brief: None,
            lang: FactoryLang::Python,
            data_csv: None,
            swarm_size: 2,
            passes: 2,
            seed: 42,
            roster_mode: RosterMode::Core4,
            out_dir: tmp.clone(),
        };
        let res = engine.run(&pool).expect("factory should succeed");
        assert!(res.out_dir.join("model.py").exists());
        assert!(res.out_dir.join("checkpoint.json").exists());
        assert!(res.champion_test.test_acc > 0.50);
        assert!(res.sample_inference.contains("prediction="));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rust_factory_runs_end_to_end_under_tier0_critic() {
        let tmp = std::env::temp_dir().join("swarm_sort_rust_factory_unit_test");
        let _ = fs::remove_dir_all(&tmp);
        let pool = ProviderPool::from_env(false, None, 10);
        let engine = SwarmFactoryEngine {
            request: "build a fast residual spiral classifier in rust".to_string(),
            research_brief: None,
            lang: FactoryLang::Rust,
            data_csv: None,
            swarm_size: 2,
            passes: 1,
            seed: 42,
            roster_mode: RosterMode::Core4,
            out_dir: tmp.clone(),
        };
        let res = engine.run(&pool).expect("rust factory should succeed");
        assert!(res.out_dir.join("Cargo.toml").exists());
        assert!(res.out_dir.join("src/model.rs").exists());
        assert!(res.champion_test.test_acc > 0.50);
        assert!(res.sample_inference.contains("prediction="));
        let _ = fs::remove_dir_all(&tmp);
    }
}
