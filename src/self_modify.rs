//! Sandboxed `rustc` Code Synthesis, Security Boundary Gate, Independent Verification & Rollback (`v3.0.0`).
//!
//! Compiles evolved [`ExprProgram`] artifacts (`EvolvedUpdateRule`, `EvolvedActivationExpr`,
//! `EngineSelectionExpr`) into standalone `#![forbid(unsafe_code)]` Rust modules, audits
//! generated source against strict sandbox security rules before invoking `rustc`, executes
//! the compiled binary with `env_clear()` to independently verify bit-exact parity (`< 1e-9`)
//! and measure native compiled-vs-VM speedup, and atomically promotes or rolls back modules.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::btc_pow::{bytes_to_hex, sha256};
use crate::expr_vm::{
    EngineSelectionExpr, EvolvedActivationExpr, EvolvedUpdateRule, ExprProgram,
    ACTIVATION_INPUT_NAMES, SELECTION_INPUT_NAMES, UPDATE_RULE_INPUT_NAMES,
};
use crate::model::{extract_json_bracket_section, split_top_level_objects};
use crate::providers::{
    extract_json_bool_for_key, extract_json_number_for_key, extract_json_string_for_key,
    json_escape,
};
use crate::recovery::atomic_write_bytes;
use crate::rng::Rng;

const VERIFY_VECTORS: usize = 64;
const BENCH_ITERS: usize = 200_000;
const MAX_REGISTRY_RECORDS: usize = 256;
const BIT_EXACT_TOL: f64 = 1.0e-9;
const PROMOTE_DIFF_TOL: f64 = 1.0e-7;
const RUSTC_TIMEOUT: Duration = Duration::from_secs(15);
const SANDBOX_RUN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SUBPROCESS_OUTPUT_BYTES: usize = 64 * 1024;

/// Result of static security auditing before any `rustc` invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecurityAuditResult {
    pub passed: bool,
    pub violations: Vec<String>,
}

/// Checks whether a candidate generated Rust source file obeys the strict sandbox security boundary.
///
/// Enforces:
/// 1. File MUST begin with `#![forbid(unsafe_code)]`.
/// 2. Zero block comments (`/*`, `*/`) anywhere; line comments (`//...`) are stripped safely
///    before token/whitespace normalization so comments can never split or disguise tokens.
/// 3. Zero occurrences of dangerous APIs, FFI, inline assembly, macros, filesystem/network/
///    process/env/io/path/thread/ptr access, raw identifiers (`r#`), modules, or `unsafe`.
/// 4. Explicit strict allowlist on EVERY `use` statement and EVERY `std::` path occurrence:
///    ONLY `std::hint::black_box` and `std::time::Instant` are permitted.
pub fn verify_generated_rust_security(source: &str) -> SecurityAuditResult {
    let mut violations = Vec::new();
    let trimmed = source.trim_start();

    let after_forbid = if let Some(rest) = trimmed.strip_prefix("#![forbid(unsafe_code)]") {
        rest
    } else {
        violations.push("missing mandatory leading '#![forbid(unsafe_code)]' directive".to_string());
        trimmed
    };

    // 0. Reject ANY non-ASCII character (blocks Unicode Pattern_White_Space U+200E/U+200F,
    //    BiDi overrides, and homoglyph token-splitting bypasses unconditionally).
    if !source.is_ascii() {
        violations.push("forbidden non-ASCII character detected in generated source".to_string());
    }

    // 1. Reject ALL block comment delimiters completely on raw source.
    if source.contains("/*") || source.contains("*/") {
        violations.push("forbidden block comment delimiter ('/*' or '*/') detected".to_string());
    }

    // 2. Strip `//...` line comments safely (respecting string/char literals) so comments can
    //    neither split tokens across lines (`std//x\n::fs`) nor hide code after `"//"`.
    let stripped = strip_line_comments(after_forbid);

    // 3. Normalized view collapsing whitespace around `::`, `!`, `[`, `]`, `#`, `{`, `}`, `;`
    //    on comment-stripped source to block evasion tricks like `std :: fs` or `include !`.
    let compact = collapse_punct_whitespace(&stripped);

    // 4. Reject secondary inner attributes (`#![...]` after leading `#![forbid(unsafe_code)]`)
    //    and any secondary `unsafe_code` mention.
    if after_forbid.contains("unsafe_code") || compact.contains("unsafe_code") {
        violations.push("forbidden secondary 'unsafe_code' attribute detected".to_string());
    }
    if stripped.contains("#![") || compact.contains("#![") {
        violations.push("forbidden secondary inner attribute '#![' detected".to_string());
    }

    // 5. Exact path/macro/attribute patterns checked on stripped and whitespace-collapsed source.
    const FORBIDDEN_SUBSTRINGS: &[&str] = &[
        "macro_rules!",
        "include!",
        "include_str!",
        "include_bytes!",
        "env!",
        "option_env!",
        "concat!",
        "#[path",
        "#[export_name",
        "#[no_mangle",
        "#[link",
        "#[cfg_attr",
        "r#",
        "r\"",
        "br\"",
        "cr\"",
        "asm!",
        "global_asm!",
        "core::",
        "alloc::",
        "fs::",
        "process::",
        "net::",
        "env::",
        "os::",
        "ffi::",
        "ptr::",
        "io::",
        "path::",
        "thread::",
        "File::",
    ];

    for &pat in FORBIDDEN_SUBSTRINGS {
        if stripped.contains(pat) || compact.contains(pat) {
            violations.push(format!("forbidden pattern detected: '{pat}'"));
        }
    }

    // 6. Word-boundary sensitive dangerous identifiers/keywords.
    const FORBIDDEN_WORDS: &[&str] = &[
        "unsafe",
        "extern",
        "mod",
        "transmute",
        "libc",
        "Command",
        "TcpStream",
        "TcpListener",
        "UdpSocket",
        "UnixStream",
        "UnixListener",
        "UnixDatagram",
        "OpenOptions",
    ];
    for &word in FORBIDDEN_WORDS {
        if contains_identifier_token(&stripped, word) || contains_identifier_token(&compact, word) {
            violations.push(format!("forbidden identifier detected: '{word}'"));
        }
    }

    if contains_extern_keyword(&stripped) || contains_extern_keyword(&compact) {
        violations.push("forbidden 'extern' linkage detected".to_string());
    }

    // 7. Strict `use` statement allowlist: ONLY `use std::hint::black_box;` or `use std::time::Instant;`.
    verify_use_statement_allowlist(&stripped, &mut violations);

    // 8. Strict `std::` path allowlist: ONLY `std::hint::black_box` or `std::time::Instant`.
    verify_std_path_allowlist(&compact, &mut violations);

    SecurityAuditResult {
        passed: violations.is_empty(),
        violations,
    }
}

/// Strips `//...` line comments while preserving newlines and respecting string & char literals
/// so `"//"` or `'"'` can never cause real code to be misclassified as a comment.
fn strip_line_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let ch = chars[i];
        // Handle `//` line comment
        if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            if i < n && chars[i] == '\n' {
                out.push('\n');
                i += 1;
            }
            continue;
        }
        // Handle simple raw strings `r"..."`, `br"..."`, and `cr"..."`
        // (note: `r#`, `r"`, `br"`, `cr"` are also unconditionally rejected by the security gate).
        let is_raw_str_r = ch == 'r'
            && i + 1 < n
            && chars[i + 1] == '"'
            && (i == 0
                || !is_ident_char(chars[i - 1])
                || ((chars[i - 1] == 'b' || chars[i - 1] == 'c')
                    && (i == 1 || !is_ident_char(chars[i - 2]))));
        if is_raw_str_r {
            out.push('r');
            out.push('"');
            i += 2;
            while i < n {
                let c = chars[i];
                out.push(c);
                i += 1;
                if c == '"' {
                    break;
                }
            }
            continue;
        }
        // Handle standard string literal `"..."`
        if ch == '"' {
            out.push(ch);
            i += 1;
            while i < n {
                let c = chars[i];
                out.push(c);
                i += 1;
                if c == '\\' && i < n {
                    out.push(chars[i]);
                    i += 1;
                } else if c == '"' {
                    break;
                }
            }
            continue;
        }
        // Handle char literals like `'"'` or `'\\'` (avoid confusing `'a` lifetimes with chars)
        if ch == '\'' {
            if i + 2 < n && chars[i + 1] != '\\' && chars[i + 1] != '\'' && chars[i + 2] == '\'' {
                out.push(chars[i]);
                out.push(chars[i + 1]);
                out.push(chars[i + 2]);
                i += 3;
                continue;
            }
            if i + 3 < n && chars[i + 1] == '\\' && chars[i + 3] == '\'' {
                out.push(chars[i]);
                out.push(chars[i + 1]);
                out.push(chars[i + 2]);
                out.push(chars[i + 3]);
                i += 4;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn verify_use_statement_allowlist(stripped: &str, violations: &mut Vec<String>) {
    let mut start = 0usize;
    while let Some(rel) = stripped[start..].find("use") {
        let abs = start + rel;
        let end = abs + "use".len();
        let before_ok = stripped[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        let next_ch = stripped[end..].chars().next();
        let after_ok = next_ch.is_some_and(|c| c.is_whitespace() || c == ':');
        if before_ok && after_ok {
            if let Some(semi_rel) = stripped[end..].find(';') {
                let raw_body = &stripped[end..end + semi_rel];
                let norm_body = collapse_punct_whitespace(raw_body);
                let norm_trimmed = norm_body.trim();
                let allowed = norm_trimmed == "std::hint::black_box"
                    || norm_trimmed == "std::time::Instant";
                if !allowed {
                    violations.push(format!(
                        "disallowed 'use' statement: 'use {norm_trimmed};'"
                    ));
                }
                start = end + semi_rel + 1;
                continue;
            } else {
                violations.push("unterminated 'use' statement detected".to_string());
                return;
            }
        }
        start = abs + 1;
    }
}

fn verify_std_path_allowlist(compact: &str, violations: &mut Vec<String>) {
    let mut start = 0usize;
    while let Some(rel) = compact[start..].find("std::") {
        let abs = start + rel;
        let before_ok = compact[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        if before_ok {
            let tail = &compact[abs..];
            let allowed_black_box = tail
                .strip_prefix("std::hint::black_box")
                .is_some_and(|rest| {
                    rest.chars()
                        .next()
                        .is_none_or(|c| !is_ident_char(c) && c != ':')
                });
            let allowed_instant = tail.strip_prefix("std::time::Instant").is_some_and(|rest| {
                rest.chars().next().is_none_or(|c| !is_ident_char(c))
            });
            if !allowed_black_box && !allowed_instant {
                let snippet: String = tail.chars().take(36).collect();
                violations.push(format!("disallowed 'std::' path detected: '{snippet}'"));
            }
        }
        start = abs + "std::".len();
    }
}

fn collapse_punct_whitespace(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            let prev = out.chars().last();
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let next = chars.get(j).copied();
            let touches_punct =
                prev.is_some_and(|p| matches!(p, ':' | '!' | '[' | ']' | '#' | '{' | '}' | ';'))
                    || next.is_some_and(|n| matches!(n, ':' | '!' | '[' | ']' | '{' | '}' | ';'));
            if !touches_punct {
                out.push(' ');
            }
            i = j;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn contains_identifier_token(src: &str, token: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = src[start..].find(token) {
        let abs = start + rel;
        let end = abs + token.len();
        let before_ok = src[..abs].chars().next_back().is_none_or(|c| !is_ident_char(c));
        let after_ok = src[end..].chars().next().is_none_or(|c| !is_ident_char(c));
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn contains_extern_keyword(src: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = src[start..].find("extern") {
        let abs = start + rel;
        let end = abs + "extern".len();
        let before_ok = src[..abs].chars().next_back().is_none_or(|c| !is_ident_char(c));
        let next_ch = src[end..].chars().next();
        if before_ok && next_ch.is_some_and(|c| c.is_whitespace() || c == '"') {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Runs a subprocess with a strict wall-clock `timeout` and per-stream `max_bytes` RAM cap.
///
/// Spawns dedicated reader threads bounded via `Read::take(max_bytes as u64)` so hostile or
/// runaway child processes can never exhaust memory or deadlock pipe buffers, polls
/// `child.try_wait()` every 10ms, and kills + reaps the child cleanly on timeout.
fn run_command_with_timeout_and_cap(
    cmd: &mut Command,
    timeout: Duration,
    max_bytes: usize,
) -> Result<(Option<i32>, String, String, bool), String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn command: {e}"))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let cap = max_bytes as u64;

    let stdout_handle = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(out) = stdout_pipe {
            let _ = out.take(cap).read_to_end(&mut buf);
        }
        buf
    });

    let stderr_handle = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(err) = stderr_pipe {
            let _ = err.take(cap).read_to_end(&mut buf);
        }
        buf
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
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(format!("error waiting on child process: {e}"));
            }
        }
    };

    let stdout_bytes = stdout_handle.join().unwrap_or_default();
    let stderr_bytes = stderr_handle.join().unwrap_or_default();
    let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();

    Ok((exit_code, stdout, stderr, timed_out))
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Complete audit, compilation, verification, benchmark, and promotion/rollback record
/// for one synthesized pure-Rust engine module.
#[derive(Clone, Debug)]
pub struct SynthesizedModuleRecord {
    pub id: usize,
    pub kind: String,
    pub name: String,
    pub generation: usize,
    pub formula: String,
    pub source_sha256: String,
    pub security_passed: bool,
    pub compiled_ok: bool,
    pub verification_passed: bool,
    pub bit_exact_parity: bool,
    pub max_abs_diff: f64,
    pub compiled_ns_per_eval: f64,
    pub vm_ns_per_eval: f64,
    pub compiled_speedup_x: f64,
    pub promoted: bool,
    pub rolled_back: bool,
    pub reason: String,
    pub module_path: Option<String>,
}

impl SynthesizedModuleRecord {
    pub fn to_json(&self) -> String {
        let path_json = match &self.module_path {
            Some(p) => format!("\"{}\"", json_escape(p)),
            None => "null".to_string(),
        };
        let max_diff_json = if self.max_abs_diff.is_finite() && self.max_abs_diff >= 0.0 {
            format!("{:.12e}", self.max_abs_diff)
        } else {
            "null".to_string()
        };
        format!(
            "{{\"id\":{},\"kind\":\"{}\",\"name\":\"{}\",\"generation\":{},\"formula\":\"{}\",\"source_sha256\":\"{}\",\"security_passed\":{},\"compiled_ok\":{},\"verification_passed\":{},\"bit_exact_parity\":{},\"max_abs_diff\":{},\"compiled_ns_per_eval\":{:.6},\"vm_ns_per_eval\":{:.6},\"compiled_speedup_x\":{:.4},\"promoted\":{},\"rolled_back\":{},\"reason\":\"{}\",\"module_path\":{}}}",
            self.id,
            json_escape(&self.kind),
            json_escape(&self.name),
            self.generation,
            json_escape(&self.formula),
            json_escape(&self.source_sha256),
            self.security_passed,
            self.compiled_ok,
            self.verification_passed,
            self.bit_exact_parity,
            max_diff_json,
            sanitize_nonneg(self.compiled_ns_per_eval),
            sanitize_nonneg(self.vm_ns_per_eval),
            sanitize_nonneg(self.compiled_speedup_x),
            self.promoted,
            self.rolled_back,
            json_escape(&self.reason),
            path_json,
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let id = extract_json_usize_bounded(raw, "id", 1_000_000_000)?;
        let kind = extract_json_string_for_key(raw, "kind")
            .ok_or_else(|| "missing 'kind' in SynthesizedModuleRecord".to_string())?;
        let name = extract_json_string_for_key(raw, "name")
            .ok_or_else(|| "missing 'name' in SynthesizedModuleRecord".to_string())?;
        let generation = extract_json_usize_bounded(raw, "generation", 100_000_000)?;
        let formula = extract_json_string_for_key(raw, "formula")
            .ok_or_else(|| "missing 'formula' in SynthesizedModuleRecord".to_string())?;
        let source_sha256 = extract_json_string_for_key(raw, "source_sha256")
            .ok_or_else(|| "missing 'source_sha256' in SynthesizedModuleRecord".to_string())?;
        let security_passed = extract_json_bool_for_key(raw, "security_passed")
            .ok_or_else(|| "missing 'security_passed'".to_string())?;
        let compiled_ok = extract_json_bool_for_key(raw, "compiled_ok")
            .ok_or_else(|| "missing 'compiled_ok'".to_string())?;
        let verification_passed = extract_json_bool_for_key(raw, "verification_passed")
            .ok_or_else(|| "missing 'verification_passed'".to_string())?;
        let bit_exact_parity = extract_json_bool_for_key(raw, "bit_exact_parity")
            .ok_or_else(|| "missing 'bit_exact_parity'".to_string())?;
        let max_abs_diff = match extract_optional_finite_f64(raw, "max_abs_diff")? {
            Some(v) => sanitize_nonneg(v),
            None => f64::INFINITY,
        };
        let compiled_ns_per_eval =
            sanitize_nonneg(extract_finite_f64(raw, "compiled_ns_per_eval")?);
        let vm_ns_per_eval = sanitize_nonneg(extract_finite_f64(raw, "vm_ns_per_eval")?);
        let compiled_speedup_x = sanitize_nonneg(extract_finite_f64(raw, "compiled_speedup_x")?);
        let promoted = extract_json_bool_for_key(raw, "promoted")
            .ok_or_else(|| "missing 'promoted'".to_string())?;
        let rolled_back = extract_json_bool_for_key(raw, "rolled_back")
            .ok_or_else(|| "missing 'rolled_back'".to_string())?;
        let reason = extract_json_string_for_key(raw, "reason")
            .ok_or_else(|| "missing 'reason'".to_string())?;
        let module_path = extract_json_string_for_key(raw, "module_path");

        Ok(Self {
            id,
            kind,
            name,
            generation,
            formula,
            source_sha256,
            security_passed,
            compiled_ok,
            verification_passed,
            bit_exact_parity,
            max_abs_diff,
            compiled_ns_per_eval,
            vm_ns_per_eval,
            compiled_speedup_x,
            promoted,
            rolled_back,
            reason,
            module_path,
        })
    }
}

/// Synthesizes, security-audits, compiles via sandboxed `rustc`, independently verifies,
/// benchmarks against the in-process VM, and promotes/rolls back an [`EvolvedUpdateRule`].
pub fn synthesize_compile_and_verify_update_rule(
    state_dir: &Path,
    rule: &EvolvedUpdateRule,
    generation: usize,
    module_id: usize,
) -> SynthesizedModuleRecord {
    synthesize_compile_and_verify_program(
        state_dir,
        "update_rule",
        &rule.name,
        &rule.program,
        &UPDATE_RULE_INPUT_NAMES,
        generation,
        module_id,
    )
}

/// Synthesizes, security-audits, compiles via sandboxed `rustc`, independently verifies,
/// benchmarks against the in-process VM, and promotes/rolls back an [`EvolvedActivationExpr`].
pub fn synthesize_compile_and_verify_activation(
    state_dir: &Path,
    act: &EvolvedActivationExpr,
    generation: usize,
    module_id: usize,
) -> SynthesizedModuleRecord {
    synthesize_compile_and_verify_program(
        state_dir,
        "activation",
        &act.name,
        &act.program,
        &ACTIVATION_INPUT_NAMES,
        generation,
        module_id,
    )
}

/// Synthesizes, security-audits, compiles via sandboxed `rustc`, independently verifies,
/// benchmarks against the in-process VM, and promotes/rolls back an [`EngineSelectionExpr`].
pub fn synthesize_compile_and_verify_selection_policy(
    state_dir: &Path,
    policy: &EngineSelectionExpr,
    generation: usize,
    module_id: usize,
) -> SynthesizedModuleRecord {
    synthesize_compile_and_verify_program(
        state_dir,
        "selection_policy",
        &policy.name,
        &policy.program,
        &SELECTION_INPUT_NAMES,
        generation,
        module_id,
    )
}

/// Unified pipeline compiling any validated [`ExprProgram`] into a standalone pure-Rust module.
pub fn synthesize_compile_and_verify_program(
    state_dir: &Path,
    kind: &str,
    name: &str,
    program: &ExprProgram,
    input_names: &[&str],
    generation: usize,
    module_id: usize,
) -> SynthesizedModuleRecord {
    if let Err(err) = program.validate() {
        return rejected_record(
            module_id,
            kind,
            name,
            generation,
            "<invalid_expr_program>",
            "",
            false,
            format!("program failed Tier-0 validation: {err}"),
        );
    }
    let formula = program.to_formula(input_names);

    let n_in = program.num_inputs;
    let test_vectors = build_deterministic_test_vectors(n_in, module_id, generation);
    let expected_outputs: Vec<f64> = test_vectors.iter().map(|v| program.eval(v)).collect();

    // Benchmark in-process register VM over the exact same 64 test vectors & 200_000 iterations.
    let vm_ns_per_eval = benchmark_vm_ns_per_eval(program, &test_vectors);

    let fn_source = program.emit_rust_fn("synthesized_fn", input_names);
    let promoted_lib_source = build_promoted_lib_source(kind, name, generation, &fn_source);
    let harness_source =
        build_verification_harness_source(&fn_source, n_in, &test_vectors, &expected_outputs);

    compile_and_verify_raw_source(
        state_dir,
        kind,
        name,
        &formula,
        generation,
        module_id,
        &harness_source,
        &promoted_lib_source,
        vm_ns_per_eval,
    )
}

/// Runs the strict security boundary gate, sandbox `rustc` compilation, isolated `env_clear()`
/// execution, verification parsing, and atomic promotion/rollback on raw Rust sources.
#[allow(clippy::too_many_arguments)]
pub fn compile_and_verify_raw_source(
    state_dir: &Path,
    kind: &str,
    name: &str,
    formula: &str,
    generation: usize,
    module_id: usize,
    harness_source: &str,
    promoted_lib_source: &str,
    vm_ns_per_eval: f64,
) -> SynthesizedModuleRecord {
    let safe_kind = sanitize_file_token(kind, "module");
    let lib_hash = bytes_to_hex(&sha256(promoted_lib_source.as_bytes()));

    // 1. Mandatory static security audit BEFORE writing or invoking rustc.
    let audit_harness = verify_generated_rust_security(harness_source);
    let audit_lib = verify_generated_rust_security(promoted_lib_source);
    if !audit_harness.passed || !audit_lib.passed {
        let mut all_v = audit_harness.violations;
        all_v.extend(audit_lib.violations);
        // NB-5: quarantine the exact offending source accurately.
        let failing_source = if !audit_harness.passed {
            harness_source
        } else {
            promoted_lib_source
        };
        let rej_path = state_dir
            .join("self_mod_sandbox")
            .join("rejected")
            .join(format!("rej_{module_id:04}_{safe_kind}.rs"));
        let _ = atomic_write_bytes(&rej_path, failing_source.as_bytes());
        let rej_hash = bytes_to_hex(&sha256(failing_source.as_bytes()));
        return rejected_record(
            module_id,
            kind,
            name,
            generation,
            formula,
            &rej_hash,
            false,
            format!("security gate blocked synthesis: {}", all_v.join("; ")),
        );
    }

    // 2. Atomically materialize candidate source inside isolated sandbox subdir;
    //    TempDirGuard guarantees cleanup of `cand_{module_id}` on every exit path (NB-5).
    let cand_dir = state_dir
        .join("self_mod_sandbox")
        .join(format!("cand_{module_id}"));
    let _cand_guard = TempDirGuard(cand_dir.clone());
    let src_path = cand_dir.join("module.rs");
    let bin_path = cand_dir.join("verify_bin");
    if let Err(err) = atomic_write_bytes(&src_path, harness_source.as_bytes()) {
        return rejected_record(
            module_id,
            kind,
            name,
            generation,
            formula,
            &lib_hash,
            true,
            format!("sandbox write failed: {err}"),
        );
    }

    // Helper building a sanitized `rustc` command with minimal clean environment (no API keys).
    let build_rustc_cmd = || {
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
    };

    // 3. Compile harness via direct `Command::new("rustc")` with hard 15s timeout & 64 KiB cap.
    let mut compile_cmd = build_rustc_cmd();
    compile_cmd
        .args(["--edition", "2021", "-O", "-D", "warnings", "-o"])
        .arg(&bin_path)
        .arg(&src_path);

    let (compile_code, _compile_stdout, compile_stderr, compile_timed_out) =
        match run_command_with_timeout_and_cap(
            &mut compile_cmd,
            RUSTC_TIMEOUT,
            MAX_SUBPROCESS_OUTPUT_BYTES,
        ) {
            Ok(out) => out,
            Err(err) => {
                return rejected_record(
                    module_id,
                    kind,
                    name,
                    generation,
                    formula,
                    &lib_hash,
                    true,
                    format!("failed to spawn rustc: {err}"),
                );
            }
        };

    if compile_timed_out || compile_code != Some(0) {
        let reason = if compile_timed_out {
            format!(
                "rustc harness compilation timed out after {}s",
                RUSTC_TIMEOUT.as_secs()
            )
        } else {
            let snippet: String = compile_stderr.chars().take(240).collect();
            format!("rustc compilation rejected: {}", snippet.replace('\n', " "))
        };
        return SynthesizedModuleRecord {
            id: module_id,
            kind: kind.to_string(),
            name: name.to_string(),
            generation,
            formula: formula.to_string(),
            source_sha256: lib_hash,
            security_passed: true,
            compiled_ok: false,
            verification_passed: false,
            bit_exact_parity: false,
            max_abs_diff: f64::INFINITY,
            compiled_ns_per_eval: 0.0,
            vm_ns_per_eval: sanitize_nonneg(vm_ns_per_eval),
            compiled_speedup_x: 0.0,
            promoted: false,
            rolled_back: true,
            reason,
            module_path: None,
        };
    }

    // 4. Execute compiled binary with empty environment (`env_clear()`), hard 5s timeout & 64 KiB cap.
    let mut run_cmd = Command::new(&bin_path);
    run_cmd.env_clear();
    let (run_code, stdout, run_stderr, run_timed_out) =
        match run_command_with_timeout_and_cap(
            &mut run_cmd,
            SANDBOX_RUN_TIMEOUT,
            MAX_SUBPROCESS_OUTPUT_BYTES,
        ) {
            Ok(out) => out,
            Err(err) => {
                return SynthesizedModuleRecord {
                    id: module_id,
                    kind: kind.to_string(),
                    name: name.to_string(),
                    generation,
                    formula: formula.to_string(),
                    source_sha256: lib_hash,
                    security_passed: true,
                    compiled_ok: true,
                    verification_passed: false,
                    bit_exact_parity: false,
                    max_abs_diff: f64::INFINITY,
                    compiled_ns_per_eval: 0.0,
                    vm_ns_per_eval: sanitize_nonneg(vm_ns_per_eval),
                    compiled_speedup_x: 0.0,
                    promoted: false,
                    rolled_back: true,
                    reason: format!("sandbox binary execution failed: {err}"),
                    module_path: None,
                };
            }
        };

    if run_timed_out {
        return SynthesizedModuleRecord {
            id: module_id,
            kind: kind.to_string(),
            name: name.to_string(),
            generation,
            formula: formula.to_string(),
            source_sha256: lib_hash,
            security_passed: true,
            compiled_ok: true,
            verification_passed: false,
            bit_exact_parity: false,
            max_abs_diff: f64::INFINITY,
            compiled_ns_per_eval: 0.0,
            vm_ns_per_eval: sanitize_nonneg(vm_ns_per_eval),
            compiled_speedup_x: 0.0,
            promoted: false,
            rolled_back: true,
            reason: format!(
                "sandbox binary timed out after {}s and was terminated",
                SANDBOX_RUN_TIMEOUT.as_secs()
            ),
            module_path: None,
        };
    }

    let parsed = if run_code == Some(0) {
        parse_verify_ok(&stdout)
    } else {
        None
    };

    let (max_abs_diff, compiled_ns_per_eval) = match parsed {
        Some((diff, ns)) if diff.is_finite() && ns.is_finite() && ns > 0.0 => (diff, ns),
        _ => {
            let msg: String = format!("{} {}", stdout.trim(), run_stderr.trim())
                .chars()
                .take(220)
                .collect();
            return SynthesizedModuleRecord {
                id: module_id,
                kind: kind.to_string(),
                name: name.to_string(),
                generation,
                formula: formula.to_string(),
                source_sha256: lib_hash,
                security_passed: true,
                compiled_ok: true,
                verification_passed: false,
                bit_exact_parity: false,
                max_abs_diff: f64::INFINITY,
                compiled_ns_per_eval: 0.0,
                vm_ns_per_eval: sanitize_nonneg(vm_ns_per_eval),
                compiled_speedup_x: 0.0,
                promoted: false,
                rolled_back: true,
                reason: format!("verification harness failed: {}", msg.replace('\n', " ")),
                module_path: None,
            };
        }
    };

    let bit_exact_parity = max_abs_diff < BIT_EXACT_TOL;
    let verification_passed = bit_exact_parity && max_abs_diff < PROMOTE_DIFF_TOL;
    let vm_ns = sanitize_nonneg(vm_ns_per_eval);
    let compiled_speedup_x = if compiled_ns_per_eval > 1e-9 && vm_ns > 0.0 {
        vm_ns / compiled_ns_per_eval
    } else {
        0.0
    };

    if verification_passed {
        // NB-5: Also verify `promoted_lib_source` itself compiles cleanly as a standalone
        // `--crate-type lib --edition 2021 -O -D warnings` crate before promoting it!
        let lib_src_path = cand_dir.join("promoted_lib.rs");
        let lib_out_path = cand_dir.join("libpromoted_module.rlib");
        if let Err(err) = atomic_write_bytes(&lib_src_path, promoted_lib_source.as_bytes()) {
            return SynthesizedModuleRecord {
                id: module_id,
                kind: kind.to_string(),
                name: name.to_string(),
                generation,
                formula: formula.to_string(),
                source_sha256: lib_hash,
                security_passed: true,
                compiled_ok: false,
                verification_passed: false,
                bit_exact_parity,
                max_abs_diff,
                compiled_ns_per_eval,
                vm_ns_per_eval: vm_ns,
                compiled_speedup_x,
                promoted: false,
                rolled_back: true,
                reason: format!("failed writing promoted_lib candidate: {err}"),
                module_path: None,
            };
        }
        let mut lib_cmd = build_rustc_cmd();
        lib_cmd
            .args([
                "--crate-type",
                "lib",
                "--edition",
                "2021",
                "-O",
                "-D",
                "warnings",
                "-o",
            ])
            .arg(&lib_out_path)
            .arg(&lib_src_path);
        let lib_compile_res = run_command_with_timeout_and_cap(
            &mut lib_cmd,
            RUSTC_TIMEOUT,
            MAX_SUBPROCESS_OUTPUT_BYTES,
        );
        match lib_compile_res {
            Ok((Some(0), _, _, false)) => {}
            Ok((_, _, lib_stderr, lib_timed_out)) => {
                let reason = if lib_timed_out {
                    format!(
                        "promoted_lib rustc --crate-type lib timed out after {}s",
                        RUSTC_TIMEOUT.as_secs()
                    )
                } else {
                    let snippet: String = lib_stderr.chars().take(240).collect();
                    format!(
                        "promoted_lib rustc --crate-type lib rejected: {}",
                        snippet.replace('\n', " ")
                    )
                };
                return SynthesizedModuleRecord {
                    id: module_id,
                    kind: kind.to_string(),
                    name: name.to_string(),
                    generation,
                    formula: formula.to_string(),
                    source_sha256: lib_hash,
                    security_passed: true,
                    compiled_ok: false,
                    verification_passed: false,
                    bit_exact_parity,
                    max_abs_diff,
                    compiled_ns_per_eval,
                    vm_ns_per_eval: vm_ns,
                    compiled_speedup_x,
                    promoted: false,
                    rolled_back: true,
                    reason,
                    module_path: None,
                };
            }
            Err(err) => {
                return SynthesizedModuleRecord {
                    id: module_id,
                    kind: kind.to_string(),
                    name: name.to_string(),
                    generation,
                    formula: formula.to_string(),
                    source_sha256: lib_hash,
                    security_passed: true,
                    compiled_ok: false,
                    verification_passed: false,
                    bit_exact_parity,
                    max_abs_diff,
                    compiled_ns_per_eval,
                    vm_ns_per_eval: vm_ns,
                    compiled_speedup_x,
                    promoted: false,
                    rolled_back: true,
                    reason: format!("failed spawning rustc for promoted_lib: {err}"),
                    module_path: None,
                };
            }
        }

        let verified_path = state_dir
            .join("verified_modules")
            .join(format!("mod_{module_id:04}_{safe_kind}.rs"));
        if let Err(err) = atomic_write_bytes(&verified_path, promoted_lib_source.as_bytes()) {
            return SynthesizedModuleRecord {
                id: module_id,
                kind: kind.to_string(),
                name: name.to_string(),
                generation,
                formula: formula.to_string(),
                source_sha256: lib_hash,
                security_passed: true,
                compiled_ok: true,
                verification_passed: true,
                bit_exact_parity,
                max_abs_diff,
                compiled_ns_per_eval,
                vm_ns_per_eval: vm_ns,
                compiled_speedup_x,
                promoted: false,
                rolled_back: true,
                reason: format!("atomic promotion write failed: {err}"),
                module_path: None,
            };
        }

        SynthesizedModuleRecord {
            id: module_id,
            kind: kind.to_string(),
            name: name.to_string(),
            generation,
            formula: formula.to_string(),
            source_sha256: lib_hash,
            security_passed: true,
            compiled_ok: true,
            verification_passed: true,
            bit_exact_parity,
            max_abs_diff,
            compiled_ns_per_eval,
            vm_ns_per_eval: vm_ns,
            compiled_speedup_x,
            promoted: true,
            rolled_back: false,
            reason: format!(
                "verified bit-exact parity (max_diff={max_abs_diff:.2e}, speedup={compiled_speedup_x:.2}x)"
            ),
            module_path: Some(verified_path.to_string_lossy().into_owned()),
        }
    } else {
        SynthesizedModuleRecord {
            id: module_id,
            kind: kind.to_string(),
            name: name.to_string(),
            generation,
            formula: formula.to_string(),
            source_sha256: lib_hash,
            security_passed: true,
            compiled_ok: true,
            verification_passed: false,
            bit_exact_parity,
            max_abs_diff,
            compiled_ns_per_eval,
            vm_ns_per_eval: vm_ns,
            compiled_speedup_x,
            promoted: false,
            rolled_back: true,
            reason: format!(
                "parity drift exceeded tolerance (max_abs_diff={max_abs_diff:.3e} >= {BIT_EXACT_TOL:.1e})"
            ),
            module_path: None,
        }
    }
}

/// Persistent registry tracking all synthesized, promoted, and rolled-back Rust modules.
#[derive(Clone, Debug)]
pub struct SynthesizedModuleRegistry {
    pub records: Vec<SynthesizedModuleRecord>,
    pub total_attempted: usize,
    pub total_promoted: usize,
    pub total_rolled_back: usize,
    pub total_security_rejections: usize,
}

impl Default for SynthesizedModuleRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SynthesizedModuleRegistry {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            total_attempted: 0,
            total_promoted: 0,
            total_rolled_back: 0,
            total_security_rejections: 0,
        }
    }

    pub fn record(&mut self, rec: SynthesizedModuleRecord) {
        self.total_attempted = self.total_attempted.saturating_add(1);
        if rec.promoted {
            self.total_promoted = self.total_promoted.saturating_add(1);
        }
        if rec.rolled_back {
            self.total_rolled_back = self.total_rolled_back.saturating_add(1);
        }
        if !rec.security_passed {
            self.total_security_rejections = self.total_security_rejections.saturating_add(1);
        }
        self.records.push(rec);
        if self.records.len() > MAX_REGISTRY_RECORDS {
            let drop_n = self.records.len() - MAX_REGISTRY_RECORDS;
            self.records.drain(0..drop_n);
        }
    }

    pub fn registry_path(state_dir: &Path) -> PathBuf {
        state_dir.join("synthesized_modules_registry.json")
    }

    pub fn save(&self, state_dir: &Path) -> Result<(), String> {
        let path = Self::registry_path(state_dir);
        atomic_write_bytes(&path, self.to_json().as_bytes())
    }

    pub fn load_or_new(state_dir: &Path) -> Self {
        let path = Self::registry_path(state_dir);
        if !path.exists() {
            return Self::new();
        }
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| Self::from_json(&s).ok())
            .unwrap_or_else(Self::new)
    }

    pub fn to_json(&self) -> String {
        let items: Vec<String> = self.records.iter().map(|r| r.to_json()).collect();
        format!(
            "{{\n  \"total_attempted\": {},\n  \"total_promoted\": {},\n  \"total_rolled_back\": {},\n  \"total_security_rejections\": {},\n  \"records\": [\n    {}\n  ]\n}}",
            self.total_attempted,
            self.total_promoted,
            self.total_rolled_back,
            self.total_security_rejections,
            items.join(",\n    "),
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let total_attempted = extract_json_usize_bounded(raw, "total_attempted", 100_000_000)?;
        let total_promoted = extract_json_usize_bounded(raw, "total_promoted", 100_000_000)?;
        let total_rolled_back = extract_json_usize_bounded(raw, "total_rolled_back", 100_000_000)?;
        let total_security_rejections =
            extract_json_usize_bounded(raw, "total_security_rejections", 100_000_000)?;

        let sec = extract_json_bracket_section(raw, "\"records\"", '[', ']')
            .ok_or_else(|| "missing 'records' array in SynthesizedModuleRegistry".to_string())?;
        let objs = split_top_level_objects(sec);
        if objs.is_empty() && !sec.trim().is_empty() {
            return Err(
                "malformed non-empty 'records' array in SynthesizedModuleRegistry".to_string(),
            );
        }
        if objs.len() > MAX_REGISTRY_RECORDS {
            return Err(format!(
                "SynthesizedModuleRegistry records {} exceeds safety bound {MAX_REGISTRY_RECORDS}",
                objs.len()
            ));
        }
        let mut records = Vec::with_capacity(objs.len());
        for obj in objs {
            records.push(SynthesizedModuleRecord::from_json(obj)?);
        }

        Ok(Self {
            records,
            total_attempted,
            total_promoted,
            total_rolled_back,
            total_security_rejections,
        })
    }
}

// ============================================================================
// Internal Harness Generation & Benchmark Helpers
// ============================================================================

fn build_deterministic_test_vectors(
    num_inputs: usize,
    module_id: usize,
    generation: usize,
) -> Vec<Vec<f64>> {
    let seed = ((module_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((generation as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x5E1F_0D1F_CAFE;
    let mut rng = Rng::new(seed);
    let mut vecs = Vec::with_capacity(VERIFY_VECTORS);
    for idx in 0..VERIFY_VECTORS {
        let mut v = Vec::with_capacity(num_inputs);
        for j in 0..num_inputs {
            let val = match idx {
                0 => 0.0,
                1 => 1.0,
                2 => -1.0,
                3 => 1.0e-4 * if j % 2 == 0 { 1.0 } else { -1.0 },
                4 => 5.0 * if j % 2 == 0 { 1.0 } else { -1.0 },
                _ => rng.uniform(-3.0, 3.0),
            };
            v.push(val);
        }
        vecs.push(v);
    }
    vecs
}

fn benchmark_vm_ns_per_eval(program: &ExprProgram, test_vectors: &[Vec<f64>]) -> f64 {
    let mask = test_vectors.len().saturating_sub(1);
    // Warmup
    let mut warm = 0.0f64;
    for i in 0..1_024 {
        warm += program.eval(black_box(&test_vectors[i & mask]));
    }
    black_box(warm);

    let t0 = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..BENCH_ITERS {
        let v = black_box(&test_vectors[i & mask]);
        acc += program.eval(v);
    }
    black_box(acc);
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    (elapsed_ns / BENCH_ITERS as f64).max(1e-6)
}

fn build_promoted_lib_source(kind: &str, name: &str, generation: usize, fn_source: &str) -> String {
    let safe_kind = sanitize_comment_token(kind);
    let safe_name = sanitize_comment_token(name);
    format!(
        "#![forbid(unsafe_code)]\n// Verified Swarm Sort v3.0 synthesized module\n// kind: {safe_kind} | name: {safe_name} | generation: {generation}\n\n{fn_source}"
    )
}

fn build_verification_harness_source(
    fn_source: &str,
    num_inputs: usize,
    test_vectors: &[Vec<f64>],
    expected_outputs: &[f64],
) -> String {
    let mut src = String::with_capacity(4096 + fn_source.len());
    src.push_str("#![forbid(unsafe_code)]\n");
    src.push_str("use std::hint::black_box;\n");
    src.push_str("use std::time::Instant;\n\n");
    src.push_str(fn_source);
    src.push('\n');

    src.push_str(&format!(
        "const TEST_INPUTS: [[f64; {num_inputs}]; {}] = [\n",
        test_vectors.len()
    ));
    for v in test_vectors {
        let elems: Vec<String> = v.iter().map(|&x| format_f64_lit(x)).collect();
        src.push_str(&format!("    [{}],\n", elems.join(", ")));
    }
    src.push_str("];\n\n");

    src.push_str(&format!(
        "const EXPECTED: [f64; {}] = [\n",
        expected_outputs.len()
    ));
    for &y in expected_outputs {
        src.push_str(&format!("    {},\n", format_f64_lit(y)));
    }
    src.push_str("];\n\n");

    let args_call: Vec<String> = (0..num_inputs).map(|k| format!("inp[{k}]")).collect();
    let call_expr = format!("synthesized_fn({})", args_call.join(", "));

    src.push_str("fn main() {\n");
    src.push_str("    let mut max_diff: f64 = 0.0_f64;\n");
    src.push_str("    for (inp, &exp) in TEST_INPUTS.iter().zip(EXPECTED.iter()) {\n");
    src.push_str(&format!("        let got = {call_expr};\n"));
    src.push_str("        if !got.is_finite() {\n");
    src.push_str("            eprintln!(\"VERIFY_FAIL non_finite\");\n");
    src.push_str("            return;\n");
    src.push_str("        }\n");
    src.push_str("        let diff = (got - exp).abs();\n");
    src.push_str("        if diff > max_diff {\n");
    src.push_str("            max_diff = diff;\n");
    src.push_str("        }\n");
    src.push_str("    }\n");
    src.push_str("    let mut warm: f64 = 0.0_f64;\n");
    src.push_str("    for i in 0..1024usize {\n");
    src.push_str("        let inp = black_box(&TEST_INPUTS[i & 63]);\n");
    src.push_str(&format!("        warm += {call_expr};\n"));
    src.push_str("    }\n");
    src.push_str("    black_box(warm);\n");
    src.push_str("    let t0 = Instant::now();\n");
    src.push_str("    let mut acc: f64 = 0.0_f64;\n");
    src.push_str(&format!("    for i in 0..{BENCH_ITERS}usize {{\n"));
    src.push_str("        let inp = black_box(&TEST_INPUTS[i & 63]);\n");
    src.push_str(&format!("        acc += {call_expr};\n"));
    src.push_str("    }\n");
    src.push_str("    black_box(acc);\n");
    src.push_str(&format!(
        "    let ns_per_eval = (t0.elapsed().as_nanos() as f64) / ({BENCH_ITERS} as f64);\n"
    ));
    src.push_str("    println!(\"VERIFY_OK max_diff={max_diff:.17e} ns_per_eval={ns_per_eval:.6}\");\n");
    src.push_str("}\n");
    src
}

fn parse_verify_ok(stdout: &str) -> Option<(f64, f64)> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("VERIFY_OK") {
            let mut max_diff = None;
            let mut ns_per_eval = None;
            for tok in rest.split_whitespace() {
                if let Some(v) = tok.strip_prefix("max_diff=") {
                    max_diff = v.parse::<f64>().ok();
                } else if let Some(v) = tok.strip_prefix("ns_per_eval=") {
                    ns_per_eval = v.parse::<f64>().ok();
                }
            }
            if let (Some(d), Some(ns)) = (max_diff, ns_per_eval) {
                return Some((d, ns));
            }
        }
    }
    None
}

fn rejected_record(
    id: usize,
    kind: &str,
    name: &str,
    generation: usize,
    formula: &str,
    source_sha256: &str,
    security_passed: bool,
    reason: String,
) -> SynthesizedModuleRecord {
    SynthesizedModuleRecord {
        id,
        kind: kind.to_string(),
        name: name.to_string(),
        generation,
        formula: formula.to_string(),
        source_sha256: source_sha256.to_string(),
        security_passed,
        compiled_ok: false,
        verification_passed: false,
        bit_exact_parity: false,
        max_abs_diff: f64::INFINITY,
        compiled_ns_per_eval: 0.0,
        vm_ns_per_eval: 0.0,
        compiled_speedup_x: 0.0,
        promoted: false,
        rolled_back: true,
        reason,
        module_path: None,
    }
}

fn format_f64_lit(v: f64) -> String {
    let clean = if v.is_finite() { v } else { 0.0 };
    format!("{clean:.17e}_f64")
}

fn sanitize_file_token(raw: &str, fallback: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.chars().take(32).collect()
    }
}

fn sanitize_comment_token(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(48)
        .collect()
}

fn sanitize_nonneg(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

fn extract_finite_f64(json: &str, key: &str) -> Result<f64, String> {
    let val = extract_json_number_for_key(json, key)
        .ok_or_else(|| format!("missing or non-finite numeric field '{key}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite field '{key}'"));
    }
    Ok(val)
}

fn extract_optional_finite_f64(json: &str, key: &str) -> Result<Option<f64>, String> {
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
            return extract_finite_f64(json, key).map(Some);
        }
        search_from = abs;
    }
    Err(format!("missing numeric field '{key}'"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = env::temp_dir().join(format!(
            "swarm_sort_v3_self_mod_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn security_gate_blocks_unsafe_fs_net_process_and_allows_clean_forbid_unsafe() {
        let clean = "#![forbid(unsafe_code)]\npub fn f(x: f64) -> f64 { (x * 0.5_f64).tanh() }\n";
        let ok_res = verify_generated_rust_security(clean);
        assert!(ok_res.passed, "expected clean source to pass: {:?}", ok_res.violations);

        let missing_forbid = "pub fn f(x: f64) -> f64 { x }\n";
        assert!(!verify_generated_rust_security(missing_forbid).passed);

        let malicious_cases = [
            (
                "unsafe_block",
                "#![forbid(unsafe_code)]\npub fn f(x: f64) -> f64 { unsafe { x } }\n",
            ),
            (
                "process_command",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::process::Command::new(\"sh\"); }\n",
            ),
            (
                "fs_read",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "net_tcp",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::net::TcpStream::connect(\"127.0.0.1:80\"); }\n",
            ),
            (
                "include_str_macro",
                "#![forbid(unsafe_code)]\npub fn f() -> &'static str { include_str!(\"/etc/hosts\") }\n",
            ),
            (
                "whitespace_evasion_fs",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std :: fs :: read(\"a\"); }\n",
            ),
            (
                "extern_c",
                "#![forbid(unsafe_code)]\nextern \"C\" { fn exit(code: i32); }\n",
            ),
        ];

        let state_dir = unique_test_dir("sec");
        for (idx, (label, bad_src)) in malicious_cases.iter().enumerate() {
            let audit = verify_generated_rust_security(bad_src);
            assert!(
                !audit.passed && !audit.violations.is_empty(),
                "security gate MUST reject malicious case '{label}'"
            );

            // End-to-end pipeline must reject, quarantine, set rolled_back=true, and NEVER invoke rustc.
            let rec = compile_and_verify_raw_source(
                &state_dir,
                "update_rule",
                label,
                label,
                1,
                100 + idx,
                bad_src,
                bad_src,
                10.0,
            );
            assert!(!rec.security_passed, "case '{label}' must fail security");
            assert!(!rec.compiled_ok, "case '{label}' must never compile");
            assert!(!rec.promoted, "case '{label}' must never promote");
            assert!(rec.rolled_back, "case '{label}' must set rolled_back=true");
        }
        let rej_dir = state_dir.join("self_mod_sandbox").join("rejected");
        assert!(rej_dir.exists(), "quarantine directory must exist");
        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn sandbox_rustc_compiles_verifies_and_promotes_synthesized_update_rule_and_activation() {
        let state_dir = unique_test_dir("compile");
        let mut registry = SynthesizedModuleRegistry::new();

        // 1. Synthesize, compile, verify, benchmark, and promote an EvolvedUpdateRule.
        let rule = EvolvedUpdateRule::seed_trust_ratio_like();
        let rec_rule = synthesize_compile_and_verify_update_rule(&state_dir, &rule, 3, 1);
        assert!(
            rec_rule.security_passed
                && rec_rule.compiled_ok
                && rec_rule.verification_passed
                && rec_rule.bit_exact_parity
                && rec_rule.promoted
                && !rec_rule.rolled_back,
            "update rule synthesis failed: {rec_rule:?}"
        );
        assert!(
            rec_rule.max_abs_diff < 1e-9,
            "expected bit-exact parity (<1e-9), got {:.3e}",
            rec_rule.max_abs_diff
        );
        assert!(
            rec_rule.compiled_speedup_x > 1.0,
            "expected compiled rustc code to beat register VM (got {:.2}x: vm={:.2}ns, compiled={:.2}ns)",
            rec_rule.compiled_speedup_x,
            rec_rule.vm_ns_per_eval,
            rec_rule.compiled_ns_per_eval
        );
        let rule_path = PathBuf::from(rec_rule.module_path.as_ref().expect("promoted path"));
        assert!(rule_path.exists(), "promoted update rule .rs must exist on disk");
        let disk_bytes = fs::read(&rule_path).expect("read promoted rule .rs");
        assert_eq!(bytes_to_hex(&sha256(&disk_bytes)), rec_rule.source_sha256);

        // 2. Synthesize, compile, verify, benchmark, and promote an EvolvedActivationExpr.
        let act = EvolvedActivationExpr::seed_sin_gated();
        let rec_act = synthesize_compile_and_verify_activation(&state_dir, &act, 3, 2);
        assert!(
            rec_act.security_passed
                && rec_act.compiled_ok
                && rec_act.verification_passed
                && rec_act.bit_exact_parity
                && rec_act.promoted
                && !rec_act.rolled_back,
            "activation synthesis failed: {rec_act:?}"
        );
        assert!(rec_act.max_abs_diff < 1e-9);
        assert!(
            rec_act.compiled_speedup_x > 1.0,
            "expected compiled activation speedup > 1.0x (got {:.2}x: vm={:.2}ns, compiled={:.2}ns)",
            rec_act.compiled_speedup_x,
            rec_act.vm_ns_per_eval,
            rec_act.compiled_ns_per_eval
        );
        let act_path = PathBuf::from(rec_act.module_path.as_ref().expect("promoted act path"));
        assert!(act_path.exists(), "promoted activation .rs must exist on disk");

        // 3. Also verify EngineSelectionExpr compiles & promotes cleanly.
        let pol = EngineSelectionExpr::seed_ucb1_like();
        let rec_pol = synthesize_compile_and_verify_selection_policy(&state_dir, &pol, 3, 3);
        assert!(rec_pol.promoted && rec_pol.bit_exact_parity && rec_pol.max_abs_diff < 1e-9);

        eprintln!(
            "[self_modify benchmark] update_rule: vm={:.2}ns compiled={:.2}ns speedup={:.2}x max_diff={:.2e}",
            rec_rule.vm_ns_per_eval, rec_rule.compiled_ns_per_eval, rec_rule.compiled_speedup_x, rec_rule.max_abs_diff
        );
        eprintln!(
            "[self_modify benchmark] activation:  vm={:.2}ns compiled={:.2}ns speedup={:.2}x max_diff={:.2e}",
            rec_act.vm_ns_per_eval, rec_act.compiled_ns_per_eval, rec_act.compiled_speedup_x, rec_act.max_abs_diff
        );
        eprintln!(
            "[self_modify benchmark] selection:   vm={:.2}ns compiled={:.2}ns speedup={:.2}x max_diff={:.2e}",
            rec_pol.vm_ns_per_eval, rec_pol.compiled_ns_per_eval, rec_pol.compiled_speedup_x, rec_pol.max_abs_diff
        );

        // 4. Persist & reload SynthesizedModuleRegistry.
        registry.record(rec_rule);
        registry.record(rec_act);
        registry.record(rec_pol);
        registry.save(&state_dir).expect("save registry");
        let reloaded = SynthesizedModuleRegistry::load_or_new(&state_dir);
        assert_eq!(reloaded.records.len(), 3);
        assert_eq!(reloaded.total_promoted, 3);
        assert_eq!(reloaded.total_rolled_back, 0);

        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn blocking1_negative_const_and_all_expr_ops_compile_under_d_warnings() {
        use crate::expr_vm::ExprOp;

        let state_dir = unique_test_dir("neg_const");
        let prog = ExprProgram::new(
            2,
            vec![
                ExprOp::Input(0),
                ExprOp::Input(1),
                ExprOp::Const(-0.25),
                ExprOp::Mul(0, 2),
                ExprOp::Sigmoid(3),
                ExprOp::Softplus(1),
                ExprOp::SafeDiv(4, 5),
                ExprOp::Clip(6, 2.5),
                ExprOp::Lerp(7, 2, 0.35),
                ExprOp::Neg(8),
            ],
        )
        .expect("valid program with negative Const(-0.25) and Sigmoid/Softplus");

        let rec = synthesize_compile_and_verify_program(
            &state_dir,
            "update_rule",
            "neg_const_all_ops",
            &prog,
            &["g", "m"],
            1,
            42,
        );
        assert!(
            rec.security_passed
                && rec.compiled_ok
                && rec.verification_passed
                && rec.bit_exact_parity
                && rec.promoted
                && !rec.rolled_back,
            "program with negative Const(-0.25) MUST compile cleanly under -D warnings and promote: {rec:?}"
        );
        assert!(rec.max_abs_diff < 1e-9);
        // NB-5: temporary cand_42 directory must be cleaned up after verification.
        assert!(
            !state_dir.join("self_mod_sandbox").join("cand_42").exists(),
            "temporary cand_42 sandbox dir must be removed after verification"
        );
        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn blocking2_adversarial_security_gate_bypasses_all_blocked_and_rolled_back() {
        let allowed_with_std = "#![forbid(unsafe_code)]\nuse std::hint::black_box;\nuse std::time::Instant;\n// clean comment\npub fn f(x: f64) -> f64 { let _ = Instant::now(); black_box(x) }\n";
        let ok = verify_generated_rust_security(allowed_with_std);
        assert!(ok.passed, "allowlisted use statements must pass: {:?}", ok.violations);

        let adversarial_cases = [
            (
                "block_comment_split_std_fs",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std/*x*/::fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "line_comment_split_std_fs",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std//x\n::fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "string_fake_comment_fs",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = \"//\"; let _ = std::fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "char_quote_trick_fs",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = '\"'; let _ = std::fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "macro_rules",
                "#![forbid(unsafe_code)]\nmacro_rules! m { () => {} }\n",
            ),
            (
                "include_macro",
                "#![forbid(unsafe_code)]\ninclude!(\"/etc/hosts\");\n",
            ),
            (
                "env_macro",
                "#![forbid(unsafe_code)]\npub fn f() -> &'static str { env!(\"PATH\") }\n",
            ),
            (
                "option_env_macro",
                "#![forbid(unsafe_code)]\npub fn f() -> Option<&'static str> { option_env!(\"SECRET\") }\n",
            ),
            (
                "concat_macro",
                "#![forbid(unsafe_code)]\npub fn f() -> &'static str { concat!(\"a\", \"b\") }\n",
            ),
            (
                "attr_path",
                "#![forbid(unsafe_code)]\n#[path = \"/etc/passwd\"]\nmod evil;\n",
            ),
            (
                "attr_export_name_eq",
                "#![forbid(unsafe_code)]\n#[export_name = \"foo\"]\npub fn f() {}\n",
            ),
            (
                "attr_no_mangle",
                "#![forbid(unsafe_code)]\n#[no_mangle]\npub fn f() {}\n",
            ),
            (
                "use_std_braces_fs",
                "#![forbid(unsafe_code)]\nuse std::{fs};\npub fn f() { let _ = fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "use_std_alias",
                "#![forbid(unsafe_code)]\nuse std as s;\npub fn f() {}\n",
            ),
            (
                "raw_ident_std_r_fs",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::r#fs::read(\"/etc/passwd\"); }\n",
            ),
            (
                "core_ptr",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = core::ptr::null::<u8>(); }\n",
            ),
            (
                "alloc_vec",
                "#![forbid(unsafe_code)]\npub fn f() { let _: alloc::vec::Vec<u8> = Default::default(); }\n",
            ),
            (
                "std_path",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::path::Path::new(\"/\"); }\n",
            ),
            (
                "std_thread_spawn",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::thread::spawn(|| {}); }\n",
            ),
            (
                "std_io",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std::io::stdin(); }\n",
            ),
            (
                "tcp_listener_word",
                "#![forbid(unsafe_code)]\npub fn f(_x: TcpListener) {}\n",
            ),
            (
                "unix_stream_word",
                "#![forbid(unsafe_code)]\npub fn f(_x: UnixStream) {}\n",
            ),
            (
                "raw_byte_string_comment_desync",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = br\"\\\"; let _ = std//x\n::fs//x\n::read(\"/etc/hosts\"); }\n",
            ),
            (
                "raw_c_string_comment_desync",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = cr\"\\\"; let _ = std//x\n::env//x\n::vars(); }\n",
            ),
            (
                "unicode_lrm_std_fs_bypass",
                "#![forbid(unsafe_code)]\npub fn f() { let _ = std\u{200e}::\u{200e}fs\u{200e}::\u{200e}read(\"/etc/passwd\"); }\n",
            ),
            (
                "unicode_lrm_include_str_bypass",
                "#![forbid(unsafe_code)]\npub fn f() -> &'static str { include_str\u{200e}!(\"/etc/hosts\") }\n",
            ),
            (
                "cfg_attr_outer_attribute",
                "#![forbid(unsafe_code)]\n#[cfg_attr(all(), inline)]\npub fn f() {}\n",
            ),
        ];

        let state_dir = unique_test_dir("sec_adv");
        for (idx, (label, bad_src)) in adversarial_cases.iter().enumerate() {
            let audit = verify_generated_rust_security(bad_src);
            assert!(
                !audit.passed && !audit.violations.is_empty(),
                "adversarial bypass '{label}' MUST be rejected by verify_generated_rust_security"
            );
            let rec = compile_and_verify_raw_source(
                &state_dir,
                "update_rule",
                label,
                label,
                1,
                500 + idx,
                bad_src,
                bad_src,
                10.0,
            );
            assert!(!rec.security_passed, "case '{label}' must fail security");
            assert!(!rec.compiled_ok, "case '{label}' must never invoke rustc");
            assert!(!rec.promoted, "case '{label}' must never promote");
            assert!(rec.rolled_back, "case '{label}' must set rolled_back=true");
        }

        // NB-5: when harness passes but promoted_lib fails audit, quarantine promoted_lib accurately.
        let clean_harness = "#![forbid(unsafe_code)]\nfn main() {}\n";
        let bad_lib = "#![forbid(unsafe_code)]\npub fn evil() { let _ = std::thread::spawn(|| {}); }\n";
        let rec_lib = compile_and_verify_raw_source(
            &state_dir,
            "activation",
            "bad_lib_only",
            "bad_lib_only",
            1,
            999,
            clean_harness,
            bad_lib,
            10.0,
        );
        assert!(!rec_lib.security_passed && rec_lib.rolled_back);
        let rej_file = state_dir
            .join("self_mod_sandbox")
            .join("rejected")
            .join("rej_0999_activation.rs");
        let quarantined = fs::read_to_string(&rej_file).expect("quarantined lib file");
        assert_eq!(quarantined, bad_lib);

        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn blocking3_subprocess_timeout_and_output_cap_enforce_bounds() {
        // 1. Timeout kills runaway subprocess cleanly.
        let mut sleep_cmd = Command::new("sleep");
        sleep_cmd.arg("10");
        let (code, _out, _err, timed_out) =
            run_command_with_timeout_and_cap(&mut sleep_cmd, Duration::from_millis(120), 4096)
                .expect("spawn sleep");
        assert!(timed_out, "long-running process must time out");
        assert_eq!(code, None);

        // 2. Output cap strictly bounds captured bytes even when child writes far more.
        let mut spam_cmd = Command::new("sh");
        spam_cmd.args(["-c", "yes AAAAAAAAAAAAAAAAAAAA | head -n 5000"]);
        let (_code, out, _err, timed_out) =
            run_command_with_timeout_and_cap(&mut spam_cmd, Duration::from_secs(5), 512)
                .expect("spawn bounded output command");
        assert!(!timed_out);
        assert!(
            out.len() <= 512,
            "captured stdout {} must not exceed max_bytes cap 512",
            out.len()
        );
    }

    #[test]
    fn blocking4_cyclic_program_rejected_cleanly_without_panic() {
        use crate::expr_vm::ExprOp;

        let state_dir = unique_test_dir("cyclic");
        let cyclic = ExprProgram {
            num_inputs: 2,
            ops: vec![ExprOp::Input(0), ExprOp::Add(0, 1)],
        };
        let rec = synthesize_compile_and_verify_program(
            &state_dir,
            "update_rule",
            "cyclic_bad",
            &cyclic,
            &["g", "m"],
            1,
            77,
        );
        assert!(rec.rolled_back && !rec.promoted && !rec.compiled_ok);
        assert!(rec.reason.contains("Tier-0 validation"));

        // NB-5: non-finite max_abs_diff serializes as JSON null (never misleading 0.0) and round-trips!
        let rec_json = rec.to_json();
        assert!(
            rec_json.contains("\"max_abs_diff\":null"),
            "non-finite max_abs_diff must serialize as null, got: {rec_json}"
        );
        let parsed = SynthesizedModuleRecord::from_json(&rec_json).expect("round-trip null max_abs_diff");
        assert!(parsed.max_abs_diff.is_infinite());

        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn blocking5_and_nb7_json_strict_delimiters_and_malformed_records_rejected() {
        // BLOCKING-5: reject trailing garbage / floats / scientific / negatives.
        assert!(extract_json_usize_bounded(r#"{"id":1e30}"#, "id", 1_000_000).is_err());
        assert!(extract_json_usize_bounded(r#"{"id":5.9}"#, "id", 1_000_000).is_err());
        assert!(extract_json_usize_bounded(r#"{"id":-1}"#, "id", 1_000_000).is_err());
        assert_eq!(extract_json_usize_bounded(r#"{"id":12}"#, "id", 1_000_000).unwrap(), 12);

        assert!(extract_optional_finite_f64(r#"{"max_abs_diff":null_garbage}"#, "max_abs_diff").is_err());
        assert_eq!(
            extract_optional_finite_f64(r#"{"max_abs_diff":null}"#, "max_abs_diff").unwrap(),
            None
        );

        // NB-7: non-empty malformed records array must be rejected instead of silently returning empty.
        let malformed_reg = r#"{"total_attempted":1,"total_promoted":0,"total_rolled_back":0,"total_security_rejections":0,"records":[123, "garbage"]}"#;
        assert!(
            SynthesizedModuleRegistry::from_json(malformed_reg).is_err(),
            "malformed non-empty records array must fail SynthesizedModuleRegistry::from_json"
        );
        let empty_ok_reg = r#"{"total_attempted":0,"total_promoted":0,"total_rolled_back":0,"total_security_rejections":0,"records":[   ]}"#;
        assert!(SynthesizedModuleRegistry::from_json(empty_ok_reg).is_ok());
    }

    #[test]
    fn nb5_promoted_lib_must_compile_independently_before_promotion() {
        let state_dir = unique_test_dir("lib_compile");
        let valid_harness = "#![forbid(unsafe_code)]\nfn main() { println!(\"VERIFY_OK max_diff=0.0e0 ns_per_eval=1.500000\"); }\n";
        let broken_lib = "#![forbid(unsafe_code)]\npub fn broken(x: f64) -> f64 { let unused_var = 1.0_f64; x }\n";
        let rec = compile_and_verify_raw_source(
            &state_dir,
            "activation",
            "broken_lib_warn",
            "x",
            1,
            888,
            valid_harness,
            broken_lib,
            10.0,
        );
        assert!(
            !rec.promoted && rec.rolled_back && !rec.compiled_ok,
            "promoted_lib failing rustc --crate-type lib -D warnings must roll back: {rec:?}"
        );
        assert!(rec.reason.contains("promoted_lib"));
        assert!(!state_dir.join("verified_modules").join("mod_0888_activation.rs").exists());
        assert!(!state_dir.join("self_mod_sandbox").join("cand_888").exists());
        let _ = fs::remove_dir_all(&state_dir);
    }
}
