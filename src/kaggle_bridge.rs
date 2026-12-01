//! Kaggle GPU Training Bridge & Multi-Round Cloud Feedback Loop (`v0.7`):
//!
//! Connects Swarm Sort to Kaggle's free/cloud GPU runtimes (`NvidiaTeslaT4` T4 x2,
//! `TpuV5E8`, or CPU) using the official `kaggle` CLI and `~/.kaggle/access_token`
//! (zero external Cargo dependencies, zero secrets passed on command lines).
//!
//! Pipeline per Round:
//!   1. `neon` (Architect) + `argon` (Researcher) plan a concrete GPU `KaggleRoundSpec`
//!      from the user's `--request`, live `ResearchDossier`, and previous round's metrics.
//!   2. Generates a private Kaggle script bundle (`kernel-metadata.json` + `train_swarm_gpu.py`)
//!      running a real PyTorch CUDA/AMP Odd-Even Parallel Pairwise Swarm Sort engine across
//!      5 native GPU architectures:
//!        - `mlp`: Deep Residual Tabular MLP (LayerNorm + SiLU + Dropout)
//!        - `moe`: Sparse Top-K Mixture-of-Experts + Full-Precision Shared Expert + Selective Routed-Expert Quantization Parity Bench
//!        - `conv1d`: Multi-Scale 1D-CNN + Squeeze-Excite Residual Blocks
//!        - `transformer`: Modern Causal Transformer LM (RMSNorm + RoPE + SwiGLU + DSpine Layer-Wise Causal Injection + k=4 Speculative Bench)
//!        - `platonic`: Weight-Tied Platonic Looped Reasoning LM (1 shared block x K loops + loop_emb/loop_gates + DSpine + Linear CKA/Mutual k-NN + Entropy/Uncertainty Fetch Rate)
//!   3. Local Tier-0 Pre-Flight Safety + `python3 -m py_compile` gate (blocks dangerous calls
//!      and verifies zero secret strings ever enter the uploaded notebook).
//!   4. Pushes via `kaggle kernels push`, polls `kaggle kernels status`, captures logs,
//!      and downloads outputs (`best_model.pt`, `metrics.json`, `lineage.json`, `infer.py`).
//!   5. Immutable Local Tier-0 Critic verifies checkpoint integrity, finite test metrics,
//!      and baseline comparison, selecting the strictly best champion across all rounds.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::data_hub::{find_kaggle_cli, search_kaggle_datasets};
use crate::providers::{
    extract_json_number_for_key, extract_json_string_for_key, json_escape, ProviderPool,
};
use crate::research_web::ResearchDossier;
use crate::roster::{RosterMode, SwarmRoster};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KaggleAccelerator {
    NvidiaTeslaT4,
    Cpu,
    TpuV5E8,
}

impl KaggleAccelerator {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "gpu" | "t4" | "t4x2" | "nvidiateslat4" | "nvidia_tesla_t4" => Ok(Self::NvidiaTeslaT4),
            "cpu" | "none" => Ok(Self::Cpu),
            "tpu" | "tpuv5e8" | "tpu_v5e_8" => Ok(Self::TpuV5E8),
            other => Err(format!(
                "unknown --accelerator '{other}' (expected NvidiaTeslaT4, cpu, or TpuV5E8)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::NvidiaTeslaT4 => "NvidiaTeslaT4",
            Self::Cpu => "cpu",
            Self::TpuV5E8 => "TpuV5E8",
        }
    }

    pub fn cli_flag(self) -> Option<&'static str> {
        match self {
            Self::NvidiaTeslaT4 => Some("NvidiaTeslaT4"),
            Self::Cpu => None,
            Self::TpuV5E8 => Some("TpuV5E8"),
        }
    }

    pub fn enable_gpu(self) -> bool {
        matches!(self, Self::NvidiaTeslaT4)
    }

    pub fn enable_tpu(self) -> bool {
        matches!(self, Self::TpuV5E8)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KaggleModelArch {
    Mlp,
    Moe,
    Conv1d,
    TransformerLm,
    PlatonicCore,
}

impl KaggleModelArch {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "mlp" | "dense" | "tabular" | "resnet" => Ok(Self::Mlp),
            "moe" | "experts" | "mixture" => Ok(Self::Moe),
            "conv" | "conv1d" | "cnn" => Ok(Self::Conv1d),
            "transformer" | "lm" | "llm" | "gpt" | "text" => Ok(Self::TransformerLm),
            "platonic" | "looped" | "reasoning" | "platonic-core" => Ok(Self::PlatonicCore),
            other => Err(format!(
                "unknown Kaggle architecture '{other}' (expected mlp, moe, conv1d, transformer, or platonic)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mlp => "mlp",
            Self::Moe => "moe",
            Self::Conv1d => "conv1d",
            Self::TransformerLm => "transformer",
            Self::PlatonicCore => "platonic",
        }
    }

    pub fn is_lm(self) -> bool {
        matches!(self, Self::TransformerLm | Self::PlatonicCore)
    }
}

#[derive(Clone, Debug)]
pub struct KaggleRoundSpec {
    pub round: usize,
    pub hidden_dim: usize,
    pub depth: usize,
    pub n_heads: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub dropout: f64,
    pub lr: f64,
    pub weight_decay: f64,
    pub batch_size: usize,
    pub ctx_len: usize,
    pub epochs_per_step: usize,
    pub focus_mutation: String,
    pub planned_by: String,
    pub rationale: String,
}

#[derive(Clone, Debug)]
pub struct KaggleBuildConfig {
    pub request: String,
    pub arch: KaggleModelArch,
    pub accelerator: KaggleAccelerator,
    pub is_private: bool,
    pub enable_internet: bool,
    pub kaggle_dataset: Option<String>,
    pub hf_dataset: Option<String>,
    pub local_data_path: Option<PathBuf>,
    pub slug: Option<String>,
    pub swarm_size: usize,
    pub passes: usize,
    pub epochs_per_step: Option<usize>,
    pub rounds: usize,
    pub timeout_secs: u64,
    pub poll_interval_secs: u64,
    pub dry_run: bool,
    pub out_dir: PathBuf,
    pub seed: u64,
    pub research_brief: Option<String>,
    pub verbose: bool,
}

#[derive(Clone, Debug)]
pub struct KaggleProbeReport {
    pub cli_path: Option<String>,
    pub cli_version: Option<String>,
    pub username: Option<String>,
    pub kernels_accessible: bool,
    pub recent_kernel_count: usize,
    pub datasets_accessible: bool,
    pub sample_dataset_ref: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KaggleKernelStatus {
    Queued,
    Running,
    Complete,
    Error,
    Canceled,
    Unknown(String),
}

impl KaggleKernelStatus {
    pub fn label(&self) -> String {
        match self {
            Self::Queued => "QUEUED".to_string(),
            Self::Running => "RUNNING".to_string(),
            Self::Complete => "COMPLETE".to_string(),
            Self::Error => "ERROR".to_string(),
            Self::Canceled => "CANCELED".to_string(),
            Self::Unknown(s) => format!("UNKNOWN({s})"),
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Complete | Self::Error | Self::Canceled)
    }
}

#[derive(Clone, Debug)]
pub struct KaggleRunMetrics {
    pub arch: String,
    pub device: String,
    pub gpu_name: String,
    pub gpu_count: usize,
    pub dataset_source: String,
    pub metric_name: String,
    pub higher_is_better: bool,
    pub train_samples: usize,
    pub val_samples: usize,
    pub test_samples: usize,
    pub param_count: usize,
    pub baseline_val_metric: f64,
    pub swarm_val_metric: f64,
    pub baseline_test_metric: f64,
    pub swarm_test_metric: f64,
    pub baseline_test_loss: f64,
    pub swarm_test_loss: f64,
    pub gain_vs_baseline: f64,
    pub swaps: usize,
    pub accepted_mutations: usize,
    pub elapsed_secs: f64,
    pub sample_output: String,
    // Optional v0.6 Selective Quantization & DSpine Speculative Telemetry
    pub quant_mode: Option<String>,
    pub eff_bpw: Option<f64>,
    pub compression_x: Option<f64>,
    pub quant_test_metric: Option<f64>,
    pub quant_logit_cosine: Option<f64>,
    pub dspine_avg_accepted_len: Option<f64>,
    pub dspine_exact_parity: Option<bool>,
    pub dspine_speedup_x: Option<f64>,
    // Optional v0.7 Platonic Representation Alignment & Looped Reasoning Core Telemetry
    pub platonic_cka: Option<f64>,
    pub platonic_mutual_knn: Option<f64>,
    pub loop_depth: Option<usize>,
    pub param_compression_vs_baseline: Option<f64>,
    pub mean_entropy: Option<f64>,
    pub uncertainty_fetch_rate: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Tier0KaggleVerdict {
    pub passed: bool,
    pub beat_baseline: bool,
    pub checkpoint_bytes: u64,
    pub metrics: Option<KaggleRunMetrics>,
    pub reasons: Vec<String>,
}

impl Tier0KaggleVerdict {
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"tier0_passed\": {},\n", self.passed));
        out.push_str(&format!("  \"beat_baseline\": {},\n", self.beat_baseline));
        out.push_str(&format!("  \"checkpoint_bytes\": {},\n", self.checkpoint_bytes));
        if let Some(m) = &self.metrics {
            out.push_str(&format!("  \"arch\": \"{}\",\n", json_escape(&m.arch)));
            out.push_str(&format!("  \"device\": \"{}\",\n", json_escape(&m.device)));
            out.push_str(&format!("  \"gpu_name\": \"{}\",\n", json_escape(&m.gpu_name)));
            out.push_str(&format!("  \"dataset_source\": \"{}\",\n", json_escape(&m.dataset_source)));
            out.push_str(&format!("  \"metric_name\": \"{}\",\n", json_escape(&m.metric_name)));
            out.push_str(&format!("  \"higher_is_better\": {},\n", m.higher_is_better));
            out.push_str(&format!("  \"param_count\": {},\n", m.param_count));
            out.push_str(&format!("  \"baseline_test_metric\": {:.6},\n", m.baseline_test_metric));
            out.push_str(&format!("  \"swarm_test_metric\": {:.6},\n", m.swarm_test_metric));
            out.push_str(&format!("  \"baseline_test_loss\": {:.6},\n", m.baseline_test_loss));
            out.push_str(&format!("  \"swarm_test_loss\": {:.6},\n", m.swarm_test_loss));
            out.push_str(&format!("  \"gain_vs_baseline\": {:.6},\n", m.gain_vs_baseline));
            out.push_str(&format!("  \"swaps\": {},\n", m.swaps));
            out.push_str(&format!("  \"accepted_mutations\": {},\n", m.accepted_mutations));
            out.push_str(&format!("  \"elapsed_secs\": {:.2},\n", m.elapsed_secs));
            if let Some(ref qm) = m.quant_mode {
                out.push_str(&format!("  \"quant_mode\": \"{}\",\n", json_escape(qm)));
            }
            if let Some(v) = m.eff_bpw {
                out.push_str(&format!("  \"eff_bpw\": {:.4},\n", v));
            }
            if let Some(v) = m.compression_x {
                out.push_str(&format!("  \"compression_x\": {:.4},\n", v));
            }
            if let Some(v) = m.quant_test_metric {
                out.push_str(&format!("  \"quant_test_metric\": {:.6},\n", v));
            }
            if let Some(v) = m.quant_logit_cosine {
                out.push_str(&format!("  \"quant_logit_cosine\": {:.6},\n", v));
            }
            if let Some(v) = m.dspine_avg_accepted_len {
                out.push_str(&format!("  \"dspine_avg_accepted_len\": {:.4},\n", v));
            }
            if let Some(v) = m.dspine_exact_parity {
                out.push_str(&format!("  \"dspine_exact_parity\": {},\n", v));
            }
            if let Some(v) = m.dspine_speedup_x {
                out.push_str(&format!("  \"dspine_speedup_x\": {:.4},\n", v));
            }
            if let Some(v) = m.platonic_cka {
                out.push_str(&format!("  \"platonic_cka\": {:.6},\n", v));
            }
            if let Some(v) = m.platonic_mutual_knn {
                out.push_str(&format!("  \"platonic_mutual_knn\": {:.6},\n", v));
            }
            if let Some(v) = m.loop_depth {
                out.push_str(&format!("  \"loop_depth\": {},\n", v));
            }
            if let Some(v) = m.param_compression_vs_baseline {
                out.push_str(&format!("  \"param_compression_vs_baseline\": {:.4},\n", v));
            }
            if let Some(v) = m.mean_entropy {
                out.push_str(&format!("  \"mean_entropy\": {:.6},\n", v));
            }
            if let Some(v) = m.uncertainty_fetch_rate {
                out.push_str(&format!("  \"uncertainty_fetch_rate\": {:.6},\n", v));
            }
        }
        out.push_str("  \"reasons\": [\n");
        for (i, r) in self.reasons.iter().enumerate() {
            let c = if i + 1 < self.reasons.len() { "," } else { "" };
            out.push_str(&format!("    \"{}\"{c}\n", json_escape(r)));
        }
        out.push_str("  ]\n}\n");
        out
    }
}

#[derive(Clone, Debug)]
pub struct KaggleRoundOutcome {
    pub round: usize,
    pub kernel_ref: String,
    pub round_dir: PathBuf,
    pub spec: KaggleRoundSpec,
    pub pushed: bool,
    pub status: KaggleKernelStatus,
    pub verdict: Option<Tier0KaggleVerdict>,
    pub logs_excerpt: Option<String>,
}

#[derive(Clone, Debug)]
pub struct KaggleBuildSummary {
    pub username: String,
    pub base_slug: String,
    pub arch: KaggleModelArch,
    pub accelerator: KaggleAccelerator,
    pub dry_run: bool,
    pub rounds: Vec<KaggleRoundOutcome>,
    pub champion_round: Option<usize>,
    pub champion_dir: Option<PathBuf>,
    pub out_dir: PathBuf,
}

/// Probes live `kaggle` CLI installation, authentication username, kernel access, and dataset search.
pub fn probe_kaggle() -> KaggleProbeReport {
    let Some(cli) = find_kaggle_cli() else {
        return KaggleProbeReport {
            cli_path: None,
            cli_version: None,
            username: None,
            kernels_accessible: false,
            recent_kernel_count: 0,
            datasets_accessible: false,
            sample_dataset_ref: None,
            error: Some("kaggle CLI not found (install via `uv tool install --with six kaggle`)".to_string()),
        };
    };

    let cli_version = Command::new(&cli)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());

    let username = resolve_kaggle_username(&cli).ok();

    let (kernels_accessible, recent_kernel_count) = match Command::new(&cli)
        .args(["kernels", "list", "--mine", "--page-size", "5"])
        .output()
    {
        Ok(o) if o.status.success() => {
            let txt = String::from_utf8_lossy(&o.stdout);
            let count = txt
                .lines()
                .filter(|l| l.contains('/') && !l.starts_with("---"))
                .count();
            (true, count)
        }
        _ => (false, 0),
    };

    let (datasets_accessible, sample_dataset_ref) = match search_kaggle_datasets("heart failure", Some("csv"), 2) {
        Ok(list) => (true, list.first().map(|d| d.ref_id.clone())),
        Err(_) => (false, None),
    };

    let error = if !kernels_accessible && !datasets_accessible {
        Some("Kaggle API unreachable or credentials missing (~/.kaggle/access_token or KAGGLE_API_TOKEN)".to_string())
    } else {
        None
    };

    KaggleProbeReport {
        cli_path: Some(cli.to_string_lossy().into_owned()),
        cli_version,
        username,
        kernels_accessible,
        recent_kernel_count,
        datasets_accessible,
        sample_dataset_ref,
        error,
    }
}

/// Resolves the authenticated Kaggle username from `KAGGLE_USERNAME` or `kaggle kernels init`.
pub fn resolve_kaggle_username(kaggle_cli: &Path) -> Result<String, String> {
    if let Ok(u) = env::var("KAGGLE_USERNAME") {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = env::temp_dir().join(format!("swarm_sort_kinit_{stamp}"));
    fs::create_dir_all(&tmp).map_err(|e| format!("failed to create temp init dir: {e}"))?;
    let out = Command::new(kaggle_cli)
        .args(["kernels", "init", "-p"])
        .arg(&tmp)
        .output();
    let meta_raw = fs::read_to_string(tmp.join("kernel-metadata.json")).ok();
    let _ = fs::remove_dir_all(&tmp);

    let out = out.map_err(|e| format!("failed to execute kaggle kernels init: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "kaggle kernels init failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let raw = meta_raw.ok_or("kaggle kernels init did not produce kernel-metadata.json")?;
    let id = extract_json_string_for_key(&raw, "id")
        .ok_or("missing 'id' field in kernel-metadata.json")?;
    let user = id.split('/').next().unwrap_or("").trim();
    if user.is_empty() || user.eq_ignore_ascii_case("insert_username_here") {
        return Err("could not determine authenticated Kaggle username (set KAGGLE_USERNAME or ~/.kaggle/access_token)".to_string());
    }
    Ok(user.to_string())
}

/// Parses `kaggle kernels status <ref>` text output into a structured `KaggleKernelStatus`.
pub fn parse_kaggle_status(raw: &str) -> KaggleKernelStatus {
    let up = raw.to_ascii_uppercase();
    if up.contains("COMPLETE") {
        KaggleKernelStatus::Complete
    } else if up.contains("RUNNING") {
        KaggleKernelStatus::Running
    } else if up.contains("QUEUED") || up.contains("PENDING") {
        KaggleKernelStatus::Queued
    } else if up.contains("CANCEL") {
        KaggleKernelStatus::Canceled
    } else if up.contains("ERROR") || up.contains("FAILED") {
        KaggleKernelStatus::Error
    } else {
        KaggleKernelStatus::Unknown(raw.trim().to_string())
    }
}

/// Checks live status and optional logs of an existing Kaggle kernel ref (`user/slug`).
pub fn check_kaggle_status(kernel_ref: &str) -> Result<(KaggleKernelStatus, String), String> {
    let cli = find_kaggle_cli()
        .ok_or_else(|| "kaggle CLI not found (install via `uv tool install --with six kaggle`)".to_string())?;
    let out = Command::new(&cli)
        .args(["kernels", "status", kernel_ref])
        .output()
        .map_err(|e| format!("failed to run kaggle kernels status: {e}"))?;
    let combined = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout).trim(),
        String::from_utf8_lossy(&out.stderr).trim()
    )
    .trim()
    .to_string();
    if !out.status.success() && combined.is_empty() {
        return Err(format!("kaggle kernels status failed for '{kernel_ref}'"));
    }
    Ok((parse_kaggle_status(&combined), combined))
}

/// Fetches execution logs from a Kaggle kernel run via `kaggle kernels logs <ref>`.
pub fn fetch_kaggle_logs(kernel_ref: &str) -> Option<String> {
    let cli = find_kaggle_cli()?;
    let out = Command::new(&cli)
        .args(["kernels", "logs", kernel_ref])
        .output()
        .ok()?;
    let text = if !out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else {
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Pulls output artifacts from a completed Kaggle kernel and verifies them through
/// the immutable local Tier-0 Critic.
pub fn pull_and_verify_kaggle_outputs(
    kernel_ref: &str,
    artifacts_dir: &Path,
) -> Result<Tier0KaggleVerdict, String> {
    let cli = find_kaggle_cli()
        .ok_or_else(|| "kaggle CLI not found (install via `uv tool install --with six kaggle`)".to_string())?;
    fs::create_dir_all(artifacts_dir)
        .map_err(|e| format!("failed to create '{}': {e}", artifacts_dir.display()))?;

    let out = Command::new(&cli)
        .args(["kernels", "output", kernel_ref, "-p"])
        .arg(artifacts_dir)
        .output()
        .map_err(|e| format!("failed to run kaggle kernels output: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "kaggle kernels output '{}' failed: {} {}",
            kernel_ref,
            String::from_utf8_lossy(&out.stderr).trim(),
            String::from_utf8_lossy(&out.stdout).trim()
        ));
    }

    let verdict = verify_kaggle_artifacts(artifacts_dir);
    let _ = fs::write(
        artifacts_dir.join("tier0_verification.json"),
        verdict.to_json(),
    );
    Ok(verdict)
}

/// Immutable Local Tier-0 Critic: verifies pulled Kaggle GPU artifacts deterministically.
pub fn verify_kaggle_artifacts(artifacts_dir: &Path) -> Tier0KaggleVerdict {
    let mut reasons = Vec::new();
    let ckpt_path = artifacts_dir.join("best_model.pt");
    let metrics_path = artifacts_dir.join("metrics.json");

    let checkpoint_bytes = fs::metadata(&ckpt_path).map(|m| m.len()).unwrap_or(0);
    if checkpoint_bytes < 512 {
        reasons.push(format!(
            "missing or too-small best_model.pt ({checkpoint_bytes} bytes, need >= 512)"
        ));
    }

    let raw_metrics = match fs::read_to_string(&metrics_path) {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("missing metrics.json: {e}"));
            return Tier0KaggleVerdict {
                passed: false,
                beat_baseline: false,
                checkpoint_bytes,
                metrics: None,
                reasons,
            };
        }
    };

    let parsed = match parse_kaggle_metrics_json(&raw_metrics) {
        Ok(m) => m,
        Err(e) => {
            reasons.push(format!("invalid metrics.json: {e}"));
            return Tier0KaggleVerdict {
                passed: false,
                beat_baseline: false,
                checkpoint_bytes,
                metrics: None,
                reasons,
            };
        }
    };

    if parsed.param_count == 0 {
        reasons.push("param_count must be > 0".to_string());
    }
    if parsed.test_samples == 0 {
        reasons.push("test_samples must be > 0".to_string());
    }
    if !parsed.swarm_test_metric.is_finite()
        || !parsed.baseline_test_metric.is_finite()
        || !parsed.swarm_test_loss.is_finite()
        || !parsed.baseline_test_loss.is_finite()
    {
        reasons.push("non-finite test metrics (NaN or Inf detected)".to_string());
    }

    let beat_baseline = if parsed.higher_is_better {
        parsed.swarm_test_metric > parsed.baseline_test_metric + 1e-9
            || ((parsed.swarm_test_metric - parsed.baseline_test_metric).abs() <= 1e-9
                && parsed.swarm_test_loss < parsed.baseline_test_loss - 1e-6)
    } else {
        parsed.swarm_test_metric < parsed.baseline_test_metric - 1e-9
            || parsed.swarm_test_loss < parsed.baseline_test_loss - 1e-6
    };

    let passed = reasons.is_empty();
    if passed {
        reasons.push(format!(
            "Tier-0 Verified: {} ({} params, {} on {}) — test {}: Swarm {:.4} vs Baseline {:.4} (loss {:.4} vs {:.4})",
            parsed.arch,
            parsed.param_count,
            parsed.device,
            parsed.gpu_name,
            parsed.metric_name,
            parsed.swarm_test_metric,
            parsed.baseline_test_metric,
            parsed.swarm_test_loss,
            parsed.baseline_test_loss,
        ));
    }

    Tier0KaggleVerdict {
        passed,
        beat_baseline,
        checkpoint_bytes,
        metrics: Some(parsed),
        reasons,
    }
}

pub fn parse_kaggle_metrics_json(raw: &str) -> Result<KaggleRunMetrics, String> {
    let arch = extract_json_string_for_key(raw, "arch").ok_or("missing arch")?;
    let device = extract_json_string_for_key(raw, "device").unwrap_or_else(|| "unknown".into());
    let gpu_name = extract_json_string_for_key(raw, "gpu_name").unwrap_or_else(|| "cpu".into());
    let gpu_count = extract_json_number_for_key(raw, "gpu_count").unwrap_or(0.0).max(0.0) as usize;
    let dataset_source =
        extract_json_string_for_key(raw, "dataset_source").unwrap_or_else(|| "synthetic".into());
    let metric_name =
        extract_json_string_for_key(raw, "metric_name").unwrap_or_else(|| "accuracy".into());
    let higher_is_better = extract_json_bool_for_key(raw, "higher_is_better")
        .unwrap_or_else(|| !metric_name.eq_ignore_ascii_case("perplexity"));
    let train_samples = extract_json_number_for_key(raw, "train_samples").unwrap_or(0.0).max(0.0) as usize;
    let val_samples = extract_json_number_for_key(raw, "val_samples").unwrap_or(0.0).max(0.0) as usize;
    let test_samples = extract_json_number_for_key(raw, "test_samples").unwrap_or(0.0).max(0.0) as usize;
    let param_count = extract_json_number_for_key(raw, "param_count").unwrap_or(0.0).max(0.0) as usize;
    let baseline_val_metric = extract_json_number_for_key(raw, "baseline_val_metric")
        .ok_or("missing baseline_val_metric")?;
    let swarm_val_metric =
        extract_json_number_for_key(raw, "swarm_val_metric").ok_or("missing swarm_val_metric")?;
    let baseline_test_metric = extract_json_number_for_key(raw, "baseline_test_metric")
        .ok_or("missing baseline_test_metric")?;
    let swarm_test_metric = extract_json_number_for_key(raw, "swarm_test_metric")
        .ok_or("missing swarm_test_metric")?;
    let baseline_test_loss = extract_json_number_for_key(raw, "baseline_test_loss")
        .ok_or("missing baseline_test_loss")?;
    let swarm_test_loss =
        extract_json_number_for_key(raw, "swarm_test_loss").ok_or("missing swarm_test_loss")?;
    let gain_vs_baseline = extract_json_number_for_key(raw, "gain_vs_baseline").unwrap_or_else(|| {
        if higher_is_better {
            swarm_test_metric - baseline_test_metric
        } else {
            baseline_test_metric - swarm_test_metric
        }
    });
    let swaps = extract_json_number_for_key(raw, "swaps").unwrap_or(0.0).max(0.0) as usize;
    let accepted_mutations = extract_json_number_for_key(raw, "accepted_mutations")
        .unwrap_or(0.0)
        .max(0.0) as usize;
    let elapsed_secs = extract_json_number_for_key(raw, "elapsed_secs").unwrap_or(0.0);
    let sample_output = extract_json_string_for_key(raw, "sample_output").unwrap_or_default();

    // Optional v0.6 telemetry fields (backward-compatible with v0.5 metrics.json).
    let quant_mode = extract_json_string_for_key(raw, "quant_mode");
    let eff_bpw = extract_json_number_for_key(raw, "eff_bpw");
    let compression_x = extract_json_number_for_key(raw, "compression_x");
    let quant_test_metric = extract_json_number_for_key(raw, "quant_test_metric");
    let quant_logit_cosine = extract_json_number_for_key(raw, "quant_logit_cosine");
    let dspine_avg_accepted_len = extract_json_number_for_key(raw, "dspine_avg_accepted_len");
    let dspine_exact_parity = extract_json_bool_for_key(raw, "dspine_exact_parity");
    let dspine_speedup_x = extract_json_number_for_key(raw, "dspine_speedup_x");

    // Optional v0.7 Platonic alignment & looped reasoning telemetry (backward-compatible).
    let platonic_cka = extract_json_number_for_key(raw, "platonic_cka");
    let platonic_mutual_knn = extract_json_number_for_key(raw, "platonic_mutual_knn");
    let loop_depth =
        extract_json_number_for_key(raw, "loop_depth").map(|v| v.max(0.0).round() as usize);
    let param_compression_vs_baseline =
        extract_json_number_for_key(raw, "param_compression_vs_baseline");
    let mean_entropy = extract_json_number_for_key(raw, "mean_entropy");
    let uncertainty_fetch_rate = extract_json_number_for_key(raw, "uncertainty_fetch_rate");

    Ok(KaggleRunMetrics {
        arch,
        device,
        gpu_name,
        gpu_count,
        dataset_source,
        metric_name,
        higher_is_better,
        train_samples,
        val_samples,
        test_samples,
        param_count,
        baseline_val_metric,
        swarm_val_metric,
        baseline_test_metric,
        swarm_test_metric,
        baseline_test_loss,
        swarm_test_loss,
        gain_vs_baseline,
        swaps,
        accepted_mutations,
        elapsed_secs,
        sample_output,
        quant_mode,
        eff_bpw,
        compression_x,
        quant_test_metric,
        quant_logit_cosine,
        dspine_avg_accepted_len,
        dspine_exact_parity,
        dspine_speedup_x,
        platonic_cka,
        platonic_mutual_knn,
        loop_depth,
        param_compression_vs_baseline,
        mean_entropy,
        uncertainty_fetch_rate,
    })
}

fn extract_json_bool_for_key(json: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = json[pos + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

/// Builds a valid Kaggle slug (<= 44 chars, lowercase alphanumeric + single hyphens)
/// and an exact 1:1 Title Case string that Kaggle slugifies back to the same slug.
pub fn make_slug_and_title(base_slug: &str, round: usize, total_rounds: usize) -> (String, String) {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in base_slug.chars() {
        if c.is_ascii_alphanumeric() {
            cur.push(c.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(cur.clone());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        tokens = vec!["swarm".into(), "sort".into(), "gpu".into()];
    }

    let mut slug = String::new();
    for tok in &tokens {
        let next_len = if slug.is_empty() {
            tok.len()
        } else {
            slug.len() + 1 + tok.len()
        };
        if next_len > 40 {
            break;
        }
        if !slug.is_empty() {
            slug.push('-');
        }
        slug.push_str(tok);
    }
    if slug.is_empty() {
        slug = "swarm-sort-gpu".to_string();
    }
    if total_rounds > 1 {
        slug = format!("{slug}-r{round}");
    }

    let title = slug
        .split('-')
        .map(|w| {
            let mut cs = w.chars();
            match cs.next() {
                None => String::new(),
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), cs.as_str()),
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    (slug, title)
}

/// Auto-generates a clean base slug from the request, architecture, and short timestamp tag.
pub fn auto_base_slug(request: &str, arch: KaggleModelArch) -> String {
    let arch_name = arch.name();
    let words: Vec<String> = request
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| {
            let l = w.to_ascii_lowercase();
            l.len() >= 3
                && l != arch_name
                && !matches!(
                    l.as_str(),
                    "build" | "create" | "make" | "train" | "model" | "with" | "for" | "the"
                        | "and" | "from" | "using" | "kaggle" | "gpu" | "transformer"
                        | "language" | "neural" | "network"
                )
        })
        .take(2)
        .map(|w| w.chars().take(8).collect::<String>().to_ascii_lowercase())
        .collect();
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() % 10_000)
        .unwrap_or(42);
    let short_arch = match arch {
        KaggleModelArch::TransformerLm => "lm",
        _ => arch_name,
    };
    if words.is_empty() {
        format!("swarm-sort-{short_arch}-{tag:04}")
    } else {
        format!("swarm-sort-{}-{short_arch}-{tag:04}", words.join("-"))
    }
}

/// Renders `kernel-metadata.json` matching `kaggle==2.2.5` schema.
pub fn render_kernel_metadata(
    username: &str,
    slug: &str,
    title: &str,
    accelerator: KaggleAccelerator,
    is_private: bool,
    enable_internet: bool,
    kaggle_dataset: Option<&str>,
) -> String {
    let ds_json = match kaggle_dataset {
        Some(ds) if !ds.trim().is_empty() => format!("[\"{}\"]", json_escape(ds.trim())),
        _ => "[]".to_string(),
    };
    format!(
        "{{\n\
         \x20 \"id\": \"{}/{}\",\n\
         \x20 \"title\": \"{}\",\n\
         \x20 \"code_file\": \"train_swarm_gpu.py\",\n\
         \x20 \"language\": \"python\",\n\
         \x20 \"kernel_type\": \"script\",\n\
         \x20 \"is_private\": \"{}\",\n\
         \x20 \"enable_gpu\": \"{}\",\n\
         \x20 \"enable_tpu\": \"{}\",\n\
         \x20 \"enable_internet\": \"{}\",\n\
         \x20 \"machine_shape\": \"\",\n\
         \x20 \"dataset_sources\": {},\n\
         \x20 \"competition_sources\": [],\n\
         \x20 \"kernel_sources\": [],\n\
         \x20 \"model_sources\": []\n\
         }}\n",
        json_escape(username),
        json_escape(slug),
        json_escape(title),
        if is_private { "true" } else { "false" },
        if accelerator.enable_gpu() { "true" } else { "false" },
        if accelerator.enable_tpu() { "true" } else { "false" },
        if enable_internet { "true" } else { "false" },
        ds_json,
    )
}

/// Plans concrete GPU hyperparameters & mutation focus for Round `r`, incorporating
/// live ResearchDossier and (for Round >= 2) real Kaggle metrics from the previous round.
pub fn plan_kaggle_round_spec(
    cfg: &KaggleBuildConfig,
    round: usize,
    prev_metrics: Option<&KaggleRunMetrics>,
    dossier: Option<&ResearchDossier>,
    pool: &ProviderPool,
) -> KaggleRoundSpec {
    // Deterministic Tier-0 defaults tailored to each GPU model family.
    let mut spec = match cfg.arch {
        KaggleModelArch::Mlp => KaggleRoundSpec {
            round,
            hidden_dim: 128,
            depth: 3,
            n_heads: 4,
            num_experts: 4,
            top_k: 2,
            dropout: 0.15,
            lr: 1.5e-3,
            weight_decay: 1e-3,
            batch_size: 32,
            ctx_len: 128,
            epochs_per_step: cfg.epochs_per_step.unwrap_or(18),
            focus_mutation: "auto".to_string(),
            planned_by: "local-tcb".to_string(),
            rationale: "Tier-0 default Deep Residual Tabular MLP on CUDA AMP".to_string(),
        },
        KaggleModelArch::Moe => KaggleRoundSpec {
            round,
            hidden_dim: 128,
            depth: 3,
            n_heads: 4,
            num_experts: 4,
            top_k: 2,
            dropout: 0.15,
            lr: 1.5e-3,
            weight_decay: 1e-3,
            batch_size: 32,
            ctx_len: 128,
            epochs_per_step: cfg.epochs_per_step.unwrap_or(18),
            focus_mutation: "expert_expand".to_string(),
            planned_by: "local-tcb".to_string(),
            rationale: "Tier-0 default Sparse Top-2 Mixture-of-Experts on CUDA AMP".to_string(),
        },
        KaggleModelArch::Conv1d => KaggleRoundSpec {
            round,
            hidden_dim: 96,
            depth: 3,
            n_heads: 4,
            num_experts: 4,
            top_k: 2,
            dropout: 0.12,
            lr: 1.5e-3,
            weight_decay: 1e-3,
            batch_size: 32,
            ctx_len: 128,
            epochs_per_step: cfg.epochs_per_step.unwrap_or(18),
            focus_mutation: "grow_width".to_string(),
            planned_by: "local-tcb".to_string(),
            rationale: "Tier-0 default Multi-Scale Residual 1D-CNN on CUDA AMP".to_string(),
        },
        KaggleModelArch::TransformerLm => KaggleRoundSpec {
            round,
            hidden_dim: 256,
            depth: 4,
            n_heads: 8,
            num_experts: 4,
            top_k: 2,
            dropout: 0.10,
            lr: 1.0e-3,
            weight_decay: 1e-2,
            batch_size: 32,
            ctx_len: 128,
            epochs_per_step: cfg.epochs_per_step.unwrap_or(80),
            focus_mutation: "grow_depth".to_string(),
            planned_by: "local-tcb".to_string(),
            rationale: "Tier-0 default RoPE+RMSNorm+SwiGLU Causal Transformer LM on CUDA AMP".to_string(),
        },
        KaggleModelArch::PlatonicCore => KaggleRoundSpec {
            round,
            hidden_dim: 256,
            depth: 4,
            n_heads: 8,
            num_experts: 4,
            top_k: 2,
            dropout: 0.10,
            lr: 1.2e-3,
            weight_decay: 1e-2,
            batch_size: 32,
            ctx_len: 128,
            epochs_per_step: cfg.epochs_per_step.unwrap_or(80),
            focus_mutation: "grow_depth".to_string(),
            planned_by: "local-tcb".to_string(),
            rationale: "Tier-0 default Weight-Tied Platonic Looped Reasoning LM (RoPE+SwiGLU+DSpine+CKA) on CUDA AMP".to_string(),
        },
    };

    // Deterministic Round k+1 Cloud Feedback adjustment before optional LLM review.
    if let Some(prev) = prev_metrics {
        let overfit_signal = if prev.higher_is_better {
            prev.swarm_val_metric - prev.swarm_test_metric > 0.05
        } else {
            prev.swarm_test_metric > prev.swarm_val_metric * 1.12
        };
        if overfit_signal {
            spec.dropout = (spec.dropout + 0.10).min(0.40);
            spec.weight_decay = (spec.weight_decay * 2.5).min(0.03);
            spec.lr = (spec.lr * 0.7).max(2e-4);
            spec.focus_mutation = "dropout_reg".to_string();
            spec.rationale = format!(
                "Round {round} feedback: increased regularization after prev test/val gap"
            );
        } else {
            spec.hidden_dim = (spec.hidden_dim + 64).min(512);
            spec.depth = (spec.depth + 1).min(6);
            if cfg.arch == KaggleModelArch::Moe {
                spec.num_experts = (spec.num_experts + 2).min(8);
            }
            spec.focus_mutation = "grow_depth".to_string();
            spec.rationale = format!(
                "Round {round} feedback: scaled capacity (dim={}, depth={}) after prev clean fit",
                spec.hidden_dim, spec.depth
            );
        }
    }

    // Live Elemental Swarm review via `neon` (Architect) on NVIDIA NIM / Token Harbor.
    if pool.llm_enabled && pool.has_any_cloud_key() {
        let roster = SwarmRoster::build(RosterMode::Core4, 4, 4, 4);
        let neon = &roster.agents[0];
        let sys = "You are 'neon', Swarm Sort Lead GPU Architect. Design concrete PyTorch GPU training hyperparameters for Kaggle T4x2. \
                   Reply ONLY with compact JSON: \
                   {\"hidden_dim\":128,\"depth\":3,\"n_heads\":8,\"num_experts\":4,\"dropout\":0.15,\"lr\":0.0015,\"weight_decay\":0.002,\"batch_size\":32,\"focus_mutation\":\"auto|grow_width|grow_depth|tune_lr|dropout_reg|expert_expand|pair_graft\",\"rationale\":\"short\"}";
        let prev_ctx = match prev_metrics {
            Some(m) => format!(
                "prev_round_test_{}={:.4}, prev_baseline={:.4}, prev_test_loss={:.4}, prev_params={}, prev_gpu={}",
                m.metric_name, m.swarm_test_metric, m.baseline_test_metric, m.swarm_test_loss, m.param_count, m.gpu_name
            ),
            None => "none (first round)".to_string(),
        };
        let research_ctx = cfg
            .research_brief
            .as_deref()
            .or_else(|| dossier.map(|_| ""))
            .unwrap_or("none");
        let dossier_owned = dossier.map(ResearchDossier::prompt_brief);
        let effective_research = if research_ctx.is_empty() {
            dossier_owned.as_deref().unwrap_or("none")
        } else {
            research_ctx
        };
        let usr = format!(
            "round={}/{} arch={} accelerator={} request=\"{}\" kaggle_dataset=\"{}\" prev_feedback=\"{}\" live_research=\"{}\"",
            round,
            cfg.rounds,
            cfg.arch.name(),
            cfg.accelerator.name(),
            cfg.request,
            cfg.kaggle_dataset.as_deref().unwrap_or("none"),
            prev_ctx,
            effective_research
        );
        if let Some(resp) = pool.request_with_failover(&neon.routes, sys, &usr, 240, 0.15) {
            let mut applied = false;
            if let Some(h) = extract_json_number_for_key(&resp.content, "hidden_dim") {
                let mut hv = (h.round() as usize).clamp(64, 512);
                // Keep divisible by 16 for clean multi-head attention & Tensor Cores.
                hv = ((hv + 15) / 16) * 16;
                spec.hidden_dim = hv;
                applied = true;
            }
            if let Some(d) = extract_json_number_for_key(&resp.content, "depth") {
                spec.depth = (d.round() as usize).clamp(2, 6);
                applied = true;
            }
            if let Some(nh) = extract_json_number_for_key(&resp.content, "n_heads") {
                let c = if nh >= 6.0 { 8 } else { 4 };
                if spec.hidden_dim % c == 0 {
                    spec.n_heads = c;
                }
            }
            if let Some(ne) = extract_json_number_for_key(&resp.content, "num_experts") {
                spec.num_experts = (ne.round() as usize).clamp(2, 8);
            }
            if let Some(dr) = extract_json_number_for_key(&resp.content, "dropout") {
                spec.dropout = dr.clamp(0.0, 0.45);
            }
            if let Some(lr) = extract_json_number_for_key(&resp.content, "lr") {
                spec.lr = lr.clamp(1e-4, 5e-3);
            }
            if let Some(wd) = extract_json_number_for_key(&resp.content, "weight_decay") {
                spec.weight_decay = wd.clamp(0.0, 0.05);
            }
            if let Some(bs) = extract_json_number_for_key(&resp.content, "batch_size") {
                spec.batch_size = (bs.round() as usize).clamp(16, 128);
            }
            if let Some(fm) = extract_json_string_for_key(&resp.content, "focus_mutation") {
                if matches!(
                    fm.as_str(),
                    "auto" | "grow_width" | "grow_depth" | "tune_lr" | "dropout_reg" | "expert_expand" | "pair_graft"
                ) {
                    spec.focus_mutation = fm;
                }
            }
            if applied {
                spec.planned_by = resp.route_used.label();
                if let Some(rat) = extract_json_string_for_key(&resp.content, "rationale") {
                    if !rat.trim().is_empty() {
                        spec.rationale = rat;
                    }
                }
            }
        }
    }

    // Tier-0 hardware-budget guard: prevent LLM architects from sizing a GPU-scale Transformer / PlatonicCore on CPU.
    if cfg.accelerator == KaggleAccelerator::Cpu
        && matches!(cfg.arch, KaggleModelArch::TransformerLm | KaggleModelArch::PlatonicCore)
    {
        spec.hidden_dim = spec.hidden_dim.min(128);
        spec.depth = spec.depth.min(3);
        spec.batch_size = spec.batch_size.min(16);
        spec.ctx_len = spec.ctx_len.min(64);
    }

    // Guarantee Transformer head divisibility.
    if spec.hidden_dim % spec.n_heads != 0 {
        spec.n_heads = 4;
        spec.hidden_dim = ((spec.hidden_dim + 3) / 4) * 4;
    }

    spec
}

/// Pre-flight Tier-0 Safety Gate on generated Kaggle scripts:
/// blocks dangerous shell/eval primitives AND verifies zero secret keys ever enter uploaded code.
pub fn validate_kaggle_script_safety(script: &str) -> Result<(), String> {
    if script.trim().len() < 400 {
        return Err("generated Kaggle script unexpectedly short".to_string());
    }
    let banned = [
        "subprocess",
        "os.system",
        "os.popen",
        "socket.",
        "shutil.rmtree",
        "KGAT_",
        "nvapi-",
        "thk_live_",
    ];
    for tok in banned {
        if script.contains(tok) {
            return Err(format!(
                "Tier-0 safety gate blocked forbidden token '{tok}' in Kaggle script"
            ));
        }
    }
    for call in ["eval(", "exec("] {
        if contains_standalone_call(script, call) {
            return Err(format!(
                "Tier-0 safety gate blocked forbidden builtin '{call}' in Kaggle script"
            ));
        }
    }
    Ok(())
}

fn contains_standalone_call(text: &str, needle: &str) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = text[start..].find(needle) {
        let idx = start + rel;
        let preceded_by_ident_or_dot = idx > 0
            && matches!(bytes[idx - 1], b'.' | b'_' | b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9');
        if !preceded_by_ident_or_dot {
            return true;
        }
        start = idx + needle.len();
    }
    false
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Generates the self-contained PyTorch GPU Odd-Even Parallel Swarm Sort script (`train_swarm_gpu.py`).
pub fn render_kaggle_train_script(
    cfg: &KaggleBuildConfig,
    spec: &KaggleRoundSpec,
) -> Result<String, String> {
    let inline_b64 = if let Some(local_p) = &cfg.local_data_path {
        if cfg.kaggle_dataset.is_none() {
            let bytes = fs::read(local_p)
                .map_err(|e| format!("failed to read local --data '{}': {e}", local_p.display()))?;
            if bytes.len() > 512_000 {
                return Err(format!(
                    "local --data '{}' exceeds 512KB inline Kaggle limit (upload as Kaggle dataset instead)",
                    local_p.display()
                ));
            }
            base64_encode(&bytes)
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    let inline_ext = cfg
        .local_data_path
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .unwrap_or("csv")
        .to_ascii_lowercase();

    let cfg_json = format!(
        "{{\
         \"request\":\"{}\",\
         \"arch\":\"{}\",\
         \"round\":{},\
         \"swarm_size\":{},\
         \"passes\":{},\
         \"hidden_dim\":{},\
         \"depth\":{},\
         \"n_heads\":{},\
         \"num_experts\":{},\
         \"top_k\":{},\
         \"dropout\":{:.4},\
         \"lr\":{:.6},\
         \"weight_decay\":{:.6},\
         \"batch_size\":{},\
         \"ctx_len\":{},\
         \"epochs_per_step\":{},\
         \"focus_mutation\":\"{}\",\
         \"seed\":{},\
         \"kaggle_dataset\":\"{}\",\
         \"hf_dataset\":\"{}\",\
         \"inline_ext\":\"{}\",\
         \"planned_by\":\"{}\",\
         \"rationale\":\"{}\"\
         }}",
        json_escape(&cfg.request),
        cfg.arch.name(),
        spec.round,
        cfg.swarm_size.max(2),
        cfg.passes.max(1),
        spec.hidden_dim,
        spec.depth,
        spec.n_heads,
        spec.num_experts,
        spec.top_k,
        spec.dropout,
        spec.lr,
        spec.weight_decay,
        spec.batch_size,
        spec.ctx_len,
        spec.epochs_per_step,
        json_escape(&spec.focus_mutation),
        cfg.seed.wrapping_add(spec.round as u64 * 997),
        json_escape(cfg.kaggle_dataset.as_deref().unwrap_or("")),
        json_escape(cfg.hf_dataset.as_deref().unwrap_or("")),
        json_escape(&inline_ext),
        json_escape(&spec.planned_by),
        json_escape(&spec.rationale),
    );

    let script = KAGGLE_TRAIN_TEMPLATE
        .replace("__SWARM_CFG_JSON__", &cfg_json)
        .replace("__INLINE_DATA_B64__", &inline_b64);

    validate_kaggle_script_safety(&script)?;
    Ok(script)
}

/// Runs the complete Kaggle GPU Bridge build (1 or more Cloud Feedback Loop rounds).
pub fn run_kaggle_build(
    cfg: &KaggleBuildConfig,
    dossier: Option<&ResearchDossier>,
    pool: &ProviderPool,
) -> Result<KaggleBuildSummary, String> {
    // Immutable Tier-0 Kaggle ToS backstop: block any crypto mining / PoW or local-only
    // autonomous recursive evolution workload regardless of CLI path.
    let blocked_field = [
        ("request", Some(cfg.request.as_str())),
        ("slug", cfg.slug.as_deref()),
        ("kaggle_dataset", cfg.kaggle_dataset.as_deref()),
        ("hf_dataset", cfg.hf_dataset.as_deref()),
    ]
    .into_iter()
    .find_map(|(k, v)| {
        v.filter(|s| {
            crate::spec::is_btc_pow_request(s) || crate::spec::is_autonomous_evolution_request(s)
        })
        .map(|_| k)
    })
    .or_else(|| {
        cfg.local_data_path
            .as_ref()
            .and_then(|p| p.to_str())
            .filter(|s| {
                crate::spec::is_btc_pow_request(s)
                    || crate::spec::is_autonomous_evolution_request(s)
            })
            .map(|_| "local_data_path")
    });
    if let Some(field) = blocked_field {
        return Err(format!(
            "refusing to run local-only PoW/autonomous-evolution workload on Kaggle (matched '{field}'; Kaggle AUP prohibits crypto mining). Use local `swarm-sort evolve` or `swarm-sort btc-pow` instead."
        ));
    }

    let kaggle_cli = find_kaggle_cli();
    let username = if cfg.dry_run {
        kaggle_cli
            .as_deref()
            .and_then(|c| resolve_kaggle_username(c).ok())
            .unwrap_or_else(|| "kaggle_user".to_string())
    } else {
        let cli = kaggle_cli
            .as_deref()
            .ok_or_else(|| "kaggle CLI not found (install via `uv tool install --with six kaggle`)".to_string())?;
        resolve_kaggle_username(cli)?
    };

    let base_slug = cfg
        .slug
        .clone()
        .unwrap_or_else(|| auto_base_slug(&cfg.request, cfg.arch));

    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create '{}': {e}", cfg.out_dir.display()))?;

    let mut rounds_out: Vec<KaggleRoundOutcome> = Vec::new();
    let mut prev_metrics: Option<KaggleRunMetrics> = None;
    let mut champion_round: Option<usize> = None;
    let mut champion_score: f64 = f64::NEG_INFINITY;
    let mut champion_dir: Option<PathBuf> = None;

    let total_rounds = cfg.rounds.max(1);
    for round in 1..=total_rounds {
        let spec = plan_kaggle_round_spec(cfg, round, prev_metrics.as_ref(), dossier, pool);
        let (slug, title) = make_slug_and_title(&base_slug, round, total_rounds);
        let kernel_ref = format!("{username}/{slug}");
        let round_dir = cfg.out_dir.join(format!("round_{round}"));
        let artifacts_dir = round_dir.join("artifacts");
        fs::create_dir_all(&round_dir)
            .map_err(|e| format!("failed to create '{}': {e}", round_dir.display()))?;

        let meta_json = render_kernel_metadata(
            &username,
            &slug,
            &title,
            cfg.accelerator,
            cfg.is_private,
            cfg.enable_internet,
            cfg.kaggle_dataset.as_deref(),
        );
        let script_py = render_kaggle_train_script(cfg, &spec)?;

        let meta_path = round_dir.join("kernel-metadata.json");
        let script_path = round_dir.join("train_swarm_gpu.py");
        fs::write(&meta_path, &meta_json)
            .map_err(|e| format!("failed to write '{}': {e}", meta_path.display()))?;
        fs::write(&script_path, &script_py)
            .map_err(|e| format!("failed to write '{}': {e}", script_path.display()))?;

        // Local Tier-0 syntax verification via `python3 -m py_compile`.
        let py_check = Command::new("python3")
            .args(["-m", "py_compile"])
            .arg(&script_path)
            .output()
            .map_err(|e| format!("failed to run local python3 -m py_compile: {e}"))?;
        if !py_check.status.success() {
            return Err(format!(
                "local Tier-0 py_compile failed on generated Kaggle script: {}",
                String::from_utf8_lossy(&py_check.stderr).trim()
            ));
        }

        println!(
            "=== KAGGLE GPU BRIDGE [Round {round}/{total_rounds}] ==="
        );
        println!("  Kernel Ref:  {kernel_ref} (private={})", cfg.is_private);
        println!("  Accelerator: {} | Arch: {}", cfg.accelerator.name(), cfg.arch.name());
        println!(
            "  Spec:        dim={}, depth={}, lr={:.4}, drop={:.2}, focus={} (by {})",
            spec.hidden_dim, spec.depth, spec.lr, spec.dropout, spec.focus_mutation, spec.planned_by
        );
        println!("  Rationale:   {}", spec.rationale);
        if let Some(ds) = &cfg.kaggle_dataset {
            println!("  Kaggle Data: {ds} (mounted directly at /kaggle/input/)");
        } else if let Some(hf) = &cfg.hf_dataset {
            println!("  HF Data:     {hf} (streamed inside Kaggle kernel)");
        }
        println!("  Pre-Flight:  Tier-0 safety + python3 py_compile PASSED");
        println!("  Bundle Dir:  {}", round_dir.display());

        if cfg.dry_run {
            println!("  Dry-Run:     skipping `kaggle kernels push` (bundle ready to inspect or push)\n");
            rounds_out.push(KaggleRoundOutcome {
                round,
                kernel_ref,
                round_dir,
                spec,
                pushed: false,
                status: KaggleKernelStatus::Unknown("DRY_RUN".to_string()),
                verdict: None,
                logs_excerpt: None,
            });
            break;
        }

        let cli = kaggle_cli
            .as_deref()
            .ok_or("kaggle CLI missing before push")?;
        let mut push_cmd = Command::new(cli);
        push_cmd.args(["kernels", "push", "-p"]).arg(&round_dir);
        if let Some(acc) = cfg.accelerator.cli_flag() {
            push_cmd.args(["--accelerator", acc]);
        }
        if cfg.timeout_secs > 0 {
            push_cmd.args(["-t", &cfg.timeout_secs.to_string()]);
        }

        println!("  Pushing to Kaggle cloud...");
        let push_out = push_cmd
            .output()
            .map_err(|e| format!("failed to run kaggle kernels push: {e}"))?;
        let push_stdout = String::from_utf8_lossy(&push_out.stdout).trim().to_string();
        let push_stderr = String::from_utf8_lossy(&push_out.stderr).trim().to_string();
        if !push_out.status.success() {
            return Err(format!(
                "kaggle kernels push failed for '{kernel_ref}': {push_stderr} {push_stdout}"
            ));
        }
        if !push_stdout.is_empty() {
            println!("  Kaggle Push: {push_stdout}");
        }

        // Poll until terminal state or timeout (gracefully preserving prior completed rounds).
        let started = Instant::now();
        let poll_interval = Duration::from_secs(cfg.poll_interval_secs.clamp(5, 60));
        let max_wait = Duration::from_secs(cfg.timeout_secs.max(120) + 180);
        thread::sleep(Duration::from_secs(5));
        let final_status = loop {
            let (st, raw_line) = check_kaggle_status(&kernel_ref)?;
            let elapsed = started.elapsed().as_secs();
            println!("  [+{elapsed:3}s] status={}", st.label());
            if cfg.verbose && !raw_line.is_empty() {
                println!("         raw: {raw_line}");
            }
            if st.is_terminal() {
                break st;
            }
            if started.elapsed() >= max_wait {
                println!(
                    "  Note:        Kaggle kernel '{kernel_ref}' is still {} after {elapsed}s.",
                    st.label()
                );
                println!("  Resume cmd:  swarm-sort kaggle-status {kernel_ref} -v");
                println!(
                    "               swarm-sort kaggle-pull {kernel_ref} --out-dir {}",
                    artifacts_dir.display()
                );
                break st;
            }
            thread::sleep(poll_interval);
        };

        let logs_full = fetch_kaggle_logs(&kernel_ref);
        if let Some(ref logs) = logs_full {
            let _ = fs::write(round_dir.join("kernel.log"), logs);
        }
        let logs_excerpt = logs_full.as_deref().map(|l| tail_lines(l, 25));

        if final_status != KaggleKernelStatus::Complete {
            if let Some(ref exc) = logs_excerpt {
                eprintln!("--- Kaggle Kernel Logs Tail ({kernel_ref}) ---\n{exc}\n---");
            }
            rounds_out.push(KaggleRoundOutcome {
                round,
                kernel_ref,
                round_dir,
                spec,
                pushed: true,
                status: final_status,
                verdict: None,
                logs_excerpt,
            });
            break;
        }

        println!("  Pulling Kaggle outputs & running local Immutable Tier-0 Critic...");
        let verdict = pull_and_verify_kaggle_outputs(&kernel_ref, &artifacts_dir)?;
        for r in &verdict.reasons {
            println!("  Critic:      {r}");
        }

        if let Some(ref m) = verdict.metrics {
            let round_score = if m.higher_is_better {
                m.swarm_test_metric - 0.1 * m.swarm_test_loss
            } else {
                -m.swarm_test_metric - 0.1 * m.swarm_test_loss
            };
            if verdict.passed && round_score > champion_score {
                champion_score = round_score;
                champion_round = Some(round);
                let champ_dst = cfg.out_dir.join("champion");
                let _ = copy_dir_files(&artifacts_dir, &champ_dst);
                champion_dir = Some(champ_dst);
            }
            prev_metrics = Some(m.clone());
        }

        println!();
        rounds_out.push(KaggleRoundOutcome {
            round,
            kernel_ref,
            round_dir,
            spec,
            pushed: true,
            status: final_status,
            verdict: Some(verdict),
            logs_excerpt,
        });
    }

    Ok(KaggleBuildSummary {
        username,
        base_slug,
        arch: cfg.arch,
        accelerator: cfg.accelerator,
        dry_run: cfg.dry_run,
        rounds: rounds_out,
        champion_round,
        champion_dir,
        out_dir: cfg.out_dir.clone(),
    })
}

fn tail_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

fn copy_dir_files(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("failed to create '{}': {e}", dst.display()))?;
    let entries = fs::read_dir(src).map_err(|e| format!("failed to read '{}': {e}", src.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name() {
                let _ = fs::copy(&p, dst.join(name));
            }
        }
    }
    Ok(())
}

const KAGGLE_TRAIN_TEMPLATE: &str = r###"#!/usr/bin/env python3
"""
Swarm Sort v0.7 — PyTorch GPU Odd-Even Parallel Pairwise Model Builder
Runs on Kaggle GPU (T4 x2), TPU, or CPU with strict held-out Train/Val/Test evaluation,
Shared-Expert Sparse MoE Selective Routed-Expert Quantization Parity Bench (Int2/Ternary/Int8),
DSpine Layer-Wise Causal Injection + k=4 Parallel Speculative Verification Benchmark,
and Weight-Tied Platonic Looped Reasoning LM (Linear CKA, Mutual k-NN & Entropy-Gated Fetch Rate).
Exports:
  - best_model.pt   (trained PyTorch weights + architecture metadata + scaler/vocab)
  - metrics.json    (verified baseline vs. Swarm Sort test comparison, quant, DSpine & Platonic telemetry)
  - lineage.json    (pass-by-pass Odd-Even Swarm Sort mutation & swap history)
  - infer.py        (standalone runnable inference / text-generation script)
"""

import base64
import contextlib
import copy
import csv
import json
import math
import os
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG = json.loads(r'''__SWARM_CFG_JSON__''')
INLINE_DATA_B64 = "__INLINE_DATA_B64__"

ID_COLS = {
    "id", "row_id", "index", "unnamed: 0", "idx", "uid",
    "sample_id", "patient_id", "passengerid", "customerid",
}
TARGET_HINTS = {
    "label", "target", "class", "species", "status", "diagnosis", "outcome",
    "category", "death_event", "heartdisease", "heart_disease", "survived",
    "stroke", "diabetes", "churn", "fraud", "default", "y",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scaler(use_cuda: bool):
    if not use_cuda:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def amp_ctx(use_cuda: bool):
    if not use_cuda:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# 1. Universal Data Acquisition & Zero-Leakage Preprocessing
# ============================================================================

def find_kaggle_input_files(exts):
    root = Path("/kaggle/input")
    if not root.exists():
        return []
    found = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            found.append(p)
    found.sort(key=lambda p: p.stat().st_size, reverse=True)
    return found


def fetch_hf_rows(dataset_id: str, max_rows: int = 1200):
    q = urllib.parse.quote(dataset_id, safe="")
    with urllib.request.urlopen(f"https://datasets-server.huggingface.co/splits?dataset={q}", timeout=20) as r:
        splits = json.loads(r.read().decode("utf-8")).get("splits", [])
    if not splits:
        raise RuntimeError(f"HF dataset {dataset_id} has no splits")
    chosen = next((s for s in splits if s.get("split") == "train"), splits[0])
    cfg_name = urllib.parse.quote(chosen["config"], safe="")
    spl_name = urllib.parse.quote(chosen["split"], safe="")
    rows = []
    offset = 0
    while len(rows) < max_rows:
        chunk = min(100, max_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?dataset={q}"
            f"&config={cfg_name}&split={spl_name}&offset={offset}&length={chunk}"
        )
        with urllib.request.urlopen(url, timeout=20) as r:
            payload = json.loads(r.read().decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            if isinstance(item.get("row"), dict):
                rows.append(item["row"])
        if len(batch) < chunk:
            break
        offset += len(batch)
    return rows


def parse_tabular_csv_file(path: Path):
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader, [])]
        raw_rows = [r for r in reader if len(r) == len(headers)]
    if len(headers) < 3 or len(raw_rows) < 24:
        raise RuntimeError(f"CSV {path} insufficient shape ({len(raw_rows)}x{len(headers)})")

    usable_idxs = [i for i, h in enumerate(headers) if h.lower() not in ID_COLS]
    target_idx = None
    for i in reversed(usable_idxs):
        low = headers[i].lower()
        if low in TARGET_HINTS or low.startswith("is_") or low.startswith("has_"):
            target_idx = i
            break
    if target_idx is None:
        for i in reversed(usable_idxs):
            uniq = {r[i].strip() for r in raw_rows if r[i].strip() != ""}
            if 2 <= len(uniq) <= 20:
                target_idx = i
                break
    if target_idx is None:
        target_idx = usable_idxs[-1]

    def try_float(val: str):
        s = val.strip()
        if s == "" or s.lower() in {"na", "nan", "null", "none", "?"}:
            return None
        if s.lower() in {"true", "yes", "y"}:
            return 1.0
        if s.lower() in {"false", "no", "n"}:
            return 0.0
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    feat_specs = []
    for idx in usable_idxs:
        if idx == target_idx:
            continue
        vals = [r[idx].strip() for r in raw_rows]
        nums = [try_float(v) for v in vals]
        valid_nums = [v for v in nums if v is not None]
        if len(valid_nums) >= 0.85 * len(raw_rows):
            med = float(np.median(valid_nums))
            feat_specs.append(("num", idx, headers[idx], med))
        else:
            uniq = sorted({v for v in vals if v != "" and v.lower() not in {"na", "nan"}})
            if 2 <= len(uniq) <= 32:
                mapping = {k: float(i) for i, k in enumerate(uniq)}
                feat_specs.append(("cat", idx, headers[idx], mapping))

    if len(feat_specs) < 2:
        raise RuntimeError(f"CSV {path} yielded fewer than 2 usable feature columns")

    raw_labels = [r[target_idx].strip() for r in raw_rows]
    class_names = sorted({lbl for lbl in raw_labels if lbl != ""})
    if not (2 <= len(class_names) <= 24):
        raise RuntimeError(f"Target column {headers[target_idx]} has {len(class_names)} classes")
    lbl_to_id = {c: i for i, c in enumerate(class_names)}

    X_list, y_list = [], []
    for r in raw_rows:
        lbl = r[target_idx].strip()
        if lbl not in lbl_to_id:
            continue
        vec = []
        for kind, idx, _, meta in feat_specs:
            if kind == "num":
                v = try_float(r[idx])
                vec.append(meta if v is None else v)
            else:
                vec.append(meta.get(r[idx].strip(), -1.0))
        X_list.append(vec)
        y_list.append(lbl_to_id[lbl])

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    feature_names = [f[2] for f in feat_specs]
    return X, y, class_names, feature_names


def load_tabular_data(seed: int):
    source = "synthetic"
    X = y = class_names = feature_names = None

    # 1. Attached Kaggle input CSV
    csv_files = find_kaggle_input_files({".csv"})
    for csv_p in csv_files:
        try:
            X, y, class_names, feature_names = parse_tabular_csv_file(csv_p)
            source = f"kaggle:{CFG.get('kaggle_dataset') or csv_p.parent.name}/{csv_p.name}"
            break
        except Exception as exc:
            print(f"[data] skipped {csv_p.name}: {exc}")

    # 2. Inline base64 local dataset
    if X is None and INLINE_DATA_B64:
        tmp_p = Path("/kaggle/working/_inline_data.csv") if Path("/kaggle/working").exists() else Path("_inline_data.csv")
        tmp_p.write_bytes(base64.b64decode(INLINE_DATA_B64))
        X, y, class_names, feature_names = parse_tabular_csv_file(tmp_p)
        source = "inline:local_csv"

    # 3. Hugging Face Datasets Server fallback
    if X is None and CFG.get("hf_dataset"):
        try:
            rows = fetch_hf_rows(CFG["hf_dataset"], max_rows=1500)
            tmp_p = Path("_hf_data.csv")
            keys = list(rows[0].keys())
            with open(tmp_p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(keys)
                for r in rows:
                    w.writerow([r.get(k, "") for k in keys])
            X, y, class_names, feature_names = parse_tabular_csv_file(tmp_p)
            source = f"hf:{CFG['hf_dataset']}"
        except Exception as exc:
            print(f"[data] HF fetch fallback failed: {exc}")

    # 4. Rich synthetic fallback
    if X is None:
        rng = np.random.default_rng(seed)
        if CFG["arch"] == "conv1d":
            n_per = 400
            t = np.linspace(0.0, 2.0 * np.pi, 32, dtype=np.float32)
            xs, ys = [], []
            for cls in range(4):
                for _ in range(n_per):
                    phase = rng.uniform(0, 2 * np.pi)
                    noise = rng.normal(0, 0.18, size=32).astype(np.float32)
                    if cls == 0:
                        sig = np.sin(2 * t + phase) + noise
                    elif cls == 1:
                        sig = np.sign(np.sin(2 * t + phase)) + noise
                    elif cls == 2:
                        sig = np.sin(4 * t + phase) * np.exp(-0.3 * t) + noise
                    else:
                        sig = (2.0 / np.pi) * np.arcsin(np.sin(2 * t + phase)) + noise
                    xs.append(sig)
                    ys.append(cls)
            X = np.asarray(xs, dtype=np.float32)
            y = np.asarray(ys, dtype=np.int64)
            class_names = ["sine", "square", "damped_chirp", "triangle"]
            feature_names = [f"t_{i}" for i in range(32)]
            source = "synthetic:waveforms_32x4"
        else:
            n_per = 450
            xs, ys = [], []
            for cls in range(3):
                r = np.linspace(0.15, 1.0, n_per)
                theta = r * 4.2 + cls * (2.0 * np.pi / 3.0) + rng.normal(0, 0.22, n_per)
                x0 = r * np.cos(theta)
                x1 = r * np.sin(theta)
                x2 = np.sin(2.0 * x0) + 0.5 * x1 * x1 + rng.normal(0, 0.1, n_per)
                x3 = np.cos(2.0 * x1) - 0.5 * x0 * x0 + rng.normal(0, 0.1, n_per)
                x4 = x0 * x1 + rng.normal(0, 0.1, n_per)
                x5 = np.sqrt(x0 * x0 + x1 * x1) + rng.normal(0, 0.08, n_per)
                xs.append(np.stack([x0, x1, x2, x3, x4, x5], axis=1))
                ys.append(np.full(n_per, cls, dtype=np.int64))
            X = np.concatenate(xs, axis=0).astype(np.float32)
            y = np.concatenate(ys, axis=0)
            class_names = ["spiral_0", "spiral_1", "spiral_2"]
            feature_names = [f"f_{i}" for i in range(6)]
            source = "synthetic:spirals_6d_3class"

    # Stratified 70/15/15 split with train-only z-score normalization (zero leakage!).
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for c in range(len(class_names)):
        idxs = np.where(y == c)[0]
        rng.shuffle(idxs)
        n = len(idxs)
        n_te = max(1, int(round(0.15 * n)))
        n_va = max(1, int(round(0.15 * n)))
        n_tr = max(1, n - n_va - n_te)
        tr_idx.extend(idxs[:n_tr])
        va_idx.extend(idxs[n_tr:n_tr + n_va])
        te_idx.extend(idxs[n_tr + n_va:])
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    rng.shuffle(te_idx)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std

    return {
        "source": source,
        "X_tr": torch.from_numpy(X_tr), "y_tr": torch.from_numpy(y_tr),
        "X_va": torch.from_numpy(X_va), "y_va": torch.from_numpy(y_va),
        "X_te": torch.from_numpy(X_te), "y_te": torch.from_numpy(y_te),
        "mean": mean.squeeze(0).tolist(),
        "std": std.squeeze(0).tolist(),
        "class_names": class_names,
        "feature_names": feature_names,
        "in_dim": int(X_tr.shape[1]),
        "num_classes": len(class_names),
    }


def load_text_corpus():
    source = "synthetic:scientific_corpus"
    corpus = ""
    max_chars = 600_000

    # 1. Kaggle input text or CSV
    for p in find_kaggle_input_files({".txt", ".md"}):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if len(txt) >= 1000:
                corpus = txt[:max_chars]
                source = f"kaggle:{CFG.get('kaggle_dataset') or p.parent.name}/{p.name}"
                break
        except Exception:
            pass

    if not corpus:
        for p in find_kaggle_input_files({".csv"}):
            try:
                with open(p, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                    reader = csv.reader(f)
                    headers = next(reader, [])
                    sample = [r for _, r in zip(range(2000), reader) if len(r) == len(headers)]
                if sample:
                    best_col = max(range(len(headers)), key=lambda c: sum(len(r[c]) for r in sample))
                    joined = "\n".join(r[best_col].strip() for r in sample if len(r[best_col].strip()) >= 16)
                    if len(joined) >= 1000:
                        corpus = joined[:max_chars]
                        source = f"kaggle:{CFG.get('kaggle_dataset') or p.parent.name}/{p.name}"
                        break
            except Exception:
                pass

    # 2. Inline base64 text
    if not corpus and INLINE_DATA_B64:
        corpus = base64.b64decode(INLINE_DATA_B64).decode("utf-8", errors="ignore")[:max_chars]
        source = "inline:local_corpus"

    # 3. Hugging Face Datasets Server
    if not corpus and CFG.get("hf_dataset"):
        try:
            rows = fetch_hf_rows(CFG["hf_dataset"], max_rows=600)
            if rows:
                str_keys = [k for k, v in rows[0].items() if isinstance(v, str)]
                best_k = next((k for k in str_keys if k.lower() in {"text", "story", "content"}), str_keys[0])
                corpus = "\n".join(str(r.get(best_k, "")).strip() for r in rows)[:max_chars]
                source = f"hf:{CFG['hf_dataset']}"
        except Exception as exc:
            print(f"[data] HF text fetch failed: {exc}")

    # 4. Rich synthetic corpus fallback
    if len(corpus) < 1000:
        base_lines = [
            "Swarm Sort arranges competing neural architectures in an odd-even parallel sorting network.",
            "Each adjacent pair inspects validation loss, generalization gap, and representation capacity.",
            "Rotary positional embeddings encode relative token distances directly inside causal attention.",
            "SwiGLU feed-forward layers pair gated linear units with SiLU activations and pre-RMSNorm.",
            "Sparse mixture-of-experts routes every token to specialized sub-networks with load balance.",
            "An immutable critic evaluates held-out validation perplexity before accepting any mutation.",
            "Function-preserving residual depth growth starts from zero-initialized output projections.",
            "Compare-and-swap bubbles strictly verified architectures toward the top of the swarm line.",
        ]
        corpus = "\n".join(base_lines * 120)

    chars = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)
    n = len(data)
    n_tr = int(n * 0.80)
    n_va = int(n * 0.10)
    return {
        "source": source,
        "train": data[:n_tr],
        "val": data[n_tr:n_tr + n_va],
        "test": data[n_tr + n_va:],
        "vocab_size": len(chars),
        "stoi": stoi,
        "itos": itos,
    }


# ============================================================================
# 2. Four PyTorch GPU Model Families (MLP, Sparse MoE, Multi-Scale Conv1D, Modern LM)
# ============================================================================

class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float, zero_init: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim * 2, dim)
        if zero_init:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        h = self.fc2(self.drop(F.silu(self.fc1(self.norm(x)))))
        return x + h


class ResTabularMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int, depth: int, dropout: float):
        super().__init__()
        self.cfg = {"in_dim": in_dim, "num_classes": num_classes, "hidden_dim": hidden_dim, "depth": depth, "dropout": dropout}
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes))

    def forward(self, x):
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h), x.new_tensor(0.0)


class SparseMoELayer(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int, dropout: float, zero_init: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.norm = nn.LayerNorm(dim)
        self.router = nn.Linear(dim, num_experts)
        # Dedicated full-precision Shared Expert (always active alongside sparse routed experts)
        self.shared_expert = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(dim * 2, dim),
            )
            for _ in range(num_experts)
        ])
        if zero_init:
            nn.init.zeros_(self.shared_expert[-1].weight)
            nn.init.zeros_(self.shared_expert[-1].bias)
            for exp in self.experts:
                nn.init.zeros_(exp[-1].weight)
                nn.init.zeros_(exp[-1].bias)

    def forward(self, x):
        h = self.norm(x)
        logits = self.router(h)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)

        out = self.shared_expert(h)
        for e_idx, expert in enumerate(self.experts):
            mask = (topk_idx == e_idx)
            if mask.any():
                weights = (topk_vals * mask.float()).sum(dim=-1, keepdim=True)
                out = out + weights * expert(h)

        # Auxiliary load-balancing loss encouraging uniform expert usage
        mean_prob = probs.mean(dim=0)
        load_frac = F.one_hot(topk_idx[:, 0], self.num_experts).float().mean(dim=0)
        aux_loss = self.num_experts * (mean_prob * load_frac).sum()
        return x + out, aux_loss


class SparseMoENet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int, depth: int, num_experts: int, top_k: int, dropout: float):
        super().__init__()
        self.cfg = {
            "in_dim": in_dim, "num_classes": num_classes, "hidden_dim": hidden_dim,
            "depth": depth, "num_experts": num_experts, "top_k": top_k, "dropout": dropout,
        }
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([SparseMoELayer(hidden_dim, num_experts, top_k, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes))

    def forward(self, x):
        h = self.stem(x)
        aux_total = x.new_tensor(0.0)
        for layer in self.layers:
            h, aux = layer(h)
            aux_total = aux_total + aux
        return self.head(h), aux_total / max(1, len(self.layers))


class Conv1DResBlock(nn.Module):
    def __init__(self, ch: int, dropout: float, zero_init: bool = False):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.b2 = nn.BatchNorm1d(ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(ch, max(8, ch // 4), 1),
            nn.SiLU(),
            nn.Conv1d(max(8, ch // 4), ch, 1),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout(dropout)
        if zero_init:
            nn.init.zeros_(self.b2.weight)

    def forward(self, x):
        h = self.drop(F.silu(self.b1(self.c1(x))))
        h = self.b2(self.c2(h))
        h = h * self.se(h)
        return F.silu(x + h)


class MultiScaleConv1DNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int, depth: int, dropout: float):
        super().__init__()
        self.cfg = {"in_dim": in_dim, "num_classes": num_classes, "hidden_dim": hidden_dim, "depth": depth, "dropout": dropout}
        c3 = hidden_dim // 3
        c5 = hidden_dim // 3
        c7 = hidden_dim - c3 - c5
        self.b3 = nn.Conv1d(1, c3, kernel_size=3, padding=1)
        self.b5 = nn.Conv1d(1, c5, kernel_size=5, padding=2)
        self.b7 = nn.Conv1d(1, c7, kernel_size=7, padding=3)
        self.stem_bn = nn.BatchNorm1d(hidden_dim)
        self.blocks = nn.ModuleList([Conv1DResBlock(hidden_dim, dropout) for _ in range(depth)])
        self.head = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        seq = x.unsqueeze(1)
        h = F.silu(self.stem_bn(torch.cat([self.b3(seq), self.b5(seq), self.b7(seq)], dim=1)))
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled), x.new_tensor(0.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(q, k):
    # q, k: [B, H, T, D]
    T, D = q.size(-2), q.size(-1)
    half = D // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=q.device, dtype=torch.float32) / max(1, half)
    )
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    cos = angles.cos()[None, None, :, :].to(q.dtype)
    sin = angles.sin()[None, None, :, :].to(q.dtype)

    def rot(t):
        t1, t2 = t[..., :half], t[..., half:2 * half]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return rot(q), rot(k)


class ModernTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, zero_init: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        ffn_dim = int(d_model * 8 / 3)
        ffn_dim = ((ffn_dim + 15) // 16) * 16
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.dropout = dropout
        if zero_init:
            nn.init.zeros_(self.o_proj.weight)
            nn.init.zeros_(self.w_down.weight)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k)
        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(attn)
        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x


class ModernCausalTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, depth: int, ctx_len: int, dropout: float):
        super().__init__()
        self.cfg = {
            "vocab_size": vocab_size, "d_model": d_model, "n_heads": n_heads,
            "depth": depth, "ctx_len": ctx_len, "dropout": dropout, "dspine": True,
        }
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([ModernTransformerBlock(d_model, n_heads, dropout) for _ in range(depth)])
        # DSpine Layer-Wise Gated Adjacent Causal Injection (predecessor t-1 -> successor t)
        self.dspine_proj = nn.ModuleList([self._make_dspine_proj(d_model) for _ in range(depth)])
        self.dspine_gate = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, d_model)) for _ in range(depth)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _make_dspine_proj(d_model: int) -> nn.Linear:
        proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(proj.weight, mean=0.0, std=0.02)
        return proj

    def add_block(self, dropout: float, device):
        d_model = self.cfg["d_model"]
        n_heads = self.cfg["n_heads"]
        self.blocks.append(ModernTransformerBlock(d_model, n_heads, dropout, zero_init=True).to(device))
        self.dspine_proj.append(self._make_dspine_proj(d_model).to(device))
        self.dspine_gate.append(nn.Parameter(torch.zeros(1, 1, d_model, device=device)))
        self.cfg["depth"] += 1

    def forward(self, idx, return_layer_states: bool = False, early_exit_layers=None, return_hidden: bool = False):
        x = self.tok_emb(idx)
        layer_states = []
        max_l = len(self.blocks) if early_exit_layers is None else max(1, min(int(early_exit_layers), len(self.blocks)))
        for l_idx in range(max_l):
            prev_h = torch.zeros_like(x)
            if x.size(1) > 1:
                prev_h[:, 1:, :] = x[:, :-1, :]
            gate = torch.tanh(self.dspine_gate[l_idx]).to(x.dtype)
            x = x + gate * self.dspine_proj[l_idx](prev_h)
            x = self.blocks[l_idx](x)
            if return_layer_states:
                layer_states.append(x)
        h_final = self.norm_f(x)
        logits = self.lm_head(h_final)
        if return_hidden and return_layer_states:
            return logits, layer_states, h_final
        if return_hidden:
            return logits, h_final
        if return_layer_states:
            return logits, layer_states
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=96, temperature=0.75, top_k=12):
        self.eval()
        ctx = self.cfg["ctx_len"]
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -ctx:]
            logits = self(idx_cond)[:, -1, :] / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


class PlatonicLoopedReasoningLM(nn.Module):
    """Weight-tied Looped Modern Transformer (v0.7 Platonic Reasoning Core):
    Executes ONE shared ModernTransformerBlock for `num_loops = max(3, depth)` iterations
    with learned per-loop step embeddings (`loop_emb`), zero-initialized per-loop residual
    gates (`loop_gates`), and DSpine layer-wise gated adjacent causal injection.
    Achieves ~3x-4x parameter compression vs. unrolled ModernCausalTransformerLM."""
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, depth: int, ctx_len: int, dropout: float):
        super().__init__()
        self.num_loops = max(3, int(depth))
        self.cfg = {
            "vocab_size": vocab_size, "d_model": d_model, "n_heads": n_heads,
            "depth": self.num_loops, "num_loops": self.num_loops,
            "ctx_len": ctx_len, "dropout": dropout, "dspine": True, "weight_tied": True,
        }
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.shared_block = ModernTransformerBlock(d_model, n_heads, dropout)
        self.loop_emb = nn.ParameterList([nn.Parameter(torch.randn(1, 1, d_model) * 0.02) for _ in range(self.num_loops)])
        init_gate = 1.0 / max(1, self.num_loops)
        self.loop_gates = nn.ParameterList([nn.Parameter(torch.full((1, 1, d_model), init_gate)) for _ in range(self.num_loops)])
        # Weight-tied DSpine adjacent causal projection + per-loop zero-init gates
        self.dspine_proj = ModernCausalTransformerLM._make_dspine_proj(d_model)
        self.dspine_gate = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, d_model)) for _ in range(self.num_loops)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def add_loop(self, device):
        d_model = self.cfg["d_model"]
        self.loop_emb.append(nn.Parameter(torch.randn(1, 1, d_model, device=device) * 0.02))
        self.loop_gates.append(nn.Parameter(torch.zeros(1, 1, d_model, device=device)))
        self.dspine_gate.append(nn.Parameter(torch.zeros(1, 1, d_model, device=device)))
        self.num_loops += 1
        self.cfg["depth"] = self.num_loops
        self.cfg["num_loops"] = self.num_loops

    def forward(self, idx, return_layer_states: bool = False, early_exit_layers=None, return_hidden: bool = False):
        x = self.tok_emb(idx)
        layer_states = []
        max_l = self.num_loops if early_exit_layers is None else max(1, min(int(early_exit_layers), self.num_loops))
        for l_idx in range(max_l):
            prev_h = torch.zeros_like(x)
            if x.size(1) > 1:
                prev_h[:, 1:, :] = x[:, :-1, :]
            d_gate = torch.tanh(self.dspine_gate[l_idx]).to(x.dtype)
            x = x + d_gate * self.dspine_proj(prev_h)
            step_in = x + self.loop_emb[l_idx].to(x.dtype)
            h_blk = self.shared_block(step_in)
            l_gate = torch.tanh(self.loop_gates[l_idx]).to(x.dtype)
            if l_idx == 0:
                x = h_blk + l_gate * (h_blk - x)
            else:
                x = x + l_gate * (h_blk - step_in)
            if return_layer_states:
                layer_states.append(x)
        h_final = self.norm_f(x)
        logits = self.lm_head(h_final)
        if return_hidden and return_layer_states:
            return logits, layer_states, h_final
        if return_hidden:
            return logits, h_final
        if return_layer_states:
            return logits, layer_states
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=96, temperature=0.75, top_k=12):
        self.eval()
        ctx = self.cfg["ctx_len"]
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -ctx:]
            logits = self(idx_cond)[:, -1, :] / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ============================================================================
# 3. Researched Mutations (Function-Preserving Growth, Grafting & Distillation)
# ============================================================================

def build_tabular_model(arch: str, data, hidden_dim: int, depth: int, num_experts: int, top_k: int, dropout: float, device):
    if arch == "moe":
        m = SparseMoENet(data["in_dim"], data["num_classes"], hidden_dim, depth, num_experts, top_k, dropout)
    elif arch == "conv1d":
        m = MultiScaleConv1DNet(data["in_dim"], data["num_classes"], hidden_dim, depth, dropout)
    else:
        m = ResTabularMLP(data["in_dim"], data["num_classes"], hidden_dim, depth, dropout)
    return m.to(device)


def warm_copy_overlapping(src: nn.Module, dst: nn.Module):
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    with torch.no_grad():
        for k, v in dst_sd.items():
            if k in src_sd:
                sv = src_sd[k]
                if sv.shape == v.shape:
                    v.copy_(sv)
                elif sv.ndim == v.ndim:
                    slices = tuple(slice(0, min(a, b)) for a, b in zip(sv.shape, v.shape))
                    v[slices].copy_(sv[slices])


def mutate_tabular_slot(slot, partner_slot, action: str, data, device):
    arch = CFG["arch"]
    m = copy.deepcopy(slot["model"]).to(device)
    lr = slot["lr"]
    wd = slot["wd"]
    drop = slot["dropout"]
    distill_teacher = None

    if action == "grow_depth":
        cur_d = m.cfg["depth"]
        if cur_d < 7:
            if arch == "moe":
                m.layers.append(SparseMoELayer(m.cfg["hidden_dim"], m.cfg["num_experts"], m.cfg["top_k"], drop, zero_init=True).to(device))
            elif arch == "conv1d":
                m.blocks.append(Conv1DResBlock(m.cfg["hidden_dim"], drop, zero_init=True).to(device))
            else:
                m.blocks.append(ResBlock(m.cfg["hidden_dim"], drop, zero_init=True).to(device))
            m.cfg["depth"] = cur_d + 1
    elif action == "grow_width":
        new_h = min(m.cfg["hidden_dim"] + 32, 512)
        if new_h > m.cfg["hidden_dim"]:
            ne = m.cfg.get("num_experts", CFG["num_experts"])
            tk = m.cfg.get("top_k", CFG["top_k"])
            m2 = build_tabular_model(arch, data, new_h, m.cfg["depth"], ne, tk, drop, device)
            warm_copy_overlapping(m, m2)
            m = m2
    elif action == "expert_expand" and arch == "moe":
        new_ne = min(m.cfg["num_experts"] + 2, 8)
        if new_ne > m.cfg["num_experts"]:
            m2 = build_tabular_model(arch, data, m.cfg["hidden_dim"], m.cfg["depth"], new_ne, m.cfg["top_k"], drop, device)
            warm_copy_overlapping(m, m2)
            m = m2
    elif action == "dropout_reg":
        drop = min(0.45, drop + 0.08)
        wd = min(0.05, max(1e-4, wd * 2.0))
        for mod in m.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = drop
        m.cfg["dropout"] = drop
    elif action == "tune_lr":
        lr = max(1.5e-4, min(4e-3, lr * random.choice([0.6, 0.8, 1.25])))
    elif action == "pair_graft":
        # EMA weight graft if identical shapes, else cross-architecture knowledge distillation!
        p_sd = partner_slot["model"].state_dict()
        m_sd = m.state_dict()
        if set(p_sd.keys()) == set(m_sd.keys()) and all(p_sd[k].shape == m_sd[k].shape for k in m_sd):
            with torch.no_grad():
                for k in m_sd:
                    if m_sd[k].is_floating_point():
                        m_sd[k].mul_(0.40).add_(p_sd[k].to(device), alpha=0.60)
        else:
            distill_teacher = partner_slot["model"]

    return m, lr, wd, drop, distill_teacher


def eval_tabular(model: nn.Module, X: torch.Tensor, y: torch.Tensor, device):
    model.eval()
    with torch.no_grad():
        logits, _ = model(X.to(device))
        loss = F.cross_entropy(logits, y.to(device)).item()
        acc = (logits.argmax(dim=-1) == y.to(device)).float().mean().item()
    return acc, loss


def train_tabular_epochs(model: nn.Module, data, epochs: int, lr: float, wd: float, device, use_cuda: bool, teacher=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = make_scaler(use_cuda)
    X_tr, y_tr = data["X_tr"].to(device), data["y_tr"].to(device)
    bs = min(CFG["batch_size"], max(8, len(X_tr)))
    n = len(X_tr)
    if teacher is not None:
        teacher.eval()

    best_va_loss = float("inf")
    best_state = None

    for ep_idx in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = X_tr[idx], y_tr[idx]
            opt.zero_grad(set_to_none=True)
            with amp_ctx(use_cuda):
                logits, aux = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05) + 0.02 * aux
                if teacher is not None:
                    with torch.no_grad():
                        t_logits, _ = teacher(xb)
                    T = 2.0
                    kd = F.kl_div(
                        F.log_softmax(logits / T, dim=-1),
                        F.softmax(t_logits / T, dim=-1),
                        reduction="batchmean",
                    ) * (T * T)
                    loss = 0.7 * loss + 0.3 * kd
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
        sched.step()
        if (ep_idx + 1) % 3 == 0 or ep_idx + 1 == epochs:
            _, va_l = eval_tabular(model, data["X_va"], data["y_va"], device)
            if math.isfinite(va_l) and va_l < best_va_loss:
                best_va_loss = va_l
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})


def run_tabular_swarm_sort(device, use_cuda: bool, t0: float):
    data = load_tabular_data(CFG["seed"])
    arch = CFG["arch"]
    S = CFG["swarm_size"]
    P = CFG["passes"]
    ep = CFG["epochs_per_step"]
    print(f"[swarm-gpu] loaded {data['source']} ({len(data['X_tr'])}/{len(data['X_va'])}/{len(data['X_te'])} split, dim={data['in_dim']}, classes={data['num_classes']})")

    # Fixed Baseline trained with matched total epoch budget
    baseline = build_tabular_model(arch, data, CFG["hidden_dim"], CFG["depth"], CFG["num_experts"], CFG["top_k"], CFG["dropout"], device)
    train_tabular_epochs(baseline, data, epochs=ep * (P + 1), lr=CFG["lr"], wd=CFG["weight_decay"], device=device, use_cuda=use_cuda)
    base_va_acc, base_va_loss = eval_tabular(baseline, data["X_va"], data["y_va"], device)
    base_te_acc, base_te_loss = eval_tabular(baseline, data["X_te"], data["y_te"], device)

    # Initialize Swarm Sort population with slight architectural diversity
    slots = []
    for i in range(S):
        h_i = max(64, CFG["hidden_dim"] + (i % 3 - 1) * 16)
        lr_i = CFG["lr"] * (0.85 if i % 2 == 0 else 1.15)
        m = build_tabular_model(arch, data, h_i, CFG["depth"], CFG["num_experts"], CFG["top_k"], CFG["dropout"], device)
        train_tabular_epochs(m, data, epochs=ep, lr=lr_i, wd=CFG["weight_decay"], device=device, use_cuda=use_cuda)
        va_acc, va_loss = eval_tabular(m, data["X_va"], data["y_va"], device)
        tr_acc, tr_loss = eval_tabular(m, data["X_tr"], data["y_tr"], device)
        score = 2.0 * va_acc - va_loss - 0.15 * max(0.0, va_loss - tr_loss)
        slots.append({"id": i, "model": m, "lr": lr_i, "wd": CFG["weight_decay"], "dropout": CFG["dropout"],
                      "va_acc": va_acc, "va_loss": va_loss, "tr_loss": tr_loss, "score": score})

    actions = ["grow_depth", "grow_width", "tune_lr", "dropout_reg", "pair_graft"]
    if arch == "moe":
        actions.append("expert_expand")
    ucb_n = {a: 1 for a in actions}
    ucb_r = {a: 0.25 for a in actions}
    if CFG["focus_mutation"] in ucb_r:
        ucb_r[CFG["focus_mutation"]] += 0.35

    swaps = 0
    accepted = 0
    lineage = []

    for p in range(P):
        offset = p % 2
        total_n = sum(ucb_n.values())
        for left in range(offset, S - 1, 2):
            right = left + 1
            better, weaker = (left, right) if slots[left]["score"] >= slots[right]["score"] else (right, left)
            gen_gap = max(0.0, slots[weaker]["va_loss"] - slots[weaker]["tr_loss"])

            # Researcher UCB1 + Diagnostic action selection
            def action_priority(a):
                val = (ucb_r[a] / ucb_n[a]) + 0.55 * math.sqrt(math.log(total_n + 1.0) / ucb_n[a])
                if a == "dropout_reg" and gen_gap > 0.10:
                    val += 0.35
                if a == "grow_depth" and gen_gap < 0.05:
                    val += 0.15
                return val

            chosen = max(actions, key=action_priority)
            cand_m, c_lr, c_wd, c_drop, teacher = mutate_tabular_slot(slots[weaker], slots[better], chosen, data, device)
            train_tabular_epochs(cand_m, data, epochs=ep, lr=c_lr, wd=c_wd, device=device, use_cuda=use_cuda, teacher=teacher)
            c_va_acc, c_va_loss = eval_tabular(cand_m, data["X_va"], data["y_va"], device)
            c_tr_acc, c_tr_loss = eval_tabular(cand_m, data["X_tr"], data["y_tr"], device)
            c_score = 2.0 * c_va_acc - c_va_loss - 0.15 * max(0.0, c_va_loss - c_tr_loss)

            gain = c_score - slots[weaker]["score"]
            ok = math.isfinite(c_score) and gain > 1e-4
            ucb_n[chosen] += 1
            if ok:
                accepted += 1
                ucb_r[chosen] += min(1.0, max(0.1, gain * 5.0))
                slots[weaker] = {
                    "id": slots[weaker]["id"], "model": cand_m, "lr": c_lr, "wd": c_wd, "dropout": c_drop,
                    "va_acc": c_va_acc, "va_loss": c_va_loss, "tr_loss": c_tr_loss, "score": c_score,
                }

            did_swap = False
            if slots[right]["score"] > slots[left]["score"]:
                slots[left], slots[right] = slots[right], slots[left]
                swaps += 1
                did_swap = True

            lineage.append({
                "pass": p + 1, "pair": [left, right], "action": chosen,
                "accepted": ok, "delta": round(gain, 5), "swapped": did_swap,
                "top_val_acc": round(slots[0]["va_acc"], 4),
            })

    slots.sort(key=lambda s: s["score"], reverse=True)
    champ = slots[0]
    sw_te_acc, sw_te_loss = eval_tabular(champ["model"], data["X_te"], data["y_te"], device)

    # Sample prediction on first test example
    champ["model"].eval()
    with torch.no_grad():
        sample_logits, _ = champ["model"](data["X_te"][:1].to(device))
        sample_probs = F.softmax(sample_logits, dim=-1)[0].cpu().tolist()
        pred_cls = data["class_names"][int(np.argmax(sample_probs))]
        true_cls = data["class_names"][int(data["y_te"][0].item())]
    sample_output = f"pred={pred_cls} (conf={max(sample_probs):.3f}), true={true_cls}"

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    ckpt = {
        "arch": arch,
        "model_cfg": champ["model"].cfg,
        "state_dict": {k: v.cpu() for k, v in champ["model"].state_dict().items()},
        "scaler_mean": data["mean"],
        "scaler_std": data["std"],
        "class_names": data["class_names"],
        "feature_names": data["feature_names"],
        "swarm_cfg": CFG,
    }
    torch.save(ckpt, out_dir / "best_model.pt")

    metrics = {
        "arch": arch,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "gpu_count": torch.cuda.device_count() if use_cuda else 0,
        "dataset_source": data["source"],
        "metric_name": "accuracy",
        "higher_is_better": True,
        "train_samples": int(len(data["X_tr"])),
        "val_samples": int(len(data["X_va"])),
        "test_samples": int(len(data["X_te"])),
        "param_count": count_params(champ["model"]),
        "baseline_val_metric": round(base_va_acc, 6),
        "swarm_val_metric": round(champ["va_acc"], 6),
        "baseline_test_metric": round(base_te_acc, 6),
        "swarm_test_metric": round(sw_te_acc, 6),
        "baseline_test_loss": round(base_te_loss, 6),
        "swarm_test_loss": round(sw_te_loss, 6),
        "gain_vs_baseline": round(sw_te_acc - base_te_acc, 6),
        "swaps": swaps,
        "accepted_mutations": accepted,
        "elapsed_secs": round(time.time() - t0, 2),
        "sample_output": sample_output,
    }
    if arch == "moe":
        q_res = benchmark_selective_quant_moe(champ["model"], data, device)
        metrics.update(q_res)
    return out_dir, metrics, lineage


@torch.no_grad()
def _quantize_ternary158(t: torch.Tensor) -> torch.Tensor:
    gamma = t.abs().mean(dim=-1, keepdim=True)
    safe_g = gamma.clamp_min(1e-12)
    q = torch.clamp(torch.round(t / safe_g), -1.0, 1.0) * gamma
    return torch.where(gamma > 1e-12, q, torch.zeros_like(t))


@torch.no_grad()
def _quantize_int2_block32(t: torch.Tensor) -> torch.Tensor:
    flat = t.reshape(-1)
    n = flat.numel()
    pad = (32 - (n % 32)) % 32
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blks = flat.view(-1, 32)
    max_abs = blks.abs().amax(dim=-1, keepdim=True)
    rms = blks.pow(2).mean(dim=-1, keepdim=True).sqrt()
    scale = torch.maximum(rms, max_abs * 0.5).clamp_min(1e-12)
    codes = torch.zeros_like(blks)
    for _ in range(3):
        norm = blks / scale
        codes = torch.where(
            norm <= -1.0,
            torch.full_like(blks, -1.5),
            torch.where(
                norm < 0.0,
                torch.full_like(blks, -0.5),
                torch.where(norm < 1.0, torch.full_like(blks, 0.5), torch.full_like(blks, 1.5)),
            ),
        )
        num = (blks * codes).sum(dim=-1, keepdim=True)
        den = (codes * codes).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = (num / den).abs().clamp_min(1e-12)
    out = torch.where(max_abs > 1e-12, codes * scale, torch.zeros_like(blks))
    return out.reshape(-1)[:n].view_as(t)


@torch.no_grad()
def _quantize_int8_block32(t: torch.Tensor) -> torch.Tensor:
    flat = t.reshape(-1)
    n = flat.numel()
    pad = (32 - (n % 32)) % 32
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blks = flat.view(-1, 32)
    max_abs = blks.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp_min(1e-12)
    q = torch.clamp(torch.round(blks / scale), -127.0, 127.0) * scale
    out = torch.where(max_abs > 1e-12, q, torch.zeros_like(blks))
    return out.reshape(-1)[:n].view_as(t)


@torch.no_grad()
def benchmark_selective_quant_moe(model: nn.Module, data, device):
    """Selective Routed-Expert Quantization Parity Bench (Kimi-K3.1-Pro kda-all style):
    Quantizes ONLY routed expert Linear weights (.experts.*.weight), keeping router,
    shared_expert, stem, norms, head, and all biases at 100% FP32/BF16."""
    model.eval()
    X_te = data["X_te"].to(device)
    y_te = data["y_te"].to(device)
    orig_logits, _ = model(X_te)

    modes = [
        ("int2", 2.5, _quantize_int2_block32),
        ("ternary158", 1.585, _quantize_ternary158),
        ("int8_block32", 8.5, _quantize_int8_block32),
    ]
    bench = {}
    for mode_name, bpw, qfn in modes:
        qm = copy.deepcopy(model).to(device)
        qm.eval()
        compressed = 0
        protected = 0
        for name, param in qm.named_parameters():
            if (".experts." in name) and name.endswith(".weight") and (param.ndim >= 2):
                param.data.copy_(qfn(param.data))
                compressed += param.numel()
            else:
                protected += param.numel()
        total = max(1, compressed + protected)
        eff_bpw = (compressed * bpw + protected * 16.0) / total
        compression_x = 16.0 / max(eff_bpw, 1e-6)
        q_logits, _ = qm(X_te)
        q_acc = (q_logits.argmax(dim=-1) == y_te).float().mean().item()
        logit_cos = F.cosine_similarity(orig_logits.float(), q_logits.float(), dim=-1).mean().item()
        bench[mode_name] = {
            "eff_bpw": round(eff_bpw, 4),
            "compression_x": round(compression_x, 4),
            "quant_test_metric": round(q_acc, 6),
            "quant_logit_cosine": round(logit_cos, 6),
            "compressed_params": int(compressed),
            "protected_params": int(protected),
        }

    primary = "int2" if bench["int2"]["quant_logit_cosine"] >= 0.90 else "int8_block32"
    p = bench[primary]
    print(
        f"[swarm-gpu-quant] Selective Routed-Expert Bench: primary={primary} "
        f"eff_bpw={p['eff_bpw']:.2f} ({p['compression_x']:.2f}x) "
        f"test_acc={p['quant_test_metric']:.4f} logit_cos={p['quant_logit_cosine']:.4f}"
    )
    return {
        "quant_mode": primary,
        "eff_bpw": p["eff_bpw"],
        "compression_x": p["compression_x"],
        "quant_test_metric": p["quant_test_metric"],
        "quant_logit_cosine": p["quant_logit_cosine"],
        "quant_bench": bench,
    }


# ============================================================================
# 4. Modern Causal Transformer LM Swarm Sort on GPU
# ============================================================================

def sample_lm_batch(tensor_1d: torch.Tensor, batch_size: int, ctx_len: int, device):
    max_start = max(1, len(tensor_1d) - ctx_len - 1)
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([tensor_1d[i:i + ctx_len] for i in ix]).to(device)
    y = torch.stack([tensor_1d[i + 1:i + 1 + ctx_len] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def eval_lm(model: nn.Module, split_tensor: torch.Tensor, ctx_len: int, device, batches: int = 12):
    model.eval()
    losses = []
    for _ in range(batches):
        xb, yb = sample_lm_batch(split_tensor, min(32, CFG["batch_size"]), ctx_len, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
        losses.append(loss.item())
    mean_loss = float(np.mean(losses))
    ppl = float(math.exp(min(mean_loss, 12.0)))
    return ppl, mean_loss


def train_lm_steps(model: nn.Module, train_tensor: torch.Tensor, steps: int, lr: float, wd: float, ctx_len: int, device, use_cuda: bool):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    scaler = make_scaler(use_cuda)
    model.train()
    for _ in range(steps):
        xb, yb = sample_lm_batch(train_tensor, CFG["batch_size"], ctx_len, device)
        opt.zero_grad(set_to_none=True)
        with amp_ctx(use_cuda):
            logits, layer_states = model(xb, return_layer_states=True)
            main_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            # DSpine layer-wise output-embedding auxiliary supervision: 0.08 * sum_l CE(lm_head(norm_f(h_l)), targets)
            aux_loss = logits.new_tensor(0.0)
            if len(layer_states) > 1:
                for h_l in layer_states[:-1]:
                    aux_logits = model.lm_head(model.norm_f(h_l))
                    aux_loss = aux_loss + F.cross_entropy(aux_logits.view(-1, aux_logits.size(-1)), yb.view(-1))
            loss = main_loss + 0.08 * aux_loss
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()


@torch.no_grad()
def compute_linear_cka(X, Y) -> float:
    """Exact Linear CKA (arXiv:2405.07987): ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)."""
    xa = X.detach().cpu().double().numpy() if torch.is_tensor(X) else np.asarray(X, dtype=np.float64)
    ya = Y.detach().cpu().double().numpy() if torch.is_tensor(Y) else np.asarray(Y, dtype=np.float64)
    n = min(len(xa), len(ya))
    if n < 2 or xa.ndim != 2 or ya.ndim != 2 or xa.shape[1] == 0 or ya.shape[1] == 0:
        return 0.0
    xa = xa[:n] - xa[:n].mean(axis=0, keepdims=True)
    ya = ya[:n] - ya[:n].mean(axis=0, keepdims=True)
    xtx = xa.T @ xa
    yty = ya.T @ ya
    norm_xx = float(np.linalg.norm(xtx, ord="fro"))
    norm_yy = float(np.linalg.norm(yty, ord="fro"))
    if (not math.isfinite(norm_xx)) or (not math.isfinite(norm_yy)) or norm_xx < 1e-12 or norm_yy < 1e-12:
        return 0.0
    ytx = ya.T @ xa
    hsic = float(np.sum(ytx * ytx))
    denom = norm_xx * norm_yy
    if (not math.isfinite(hsic)) or (not math.isfinite(denom)) or denom <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, hsic / denom)))


@torch.no_grad()
def compute_mutual_knn(X, Y, k: int = 8) -> float:
    """Section 2.1 Mutual k-NN alignment on L2-normalized rows (cosine top-k excluding self)."""
    xa = X.detach().cpu().double().numpy() if torch.is_tensor(X) else np.asarray(X, dtype=np.float64)
    ya = Y.detach().cpu().double().numpy() if torch.is_tensor(Y) else np.asarray(Y, dtype=np.float64)
    n = min(len(xa), len(ya))
    if n < 2 or k <= 0:
        return 0.0
    k_eff = min(k, n - 1)
    xa, ya = xa[:n], ya[:n]
    na = np.linalg.norm(xa, axis=1, keepdims=True)
    nb = np.linalg.norm(ya, axis=1, keepdims=True)
    valid = (na.squeeze(-1) > 1e-12) & (nb.squeeze(-1) > 1e-12)
    xa = np.where(na > 1e-12, xa / np.maximum(na, 1e-12), 0.0)
    ya = np.where(nb > 1e-12, ya / np.maximum(nb, 1e-12), 0.0)
    sim_a = xa @ xa.T
    sim_b = ya @ ya.T
    np.fill_diagonal(sim_a, -np.inf)
    np.fill_diagonal(sim_b, -np.inf)
    nn_a = np.argpartition(-sim_a, kth=k_eff - 1, axis=1)[:, :k_eff]
    nn_b = np.argpartition(-sim_b, kth=k_eff - 1, axis=1)[:, :k_eff]
    overlaps = 0.0
    for i in range(n):
        if valid[i]:
            overlaps += len(set(nn_a[i].tolist()).intersection(nn_b[i].tolist())) / float(k_eff)
    return float(max(0.0, min(1.0, overlaps / float(n))))


@torch.no_grad()
def benchmark_platonic_alignment_and_entropy(platonic_model, baseline_model, corpus, ctx: int, device):
    """Measures exact Platonic Linear CKA & Mutual k-NN between compact PlatonicLoopedReasoningLM
    and full-depth unrolled Baseline LM on held-out test batches, plus predictive Shannon entropy
    and uncertainty-gated external fetch rate (H_norm > 0.45)."""
    platonic_model.eval()
    baseline_model.eval()
    test_t = corpus["test"]
    V = max(2, int(corpus["vocab_size"]))
    log_v = math.log(float(V))

    eff_ctx = min(ctx, max(1, len(test_t) - 1))
    max_start = max(0, len(test_t) - eff_ctx)
    n_win = min(8, max(1, len(test_t) // max(1, eff_ctx)))
    starts = [min(max_start, int((i * max_start) // max(1, n_win))) for i in range(n_win)]
    xb = torch.stack([test_t[s:s + eff_ctx] for s in starts]).to(device)

    p_logits, p_hidden = platonic_model(xb, return_hidden=True)
    _, b_hidden = baseline_model(xb, return_hidden=True)

    hp = p_hidden.reshape(-1, p_hidden.size(-1))
    hb = b_hidden.reshape(-1, b_hidden.size(-1))
    if hp.size(0) > 512:
        step = max(1, hp.size(0) // 512)
        hp = hp[::step][:512]
        hb = hb[::step][:512]

    cka = compute_linear_cka(hp, hb)
    mknn = compute_mutual_knn(hp, hb, k=8)

    probs = F.softmax(p_logits.float(), dim=-1)
    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1) / log_v
    mean_ent = float(ent.mean().item())
    fetch_rate = float((ent > 0.45).float().mean().item())
    param_comp = float(count_params(baseline_model)) / float(max(1, count_params(platonic_model)))
    loop_d = int(getattr(platonic_model, "num_loops", platonic_model.cfg.get("depth", 3)))

    print(
        f"[swarm-gpu-platonic] loops={loop_d} | CKA={cka:.4f} | mKNN@8={mknn:.4f} "
        f"| param_save={param_comp:.2f}x | mean_H={mean_ent:.4f} | fetch_rate={fetch_rate*100:.1f}%"
    )
    return {
        "platonic_cka": round(cka, 6),
        "platonic_mutual_knn": round(mknn, 6),
        "loop_depth": loop_d,
        "param_compression_vs_baseline": round(param_comp, 4),
        "mean_entropy": round(mean_ent, 6),
        "uncertainty_fetch_rate": round(fetch_rate, 6),
    }


@torch.no_grad()
def benchmark_dspine_speculative(model: nn.Module, corpus, ctx: int, device, draft_k: int = 4):
    """Post-training DSpine k=4 Parallel Speculative Verification Benchmark."""
    model.eval()
    prompt_len = min(16, max(4, ctx // 4))
    max_new = min(48, max(16, ctx - prompt_len))
    prompt_ids = corpus["test"][:prompt_len].unsqueeze(0).to(device)
    total_depth = model.num_loops if hasattr(model, "num_loops") else len(model.blocks)
    draft_layers = max(1, total_depth // 2)

    def run_standard(p_ids, n_tok):
        idx = p_ids.clone()
        for _ in range(n_tok):
            logits = model(idx[:, -ctx:])
            nxt = logits[:, -1:, :].argmax(dim=-1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def run_speculative(p_ids, n_tok):
        idx = p_ids.clone()
        generated = 0
        draft_steps = 0
        while generated < n_tok:
            draft_steps += 1
            remaining = n_tok - generated
            cur_len = idx.size(1)
            if cur_len < ctx:
                eff_k = min(draft_k, remaining, ctx - cur_len)
                draft_idx = idx
                drafted = []
                for _ in range(eff_k):
                    d_logits = model(draft_idx, early_exit_layers=draft_layers)
                    d_tok = d_logits[:, -1:, :].argmax(dim=-1)
                    drafted.append(d_tok)
                    draft_idx = torch.cat([draft_idx, d_tok], dim=1)

                # Single parallel target verification pass over [prefix + k draft tokens]
                tgt_logits = model(draft_idx)
                base_pos = cur_len - 1
                all_ok = True
                for j, d_tok in enumerate(drafted):
                    t_tok = tgt_logits[:, base_pos + j:base_pos + j + 1, :].argmax(dim=-1)
                    idx = torch.cat([idx, t_tok], dim=1)
                    generated += 1
                    if not torch.equal(t_tok, d_tok) or generated >= n_tok:
                        all_ok = False
                        break
                if all_ok and generated < n_tok:
                    bonus = tgt_logits[:, base_pos + eff_k:base_pos + eff_k + 1, :].argmax(dim=-1)
                    idx = torch.cat([idx, bonus], dim=1)
                    generated += 1
            else:
                eff_k = min(draft_k, remaining)
                draft_idx = idx
                drafted = []
                for _ in range(eff_k):
                    d_logits = model(draft_idx[:, -ctx:], early_exit_layers=draft_layers)
                    d_tok = d_logits[:, -1:, :].argmax(dim=-1)
                    drafted.append(d_tok)
                    draft_idx = torch.cat([draft_idx, d_tok], dim=1)
                all_ok = True
                for d_tok in drafted:
                    t_logits = model(idx[:, -ctx:])
                    t_tok = t_logits[:, -1:, :].argmax(dim=-1)
                    idx = torch.cat([idx, t_tok], dim=1)
                    generated += 1
                    if not torch.equal(t_tok, d_tok) or generated >= n_tok:
                        all_ok = False
                        break
                if all_ok and generated < n_tok:
                    t_logits = model(idx[:, -ctx:])
                    bonus = t_logits[:, -1:, :].argmax(dim=-1)
                    idx = torch.cat([idx, bonus], dim=1)
                    generated += 1
        return idx, generated, draft_steps

    # Warmup
    _ = run_standard(prompt_ids, min(4, max_new))
    _ = run_speculative(prompt_ids, min(4, max_new))
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    std_ids = run_standard(prompt_ids, max_new)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_std = time.perf_counter() - t0

    t1 = time.perf_counter()
    spec_ids, gen_cnt, d_steps = run_speculative(prompt_ids, max_new)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_spec = time.perf_counter() - t1

    exact_parity = bool(torch.equal(std_ids, spec_ids))
    avg_acc_len = float(gen_cnt) / max(1, d_steps)
    speedup_x = t_std / max(t_spec, 1e-6)
    print(
        f"[swarm-gpu-dspine] k={draft_k} Speculative Bench: avg_accepted_len={avg_acc_len:.2f} "
        f"parity={exact_parity} speedup={speedup_x:.2f}x (std={t_std*1000:.1f}ms vs spec={t_spec*1000:.1f}ms)"
    )
    return {
        "dspine_avg_accepted_len": round(avg_acc_len, 4),
        "dspine_exact_parity": exact_parity,
        "dspine_speedup_x": round(speedup_x, 4),
    }


def run_lm_swarm_sort(device, use_cuda: bool, t0: float):
    corpus = load_text_corpus()
    V = corpus["vocab_size"]
    ctx = min(CFG["ctx_len"], max(32, len(corpus["val"]) // 4))
    S = CFG["swarm_size"]
    P = CFG["passes"]
    steps = CFG["epochs_per_step"]
    is_platonic = (CFG["arch"] == "platonic")
    print(f"[swarm-gpu-lm] arch={CFG['arch']} loaded {corpus['source']} (vocab={V}, train_toks={len(corpus['train'])}, ctx={ctx})")

    # Full-depth unrolled ModernCausalTransformerLM serves as the reference Baseline.
    baseline = ModernCausalTransformerLM(V, CFG["hidden_dim"], CFG["n_heads"], CFG["depth"], ctx, CFG["dropout"]).to(device)
    train_lm_steps(baseline, corpus["train"], steps * (P + 1), CFG["lr"], CFG["weight_decay"], ctx, device, use_cuda)
    base_va_ppl, base_va_loss = eval_lm(baseline, corpus["val"], ctx, device)
    base_te_ppl, base_te_loss = eval_lm(baseline, corpus["test"], ctx, device)

    def make_candidate_lm():
        if is_platonic:
            return PlatonicLoopedReasoningLM(V, CFG["hidden_dim"], CFG["n_heads"], max(3, CFG["depth"]), ctx, CFG["dropout"]).to(device)
        return ModernCausalTransformerLM(V, CFG["hidden_dim"], CFG["n_heads"], CFG["depth"], ctx, CFG["dropout"]).to(device)

    slots = []
    for i in range(S):
        lr_i = CFG["lr"] * (0.85 if i % 2 == 0 else 1.2)
        m = make_candidate_lm()
        train_lm_steps(m, corpus["train"], steps, lr_i, CFG["weight_decay"], ctx, device, use_cuda)
        va_ppl, va_loss = eval_lm(m, corpus["val"], ctx, device)
        slots.append({"id": i, "model": m, "lr": lr_i, "wd": CFG["weight_decay"], "dropout": CFG["dropout"],
                      "va_ppl": va_ppl, "va_loss": va_loss, "score": -va_loss})

    actions = ["grow_depth", "tune_lr", "dropout_reg", "pair_graft"]
    ucb_n = {a: 1 for a in actions}
    ucb_r = {a: 0.25 for a in actions}
    if CFG["focus_mutation"] in ucb_r:
        ucb_r[CFG["focus_mutation"]] += 0.35

    swaps = 0
    accepted = 0
    lineage = []

    for p in range(P):
        offset = p % 2
        total_n = sum(ucb_n.values())
        for left in range(offset, S - 1, 2):
            right = left + 1
            better, weaker = (left, right) if slots[left]["score"] >= slots[right]["score"] else (right, left)
            chosen = max(actions, key=lambda a: (ucb_r[a] / ucb_n[a]) + 0.5 * math.sqrt(math.log(total_n + 1.0) / ucb_n[a]))

            cand = copy.deepcopy(slots[weaker]["model"]).to(device)
            c_lr, c_wd, c_drop = slots[weaker]["lr"], slots[weaker]["wd"], slots[weaker]["dropout"]
            if chosen == "grow_depth":
                if is_platonic and cand.num_loops < 8:
                    cand.add_loop(device)
                elif (not is_platonic) and cand.cfg["depth"] < 8:
                    cand.add_block(c_drop, device)
            elif chosen == "tune_lr":
                c_lr = max(1e-4, min(3e-3, c_lr * random.choice([0.65, 1.3])))
            elif chosen == "dropout_reg":
                c_drop = min(0.30, c_drop + 0.05)
                c_wd = min(0.05, c_wd * 1.6)
                if is_platonic:
                    cand.shared_block.dropout = c_drop
                else:
                    for blk in cand.blocks:
                        blk.dropout = c_drop
                cand.cfg["dropout"] = c_drop
            elif chosen == "pair_graft":
                p_sd = slots[better]["model"].state_dict()
                m_sd = cand.state_dict()
                if set(p_sd.keys()) == set(m_sd.keys()) and all(p_sd[k].shape == m_sd[k].shape for k in m_sd):
                    with torch.no_grad():
                        for k in m_sd:
                            if m_sd[k].is_floating_point():
                                m_sd[k].mul_(0.40).add_(p_sd[k].to(device), alpha=0.60)

            train_lm_steps(cand, corpus["train"], steps, c_lr, c_wd, ctx, device, use_cuda)
            c_ppl, c_loss = eval_lm(cand, corpus["val"], ctx, device)
            c_score = -c_loss
            gain = c_score - slots[weaker]["score"]
            ok = math.isfinite(c_score) and gain > 1e-4
            ucb_n[chosen] += 1
            if ok:
                accepted += 1
                ucb_r[chosen] += min(1.0, max(0.1, gain * 4.0))
                slots[weaker] = {"id": slots[weaker]["id"], "model": cand, "lr": c_lr, "wd": c_wd, "dropout": c_drop,
                                 "va_ppl": c_ppl, "va_loss": c_loss, "score": c_score}

            did_swap = False
            if slots[right]["score"] > slots[left]["score"]:
                slots[left], slots[right] = slots[right], slots[left]
                swaps += 1
                did_swap = True

            lineage.append({
                "pass": p + 1, "pair": [left, right], "action": chosen,
                "accepted": ok, "delta_loss": round(-gain, 5), "swapped": did_swap,
                "top_val_ppl": round(slots[0]["va_ppl"], 4),
            })

    slots.sort(key=lambda s: s["score"], reverse=True)
    champ = slots[0]
    sw_te_ppl, sw_te_loss = eval_lm(champ["model"], corpus["test"], ctx, device)

    seed_prompt = corpus["test"][:16].unsqueeze(0).to(device)
    gen_ids = champ["model"].generate(seed_prompt, max_new_tokens=80, temperature=0.75, top_k=12)[0].cpu().tolist()
    sample_output = "".join(corpus["itos"].get(i, "") for i in gen_ids).replace("\n", " ")[:180]

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    ckpt = {
        "arch": CFG["arch"],
        "model_cfg": champ["model"].cfg,
        "state_dict": {k: v.cpu() for k, v in champ["model"].state_dict().items()},
        "stoi": corpus["stoi"],
        "itos": corpus["itos"],
        "swarm_cfg": CFG,
    }
    torch.save(ckpt, out_dir / "best_model.pt")

    dspine_bench = benchmark_dspine_speculative(champ["model"], corpus, ctx, device, draft_k=4)

    metrics = {
        "arch": CFG["arch"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "gpu_count": torch.cuda.device_count() if use_cuda else 0,
        "dataset_source": corpus["source"],
        "metric_name": "perplexity",
        "higher_is_better": False,
        "train_samples": int(len(corpus["train"])),
        "val_samples": int(len(corpus["val"])),
        "test_samples": int(len(corpus["test"])),
        "param_count": count_params(champ["model"]),
        "baseline_val_metric": round(base_va_ppl, 6),
        "swarm_val_metric": round(champ["va_ppl"], 6),
        "baseline_test_metric": round(base_te_ppl, 6),
        "swarm_test_metric": round(sw_te_ppl, 6),
        "baseline_test_loss": round(base_te_loss, 6),
        "swarm_test_loss": round(sw_te_loss, 6),
        "gain_vs_baseline": round(base_te_ppl - sw_te_ppl, 6),
        "swaps": swaps,
        "accepted_mutations": accepted,
        "elapsed_secs": round(time.time() - t0, 2),
        "sample_output": sample_output,
        "dspine_avg_accepted_len": dspine_bench["dspine_avg_accepted_len"],
        "dspine_exact_parity": dspine_bench["dspine_exact_parity"],
        "dspine_speedup_x": dspine_bench["dspine_speedup_x"],
    }
    if is_platonic:
        plat_bench = benchmark_platonic_alignment_and_entropy(champ["model"], baseline, corpus, ctx, device)
        metrics.update(plat_bench)
    return out_dir, metrics, lineage


def write_standalone_infer(out_dir: Path):
    infer_code = '''#!/usr/bin/env python3
"""Standalone inference CLI for Swarm Sort Kaggle GPU checkpoints (best_model.pt)."""
import argparse, json, torch
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="best_model.pt")
    p.add_argument("--info", action="store_true")
    args = p.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    summary = {
        "arch": ckpt.get("arch"),
        "model_cfg": ckpt.get("model_cfg"),
        "class_names": ckpt.get("class_names"),
        "feature_names": ckpt.get("feature_names"),
        "num_tensors": len(ckpt.get("state_dict", {})),
    }
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
'''
    (out_dir / "infer.py").write_text(infer_code, encoding="utf-8")


def main():
    t0 = time.time()
    set_seed(int(CFG["seed"]))
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"[swarm-gpu] CUDA active: {torch.cuda.get_device_name(0)} (count={torch.cuda.device_count()})")
    else:
        print("[swarm-gpu] running on CPU")

    if CFG["arch"] in ("transformer", "platonic"):
        out_dir, metrics, lineage = run_lm_swarm_sort(device, use_cuda, t0)
    else:
        out_dir, metrics, lineage = run_tabular_swarm_sort(device, use_cuda, t0)

    write_standalone_infer(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "lineage.json").write_text(json.dumps({"config": CFG, "lineage": lineage}, indent=2), encoding="utf-8")
    print("[swarm-gpu] COMPLETE metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
"###;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_and_title_match_kaggle_rules() {
        let (slug, title) = make_slug_and_title("Swarm Sort: Heart Failure MoE!", 1, 1);
        assert_eq!(slug, "swarm-sort-heart-failure-moe");
        assert_eq!(title, "Swarm Sort Heart Failure Moe");

        let (slug2, title2) = make_slug_and_title("very-long-name-with-many-extra-tokens-here-to-truncate", 2, 3);
        assert!(slug2.ends_with("-r2"));
        assert!(slug2.len() <= 45);
        assert!(title2.ends_with("R2"));
    }

    #[test]
    fn status_parser_handles_kaggle_v2_strings() {
        assert_eq!(
            parse_kaggle_status(r#"sanathspatil/demo has status "KernelWorkerStatus.COMPLETE""#),
            KaggleKernelStatus::Complete
        );
        assert_eq!(
            parse_kaggle_status(r#"sanathspatil/demo has status "KernelWorkerStatus.RUNNING""#),
            KaggleKernelStatus::Running
        );
        assert_eq!(
            parse_kaggle_status(r#"sanathspatil/demo has status "KernelWorkerStatus.QUEUED""#),
            KaggleKernelStatus::Queued
        );
        assert_eq!(
            parse_kaggle_status(r#"sanathspatil/demo has status "KernelWorkerStatus.ERROR""#),
            KaggleKernelStatus::Error
        );
    }

    #[test]
    fn generated_scripts_pass_safety_and_py_compile_for_all_4_archs() {
        let pool = ProviderPool::from_env(false, Some(0), 5);
        for arch in [
            KaggleModelArch::Mlp,
            KaggleModelArch::Moe,
            KaggleModelArch::Conv1d,
            KaggleModelArch::TransformerLm,
            KaggleModelArch::PlatonicCore,
        ] {
            let cfg = KaggleBuildConfig {
                request: format!("test {} gpu model", arch.name()),
                arch,
                accelerator: KaggleAccelerator::NvidiaTeslaT4,
                is_private: true,
                enable_internet: true,
                kaggle_dataset: Some("andrewmvd/heart-failure-clinical-data".to_string()),
                hf_dataset: None,
                local_data_path: None,
                slug: Some(format!("swarm-test-{}", arch.name())),
                swarm_size: 4,
                passes: 2,
                epochs_per_step: Some(4),
                rounds: 1,
                timeout_secs: 300,
                poll_interval_secs: 10,
                dry_run: true,
                out_dir: env::temp_dir().join(format!("swarm_sort_ktest_{}", arch.name())),
                seed: 42,
                research_brief: None,
                verbose: false,
            };
            let spec = plan_kaggle_round_spec(&cfg, 1, None, None, &pool);
            let script = render_kaggle_train_script(&cfg, &spec).expect("render script");
            validate_kaggle_script_safety(&script).expect("safety gate");

            let py_path = env::temp_dir().join(format!("swarm_sort_check_{}.py", arch.name()));
            fs::write(&py_path, &script).unwrap();
            let out = Command::new("python3")
                .args(["-m", "py_compile"])
                .arg(&py_path)
                .output()
                .expect("run py_compile");
            let _ = fs::remove_file(&py_path);
            assert!(
                out.status.success(),
                "py_compile failed for {}: {}",
                arch.name(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn tier0_verifier_accepts_valid_artifacts_and_rejects_nan_or_missing_ckpt() {
        let dir = env::temp_dir().join("swarm_sort_tier0_kaggle_ok");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("best_model.pt"), vec![1u8; 2048]).unwrap();
        fs::write(
            dir.join("metrics.json"),
            r#"{
                "arch": "moe",
                "device": "cuda",
                "gpu_name": "Tesla T4",
                "gpu_count": 2,
                "dataset_source": "kaggle:andrewmvd/heart-failure-clinical-data",
                "metric_name": "accuracy",
                "higher_is_better": true,
                "train_samples": 209,
                "val_samples": 45,
                "test_samples": 45,
                "param_count": 148200,
                "baseline_val_metric": 0.80,
                "swarm_val_metric": 0.89,
                "baseline_test_metric": 0.8222,
                "swarm_test_metric": 0.8889,
                "baseline_test_loss": 0.441,
                "swarm_test_loss": 0.312,
                "gain_vs_baseline": 0.0667,
                "swaps": 5,
                "accepted_mutations": 4,
                "elapsed_secs": 31.4,
                "sample_output": "pred=0 (conf=0.91)"
            }"#,
        )
        .unwrap();

        let verdict = verify_kaggle_artifacts(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert!(verdict.passed);
        assert!(verdict.beat_baseline);
        assert_eq!(verdict.checkpoint_bytes, 2048);
        let m = verdict.metrics.as_ref().unwrap();
        assert_eq!(m.gpu_name, "Tesla T4");
        // Backward compatibility with v0.5 metrics.json (optional v0.6 fields default to None).
        assert!(m.eff_bpw.is_none());
        assert!(m.dspine_avg_accepted_len.is_none());
    }

    #[test]
    fn v06_kaggle_metrics_parser_extracts_quant_and_dspine_telemetry() {
        let moe_json = r#"{
            "arch": "moe",
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "gpu_count": 2,
            "dataset_source": "kaggle:heart",
            "metric_name": "accuracy",
            "higher_is_better": true,
            "train_samples": 200,
            "val_samples": 50,
            "test_samples": 50,
            "param_count": 180000,
            "baseline_val_metric": 0.80,
            "swarm_val_metric": 0.88,
            "baseline_test_metric": 0.82,
            "swarm_test_metric": 0.88,
            "baseline_test_loss": 0.44,
            "swarm_test_loss": 0.31,
            "quant_mode": "int2",
            "eff_bpw": 5.42,
            "compression_x": 2.952,
            "quant_test_metric": 0.88,
            "quant_logit_cosine": 0.986
        }"#;
        let m_moe = parse_kaggle_metrics_json(moe_json).expect("parse v0.6 moe metrics");
        assert_eq!(m_moe.quant_mode.as_deref(), Some("int2"));
        assert!((m_moe.eff_bpw.unwrap() - 5.42).abs() < 1e-6);
        assert!((m_moe.compression_x.unwrap() - 2.952).abs() < 1e-6);
        assert!((m_moe.quant_test_metric.unwrap() - 0.88).abs() < 1e-6);
        assert!((m_moe.quant_logit_cosine.unwrap() - 0.986).abs() < 1e-6);

        let lm_json = r#"{
            "arch": "transformer",
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "gpu_count": 2,
            "dataset_source": "hf:roneneldan/TinyStories",
            "metric_name": "perplexity",
            "higher_is_better": false,
            "train_samples": 10000,
            "val_samples": 2000,
            "test_samples": 2000,
            "param_count": 2400000,
            "baseline_val_metric": 6.5,
            "swarm_val_metric": 5.2,
            "baseline_test_metric": 6.6,
            "swarm_test_metric": 5.1,
            "baseline_test_loss": 1.88,
            "swarm_test_loss": 1.63,
            "dspine_avg_accepted_len": 2.85,
            "dspine_exact_parity": true,
            "dspine_speedup_x": 1.62
        }"#;
        let m_lm = parse_kaggle_metrics_json(lm_json).expect("parse v0.6 lm metrics");
        assert!((m_lm.dspine_avg_accepted_len.unwrap() - 2.85).abs() < 1e-6);
        assert_eq!(m_lm.dspine_exact_parity, Some(true));
        assert!((m_lm.dspine_speedup_x.unwrap() - 1.62).abs() < 1e-6);

        // Verify v0.6 template upgrades are present in rendered script.
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("self.shared_expert"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("benchmark_selective_quant_moe"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("self.dspine_proj"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("self.dspine_gate"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("benchmark_dspine_speculative"));
    }

    #[test]
    fn v07_kaggle_metrics_parser_extracts_platonic_telemetry_and_cpu_clamp() {
        assert_eq!(KaggleModelArch::from_str("platonic").unwrap(), KaggleModelArch::PlatonicCore);
        assert_eq!(KaggleModelArch::from_str("looped").unwrap(), KaggleModelArch::PlatonicCore);
        assert_eq!(KaggleModelArch::from_str("reasoning").unwrap(), KaggleModelArch::PlatonicCore);
        assert_eq!(KaggleModelArch::from_str("platonic-core").unwrap(), KaggleModelArch::PlatonicCore);
        assert_eq!(KaggleModelArch::PlatonicCore.name(), "platonic");
        assert!(KaggleModelArch::PlatonicCore.is_lm());

        let plat_json = r#"{
            "arch": "platonic",
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "gpu_count": 2,
            "dataset_source": "hf:roneneldan/TinyStories",
            "metric_name": "perplexity",
            "higher_is_better": false,
            "train_samples": 12000,
            "val_samples": 2000,
            "test_samples": 2000,
            "param_count": 880000,
            "baseline_val_metric": 6.2,
            "swarm_val_metric": 5.4,
            "baseline_test_metric": 6.4,
            "swarm_test_metric": 5.3,
            "baseline_test_loss": 1.856,
            "swarm_test_loss": 1.667,
            "dspine_avg_accepted_len": 2.9,
            "dspine_exact_parity": true,
            "dspine_speedup_x": 1.55,
            "platonic_cka": 0.9142,
            "platonic_mutual_knn": 0.7850,
            "loop_depth": 4,
            "param_compression_vs_baseline": 3.85,
            "mean_entropy": 0.3412,
            "uncertainty_fetch_rate": 0.2150
        }"#;
        let m = parse_kaggle_metrics_json(plat_json).expect("parse v0.7 platonic metrics");
        assert_eq!(m.arch, "platonic");
        assert!((m.platonic_cka.unwrap() - 0.9142).abs() < 1e-6);
        assert!((m.platonic_mutual_knn.unwrap() - 0.7850).abs() < 1e-6);
        assert_eq!(m.loop_depth, Some(4));
        assert!((m.param_compression_vs_baseline.unwrap() - 3.85).abs() < 1e-6);
        assert!((m.mean_entropy.unwrap() - 0.3412).abs() < 1e-6);
        assert!((m.uncertainty_fetch_rate.unwrap() - 0.2150).abs() < 1e-6);

        // Tier-0 CPU clamp must bound PlatonicCore just like TransformerLm.
        let pool = ProviderPool::from_env(false, Some(0), 5);
        let cpu_cfg = KaggleBuildConfig {
            request: "platonic looped reasoning core on cpu".to_string(),
            arch: KaggleModelArch::PlatonicCore,
            accelerator: KaggleAccelerator::Cpu,
            is_private: true,
            enable_internet: false,
            kaggle_dataset: None,
            hf_dataset: None,
            local_data_path: None,
            slug: None,
            swarm_size: 2,
            passes: 1,
            epochs_per_step: Some(2),
            rounds: 1,
            timeout_secs: 120,
            poll_interval_secs: 10,
            dry_run: true,
            out_dir: env::temp_dir().join("swarm_sort_plat_cpu_clamp"),
            seed: 42,
            research_brief: None,
            verbose: false,
        };
        let spec = plan_kaggle_round_spec(&cpu_cfg, 1, None, None, &pool);
        assert!(spec.hidden_dim <= 128);
        assert!(spec.depth <= 3);
        assert!(spec.batch_size <= 16);
        assert!(spec.ctx_len <= 64);

        // Verify v0.7 template upgrades are present.
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("class PlatonicLoopedReasoningLM"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("def compute_linear_cka"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("def compute_mutual_knn"));
        assert!(KAGGLE_TRAIN_TEMPLATE.contains("benchmark_platonic_alignment_and_entropy"));
    }

    #[test]
    fn safety_gate_rejects_secrets_and_shell_calls() {
        let bad_secret = format!("{} # KGAT_1234567890", "x".repeat(500));
        assert!(validate_kaggle_script_safety(&bad_secret).is_err());
        let bad_sub = format!("{} import subprocess", "x".repeat(500));
        assert!(validate_kaggle_script_safety(&bad_sub).is_err());
    }
}
