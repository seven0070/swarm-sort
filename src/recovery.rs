//! SHA-256 Checksummed Checkpoints, Autonomous Failure Recovery & Resource Optimizer (`v2.0.0`).
//!
//! Uses pure-Rust FIPS 180-4 [`sha256`] and [`bytes_to_hex`] from `crate::btc_pow` to
//! provide atomic file writes, rolling verified state checkpoints, quarantine-preserving
//! autonomous corruption recovery, and adaptive Pareto time/memory resource budgeting.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::btc_pow::{bytes_to_hex, sha256};
use crate::model::{extract_json_bracket_section, split_top_level_objects};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, json_escape};

const MAX_MANIFEST_FILES: usize = 512;
static INCIDENT_COUNTER: AtomicU64 = AtomicU64::new(1);
static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Cryptographic SHA-256 checksum record for a single tracked state file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileChecksum {
    pub relative_path: String,
    pub byte_len: u64,
    pub sha256_hex: String,
}

/// Verified immutable manifest written last for each generation checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointManifest {
    pub generation: usize,
    pub created_seq: u64,
    pub files: Vec<FileChecksum>,
}

impl CheckpointManifest {
    pub fn to_json(&self) -> String {
        let items: Vec<String> = self
            .files
            .iter()
            .map(|f| {
                format!(
                    "{{\"relative_path\":\"{}\",\"byte_len\":{},\"sha256_hex\":\"{}\"}}",
                    json_escape(&f.relative_path),
                    f.byte_len,
                    json_escape(&f.sha256_hex),
                )
            })
            .collect();
        format!(
            "{{\n  \"generation\": {},\n  \"created_seq\": {},\n  \"files\": [\n    {}\n  ]\n}}",
            self.generation,
            self.created_seq,
            items.join(",\n    ")
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let generation = extract_json_usize_bounded(raw, "generation", 100_000_000)?;
        let created_seq = extract_json_u64_exact(raw, "created_seq")?;

        let section = extract_json_bracket_section(raw, "\"files\"", '[', ']')
            .ok_or_else(|| "missing 'files' array in checkpoint manifest".to_string())?;
        let objs = split_top_level_objects(section);
        if objs.is_empty() {
            return Err("checkpoint manifest 'files' array must not be empty".to_string());
        }
        if objs.len() > MAX_MANIFEST_FILES {
            return Err(format!(
                "manifest file count {} exceeds bound {MAX_MANIFEST_FILES}",
                objs.len()
            ));
        }

        let mut files = Vec::with_capacity(objs.len());
        let mut seen_paths: HashSet<String> = HashSet::with_capacity(objs.len());
        for obj in objs {
            let relative_path = extract_json_string_for_key(obj, "relative_path")
                .ok_or_else(|| "missing 'relative_path' in manifest entry".to_string())?;
            validate_safe_relative_path(&relative_path)?;
            if !seen_paths.insert(relative_path.clone()) {
                return Err(format!(
                    "duplicate 'relative_path' in checkpoint manifest: '{relative_path}'"
                ));
            }
            let byte_len = extract_json_u64_exact(obj, "byte_len")?;
            let sha256_hex = extract_json_string_for_key(obj, "sha256_hex")
                .ok_or_else(|| "missing 'sha256_hex' in manifest entry".to_string())?;
            if sha256_hex.len() != 64 || !sha256_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("invalid sha256_hex '{sha256_hex}'"));
            }
            files.push(FileChecksum {
                relative_path,
                byte_len,
                sha256_hex: sha256_hex.to_ascii_lowercase(),
            });
        }

        Ok(Self {
            generation,
            created_seq,
            files,
        })
    }
}

/// Describes a single missing, truncated, or SHA-256-mismatched file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegrityIssue {
    pub file: String,
    pub reason: String,
}

/// Report returned by [`autonomous_recover_if_corrupted`].
#[derive(Clone, Debug)]
pub struct RecoveryReport {
    pub recovered: bool,
    pub restored_generation: usize,
    pub quarantine_dir: Option<String>,
    pub issues_detected: Vec<IntegrityIssue>,
    pub summary: String,
}

/// Atomically writes `bytes` to `path` via unique `<path>.tmp.<pid>.<seq>` opened with
/// `create_new(true)`, `sync_all`, and atomic `rename`, rejecting symlinks on `path` and its parent.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    reject_path_if_symlink(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            reject_path_if_symlink(parent)?;
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            reject_path_if_symlink(parent)?;
        }
    }

    let tmp_path = build_tmp_path(path);
    let write_res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create unique tmp '{}': {e}", tmp_path.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("failed to write tmp '{}': {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed to sync tmp '{}': {e}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    // Re-check target is not a symlink right before rename.
    if let Err(e) = reject_path_if_symlink(path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp_path.display(),
            path.display()
        )
    })
}

/// Creates a SHA-256 verified rolling checkpoint under `<state_dir>/checkpoints/gen_{generation:06}/`,
/// writes `manifest.json` last, atomically updates `<state_dir>/active_manifest.json`, and prunes
/// older checkpoints beyond `max_retained_checkpoints`.
pub fn write_verified_checkpoint(
    state_dir: &Path,
    generation: usize,
    tracked_files: &[&str],
    max_retained_checkpoints: usize,
) -> Result<CheckpointManifest, String> {
    if tracked_files.is_empty() {
        return Err("cannot write verified checkpoint with empty tracked_files".to_string());
    }
    reject_path_if_symlink(state_dir)?;
    fs::create_dir_all(state_dir)
        .map_err(|e| format!("failed to create state dir '{}': {e}", state_dir.display()))?;
    reject_path_if_symlink(state_dir)?;

    let ckpt_rel = PathBuf::from("checkpoints").join(format!("gen_{generation:06}"));
    reject_symlinks_under(state_dir, &ckpt_rel)?;
    let ckpt_root = state_dir.join("checkpoints");
    let ckpt_dir = state_dir.join(&ckpt_rel);
    fs::create_dir_all(&ckpt_dir)
        .map_err(|e| format!("failed to create checkpoint dir '{}': {e}", ckpt_dir.display()))?;
    reject_symlinks_under(state_dir, &ckpt_rel)?;

    let mut checksums = Vec::new();
    let mut seen_rel: HashSet<String> = HashSet::new();
    for &rel in tracked_files {
        validate_safe_relative_path(rel)?;
        if !seen_rel.insert(rel.to_string()) {
            return Err(format!("duplicate tracked file in checkpoint: '{rel}'"));
        }
        reject_symlinks_under(state_dir, Path::new(rel))?;
        reject_symlinks_under(&ckpt_dir, Path::new(rel))?;

        let src_path = state_dir.join(rel);
        match fs::symlink_metadata(&src_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "symlink not permitted for tracked file '{}'",
                        src_path.display()
                    ));
                }
                if !meta.is_file() {
                    return Err(format!(
                        "tracked path '{}' is not a regular file",
                        src_path.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(format!(
                    "failed to stat tracked file '{}': {e}",
                    src_path.display()
                ))
            }
        }

        let bytes = fs::read(&src_path)
            .map_err(|e| format!("failed to read tracked file '{}': {e}", src_path.display()))?;
        let digest = sha256(&bytes);
        let hex = bytes_to_hex(&digest);

        let dst_path = ckpt_dir.join(rel);
        atomic_write_bytes(&dst_path, &bytes)?;

        checksums.push(FileChecksum {
            relative_path: rel.to_string(),
            byte_len: bytes.len() as u64,
            sha256_hex: hex,
        });
    }

    if checksums.is_empty() {
        return Err(format!(
            "none of the {} tracked files exist in '{}'",
            tracked_files.len(),
            state_dir.display()
        ));
    }

    let created_seq = current_timestamp_ms().saturating_add(
        INCIDENT_COUNTER.fetch_add(1, Ordering::Relaxed),
    );
    let manifest = CheckpointManifest {
        generation,
        created_seq,
        files: checksums,
    };
    let manifest_json = manifest.to_json();

    // Write checkpoint manifest LAST so an interrupted checkpoint is never seen as complete.
    reject_symlinks_under(&ckpt_dir, Path::new("manifest.json"))?;
    reject_symlinks_under(state_dir, Path::new("active_manifest.json"))?;
    atomic_write_bytes(&ckpt_dir.join("manifest.json"), manifest_json.as_bytes())?;
    atomic_write_bytes(
        &state_dir.join("active_manifest.json"),
        manifest_json.as_bytes(),
    )?;

    // Prune oldest checkpoints beyond max_retained_checkpoints (keeping latest N).
    let retain = max_retained_checkpoints.max(1);
    let mut dirs = list_checkpoint_dirs(&ckpt_root);
    dirs.sort_by_key(|&(gen_num, _)| gen_num);
    while dirs.len() > retain {
        let Some(pos) = dirs.iter().position(|&(g, _)| g != generation) else {
            break;
        };
        let (_oldest_gen, oldest_path) = dirs.remove(pos);
        if fs::symlink_metadata(&oldest_path)
            .map(|m| !m.file_type().is_symlink() && m.is_dir())
            .unwrap_or(false)
        {
            let _ = fs::remove_dir_all(&oldest_path);
        }
    }

    Ok(manifest)
}

/// Verifies `active_manifest.json` and recomputes SHA-256 of EVERY tracked file in `state_dir`.
/// Returns `Ok(None)` only for a fresh state directory with no active manifest and no checkpoints.
pub fn verify_active_state(state_dir: &Path) -> Result<Option<CheckpointManifest>, Vec<IntegrityIssue>> {
    if let Err(e) = reject_path_if_symlink(state_dir) {
        return Err(vec![IntegrityIssue {
            file: ".".to_string(),
            reason: e,
        }]);
    }
    if let Err(e) = reject_symlinks_under(state_dir, Path::new("active_manifest.json")) {
        return Err(vec![IntegrityIssue {
            file: "active_manifest.json".to_string(),
            reason: e,
        }]);
    }

    let manifest_path = state_dir.join("active_manifest.json");
    if !manifest_path.exists() {
        let ckpt_root = state_dir.join("checkpoints");
        let existing_ckpts = list_checkpoint_dirs(&ckpt_root);
        if existing_ckpts.is_empty() {
            return Ok(None);
        }
        return Err(vec![IntegrityIssue {
            file: "active_manifest.json".to_string(),
            reason: "active_manifest.json is missing while checkpoints exist".to_string(),
        }]);
    }

    let raw = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(e) => {
            return Err(vec![IntegrityIssue {
                file: "active_manifest.json".to_string(),
                reason: format!("unreadable active manifest: {e}"),
            }])
        }
    };

    let manifest = match CheckpointManifest::from_json(&raw) {
        Ok(m) => m,
        Err(e) => {
            return Err(vec![IntegrityIssue {
                file: "active_manifest.json".to_string(),
                reason: format!("corrupt active manifest JSON: {e}"),
            }])
        }
    };

    let issues = verify_files_against_manifest(state_dir, &manifest);
    if issues.is_empty() {
        Ok(Some(manifest))
    } else {
        Err(issues)
    }
}

/// Verifies active state and, if ANY corruption is detected, quarantines corrupted active files
/// (and any corrupt newer checkpoints skipped during fallback) into `<state_dir>/quarantine/incident_<ts>/`,
/// finds the newest SHA-256-verified checkpoint in descending generation order, atomically restores
/// all verified files + `active_manifest.json`, and appends an immutable incident line to
/// `<state_dir>/recovery_journal.log`.
pub fn autonomous_recover_if_corrupted(state_dir: &Path) -> Result<RecoveryReport, String> {
    reject_path_if_symlink(state_dir)?;
    match verify_active_state(state_dir) {
        Ok(opt_manifest) => {
            let gen = opt_manifest.map_or(0, |m| m.generation);
            Ok(RecoveryReport {
                recovered: false,
                restored_generation: gen,
                quarantine_dir: None,
                issues_detected: Vec::new(),
                summary: format!("active state verified clean at gen {gen} (SHA-256 intact)"),
            })
        }
        Err(issues) => {
            reject_symlinks_under(state_dir, Path::new("checkpoints"))?;
            let ckpt_root = state_dir.join("checkpoints");
            let mut candidates = list_checkpoint_dirs(&ckpt_root);
            // Scan newest generation first.
            candidates.sort_by(|a, b| b.0.cmp(&a.0));

            let mut healthy: Option<(PathBuf, CheckpointManifest, String)> = None;
            let mut corrupt_newer_ckpts: Vec<(usize, PathBuf)> = Vec::new();
            for (gen_num, dir) in candidates {
                if reject_symlinks_under(&dir, Path::new("manifest.json")).is_err() {
                    corrupt_newer_ckpts.push((gen_num, dir));
                    continue;
                }
                let m_path = dir.join("manifest.json");
                let Ok(m_raw) = fs::read_to_string(&m_path) else {
                    corrupt_newer_ckpts.push((gen_num, dir));
                    continue;
                };
                let Ok(m) = CheckpointManifest::from_json(&m_raw) else {
                    corrupt_newer_ckpts.push((gen_num, dir));
                    continue;
                };
                if verify_files_against_manifest(&dir, &m).is_empty() {
                    healthy = Some((dir, m, m_raw));
                    break;
                } else {
                    corrupt_newer_ckpts.push((gen_num, dir));
                }
            }

            let Some((healthy_dir, healthy_manifest, healthy_manifest_raw)) = healthy else {
                return Err(format!(
                    "autonomous recovery failed: {} integrity issue(s) detected and no healthy SHA-256 checkpoint available",
                    issues.len()
                ));
            };

            // Quarantine all existing active files (never silently delete forensic evidence!).
            let ts = current_timestamp_ms();
            let seq = INCIDENT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let q_rel = PathBuf::from("quarantine").join(format!("incident_{ts}_{seq}"));
            reject_symlinks_under(state_dir, &q_rel)?;
            let quarantine_dir = state_dir.join(&q_rel);
            fs::create_dir_all(&quarantine_dir).map_err(|e| {
                format!(
                    "failed to create quarantine dir '{}': {e}",
                    quarantine_dir.display()
                )
            })?;
            reject_symlinks_under(state_dir, &q_rel)?;

            let mut to_quarantine: Vec<String> = healthy_manifest
                .files
                .iter()
                .map(|f| f.relative_path.clone())
                .collect();
            to_quarantine.push("active_manifest.json".to_string());
            for issue in &issues {
                if validate_safe_relative_path(&issue.file).is_ok()
                    && !to_quarantine.contains(&issue.file)
                {
                    to_quarantine.push(issue.file.clone());
                }
            }

            for rel in &to_quarantine {
                let rel_path = Path::new(rel);
                let src = state_dir.join(rel_path);
                if reject_symlinks_under(state_dir, rel_path).is_err() {
                    // Never read through a malicious symlink; unlink the symlink so restore writes a real file.
                    if fs::symlink_metadata(&src)
                        .map(|m| m.file_type().is_symlink())
                        .unwrap_or(false)
                    {
                        let _ = fs::remove_file(&src);
                    }
                    continue;
                }
                if fs::symlink_metadata(&src)
                    .map(|m| !m.file_type().is_symlink() && m.is_file())
                    .unwrap_or(false)
                {
                    let q_dst = quarantine_dir.join(rel_path);
                    if reject_symlinks_under(&quarantine_dir, rel_path).is_ok() {
                        if let Some(parent) = q_dst.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        if let Ok(corrupt_bytes) = fs::read(&src) {
                            let _ = atomic_write_bytes(&q_dst, &corrupt_bytes);
                        }
                    }
                }
            }

            // NB4: Quarantine any corrupt newer checkpoints skipped during rollback so rolling
            // pruning never retains corrupt future checkpoints over healthy ones.
            if !corrupt_newer_ckpts.is_empty() {
                let q_ckpt_root = quarantine_dir.join("corrupt_checkpoints");
                if fs::create_dir_all(&q_ckpt_root).is_ok() {
                    for (bad_gen, bad_dir) in &corrupt_newer_ckpts {
                        if fs::symlink_metadata(bad_dir)
                            .map(|m| !m.file_type().is_symlink() && m.is_dir())
                            .unwrap_or(false)
                        {
                            let dst_bad = q_ckpt_root.join(format!("gen_{bad_gen:06}"));
                            if fs::rename(bad_dir, &dst_bad).is_err() {
                                let _ = fs::remove_dir_all(bad_dir);
                            }
                        }
                    }
                }
            }

            // Atomically restore every verified file from the healthy checkpoint.
            for fc in &healthy_manifest.files {
                let rel_path = Path::new(&fc.relative_path);
                reject_symlinks_under(&healthy_dir, rel_path)?;
                reject_symlinks_under(state_dir, rel_path)?;
                let src = healthy_dir.join(rel_path);
                let bytes = fs::read(&src).map_err(|e| {
                    format!(
                        "failed to read verified checkpoint file '{}': {e}",
                        src.display()
                    )
                })?;
                let dst = state_dir.join(rel_path);
                atomic_write_bytes(&dst, &bytes)?;
            }
            reject_symlinks_under(state_dir, Path::new("active_manifest.json"))?;
            atomic_write_bytes(
                &state_dir.join("active_manifest.json"),
                healthy_manifest_raw.as_bytes(),
            )?;

            // Final post-recovery SHA-256 confirmation.
            if let Err(post_issues) = verify_active_state(state_dir) {
                return Err(format!(
                    "post-recovery verification failed with {} issue(s)",
                    post_issues.len()
                ));
            }

            let summary = format!(
                "recovered state to gen {} after {} integrity issue(s) (quarantined {} corrupt newer ckpt(s)); evidence at {}",
                healthy_manifest.generation,
                issues.len(),
                corrupt_newer_ckpts.len(),
                quarantine_dir.display()
            );

            // Append immutable line to recovery_journal.log (refusing symlinks).
            if reject_symlinks_under(state_dir, Path::new("recovery_journal.log")).is_ok() {
                let journal_path = state_dir.join("recovery_journal.log");
                let issue_desc: Vec<String> = issues
                    .iter()
                    .map(|i| format!("{}: {}", i.file, i.reason))
                    .collect();
                let log_line = format!(
                    "ts_ms={ts} restored_gen={} issues={} corrupt_ckpts_quarantined={} quarantine={} details=[{}]\n",
                    healthy_manifest.generation,
                    issues.len(),
                    corrupt_newer_ckpts.len(),
                    quarantine_dir.display(),
                    issue_desc.join("; ")
                );
                if let Ok(mut jf) = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&journal_path)
                {
                    let _ = jf.write_all(log_line.as_bytes());
                    let _ = jf.sync_all();
                }
            }

            Ok(RecoveryReport {
                recovered: true,
                restored_generation: healthy_manifest.generation,
                quarantine_dir: Some(quarantine_dir.display().to_string()),
                issues_detected: issues,
                summary,
            })
        }
    }
}

/// Adaptive Pareto resource budgeter keeping sustained multi-generation evolution inside
/// time and parameter-footprint budgets.
#[derive(Clone, Debug)]
pub struct ResourceOptimizer {
    pub budget_ms_per_gen: f64,
    pub max_params_soft_cap: usize,
    pub current_train_steps_scale: f64,
    pub current_arena_width: usize,
    pub cumulative_wall_ms: f64,
    pub total_flops_estimated: u64,
    pub peak_params_observed: usize,
    pub pareto_lambda_size: f64,
    pub pareto_lambda_time: f64,
}

impl Default for ResourceOptimizer {
    fn default() -> Self {
        Self::new(400.0, 2048)
    }
}

impl ResourceOptimizer {
    pub fn new(budget_ms_per_gen: f64, max_params_soft_cap: usize) -> Self {
        Self {
            budget_ms_per_gen: if budget_ms_per_gen.is_finite() {
                budget_ms_per_gen.clamp(10.0, 600_000.0)
            } else {
                400.0
            },
            max_params_soft_cap: max_params_soft_cap.clamp(64, 10_000_000),
            current_train_steps_scale: 1.0,
            current_arena_width: 3,
            cumulative_wall_ms: 0.0,
            total_flops_estimated: 0,
            peak_params_observed: 0,
            pareto_lambda_size: 0.015,
            pareto_lambda_time: 0.010,
        }
    }

    /// Computes a Pareto utility balancing accuracy against normalized parameter size and runtime.
    pub fn pareto_utility(&self, acc: f64, params: usize, elapsed_ms: f64) -> f64 {
        let clean_acc = if acc.is_finite() {
            acc.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let size_ratio = (params as f64) / (self.max_params_soft_cap.max(1) as f64);
        let time_ratio = if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
            elapsed_ms / self.budget_ms_per_gen.max(1.0)
        } else {
            0.0
        };
        clean_acc
            - self.pareto_lambda_size * size_ratio.max(0.0)
            - self.pareto_lambda_time * time_ratio.max(0.0)
    }

    /// Adapts `current_train_steps_scale` in `[0.35, 1.5]` and `current_arena_width` in `[2, 5]`
    /// based on observed wall-clock generation runtime and peak parameter count.
    pub fn adapt_budget(&mut self, last_gen_ms: f64, last_peak_params: usize) {
        let ms = if last_gen_ms.is_finite() && last_gen_ms >= 0.0 {
            last_gen_ms
        } else {
            0.0
        };
        self.cumulative_wall_ms += ms;
        self.peak_params_observed = self.peak_params_observed.max(last_peak_params);

        let ratio = ms / self.budget_ms_per_gen.max(1.0);
        if ratio > 1.15 {
            self.current_train_steps_scale = (self.current_train_steps_scale * 0.85).clamp(0.35, 1.5);
            if ratio > 1.40 && self.current_arena_width > 2 {
                self.current_arena_width -= 1;
            }
        } else if ratio < 0.65 {
            self.current_train_steps_scale = (self.current_train_steps_scale * 1.08).clamp(0.35, 1.5);
            if ratio < 0.45 && self.current_arena_width < 5 {
                self.current_arena_width += 1;
            }
        }

        if last_peak_params > self.max_params_soft_cap {
            self.pareto_lambda_size = (self.pareto_lambda_size * 1.10).clamp(0.001, 0.25);
        }

        self.current_train_steps_scale = self.current_train_steps_scale.clamp(0.35, 1.5);
        self.current_arena_width = self.current_arena_width.clamp(2, 5);
    }

    pub fn record_flops(&mut self, flops: u64) {
        self.total_flops_estimated = self.total_flops_estimated.saturating_add(flops);
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"budget_ms_per_gen\": {:.4},\n  \"max_params_soft_cap\": {},\n  \"current_train_steps_scale\": {:.6},\n  \"current_arena_width\": {},\n  \"cumulative_wall_ms\": {:.4},\n  \"total_flops_estimated\": {},\n  \"peak_params_observed\": {},\n  \"pareto_lambda_size\": {:.6},\n  \"pareto_lambda_time\": {:.6}\n}}",
            self.budget_ms_per_gen,
            self.max_params_soft_cap,
            self.current_train_steps_scale,
            self.current_arena_width,
            self.cumulative_wall_ms,
            self.total_flops_estimated,
            self.peak_params_observed,
            self.pareto_lambda_size,
            self.pareto_lambda_time,
        )
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let budget_ms_per_gen = extract_finite_f64(raw, "budget_ms_per_gen")?.clamp(10.0, 600_000.0);
        let max_params_soft_cap =
            extract_json_usize_bounded(raw, "max_params_soft_cap", 10_000_000)?.clamp(64, 10_000_000);
        let current_train_steps_scale =
            extract_finite_f64(raw, "current_train_steps_scale")?.clamp(0.35, 1.5);
        let current_arena_width =
            extract_json_usize_bounded(raw, "current_arena_width", 16)?.clamp(2, 5);
        let cumulative_wall_ms = extract_finite_f64(raw, "cumulative_wall_ms")?.max(0.0);
        let total_flops_estimated = extract_json_u64_exact(raw, "total_flops_estimated")?;
        let peak_params_observed =
            extract_json_usize_bounded(raw, "peak_params_observed", 100_000_000)?;
        let pareto_lambda_size =
            extract_finite_f64(raw, "pareto_lambda_size")?.clamp(0.0, 1.0);
        let pareto_lambda_time =
            extract_finite_f64(raw, "pareto_lambda_time")?.clamp(0.0, 1.0);

        Ok(Self {
            budget_ms_per_gen,
            max_params_soft_cap,
            current_train_steps_scale,
            current_arena_width,
            cumulative_wall_ms,
            total_flops_estimated,
            peak_params_observed,
            pareto_lambda_size,
            pareto_lambda_time,
        })
    }
}

fn build_tmp_path(path: &Path) -> PathBuf {
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".tmp.{pid}.{seq}"));
    PathBuf::from(os)
}

fn current_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn reject_path_if_symlink(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(format!("symlink not permitted at '{}'", path.display()))
            } else {
                Ok(())
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("failed to inspect '{}': {e}", path.display())),
    }
}

/// Verifies that neither `base` nor ANY path prefix component of `rel` under `base` is a symlink.
pub fn reject_symlinks_under(base: &Path, rel: &Path) -> Result<(), String> {
    reject_path_if_symlink(base)?;
    let mut cur = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                cur.push(seg);
                reject_path_if_symlink(&cur)?;
            }
            _ => {
                return Err(format!(
                    "unsafe path component in relative path '{}'",
                    rel.display()
                ));
            }
        }
    }
    Ok(())
}

fn validate_safe_relative_path(rel: &str) -> Result<(), String> {
    if rel.is_empty() || rel.len() > 256 {
        return Err(format!("invalid relative path length '{rel}'"));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("absolute path not permitted: '{rel}'"));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => return Err(format!("unsafe path component in '{rel}'")),
        }
    }
    Ok(())
}

fn verify_files_against_manifest(base_dir: &Path, manifest: &CheckpointManifest) -> Vec<IntegrityIssue> {
    let mut issues = Vec::new();
    if manifest.files.is_empty() {
        issues.push(IntegrityIssue {
            file: "manifest.json".to_string(),
            reason: "checkpoint manifest contains zero tracked files".to_string(),
        });
        return issues;
    }
    for fc in &manifest.files {
        if let Err(e) = validate_safe_relative_path(&fc.relative_path) {
            issues.push(IntegrityIssue {
                file: fc.relative_path.clone(),
                reason: e,
            });
            continue;
        }
        if let Err(e) = reject_symlinks_under(base_dir, Path::new(&fc.relative_path)) {
            issues.push(IntegrityIssue {
                file: fc.relative_path.clone(),
                reason: e,
            });
            continue;
        }
        let path = base_dir.join(&fc.relative_path);
        match fs::symlink_metadata(&path) {
            Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {}
            Ok(_) => {
                issues.push(IntegrityIssue {
                    file: fc.relative_path.clone(),
                    reason: "tracked path is not a regular non-symlink file".to_string(),
                });
                continue;
            }
            Err(e) => {
                issues.push(IntegrityIssue {
                    file: fc.relative_path.clone(),
                    reason: format!("missing or unreadable file: {e}"),
                });
                continue;
            }
        }
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                issues.push(IntegrityIssue {
                    file: fc.relative_path.clone(),
                    reason: format!("missing or unreadable file: {e}"),
                });
                continue;
            }
        };
        if bytes.len() as u64 != fc.byte_len {
            issues.push(IntegrityIssue {
                file: fc.relative_path.clone(),
                reason: format!(
                    "size mismatch: expected {} bytes, found {} bytes",
                    fc.byte_len,
                    bytes.len()
                ),
            });
            continue;
        }
        let actual_hex = bytes_to_hex(&sha256(&bytes));
        if actual_hex != fc.sha256_hex {
            issues.push(IntegrityIssue {
                file: fc.relative_path.clone(),
                reason: format!(
                    "SHA-256 mismatch: expected {}, got {}",
                    fc.sha256_hex, actual_hex
                ),
            });
        }
    }
    issues
}

fn list_checkpoint_dirs(ckpt_root: &Path) -> Vec<(usize, PathBuf)> {
    let mut out = Vec::new();
    if reject_path_if_symlink(ckpt_root).is_err() {
        return out;
    }
    let Ok(entries) = fs::read_dir(ckpt_root) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(num_str) = name.strip_prefix("gen_") {
            if let Ok(gen_num) = num_str.parse::<usize>() {
                out.push((gen_num, path));
            }
        }
    }
    out
}

fn extract_finite_f64(json: &str, key: &str) -> Result<f64, String> {
    let val = extract_json_number_for_key(json, key)
        .ok_or_else(|| format!("missing or non-finite numeric field '{key}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite field '{key}'"));
    }
    Ok(val)
}

fn extract_json_u64_exact(json: &str, key: &str) -> Result<u64, String> {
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
                return Err(format!("invalid u64 for '{key}'"));
            }
            if let Some(next_ch) = val[end..].chars().next() {
                if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                    return Err(format!("non-integer token for '{key}'"));
                }
            }
            return val[..end]
                .parse::<u64>()
                .map_err(|_| format!("u64 overflow for '{key}'"));
        }
        search_from = abs;
    }
    Err(format!("missing u64 field '{key}'"))
}

fn extract_json_usize_bounded(json: &str, key: &str, max_val: usize) -> Result<usize, String> {
    let raw = extract_json_u64_exact(json, key)?;
    let parsed = usize::try_from(raw).map_err(|_| format!("usize overflow for '{key}'"))?;
    if parsed > max_val {
        return Err(format!("field '{key}'={parsed} exceeds bound {max_val}"));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_test_dir(tag: &str) -> PathBuf {
        let seq = INCIDENT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "swarm_v2_recovery_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn chaos_recovery_restores_gen2_and_quarantines_corrupted_active_files() {
        let dir = fresh_test_dir("chaos_gen2");
        let tracked = ["knowledge_ledger.json", "champion_0.json"];

        // Gen 1 state + verified checkpoint.
        let g1_ledger = br#"{"generation":1,"note":"gen1_clean"}"#;
        let g1_champ = br#"{"id":0,"weights":[0.1,0.2,0.3]}"#;
        atomic_write_bytes(&dir.join(tracked[0]), g1_ledger).unwrap();
        atomic_write_bytes(&dir.join(tracked[1]), g1_champ).unwrap();
        write_verified_checkpoint(&dir, 1, &tracked, 5).unwrap();

        // Gen 2 state + verified checkpoint.
        let g2_ledger = br#"{"generation":2,"note":"gen2_clean_verified"}"#;
        let g2_champ = br#"{"id":0,"weights":[0.4,0.5,0.6,0.7]}"#;
        atomic_write_bytes(&dir.join(tracked[0]), g2_ledger).unwrap();
        atomic_write_bytes(&dir.join(tracked[1]), g2_champ).unwrap();
        write_verified_checkpoint(&dir, 2, &tracked, 5).unwrap();

        assert!(verify_active_state(&dir).is_ok());

        // Inject chaos: truncate knowledge_ledger.json AND tamper bytes in champion_0.json.
        fs::write(&dir.join(tracked[0]), b"{\"generation\":2").unwrap();
        fs::write(&dir.join(tracked[1]), b"{\"id\":0,\"weights\":[9.9,9.9,9.9,9.9]}").unwrap();

        let err = verify_active_state(&dir).expect_err("corruption must be detected");
        assert_eq!(err.len(), 2);

        // Autonomous recovery should quarantine evidence and restore exact Gen 2 bytes.
        let report = autonomous_recover_if_corrupted(&dir).expect("recovery must succeed");
        assert!(report.recovered);
        assert_eq!(report.restored_generation, 2);
        assert_eq!(report.issues_detected.len(), 2);
        let q_dir = PathBuf::from(report.quarantine_dir.expect("quarantine dir expected"));
        assert!(q_dir.join(tracked[0]).exists());
        assert!(q_dir.join(tracked[1]).exists());
        assert_eq!(fs::read(&dir.join(tracked[0])).unwrap(), g2_ledger);
        assert_eq!(fs::read(&dir.join(tracked[1])).unwrap(), g2_champ);
        assert!(dir.join("recovery_journal.log").exists());
        assert!(verify_active_state(&dir).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chaos_recovery_falls_back_to_gen1_when_active_and_gen2_checkpoint_corrupted() {
        let dir = fresh_test_dir("chaos_fallback_gen1");
        let tracked = ["knowledge_ledger.json", "champion_0.json"];

        let g1_ledger = br#"{"generation":1,"state":"healthy_v1"}"#;
        let g1_champ = br#"{"id":0,"weights":[1.0,2.0]}"#;
        atomic_write_bytes(&dir.join(tracked[0]), g1_ledger).unwrap();
        atomic_write_bytes(&dir.join(tracked[1]), g1_champ).unwrap();
        write_verified_checkpoint(&dir, 1, &tracked, 5).unwrap();

        let g2_ledger = br#"{"generation":2,"state":"healthy_v2"}"#;
        let g2_champ = br#"{"id":0,"weights":[3.0,4.0]}"#;
        atomic_write_bytes(&dir.join(tracked[0]), g2_ledger).unwrap();
        atomic_write_bytes(&dir.join(tracked[1]), g2_champ).unwrap();
        write_verified_checkpoint(&dir, 2, &tracked, 5).unwrap();

        // Corrupt BOTH active state AND the Gen 2 checkpoint!
        fs::write(&dir.join(tracked[0]), b"CORRUPTED_ACTIVE").unwrap();
        fs::write(
            dir.join("checkpoints/gen_000002").join(tracked[1]),
            b"CORRUPTED_CKPT_2",
        )
        .unwrap();

        let report = autonomous_recover_if_corrupted(&dir).expect("fallback to Gen 1 must succeed");
        assert!(report.recovered);
        assert_eq!(report.restored_generation, 1);
        assert_eq!(fs::read(&dir.join(tracked[0])).unwrap(), g1_ledger);
        assert_eq!(fs::read(&dir.join(tracked[1])).unwrap(), g1_champ);
        assert!(verify_active_state(&dir).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rolling_checkpoint_pruning_and_resource_optimizer_roundtrip() {
        let dir = fresh_test_dir("pruning");
        let tracked = ["state.json"];

        for gen in 1..=7 {
            let payload = format!("{{\"gen\":{gen}}}");
            atomic_write_bytes(&dir.join(tracked[0]), payload.as_bytes()).unwrap();
            write_verified_checkpoint(&dir, gen, &tracked, 3).unwrap();
        }

        let remaining = list_checkpoint_dirs(&dir.join("checkpoints"));
        assert_eq!(remaining.len(), 3, "expected at most 3 retained checkpoints");
        let mut gens: Vec<usize> = remaining.iter().map(|(g, _)| *g).collect();
        gens.sort();
        assert_eq!(gens, vec![5, 6, 7]);

        // ResourceOptimizer adaptive scaling and JSON round-trip.
        let mut opt = ResourceOptimizer::new(200.0, 1000);
        let u_small = opt.pareto_utility(0.92, 400, 100.0);
        let u_huge = opt.pareto_utility(0.92, 3000, 500.0);
        assert!(u_small > u_huge);

        opt.adapt_budget(350.0, 1500);
        assert!(opt.current_train_steps_scale < 1.0);
        assert!(opt.current_train_steps_scale >= 0.35);
        assert!(opt.current_arena_width >= 2 && opt.current_arena_width <= 5);
        opt.record_flops(123_456);

        let json = opt.to_json();
        let parsed = ResourceOptimizer::from_json(&json).expect("resource optimizer JSON roundtrip");
        assert_eq!(parsed.max_params_soft_cap, opt.max_params_soft_cap);
        assert_eq!(parsed.total_flops_estimated, 123_456);
        assert_eq!(parsed.current_arena_width, opt.current_arena_width);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_rejects_empty_files_and_duplicate_paths() {
        let empty_json = r#"{"generation": 3, "created_seq": 100, "files": []}"#;
        assert!(
            CheckpointManifest::from_json(empty_json).is_err(),
            "empty manifest files array must be rejected"
        );

        let zero_hex = "0".repeat(64);
        let dup_json = format!(
            r#"{{"generation": 3, "created_seq": 100, "files": [
                {{"relative_path": "a.json", "byte_len": 2, "sha256_hex": "{zero_hex}"}},
                {{"relative_path": "a.json", "byte_len": 2, "sha256_hex": "{zero_hex}"}}
            ]}}"#
        );
        assert!(
            CheckpointManifest::from_json(&dup_json).is_err(),
            "duplicate relative_path in manifest must be rejected"
        );
    }

    #[test]
    fn empty_newer_checkpoint_cannot_bypass_recovery_and_corrupt_ckpt_is_quarantined() {
        let dir = fresh_test_dir("empty_manifest_bypass");
        let tracked = ["ledger.json"];
        let g1_bytes = br#"{"generation":1,"status":"valid"}"#;
        atomic_write_bytes(&dir.join(tracked[0]), g1_bytes).unwrap();
        write_verified_checkpoint(&dir, 1, &tracked, 5).unwrap();

        // Forge a newer Gen 2 checkpoint with an empty "files": [] manifest!
        let bad_ckpt = dir.join("checkpoints/gen_000002");
        fs::create_dir_all(&bad_ckpt).unwrap();
        fs::write(
            bad_ckpt.join("manifest.json"),
            r#"{"generation": 2, "created_seq": 999, "files": []}"#,
        )
        .unwrap();

        // Corrupt active state
        fs::write(dir.join(tracked[0]), b"CORRUPTED").unwrap();

        // Recovery MUST reject empty Gen 2, restore valid Gen 1, and quarantine bad Gen 2 dir!
        let report = autonomous_recover_if_corrupted(&dir).expect("must recover to Gen 1");
        assert!(report.recovered);
        assert_eq!(report.restored_generation, 1);
        assert_eq!(fs::read(dir.join(tracked[0])).unwrap(), g1_bytes);
        assert!(
            !bad_ckpt.exists(),
            "corrupt newer checkpoint dir must be quarantined out of checkpoints/"
        );
        let q_dir = PathBuf::from(report.quarantine_dir.unwrap());
        assert!(q_dir.join("corrupt_checkpoints/gen_000002").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn recovery_rejects_symlink_traversal_on_unix() {
        use std::os::unix::fs::symlink;

        let dir = fresh_test_dir("symlink_guard");
        let outside = fresh_test_dir("symlink_outside");
        let secret_file = outside.join("secret.txt");
        fs::write(&secret_file, b"OUTSIDE_SECRET").unwrap();

        // 1. Atomic write to symlink target must be rejected.
        let sym_target = dir.join("sym_target.json");
        symlink(&secret_file, &sym_target).unwrap();
        assert!(
            atomic_write_bytes(&sym_target, b"overwrite").is_err(),
            "atomic_write_bytes must refuse symlink target"
        );
        assert_eq!(fs::read(&secret_file).unwrap(), b"OUTSIDE_SECRET");
        let _ = fs::remove_file(&sym_target);

        // 2. Write valid Gen 1 checkpoint, then replace active file with symlink + add symlinked ckpt dir.
        let tracked = ["state.json"];
        let clean = br#"{"clean":true}"#;
        atomic_write_bytes(&dir.join(tracked[0]), clean).unwrap();
        write_verified_checkpoint(&dir, 1, &tracked, 5).unwrap();

        // Add a symlinked fake Gen 99 checkpoint directory pointing outside.
        symlink(&outside, dir.join("checkpoints/gen_000099")).unwrap();
        let listed = list_checkpoint_dirs(&dir.join("checkpoints"));
        assert!(
            listed.iter().all(|(g, _)| *g != 99),
            "list_checkpoint_dirs must ignore symlinked checkpoint dirs"
        );

        // Replace active state.json with a symlink to outside secret_file.
        fs::remove_file(dir.join(tracked[0])).unwrap();
        symlink(&secret_file, dir.join(tracked[0])).unwrap();

        // verify_active_state must flag the symlink as an integrity violation.
        assert!(verify_active_state(&dir).is_err());

        // Recovery must unlink the symlink (never leaking outside file) and restore real regular Gen 1 file.
        let rep = autonomous_recover_if_corrupted(&dir).expect("recovery from symlink tamper");
        assert!(rep.recovered);
        assert_eq!(rep.restored_generation, 1);
        assert_eq!(fs::read(dir.join(tracked[0])).unwrap(), clean);
        assert!(!fs::symlink_metadata(dir.join(tracked[0])).unwrap().file_type().is_symlink());
        assert_eq!(fs::read(&secret_file).unwrap(), b"OUTSIDE_SECRET");

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
    }
}
