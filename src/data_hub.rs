//! Public Dataset Discovery & Auto-Loader (`v0.5`):
//! Discovers, downloads, schema-validates, and caches real open datasets from:
//!   - Hugging Face Datasets Server (`datasets-server.huggingface.co`)
//!   - Kaggle Datasets CLI (`kaggle datasets list` / `kaggle datasets download`)
//! into clean local `.csv` (tabular classification) or `.txt` (language model corpus) files.
//!
//! Tier-0 Data Hygiene:
//!   - Automatically skips gated/disabled datasets
//!   - Automatically drops monotonic row-ID leakage columns (`Id`, `id`, `index`)
//!   - Deterministically encodes low-cardinality categorical columns in Kaggle CSVs
//!   - Strictly validates every downloaded file through `Dataset::from_csv` or `TextCorpus::from_file`

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::dataset::{Dataset, TextCorpus};
use crate::model::{extract_json_bracket_section, split_top_level_objects};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key};
use crate::research_web::{http_get_public, url_encode, ResearchDossier};

#[derive(Clone, Debug)]
pub struct KaggleDatasetInfo {
    pub ref_id: String,
    pub title: String,
    pub size_bytes: u64,
    pub downloads: u64,
    pub votes: u64,
    pub usability: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetDownloadKind {
    TabularCsv,
    TextCorpus,
}

impl DatasetDownloadKind {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "tabular" | "csv" => Ok(Self::TabularCsv),
            "text" | "lm" | "corpus" => Ok(Self::TextCorpus),
            other => Err(format!("unknown dataset kind '{other}' (expected tabular or text)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::TabularCsv => "tabular_csv",
            Self::TextCorpus => "text_corpus",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FetchedDataset {
    pub dataset_id: String,
    pub source_url: String,
    pub config: String,
    pub split: String,
    pub kind: DatasetDownloadKind,
    pub local_path: PathBuf,
    pub row_count: usize,
    pub feature_columns: Vec<String>,
    pub dropped_id_columns: Vec<String>,
    pub target_column: Option<String>,
    pub char_count: usize,
}

#[derive(Clone, Debug)]
struct FeatureSchema {
    name: String,
    is_numeric: bool,
    is_bool: bool,
    is_class_label: bool,
    is_string: bool,
}

/// Fetches a specific public Hugging Face dataset by ID (`owner/name`) and materializes
/// it as a validated local CSV or text corpus under `cache_dir`.
pub fn fetch_hf_dataset_to_local(
    dataset_id: &str,
    kind: DatasetDownloadKind,
    max_rows: usize,
    cache_dir: &Path,
    timeout_secs: u64,
) -> Result<FetchedDataset, String> {
    let (config, split) = resolve_hf_split(dataset_id, timeout_secs)?;
    let (schemas, row_objs) = fetch_hf_rows(dataset_id, &config, &split, max_rows, timeout_secs)?;
    if row_objs.is_empty() {
        return Err(format!("dataset '{dataset_id}' returned 0 rows"));
    }

    fs::create_dir_all(cache_dir)
        .map_err(|e| format!("failed to create cache dir '{}': {e}", cache_dir.display()))?;
    let safe_name = sanitize_filename(dataset_id);

    match kind {
        DatasetDownloadKind::TabularCsv => materialize_tabular_csv(
            dataset_id,
            &config,
            &split,
            &schemas,
            &row_objs,
            &cache_dir.join(format!("{safe_name}.csv")),
        ),
        DatasetDownloadKind::TextCorpus => materialize_text_corpus(
            dataset_id,
            &config,
            &split,
            &schemas,
            &row_objs,
            &cache_dir.join(format!("{safe_name}.txt")),
        ),
    }
}

/// Automatically discovers and downloads the best open Hugging Face dataset matching
/// the user's `--request` (using live ResearchDossier candidates + curated topic fallbacks),
/// verifying every candidate through Tier-0 schema validation.
pub fn auto_discover_and_fetch_dataset(
    request: &str,
    kind: DatasetDownloadKind,
    dossier: Option<&ResearchDossier>,
    max_rows: usize,
    cache_dir: &Path,
    timeout_secs: u64,
) -> Result<FetchedDataset, String> {
    let mut candidates: Vec<String> = Vec::new();
    let low = request.to_ascii_lowercase();

    // 1. Curated high-signal open Hugging Face datasets matching topic keywords directly.
    match kind {
        DatasetDownloadKind::TabularCsv => {
            if low.contains("iris") || low.contains("flower") || low.contains("botan") {
                push_unique(&mut candidates, "scikit-learn/iris");
            }
            if low.contains("heart") || low.contains("cardiac") || low.contains("medic") || low.contains("health") || low.contains("clinic") {
                push_unique(&mut candidates, "mstz/heart_failure");
            }
            if low.contains("cancer") || low.contains("tumor") || low.contains("breast") || low.contains("diagnos") {
                push_unique(&mut candidates, "mstz/breast");
            }
            if low.contains("wine") || low.contains("chem") || low.contains("quality") {
                push_unique(&mut candidates, "mstz/wine");
            }
        }
        DatasetDownloadKind::TextCorpus => {
            if low.contains("wiki") || low.contains("encyclop") || low.contains("knowledge") || low.contains("fact") {
                push_unique(&mut candidates, "Salesforce/wikitext");
            }
            if low.contains("story") || low.contains("stories") || low.contains("fiction") || low.contains("creative") {
                push_unique(&mut candidates, "roneneldan/TinyStories");
            }
            if low.contains("emotion") || low.contains("sentiment") || low.contains("chat") {
                push_unique(&mut candidates, "dair-ai/emotion");
            }
        }
    }

    // 2. Live Hugging Face datasets discovered during the Live Research Stage.
    if let Some(d) = dossier {
        for hf_ds in d.hf_datasets.iter().take(6) {
            push_unique(&mut candidates, &hf_ds.id);
        }
    }

    // 3. Verified open fallbacks so `--auto-data` always lands on a real public HF dataset when online.
    match kind {
        DatasetDownloadKind::TabularCsv => {
            for fallback in ["mstz/heart_failure", "scikit-learn/iris", "mstz/wine", "mstz/breast"] {
                push_unique(&mut candidates, fallback);
            }
        }
        DatasetDownloadKind::TextCorpus => {
            for fallback in ["roneneldan/TinyStories", "dair-ai/emotion", "Salesforce/wikitext"] {
                push_unique(&mut candidates, fallback);
            }
        }
    }

    // If the request explicitly asks for Kaggle data, try Kaggle Datasets first.
    if low.contains("kaggle") {
        if let Ok(k_ref) = auto_discover_kaggle_dataset_ref(request, kind, dossier) {
            if let Ok(fetched) = fetch_kaggle_dataset_to_local(&k_ref, kind, max_rows, cache_dir) {
                return Ok(fetched);
            }
        }
    }

    let mut errors = Vec::new();
    for ds_id in &candidates {
        match fetch_hf_dataset_to_local(ds_id, kind, max_rows, cache_dir, timeout_secs) {
            Ok(fetched) => return Ok(fetched),
            Err(e) => errors.push(format!("{ds_id}: {e}")),
        }
    }

    // Fallback to Kaggle Datasets when Hugging Face candidates all fail.
    if let Ok(k_ref) = auto_discover_kaggle_dataset_ref(request, kind, dossier) {
        match fetch_kaggle_dataset_to_local(&k_ref, kind, max_rows, cache_dir) {
            Ok(fetched) => return Ok(fetched),
            Err(e) => errors.push(format!("kaggle:{k_ref}: {e}")),
        }
    }

    Err(format!(
        "could not auto-fetch a compatible {} dataset (tried {}): {}",
        kind.name(),
        candidates.len(),
        errors.into_iter().take(4).collect::<Vec<_>>().join(" | ")
    ))
}

fn push_unique(list: &mut Vec<String>, id: &str) {
    if !list.iter().any(|x| x == id) {
        list.push(id.to_string());
    }
}

fn resolve_hf_split(dataset_id: &str, timeout_secs: u64) -> Result<(String, String), String> {
    let url = format!(
        "https://datasets-server.huggingface.co/splits?dataset={}",
        url_encode(dataset_id)
    );
    let body = http_get_public(&url, timeout_secs)?;
    let splits_sec = extract_json_bracket_section(&body, "\"splits\"", '[', ']')
        .ok_or("no splits field in HF response")?;
    let objs = split_top_level_objects(splits_sec);
    if objs.is_empty() {
        return Err("dataset has no server-indexed splits".to_string());
    }

    // Prefer a `train` split if available.
    let mut fallback = None;
    for obj in objs {
        let Some(cfg) = extract_json_string_for_key(obj, "config") else {
            continue;
        };
        let Some(spl) = extract_json_string_for_key(obj, "split") else {
            continue;
        };
        if spl == "train" {
            return Ok((cfg, spl));
        }
        if fallback.is_none() {
            fallback = Some((cfg, spl));
        }
    }
    fallback.ok_or_else(|| "no valid (config, split) pair found".to_string())
}

fn fetch_hf_rows(
    dataset_id: &str,
    config: &str,
    split: &str,
    max_rows: usize,
    timeout_secs: u64,
) -> Result<(Vec<FeatureSchema>, Vec<String>), String> {
    let target_rows = max_rows.clamp(16, 400);
    let mut schemas: Vec<FeatureSchema> = Vec::new();
    let mut row_objs: Vec<String> = Vec::new();
    let mut offset = 0usize;

    while row_objs.len() < target_rows {
        let chunk = (target_rows - row_objs.len()).min(100);
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={}&length={}",
            url_encode(dataset_id),
            url_encode(config),
            url_encode(split),
            offset,
            chunk
        );
        let body = http_get_public(&url, timeout_secs)?;

        if schemas.is_empty() {
            if let Some(feat_sec) = extract_json_bracket_section(&body, "\"features\"", '[', ']') {
                schemas = parse_feature_schemas(feat_sec);
            }
        }

        let Some(rows_sec) = extract_json_bracket_section(&body, "\"rows\"", '[', ']') else {
            break;
        };
        let wrappers = split_top_level_objects(rows_sec);
        if wrappers.is_empty() {
            break;
        }
        let fetched_now = wrappers.len();
        for w in wrappers {
            if let Some(row_inner) = extract_json_bracket_section(w, "\"row\"", '{', '}') {
                row_objs.push(format!("{{{row_inner}}}"));
            }
        }
        if fetched_now < chunk {
            break;
        }
        offset += fetched_now;
    }

    Ok((schemas, row_objs))
}

fn parse_feature_schemas(feat_sec: &str) -> Vec<FeatureSchema> {
    let mut out = Vec::new();
    for obj in split_top_level_objects(feat_sec) {
        let Some(name) = extract_json_string_for_key(obj, "name") else {
            continue;
        };
        let type_sec = extract_json_bracket_section(obj, "\"type\"", '{', '}').unwrap_or("");
        let _type = extract_json_string_for_key(type_sec, "_type").unwrap_or_default();
        let dtype = extract_json_string_for_key(type_sec, "dtype").unwrap_or_default();

        let is_class_label = _type == "ClassLabel";
        let is_bool = dtype == "bool";
        let is_numeric = matches!(
            dtype.as_str(),
            "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64" | "float16" | "float32" | "float64"
        );
        let is_string = dtype == "string" || dtype == "large_string";

        out.push(FeatureSchema {
            name,
            is_numeric,
            is_bool,
            is_class_label,
            is_string,
        });
    }
    out
}

fn is_id_column(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "id" | "row_id"
            | "index"
            | "unnamed: 0"
            | "idx"
            | "uid"
            | "sample_id"
            | "patient_id"
            | "passengerid"
            | "customerid"
    )
}

fn is_likely_target_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "label"
            | "target"
            | "class"
            | "species"
            | "status"
            | "diagnosis"
            | "outcome"
            | "category"
            | "death_event"
            | "heartdisease"
            | "heart_disease"
            | "survived"
            | "stroke"
            | "diabetes"
            | "churn"
            | "fraud"
            | "default"
            | "y"
    ) || low.starts_with("is_")
        || low.starts_with("has_")
}

fn materialize_tabular_csv(
    dataset_id: &str,
    config: &str,
    split: &str,
    schemas: &[FeatureSchema],
    row_objs: &[String],
    out_path: &Path,
) -> Result<FetchedDataset, String> {
    if schemas.len() < 3 {
        return Err(format!(
            "dataset '{dataset_id}' has only {} columns (need >= 2 features + 1 target)",
            schemas.len()
        ));
    }

    let dropped_id_columns: Vec<String> = schemas
        .iter()
        .filter(|s| is_id_column(&s.name))
        .map(|s| s.name.clone())
        .collect();

    let usable: Vec<&FeatureSchema> = schemas.iter().filter(|s| !is_id_column(&s.name)).collect();

    // Pick target label column: explicit ClassLabel -> last named target/label/is_* -> last string -> last column.
    let target_col = usable
        .iter()
        .rev()
        .find(|s| s.is_class_label)
        .or_else(|| usable.iter().rev().find(|s| is_likely_target_name(&s.name)))
        .or_else(|| usable.iter().rev().find(|s| s.is_string))
        .or_else(|| usable.last())
        .ok_or("no target column found")?;

    let feature_cols: Vec<&FeatureSchema> = usable
        .iter()
        .copied()
        .filter(|s| s.name != target_col.name && (s.is_numeric || s.is_bool))
        .collect();

    if feature_cols.len() < 2 {
        return Err(format!(
            "dataset '{dataset_id}' has fewer than 2 numeric feature columns (found {})",
            feature_cols.len()
        ));
    }

    let mut csv_lines = Vec::with_capacity(row_objs.len() + 1);
    let mut header: Vec<String> = feature_cols.iter().map(|f| f.name.clone()).collect();
    header.push(target_col.name.clone());
    csv_lines.push(header.join(","));

    let mut distinct_labels: HashSet<String> = HashSet::new();
    let mut valid_rows = 0usize;

    for row_json in row_objs {
        let mut feat_vals = Vec::with_capacity(feature_cols.len());
        let mut ok = true;
        for f in &feature_cols {
            if let Some(val) = extract_numeric_or_bool(row_json, &f.name) {
                feat_vals.push(format!("{val:.6}"));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let Some(lbl_raw) = extract_label_string(row_json, &target_col.name) else {
            continue;
        };
        let lbl = lbl_raw.replace(',', "_").trim().to_string();
        if lbl.is_empty() {
            continue;
        }
        distinct_labels.insert(lbl.clone());
        feat_vals.push(lbl);
        csv_lines.push(feat_vals.join(","));
        valid_rows += 1;
    }

    if valid_rows < 24 {
        return Err(format!(
            "dataset '{dataset_id}' yielded only {valid_rows} clean tabular rows (need >= 24)"
        ));
    }
    if distinct_labels.len() < 2 || distinct_labels.len() > 20 {
        return Err(format!(
            "dataset '{dataset_id}' has {} distinct target classes (need 2..=20 for classification)",
            distinct_labels.len()
        ));
    }

    let content = csv_lines.join("\n") + "\n";
    fs::write(out_path, &content)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;

    // Strict Tier-0 verification: must load cleanly via Dataset::from_csv!
    Dataset::from_csv(out_path, 42)?;

    Ok(FetchedDataset {
        dataset_id: dataset_id.to_string(),
        source_url: format!("https://huggingface.co/datasets/{dataset_id}"),
        config: config.to_string(),
        split: split.to_string(),
        kind: DatasetDownloadKind::TabularCsv,
        local_path: out_path.to_path_buf(),
        row_count: valid_rows,
        feature_columns: feature_cols.iter().map(|f| f.name.clone()).collect(),
        dropped_id_columns,
        target_column: Some(target_col.name.clone()),
        char_count: content.len(),
    })
}

fn materialize_text_corpus(
    dataset_id: &str,
    config: &str,
    split: &str,
    schemas: &[FeatureSchema],
    row_objs: &[String],
    out_path: &Path,
) -> Result<FetchedDataset, String> {
    let text_col = schemas
        .iter()
        .find(|s| {
            let low = s.name.to_ascii_lowercase();
            s.is_string && matches!(low.as_str(), "text" | "story" | "content" | "sentence" | "document")
        })
        .or_else(|| schemas.iter().find(|s| s.is_string))
        .ok_or_else(|| format!("dataset '{dataset_id}' has no string text column"))?;

    let mut corpus = String::new();
    let mut rows_used = 0usize;
    let max_chars = 14_000usize;

    for row_json in row_objs {
        let Some(txt) = extract_json_string_for_key(row_json, &text_col.name) else {
            continue;
        };
        let cleaned: String = txt
            .chars()
            .filter(|&c| c.is_ascii_graphic() || c == ' ' || c == '\n')
            .collect();
        let trimmed = cleaned.trim();
        if trimmed.len() < 12 {
            continue;
        }
        corpus.push_str(trimmed);
        corpus.push('\n');
        rows_used += 1;
        if corpus.len() >= max_chars {
            break;
        }
    }

    if corpus.len() < 400 {
        return Err(format!(
            "dataset '{dataset_id}' yielded only {} usable chars (need >= 400)",
            corpus.len()
        ));
    }

    fs::write(out_path, &corpus)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;

    // Strict Tier-0 verification: must load cleanly via TextCorpus::from_file!
    TextCorpus::from_file(out_path)?;

    Ok(FetchedDataset {
        dataset_id: dataset_id.to_string(),
        source_url: format!("https://huggingface.co/datasets/{dataset_id}"),
        config: config.to_string(),
        split: split.to_string(),
        kind: DatasetDownloadKind::TextCorpus,
        local_path: out_path.to_path_buf(),
        row_count: rows_used,
        feature_columns: vec![text_col.name.clone()],
        dropped_id_columns: Vec::new(),
        target_column: None,
        char_count: corpus.len(),
    })
}

fn extract_numeric_or_bool(row_json: &str, key: &str) -> Option<f64> {
    if let Some(num) = extract_json_number_for_key(row_json, key) {
        return Some(num);
    }
    let pattern = format!("\"{key}\"");
    let pos = row_json.find(&pattern)?;
    let rest = row_json[pos + pattern.len()..].trim_start().strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(1.0)
    } else if rest.starts_with("false") {
        Some(0.0)
    } else {
        None
    }
}

fn extract_label_string(row_json: &str, key: &str) -> Option<String> {
    if let Some(s) = extract_json_string_for_key(row_json, key) {
        return Some(s);
    }
    if let Some(n) = extract_json_number_for_key(row_json, key) {
        if (n - n.round()).abs() < 1e-9 {
            return Some(format!("class_{}", n.round() as i64));
        }
        return Some(format!("{n:.3}"));
    }
    let pattern = format!("\"{key}\"");
    let pos = row_json.find(&pattern)?;
    let rest = row_json[pos + pattern.len()..].trim_start().strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some("true".to_string())
    } else if rest.starts_with("false") {
        Some("false".to_string())
    } else {
        None
    }
}

fn sanitize_filename(id: &str) -> String {
    id.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .collect()
}

/// Locates the `kaggle` CLI executable on `PATH` or in standard local bin locations.
pub fn find_kaggle_cli() -> Option<PathBuf> {
    if let Ok(out) = Command::new("kaggle").arg("--version").output() {
        if out.status.success() {
            return Some(PathBuf::from("kaggle"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let candidate = PathBuf::from(home).join(".local/bin/kaggle");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let usr_local = PathBuf::from("/usr/local/bin/kaggle");
    if usr_local.is_file() {
        return Some(usr_local);
    }
    None
}

/// Searches public Kaggle Datasets via `kaggle datasets list --format json`.
pub fn search_kaggle_datasets(
    query: &str,
    file_type: Option<&str>,
    max_results: usize,
) -> Result<Vec<KaggleDatasetInfo>, String> {
    let kaggle = find_kaggle_cli()
        .ok_or_else(|| "kaggle CLI not found (install via `uv tool install --with six kaggle`)".to_string())?;
    let page_size = max_results.clamp(1, 20).to_string();
    let mut cmd = Command::new(&kaggle);
    cmd.args(["datasets", "list", "--format", "json", "--page-size", &page_size]);
    if let Some(ft) = file_type {
        cmd.args(["--file-type", ft]);
    }
    let sanitized_query: String = query
        .split_whitespace()
        .map(|tok| tok.trim_start_matches('-'))
        .filter(|tok| !tok.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if !sanitized_query.is_empty() {
        cmd.args(["-s", &sanitized_query]);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run kaggle datasets list: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "kaggle datasets list failed: {} {}",
            stderr.trim(),
            stdout.trim()
        ));
    }
    let body = String::from_utf8_lossy(&out.stdout);
    let mut items = parse_kaggle_datasets_json(&body);
    items.truncate(max_results);
    Ok(items)
}

pub fn parse_kaggle_datasets_json(raw: &str) -> Vec<KaggleDatasetInfo> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    for obj in split_top_level_objects(inner) {
        let Some(ref_id) = extract_json_string_for_key(obj, "ref") else {
            continue;
        };
        if !ref_id.contains('/') {
            continue;
        }
        let title = extract_json_string_for_key(obj, "title").unwrap_or_else(|| ref_id.clone());
        let size_bytes = extract_json_number_for_key(obj, "size").unwrap_or(0.0).max(0.0) as u64;
        let downloads = extract_json_number_for_key(obj, "downloadCount")
            .unwrap_or(0.0)
            .max(0.0) as u64;
        let votes = extract_json_number_for_key(obj, "voteCount")
            .unwrap_or(0.0)
            .max(0.0) as u64;
        let usability = extract_json_number_for_key(obj, "usabilityRating").unwrap_or(0.0);
        out.push(KaggleDatasetInfo {
            ref_id,
            title,
            size_bytes,
            downloads,
            votes,
            usability,
        });
    }
    out
}

/// Automatically discovers a matching public Kaggle dataset slug (`owner/name`)
/// suitable for local download or direct `/kaggle/input/<slug>` GPU mounting.
pub fn auto_discover_kaggle_dataset_ref(
    request: &str,
    kind: DatasetDownloadKind,
    dossier: Option<&ResearchDossier>,
) -> Result<String, String> {
    let low = request.to_ascii_lowercase();

    // 1. High-signal curated Kaggle datasets for classic topics.
    if kind == DatasetDownloadKind::TabularCsv {
        if low.contains("heart") || low.contains("cardiac") {
            return Ok("andrewmvd/heart-failure-clinical-data".to_string());
        }
        if low.contains("iris") || low.contains("flower") {
            return Ok("uciml/iris".to_string());
        }
        if low.contains("cancer") || low.contains("tumor") || low.contains("breast") {
            return Ok("uciml/breast-cancer-wisconsin-data".to_string());
        }
        if low.contains("diabetes") {
            return Ok("uciml/pima-indians-diabetes-database".to_string());
        }
        if low.contains("wine") {
            return Ok("uciml/red-wine-quality-cortez-et-al-2009".to_string());
        }
    }

    // 2. Live Kaggle datasets already captured in the ResearchDossier.
    if let Some(d) = dossier {
        if let Some(best) = d
            .kaggle_datasets
            .iter()
            .find(|k| k.size_bytes > 0 && k.size_bytes <= 250_000_000 && k.usability >= 0.5)
        {
            return Ok(best.ref_id.clone());
        }
    }

    // 3. Live search via `kaggle datasets list`.
    let q_words: Vec<&str> = request
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| {
            let l = w.to_ascii_lowercase();
            l.len() >= 3
                && !matches!(
                    l.as_str(),
                    "build" | "create" | "make" | "train" | "model" | "kaggle" | "gpu" | "using"
                        | "with" | "for" | "the" | "and" | "from" | "moe" | "mlp" | "conv1d"
                        | "transformer" | "neural" | "network" | "pytorch" | "swarm"
                )
        })
        .take(2)
        .collect();
    let search_q = if q_words.is_empty() {
        match kind {
            DatasetDownloadKind::TabularCsv => "heart failure".to_string(),
            DatasetDownloadKind::TextCorpus => "tiny shakespeare".to_string(),
        }
    } else {
        q_words.join(" ")
    };

    let ft = match kind {
        DatasetDownloadKind::TabularCsv => Some("csv"),
        DatasetDownloadKind::TextCorpus => None,
    };
    if let Ok(list) = search_kaggle_datasets(&search_q, ft, 8) {
        if let Some(best) = list
            .iter()
            .find(|k| k.size_bytes > 0 && k.size_bytes <= 250_000_000 && k.usability >= 0.5)
            .or_else(|| list.first())
        {
            return Ok(best.ref_id.clone());
        }
    }

    match kind {
        DatasetDownloadKind::TabularCsv => Ok("andrewmvd/heart-failure-clinical-data".to_string()),
        DatasetDownloadKind::TextCorpus => {
            Err("no matching Kaggle text dataset discovered (try --kaggle-dataset owner/slug or --hf-dataset)".to_string())
        }
    }
}

/// Downloads a Kaggle dataset (`owner/slug`) via `kaggle datasets download --unzip`,
/// applies Tier-0 data hygiene (drops IDs, encodes categoricals), and validates locally.
pub fn fetch_kaggle_dataset_to_local(
    dataset_ref: &str,
    kind: DatasetDownloadKind,
    max_rows: usize,
    cache_dir: &Path,
) -> Result<FetchedDataset, String> {
    let kaggle = find_kaggle_cli()
        .ok_or_else(|| "kaggle CLI not found (install via `uv tool install --with six kaggle`)".to_string())?;
    let safe = sanitize_filename(dataset_ref);
    let raw_dir = cache_dir.join(format!("kaggle_raw_{safe}"));
    let _ = fs::remove_dir_all(&raw_dir);
    fs::create_dir_all(&raw_dir)
        .map_err(|e| format!("failed to create '{}': {e}", raw_dir.display()))?;

    let out = Command::new(&kaggle)
        .args(["datasets", "download", dataset_ref, "-p"])
        .arg(&raw_dir)
        .args(["--unzip", "--force", "--quiet"])
        .output()
        .map_err(|e| format!("failed to invoke kaggle datasets download: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "kaggle datasets download '{dataset_ref}' failed: {} {}",
            stderr.trim(),
            stdout.trim()
        ));
    }

    let mut files = Vec::new();
    collect_files_recursive(&raw_dir, &mut files);
    if files.is_empty() {
        return Err(format!("kaggle dataset '{dataset_ref}' extracted 0 files"));
    }

    match kind {
        DatasetDownloadKind::TabularCsv => {
            let mut csvs: Vec<PathBuf> = files
                .into_iter()
                .filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("csv"))
                        .unwrap_or(false)
                })
                .collect();
            csvs.sort_by_key(|p| {
                std::cmp::Reverse(fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            });
            let src_csv = csvs
                .first()
                .ok_or_else(|| format!("kaggle dataset '{dataset_ref}' contains no .csv file"))?;
            let out_path = cache_dir.join(format!("kaggle_{safe}.csv"));
            clean_raw_csv_to_tier0(dataset_ref, src_csv, max_rows, &out_path)
        }
        DatasetDownloadKind::TextCorpus => {
            let out_path = cache_dir.join(format!("kaggle_{safe}.txt"));
            extract_raw_text_to_tier0(dataset_ref, &files, &out_path)
        }
    }
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files_recursive(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

/// Cleans a raw Kaggle CSV into a strictly Tier-0 validated numeric-features + target CSV.
/// Drops monotonic ID leakage columns and deterministically encodes low-cardinality categoricals.
pub fn clean_raw_csv_to_tier0(
    dataset_ref: &str,
    src_csv: &Path,
    max_rows: usize,
    out_path: &Path,
) -> Result<FetchedDataset, String> {
    let raw = fs::read_to_string(src_csv)
        .map_err(|e| format!("failed to read '{}': {e}", src_csv.display()))?;
    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or("CSV has no header row")?;
    let headers: Vec<String> = parse_csv_line(header_line)
        .into_iter()
        .map(|h| h.trim_start_matches('\u{feff}').trim().to_string())
        .collect();
    if headers.len() < 3 {
        return Err(format!(
            "CSV '{}' has only {} columns (need >= 3)",
            src_csv.display(),
            headers.len()
        ));
    }

    let row_cap = max_rows.clamp(40, 5000);
    let mut parsed_rows: Vec<Vec<String>> = Vec::new();
    for line in lines {
        let cols = parse_csv_line(line);
        if cols.len() == headers.len() {
            parsed_rows.push(cols);
            if parsed_rows.len() >= row_cap {
                break;
            }
        }
    }
    if parsed_rows.len() < 24 {
        return Err(format!(
            "CSV '{}' has only {} usable rows (need >= 24)",
            src_csv.display(),
            parsed_rows.len()
        ));
    }

    let dropped_id_columns: Vec<String> = headers
        .iter()
        .filter(|h| is_id_column(h))
        .cloned()
        .collect();
    let usable_idxs: Vec<usize> = (0..headers.len())
        .filter(|&i| !is_id_column(&headers[i]))
        .collect();

    // Pick target column: last named likely target -> last column with 2..=20 unique values -> last usable column.
    let target_idx = usable_idxs
        .iter()
        .rev()
        .copied()
        .find(|&i| is_likely_target_name(&headers[i]))
        .or_else(|| {
            usable_idxs.iter().rev().copied().find(|&i| {
                let uniq: HashSet<&str> = parsed_rows.iter().map(|r| r[i].as_str()).collect();
                (2..=20).contains(&uniq.len())
            })
        })
        .or_else(|| usable_idxs.last().copied())
        .ok_or("no usable target column in CSV")?;

    // Inspect each feature column: numeric, bool, or low-cardinality categorical (<= 24 unique).
    enum ColEncoding {
        Numeric,
        Categorical(HashMap<String, f64>),
    }
    let mut feat_cols: Vec<(usize, String, ColEncoding)> = Vec::new();
    for &idx in &usable_idxs {
        if idx == target_idx {
            continue;
        }
        let non_empty: Vec<&str> = parsed_rows
            .iter()
            .map(|r| r[idx].trim())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("na") && !s.eq_ignore_ascii_case("nan"))
            .collect();
        if non_empty.len() * 2 < parsed_rows.len() {
            continue;
        }
        let numeric_ok = non_empty.iter().filter(|s| parse_num_or_bool(s).is_some()).count();
        if numeric_ok * 10 >= non_empty.len() * 9 {
            feat_cols.push((idx, headers[idx].clone(), ColEncoding::Numeric));
        } else {
            let mut uniq: Vec<String> = non_empty
                .iter()
                .map(|s| s.to_string())
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            uniq.sort();
            if (2..=24).contains(&uniq.len()) {
                let map: HashMap<String, f64> = uniq
                    .into_iter()
                    .enumerate()
                    .map(|(k, v)| (v, k as f64))
                    .collect();
                feat_cols.push((idx, headers[idx].clone(), ColEncoding::Categorical(map)));
            }
        }
    }

    if feat_cols.len() < 2 {
        return Err(format!(
            "CSV '{}' yielded fewer than 2 encodable feature columns (found {})",
            src_csv.display(),
            feat_cols.len()
        ));
    }

    let mut out_lines = Vec::with_capacity(parsed_rows.len() + 1);
    let mut out_header: Vec<String> = feat_cols.iter().map(|(_, n, _)| n.replace(',', "_")).collect();
    out_header.push(headers[target_idx].replace(',', "_"));
    out_lines.push(out_header.join(","));

    let mut distinct_labels = HashSet::new();
    let mut valid_rows = 0usize;
    for row in &parsed_rows {
        let mut vals = Vec::with_capacity(feat_cols.len() + 1);
        let mut ok = true;
        for (idx, _, enc) in &feat_cols {
            let cell = row[*idx].trim();
            let num = match enc {
                ColEncoding::Numeric => parse_num_or_bool(cell),
                ColEncoding::Categorical(map) => map.get(cell).copied(),
            };
            if let Some(v) = num {
                vals.push(format!("{v:.6}"));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let lbl = row[target_idx].trim().replace(',', "_");
        if lbl.is_empty() {
            continue;
        }
        distinct_labels.insert(lbl.clone());
        vals.push(lbl);
        out_lines.push(vals.join(","));
        valid_rows += 1;
    }

    if valid_rows < 24 {
        return Err(format!(
            "Kaggle CSV '{}' yielded only {valid_rows} clean rows (need >= 24)",
            dataset_ref
        ));
    }
    if distinct_labels.len() < 2 || distinct_labels.len() > 20 {
        return Err(format!(
            "Kaggle CSV '{}' target '{}' has {} distinct classes (need 2..=20)",
            dataset_ref,
            headers[target_idx],
            distinct_labels.len()
        ));
    }

    let content = out_lines.join("\n") + "\n";
    fs::write(out_path, &content)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    Dataset::from_csv(out_path, 42)?;

    Ok(FetchedDataset {
        dataset_id: dataset_ref.to_string(),
        source_url: format!("https://www.kaggle.com/datasets/{dataset_ref}"),
        config: "kaggle".to_string(),
        split: src_csv
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("data.csv")
            .to_string(),
        kind: DatasetDownloadKind::TabularCsv,
        local_path: out_path.to_path_buf(),
        row_count: valid_rows,
        feature_columns: feat_cols.into_iter().map(|(_, n, _)| n).collect(),
        dropped_id_columns,
        target_column: Some(headers[target_idx].clone()),
        char_count: content.len(),
    })
}

fn parse_num_or_bool(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        if v.is_finite() {
            return Some(v);
        }
    }
    let low = s.to_ascii_lowercase();
    match low.as_str() {
        "true" | "yes" | "y" => Some(1.0),
        "false" | "no" | "n" => Some(0.0),
        _ => None,
    }
}

fn extract_raw_text_to_tier0(
    dataset_ref: &str,
    files: &[PathBuf],
    out_path: &Path,
) -> Result<FetchedDataset, String> {
    let mut corpus = String::new();
    let max_chars = 16_000usize;
    let mut rows_used = 0usize;
    let mut picked_file = String::new();

    // Prefer .txt / .md files first.
    for p in files {
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "txt" || ext == "md" {
            if let Ok(raw) = fs::read_to_string(p) {
                picked_file = p.file_name().and_then(|n| n.to_str()).unwrap_or("text.txt").to_string();
                for line in raw.lines() {
                    let clean: String = line
                        .chars()
                        .filter(|&c| c.is_ascii_graphic() || c == ' ')
                        .collect();
                    let t = clean.trim();
                    if t.len() >= 8 {
                        corpus.push_str(t);
                        corpus.push('\n');
                        rows_used += 1;
                        if corpus.len() >= max_chars {
                            break;
                        }
                    }
                }
                if corpus.len() >= 400 {
                    break;
                }
            }
        }
    }

    // Fallback: extract longest string column from a CSV file.
    if corpus.len() < 400 {
        for p in files {
            if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("csv")).unwrap_or(false) {
                if let Ok(raw) = fs::read_to_string(p) {
                    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
                    let Some(hdr) = lines.next() else { continue };
                    let hcols = parse_csv_line(hdr);
                    let sample: Vec<Vec<String>> = lines.take(400).map(parse_csv_line).collect();
                    if sample.is_empty() {
                        continue;
                    }
                    let best_col = (0..hcols.len())
                        .max_by_key(|&c| {
                            sample
                                .iter()
                                .filter_map(|r| r.get(c))
                                .map(|s| s.len())
                                .sum::<usize>()
                        })
                        .unwrap_or(0);
                    picked_file = p.file_name().and_then(|n| n.to_str()).unwrap_or("data.csv").to_string();
                    for r in &sample {
                        if let Some(cell) = r.get(best_col) {
                            let clean: String = cell
                                .chars()
                                .filter(|&c| c.is_ascii_graphic() || c == ' ')
                                .collect();
                            let t = clean.trim();
                            if t.len() >= 12 {
                                corpus.push_str(t);
                                corpus.push('\n');
                                rows_used += 1;
                                if corpus.len() >= max_chars {
                                    break;
                                }
                            }
                        }
                    }
                    if corpus.len() >= 400 {
                        break;
                    }
                }
            }
        }
    }

    if corpus.len() < 400 {
        return Err(format!(
            "Kaggle dataset '{dataset_ref}' yielded only {} usable text chars (need >= 400)",
            corpus.len()
        ));
    }

    fs::write(out_path, &corpus)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    TextCorpus::from_file(out_path)?;

    Ok(FetchedDataset {
        dataset_id: dataset_ref.to_string(),
        source_url: format!("https://www.kaggle.com/datasets/{dataset_ref}"),
        config: "kaggle".to_string(),
        split: picked_file,
        kind: DatasetDownloadKind::TextCorpus,
        local_path: out_path.to_path_buf(),
        row_count: rows_used,
        feature_columns: vec!["text".to_string()],
        dropped_id_columns: Vec::new(),
        target_column: None,
        char_count: corpus.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabular_materializer_drops_id_column_and_builds_valid_csv() {
        let schemas = vec![
            FeatureSchema { name: "Id".into(), is_numeric: true, is_bool: false, is_class_label: false, is_string: false },
            FeatureSchema { name: "SepalLength".into(), is_numeric: true, is_bool: false, is_class_label: false, is_string: false },
            FeatureSchema { name: "PetalLength".into(), is_numeric: true, is_bool: false, is_class_label: false, is_string: false },
            FeatureSchema { name: "Species".into(), is_numeric: false, is_bool: false, is_class_label: false, is_string: true },
        ];
        let mut rows = Vec::new();
        for i in 0..30 {
            let sp = if i % 2 == 0 { "setosa" } else { "versicolor" };
            rows.push(format!(
                "{{\"Id\":{},\"SepalLength\":{:.2},\"PetalLength\":{:.2},\"Species\":\"{sp}\"}}",
                i + 1,
                4.5 + (i % 5) as f64 * 0.4,
                1.2 + (i % 2) as f64 * 2.5
            ));
        }
        let tmp = std::env::temp_dir().join("swarm_sort_datahub_test.csv");
        let fetched = materialize_tabular_csv("test/iris", "default", "train", &schemas, &rows, &tmp)
            .expect("should materialize valid CSV");
        let _ = fs::remove_file(&tmp);

        assert_eq!(fetched.dropped_id_columns, vec!["Id"]);
        assert_eq!(fetched.feature_columns, vec!["SepalLength", "PetalLength"]);
        assert_eq!(fetched.target_column.as_deref(), Some("Species"));
        assert_eq!(fetched.row_count, 30);
    }

    #[test]
    fn parse_kaggle_datasets_json_extracts_metadata() {
        let sample = r#"[
            {"ref": "andrewmvd/heart-failure-clinical-data", "title": "Heart Failure Prediction", "size": 4067, "downloadCount": 190542, "voteCount": 2531, "usabilityRating": 1},
            {"ref": "fedesoriano/heart-failure-prediction", "title": "Heart Failure Dataset", "size": 8762, "downloadCount": 291712, "voteCount": 3303, "usabilityRating": 0.95}
        ]"#;
        let parsed = parse_kaggle_datasets_json(sample);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].ref_id, "andrewmvd/heart-failure-clinical-data");
        assert_eq!(parsed[0].downloads, 190542);
        assert!((parsed[1].usability - 0.95).abs() < 1e-6);
    }

    #[test]
    fn clean_raw_csv_encodes_categoricals_and_drops_id() {
        let mut csv = String::from("patient_id,age,sex,chest_pain,DEATH_EVENT\n");
        for i in 0..32 {
            let sex = if i % 2 == 0 { "M" } else { "F" };
            let cp = match i % 3 {
                0 => "ATA",
                1 => "NAP",
                _ => "ASY",
            };
            let death = if i % 2 == 0 { 0 } else { 1 };
            csv.push_str(&format!("{},{},{},{},{}\n", i + 1, 45 + (i % 20), sex, cp, death));
        }
        let src = std::env::temp_dir().join("swarm_sort_kaggle_raw_test.csv");
        let out = std::env::temp_dir().join("swarm_sort_kaggle_clean_test.csv");
        fs::write(&src, csv).unwrap();
        let fetched = clean_raw_csv_to_tier0("owner/heart-test", &src, 100, &out)
            .expect("should clean raw kaggle csv");
        let _ = fs::remove_file(&src);
        let _ = fs::remove_file(&out);

        assert_eq!(fetched.dropped_id_columns, vec!["patient_id"]);
        assert_eq!(fetched.feature_columns, vec!["age", "sex", "chest_pain"]);
        assert_eq!(fetched.target_column.as_deref(), Some("DEATH_EVENT"));
        assert_eq!(fetched.row_count, 32);
    }
}
