//! Public Dataset Discovery & Auto-Loader (`v0.4`):
//! Discovers, downloads, schema-validates, and caches real open datasets from
//! Hugging Face Datasets Server (`datasets-server.huggingface.co`) into clean
//! local `.csv` (tabular classification) or `.txt` (language model corpus) files.
//!
//! Tier-0 Data Hygiene:
//!   - Automatically skips gated/disabled datasets
//!   - Automatically drops monotonic row-ID leakage columns (`Id`, `id`, `index`)
//!   - Strictly validates every downloaded file through `Dataset::from_csv` or `TextCorpus::from_file`

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::dataset::{Dataset, TextCorpus};
use crate::model::{extract_json_bracket_section, split_top_level_objects};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key};
use crate::research_web::{http_get_public, url_encode, ResearchDossier};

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

    let mut errors = Vec::new();
    for ds_id in &candidates {
        match fetch_hf_dataset_to_local(ds_id, kind, max_rows, cache_dir, timeout_secs) {
            Ok(fetched) => return Ok(fetched),
            Err(e) => errors.push(format!("{ds_id}: {e}")),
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
        "id" | "row_id" | "index" | "unnamed: 0" | "idx" | "uid" | "sample_id"
    )
}

fn is_likely_target_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    low == "label"
        || low == "target"
        || low == "class"
        || low == "species"
        || low == "status"
        || low == "diagnosis"
        || low == "outcome"
        || low == "category"
        || low.starts_with("is_")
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
}
