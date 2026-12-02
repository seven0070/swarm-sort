//! Real benchmark datasets, custom CSV tabular loader (zero-leakage train-only
//! z-score normalization), 1D waveform signal benchmark, and character-level
//! TextCorpus loader for the Causal Transformer Language Model.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::rng::Rng;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskKind {
    /// 3-class tightly-wound interlocking 2D spirals (~1.5 turns).
    Spirals,
    /// 5-bit nonlinear parity + majority classification (4 classes).
    BitLogic,
    /// 4-class 1D waveform signal classification (16-step time series: sine/square/chirp/impulse).
    Waveforms,
    /// User-supplied tabular CSV (last column = class label, earlier columns = numeric features).
    Csv(String),
}

impl TaskKind {
    pub fn from_str(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "spirals" => Ok(Self::Spirals),
            "bitlogic" | "bit-logic" | "bits" => Ok(Self::BitLogic),
            "waveforms" | "signals" | "conv" => Ok(Self::Waveforms),
            other => {
                if Path::new(name).exists() || other.ends_with(".csv") {
                    Ok(Self::Csv(name.to_string()))
                } else {
                    Err(format!(
                        "unknown task '{name}' (expected 'spirals', 'bitlogic', 'waveforms', or a .csv path)"
                    ))
                }
            }
        }
    }

    pub fn name(&self) -> String {
        match self {
            Self::Spirals => "spirals".to_string(),
            Self::BitLogic => "bitlogic".to_string(),
            Self::Waveforms => "waveforms".to_string(),
            Self::Csv(p) => format!("csv:{p}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sample {
    pub features: Vec<f64>,
    pub label: usize,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    pub name: String,
    pub input_dim: usize,
    pub num_classes: usize,
    pub class_names: Vec<String>,
    /// Feature normalization fitted strictly on the Train split.
    pub norm_mean: Vec<f64>,
    pub norm_std: Vec<f64>,
    pub train: Vec<Sample>,
    pub val: Vec<Sample>,
    pub test: Vec<Sample>,
}

impl Dataset {
    pub fn generate(kind: TaskKind, seed: u64) -> Self {
        match kind {
            TaskKind::Spirals => generate_spirals(seed),
            TaskKind::BitLogic => generate_bit_logic(seed),
            TaskKind::Waveforms => generate_waveforms(seed),
            TaskKind::Csv(path) => Self::from_csv(Path::new(&path), seed)
                .unwrap_or_else(|e| panic!("failed to load CSV '{path}': {e}")),
        }
    }

    pub fn load(kind: &TaskKind, seed: u64) -> Result<Self, String> {
        match kind {
            TaskKind::Spirals => Ok(generate_spirals(seed)),
            TaskKind::BitLogic => Ok(generate_bit_logic(seed)),
            TaskKind::Waveforms => Ok(generate_waveforms(seed)),
            TaskKind::Csv(path) => Self::from_csv(Path::new(path), seed),
        }
    }

    /// Loads a tabular CSV file where columns `0..N-1` are numeric features and the
    /// last column is a categorical or integer class label. Fits z-score normalization
    /// strictly on the 60% Train split so Validation and Test never leak statistics.
    pub fn from_csv(path: &Path, seed: u64) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("could not read '{}': {e}", path.display()))?;

        let mut rows: Vec<(Vec<f64>, String)> = Vec::new();
        let mut expected_cols: Option<usize> = None;

        for (line_idx, raw_line) in raw.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 2 {
                continue;
            }
            let feat_parts = &parts[..parts.len() - 1];
            let parsed_feats: Result<Vec<f64>, _> =
                feat_parts.iter().map(|s| s.parse::<f64>()).collect();

            match parsed_feats {
                Ok(feats) if feats.iter().all(|v| v.is_finite()) => {
                    if let Some(cols) = expected_cols {
                        if feats.len() != cols {
                            return Err(format!(
                                "line {}: expected {cols} feature columns, found {}",
                                line_idx + 1,
                                feats.len()
                            ));
                        }
                    } else {
                        expected_cols = Some(feats.len());
                    }
                    let label_str = parts[parts.len() - 1].trim_matches('"').to_string();
                    rows.push((feats, label_str));
                }
                _ => {
                    // Auto-skip header row on line 0.
                    if line_idx == 0 {
                        continue;
                    }
                    return Err(format!("line {}: non-numeric feature value", line_idx + 1));
                }
            }
        }

        if rows.len() < 12 {
            return Err(format!(
                "CSV '{}' has only {} valid rows (need at least 12 for train/val/test)",
                path.display(),
                rows.len()
            ));
        }

        let input_dim = expected_cols.ok_or("no numeric feature columns found")?;
        let mut label_map: HashMap<String, usize> = HashMap::new();
        let mut class_names: Vec<String> = Vec::new();
        for (_, lbl) in &rows {
            if !label_map.contains_key(lbl) {
                let id = class_names.len();
                label_map.insert(lbl.clone(), id);
                class_names.push(lbl.clone());
            }
        }
        if class_names.len() < 2 {
            return Err("CSV must contain at least 2 distinct class labels".to_string());
        }

        let mut all: Vec<Sample> = rows
            .into_iter()
            .map(|(features, lbl)| Sample {
                features,
                label: label_map[&lbl],
            })
            .collect();

        let mut rng = Rng::new(seed ^ 0xC500_DA7A);
        rng.shuffle(&mut all);

        let n = all.len();
        let train_end = ((n * 60) / 100).max(2);
        let val_end = ((n * 80) / 100).max(train_end + 1).min(n - 1);

        let mut test = all.split_off(val_end);
        let mut val = all.split_off(train_end);
        let mut train = all;

        // Fit z-score normalization ONLY on train split with explicit finiteness guards.
        let mut norm_mean = vec![0.0; input_dim];
        for s in &train {
            for i in 0..input_dim {
                norm_mean[i] += s.features[i];
            }
        }
        for (i, m) in norm_mean.iter_mut().enumerate() {
            *m /= train.len() as f64;
            if !m.is_finite() {
                return Err(format!("CSV feature column {i} produced non-finite mean"));
            }
        }
        let mut norm_std = vec![0.0; input_dim];
        for s in &train {
            for i in 0..input_dim {
                let d = s.features[i] - norm_mean[i];
                let sq = d * d;
                if !sq.is_finite() {
                    return Err(format!("CSV feature column {i} overflowed variance calculation"));
                }
                norm_std[i] += sq;
            }
        }
        for (i, sd) in norm_std.iter_mut().enumerate() {
            let var = *sd / train.len() as f64;
            if !var.is_finite() || var < 0.0 {
                return Err(format!("CSV feature column {i} produced non-finite variance"));
            }
            let v = var.sqrt();
            *sd = if !v.is_finite() || v < 1e-6 { 1.0 } else { v };
        }

        let apply_norm = |samples: &mut [Sample]| -> Result<(), String> {
            for s in samples {
                for i in 0..input_dim {
                    let scaled = (s.features[i] - norm_mean[i]) / norm_std[i];
                    if !scaled.is_finite() {
                        return Err(format!("CSV normalization produced non-finite value in column {i}"));
                    }
                    s.features[i] = scaled;
                }
            }
            Ok(())
        };
        apply_norm(&mut train)?;
        apply_norm(&mut val)?;
        apply_norm(&mut test)?;

        Ok(Self {
            name: format!("CSV Dataset ({})", path.display()),
            input_dim,
            num_classes: class_names.len(),
            class_names,
            norm_mean,
            norm_std,
            train,
            val,
            test,
        })
    }
}

fn identity_norm(dim: usize) -> (Vec<f64>, Vec<f64>) {
    (vec![0.0; dim], vec![1.0; dim])
}

/// Challenging 3-class interlocking spiral dataset (~1.5 full windings).
fn generate_spirals(seed: u64) -> Dataset {
    let mut rng = Rng::new(seed ^ 0x51A1_5001);
    let num_classes = 3usize;
    let points_per_class = 140usize;
    let mut all = Vec::with_capacity(num_classes * points_per_class);

    for class_idx in 0..num_classes {
        for i in 0..points_per_class {
            let r = (i as f64 + 1.0) / (points_per_class as f64);
            let base_theta =
                (class_idx as f64) * (2.0 * std::f64::consts::PI / num_classes as f64);
            let theta = base_theta + r * 9.0 + rng.normal() * 0.14;
            let x = r * theta.cos();
            let y = r * theta.sin();
            all.push(Sample {
                features: vec![x, y],
                label: class_idx,
            });
        }
    }

    rng.shuffle(&mut all);
    let n = all.len();
    let train_end = (n * 60) / 100;
    let val_end = (n * 80) / 100;

    let test = all.split_off(val_end);
    let val = all.split_off(train_end);
    let train = all;
    let (norm_mean, norm_std) = identity_norm(2);

    Dataset {
        name: "3-Class Interlocking Spirals (1.5 Turns)".to_string(),
        input_dim: 2,
        num_classes,
        class_names: vec![
            "spiral_0".to_string(),
            "spiral_1".to_string(),
            "spiral_2".to_string(),
        ],
        norm_mean,
        norm_std,
        train,
        val,
        test,
    }
}

/// 5-bit nonlinear parity + majority classification (4 classes).
fn generate_bit_logic(seed: u64) -> Dataset {
    let mut rng = Rng::new(seed ^ 0xB171_061C);
    let samples_per_pattern = 14usize;
    let mut all = Vec::with_capacity(32 * samples_per_pattern);

    for mask in 0u8..32u8 {
        let mut bits = [0u8; 5];
        for (i, b) in bits.iter_mut().enumerate() {
            *b = (mask >> i) & 1;
        }
        let parity = (bits[0] ^ bits[1] ^ bits[2] ^ bits[3] ^ bits[4]) as usize;
        let popcount = (bits[0] + bits[1] + bits[2] + bits[3] + bits[4]) as usize;
        let majority = usize::from(popcount >= 3);
        let label = parity * 2 + majority;

        for _ in 0..samples_per_pattern {
            let features = bits
                .iter()
                .map(|&b| {
                    let sign = if b == 1 { 1.0 } else { -1.0 };
                    sign + rng.normal() * 0.16
                })
                .collect();
            all.push(Sample { features, label });
        }
    }

    rng.shuffle(&mut all);
    let n = all.len();
    let train_end = (n * 60) / 100;
    let val_end = (n * 80) / 100;

    let test = all.split_off(val_end);
    let val = all.split_off(train_end);
    let train = all;
    let (norm_mean, norm_std) = identity_norm(5);

    Dataset {
        name: "5-Bit Parity + Majority Logic".to_string(),
        input_dim: 5,
        num_classes: 4,
        class_names: vec![
            "even_low".to_string(),
            "even_maj".to_string(),
            "odd_low".to_string(),
            "odd_maj".to_string(),
        ],
        norm_mean,
        norm_std,
        train,
        val,
        test,
    }
}

/// 4-class 1D phase-shifted waveform classification (16 time steps per sample):
/// Class 0: pure sine with random phase
/// Class 1: square wave with random phase
/// Class 2: rising frequency chirp
/// Class 3: localized impulse / double spike at random offset
/// Phase-shift invariance makes 1D Conv filters shine over plain MLPs.
fn generate_waveforms(seed: u64) -> Dataset {
    let mut rng = Rng::new(seed ^ 0xA1F0_1D00);
    let seq_len = 16usize;
    let per_class = 90usize;
    let mut all = Vec::with_capacity(4 * per_class);

    for class_idx in 0..4usize {
        for _ in 0..per_class {
            let phase = rng.uniform(0.0, 2.0 * std::f64::consts::PI);
            let spike_pos = rng.usize_range(seq_len - 2) + 1;
            let mut features = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let u = t as f64 / seq_len as f64;
                let base = match class_idx {
                    0 => (2.0 * std::f64::consts::PI * 2.0 * u + phase).sin(),
                    1 => {
                        let s = (2.0 * std::f64::consts::PI * 2.0 * u + phase).sin();
                        if s >= 0.0 { 1.0 } else { -1.0 }
                    }
                    2 => (2.0 * std::f64::consts::PI * (1.0 + 3.5 * u) * u + phase).sin(),
                    _ => {
                        if t == spike_pos {
                            1.8
                        } else if t == spike_pos + 1 {
                            -1.4
                        } else {
                            0.0
                        }
                    }
                };
                features.push(base + rng.normal() * 0.16);
            }
            all.push(Sample {
                features,
                label: class_idx,
            });
        }
    }

    rng.shuffle(&mut all);
    let n = all.len();
    let train_end = (n * 60) / 100;
    let val_end = (n * 80) / 100;
    let test = all.split_off(val_end);
    let val = all.split_off(train_end);
    let train = all;
    let (norm_mean, norm_std) = identity_norm(seq_len);

    Dataset {
        name: "4-Class Phase-Shifted 1D Waveforms".to_string(),
        input_dim: seq_len,
        num_classes: 4,
        class_names: vec![
            "sine".to_string(),
            "square".to_string(),
            "chirp".to_string(),
            "impulse".to_string(),
        ],
        norm_mean,
        norm_std,
        train,
        val,
        test,
    }
}

/// Character-level corpus with strict Train / Validation / Test token splits
/// for the native pure-Rust Causal Transformer Language Model.
#[derive(Clone, Debug)]
pub struct TextCorpus {
    pub name: String,
    pub vocab: Vec<char>,
    pub char_to_id: HashMap<char, usize>,
    pub train_tokens: Vec<usize>,
    pub val_tokens: Vec<usize>,
    pub test_tokens: Vec<usize>,
}

impl TextCorpus {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("could not read text corpus '{}': {e}", path.display()))?;
        Self::from_text(format!("Text Corpus ({})", path.display()), &text)
    }

    /// Clean structured built-in corpus used when the user requests a language model
    /// without specifying an external `--data` text file.
    pub fn builtin_sample() -> Self {
        let base = concat!(
            "swarm sort pairs research every bit and build stronger neural models.\n",
            "neon designs deeper residual layers while argon scans bit sensitivity.\n",
            "carbon trains hard examples fast and hydrogen audits validation loss.\n",
            "boron grafts winning weights across neighbors so better models rise.\n",
            "critic gates every update strictly on validation with zero regressions.\n",
            "even pairs run in parallel then odd pairs swap winners toward rank zero.\n",
            "when depth grows smoothly residual skips preserve learned knowledge.\n",
            "clean models generalize well on unseen test sequences and stay compact.\n",
        );
        let mut repeated = String::with_capacity(base.len() * 8);
        for _ in 0..8 {
            repeated.push_str(base);
        }
        Self::from_text("Built-in Swarm Architecture Corpus".to_string(), &repeated)
            .expect("built-in corpus is valid")
    }

    pub fn from_text(name: String, text: &str) -> Result<Self, String> {
        let chars: Vec<char> = text.chars().collect();
        if chars.len() < 120 {
            return Err(format!(
                "text corpus too short ({} chars; need at least 120)",
                chars.len()
            ));
        }

        let mut vocab: Vec<char> = Vec::new();
        let mut char_to_id: HashMap<char, usize> = HashMap::new();
        for &c in &chars {
            if !char_to_id.contains_key(&c) {
                let id = vocab.len();
                char_to_id.insert(c, id);
                vocab.push(c);
            }
        }
        // Keep deterministic sorted vocab ordering.
        vocab.sort_unstable();
        char_to_id.clear();
        for (i, &c) in vocab.iter().enumerate() {
            char_to_id.insert(c, i);
        }

        let tokens: Vec<usize> = chars.iter().map(|c| char_to_id[c]).collect();
        let n = tokens.len();
        let train_end = (n * 70) / 100;
        let val_end = (n * 85) / 100;

        Ok(Self {
            name,
            vocab,
            char_to_id,
            train_tokens: tokens[..train_end].to_vec(),
            val_tokens: tokens[train_end..val_end].to_vec(),
            test_tokens: tokens[val_end..].to_vec(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| self.char_to_id.get(&c).copied())
            .collect()
    }

    pub fn decode(&self, tokens: &[usize]) -> String {
        tokens
            .iter()
            .filter_map(|&id| self.vocab.get(id).copied())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_loader_normalizes_using_train_split_only() {
        let tmp = std::env::temp_dir().join("swarm_sort_test_csv.csv");
        let mut csv = String::from("f1,f2,label\n");
        for i in 0..30 {
            let x = i as f64;
            let y = (i % 3) as f64;
            let lbl = if i % 2 == 0 { "cat" } else { "dog" };
            csv.push_str(&format!("{x},{y},{lbl}\n"));
        }
        fs::write(&tmp, csv).unwrap();
        let ds = Dataset::from_csv(&tmp, 7).expect("csv should parse");
        let _ = fs::remove_file(&tmp);

        assert_eq!(ds.input_dim, 2);
        assert_eq!(ds.num_classes, 2);
        assert_eq!(ds.train.len() + ds.val.len() + ds.test.len(), 30);
        // Train mean after z-score normalization should be ~0.
        let m0: f64 = ds.train.iter().map(|s| s.features[0]).sum::<f64>() / ds.train.len() as f64;
        assert!(m0.abs() < 1e-9);
    }

    #[test]
    fn text_corpus_round_trips_encoding() {
        let corpus = TextCorpus::builtin_sample();
        assert!(corpus.vocab_size() >= 20);
        let ids = corpus.encode("swarm sort");
        assert_eq!(corpus.decode(&ids), "swarm sort");
    }
}
