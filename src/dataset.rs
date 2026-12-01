//! Real non-linear benchmark datasets with strict Train / Validation / Test splits.
//!
//! Validation is used exclusively by the Critic and Researcher during Swarm Sort.
//! Test is held out completely until final evaluation of the winning AI model.

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskKind {
    /// 3-class tightly-wound interlocking 2D spirals (~1.5 turns).
    /// Linear and tiny shallow models fail; requires genuine depth/width + tuning.
    Spirals,
    /// 5-bit nonlinear parity + majority classification (4 classes: parity * 2 + majority).
    BitLogic,
}

impl TaskKind {
    pub fn from_str(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "spirals" => Ok(Self::Spirals),
            "bitlogic" | "bit-logic" | "bits" => Ok(Self::BitLogic),
            other => Err(format!(
                "unknown task '{other}' (expected 'spirals' or 'bitlogic')"
            )),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Spirals => "spirals",
            Self::BitLogic => "bitlogic",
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
    pub name: &'static str,
    pub input_dim: usize,
    pub num_classes: usize,
    pub train: Vec<Sample>,
    pub val: Vec<Sample>,
    pub test: Vec<Sample>,
}

impl Dataset {
    pub fn generate(kind: TaskKind, seed: u64) -> Self {
        match kind {
            TaskKind::Spirals => generate_spirals(seed),
            TaskKind::BitLogic => generate_bit_logic(seed),
        }
    }
}

/// Generates a challenging 3-class interlocking spiral dataset (~1.5 full windings).
/// A tiny 6-neuron single-layer network struggles (~55-70%), while a multi-layer /
/// well-built Swarm Sort model can reach >90% held-out test accuracy.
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

    Dataset {
        name: "3-Class Interlocking Spirals (1.5 Turns)",
        input_dim: 2,
        num_classes,
        train,
        val,
        test,
    }
}

/// Generates a 5-bit nonlinear bit-logic benchmark:
/// Inputs are 5 noisy continuous bits in {-1, +1} + Gaussian noise.
/// Class = (5-bit XOR parity) * 2 + (popcount >= 3 ? 1 : 0), yielding 4 classes.
/// 5-bit XOR parity is famously difficult for shallow fixed-size networks.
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

    Dataset {
        name: "5-Bit Parity + Majority Logic",
        input_dim: 5,
        num_classes: 4,
        train,
        val,
        test,
    }
}
