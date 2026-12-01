//! Platonic Representation Alignment Engine (`v0.7`, inspired by *The Platonic
//! Representation Hypothesis*, arXiv:2405.07987).
//!
//! Provides exact, zero-dependency representation-alignment metrics and controlled
//! Teacher-vs-Student Platonic Distillation benchmarks:
//!   - [`linear_cka`]: Linear Centered Kernel Alignment (invariant to orthogonal
//!     rotations & isotropic scaling; works cleanly when `d_a != d_b`).
//!   - [`mutual_knn`]: Section 2.1 Mutual k-NN alignment on L2-normalized rows.
//!   - [`run_platonic_benchmark`]: Compares a larger Teacher against two compact
//!     same-parameter Students (`student_raw` vs. `student_platonic` trained with
//!     task CE + KL logit distillation + exact analytical CKA/Gram alignment) and
//!     reports accuracy, alignment, parameter compression, and reasoning efficiency
//!     (`acc / log10(params)`).

use std::cmp::Ordering;
use std::time::Instant;

use crate::dataset::Dataset;
use crate::model::{Activation, HyperParams, ModelFamily, NeuralModel};
use crate::providers::json_escape;
use crate::rng::Rng;

/// Column-centers a matrix `[n, d]` in place of copying, returning `None` if invalid.
fn center_columns(feats: &[Vec<f64>], n: usize) -> Option<(Vec<Vec<f64>>, usize)> {
    if n < 2 || feats.len() < n {
        return None;
    }
    let d = feats[0].len();
    if d == 0 {
        return None;
    }
    for row in &feats[..n] {
        if row.len() != d {
            return None;
        }
    }
    let mut means = vec![0.0; d];
    for row in &feats[..n] {
        for (c, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return None;
            }
            means[c] += v;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for m in &mut means {
        *m *= inv_n;
    }
    let mut centered = vec![vec![0.0; d]; n];
    for i in 0..n {
        for c in 0..d {
            centered[i][c] = feats[i][c] - means[c];
        }
    }
    Some((centered, d))
}

/// Computes exact **Linear Centered Kernel Alignment (Linear CKA)** between two
/// representation matrices `feats_a` (`N x d_a`) and `feats_b` (`N x d_b`).
///
/// Works cleanly even when `d_a != d_b`:
///   `CKA(X, Y) = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)`
/// after column-centering `X` and `Y`.
///
/// Invariant to orthogonal transformations and isotropic scaling, with safe
/// zero-norm guards and output clamped to `[0.0, 1.0]`.
pub fn linear_cka(feats_a: &[Vec<f64>], feats_b: &[Vec<f64>]) -> f64 {
    let n = feats_a.len().min(feats_b.len());
    let Some((x, d_a)) = center_columns(feats_a, n) else {
        return 0.0;
    };
    let Some((y, d_b)) = center_columns(feats_b, n) else {
        return 0.0;
    };

    // ||X^T X||_F
    let mut xtx = vec![0.0; d_a * d_a];
    for row in &x {
        for a in 0..d_a {
            let xa = row[a];
            let off = a * d_a;
            for b in 0..d_a {
                xtx[off + b] += xa * row[b];
            }
        }
    }
    let norm_xx = xtx.iter().map(|v| v * v).sum::<f64>().sqrt();

    // ||Y^T Y||_F
    let mut yty = vec![0.0; d_b * d_b];
    for row in &y {
        for a in 0..d_b {
            let ya = row[a];
            let off = a * d_b;
            for b in 0..d_b {
                yty[off + b] += ya * row[b];
            }
        }
    }
    let norm_yy = yty.iter().map(|v| v * v).sum::<f64>().sqrt();

    if !norm_xx.is_finite() || !norm_yy.is_finite() || norm_xx < 1e-12 || norm_yy < 1e-12 {
        return 0.0;
    }

    // ||Y^T X||_F^2
    let mut ytx = vec![0.0; d_b * d_a];
    for i in 0..n {
        let xi = &x[i];
        let yi = &y[i];
        for r in 0..d_b {
            let yr = yi[r];
            let off = r * d_a;
            for c in 0..d_a {
                ytx[off + c] += yr * xi[c];
            }
        }
    }
    let hsic_xy: f64 = ytx.iter().map(|v| v * v).sum();
    let denom = norm_xx * norm_yy;
    if !hsic_xy.is_finite() || !denom.is_finite() || denom < 1e-12 {
        return 0.0;
    }
    (hsic_xy / denom).clamp(0.0, 1.0)
}

/// Computes **Mutual k-NN Alignment** (arXiv:2405.07987, Section 2.1) on L2-normalized rows:
/// for each sample `i`, takes the top-`k` nearest neighbors by cosine similarity
/// (excluding self) in space A and space B, and averages `|NN_A(i) ∩ NN_B(i)| / k`.
///
/// Safe against small `N`, `k == 0`, mismatched dimensions, and zero-norm rows.
pub fn mutual_knn(feats_a: &[Vec<f64>], feats_b: &[Vec<f64>], k: usize) -> f64 {
    let n = feats_a.len().min(feats_b.len());
    if n < 2 || k == 0 {
        return 0.0;
    }
    let d_a = feats_a[0].len();
    let d_b = feats_b[0].len();
    if d_a == 0 || d_b == 0 {
        return 0.0;
    }
    if feats_a[..n].iter().any(|r| r.len() != d_a) || feats_b[..n].iter().any(|r| r.len() != d_b) {
        return 0.0;
    }

    let k_eff = k.min(n - 1);
    let (norm_a, valid_a) = l2_normalize_rows(&feats_a[..n]);
    let (norm_b, valid_b) = l2_normalize_rows(&feats_b[..n]);

    let mut total_overlap = 0.0;
    for i in 0..n {
        if !valid_a[i] || !valid_b[i] {
            continue;
        }
        let nn_a = top_k_cosine_neighbors(&norm_a, i, k_eff);
        let nn_b = top_k_cosine_neighbors(&norm_b, i, k_eff);
        let overlap = nn_a.iter().filter(|idx| nn_b.contains(idx)).count();
        total_overlap += overlap as f64 / (k_eff as f64);
    }

    (total_overlap / (n as f64)).clamp(0.0, 1.0)
}

fn l2_normalize_rows(rows: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<bool>) {
    let mut out = Vec::with_capacity(rows.len());
    let mut valid = Vec::with_capacity(rows.len());
    for row in rows {
        let mut sq = 0.0;
        let mut finite = true;
        for &v in row {
            if !v.is_finite() {
                finite = false;
                break;
            }
            sq += v * v;
        }
        let norm = sq.sqrt();
        if !finite || !norm.is_finite() || norm < 1e-12 {
            out.push(vec![0.0; row.len()]);
            valid.push(false);
        } else {
            let inv = 1.0 / norm;
            out.push(row.iter().map(|&v| v * inv).collect());
            valid.push(true);
        }
    }
    (out, valid)
}

fn top_k_cosine_neighbors(norm_rows: &[Vec<f64>], self_idx: usize, k: usize) -> Vec<usize> {
    let query = &norm_rows[self_idx];
    let mut sims: Vec<(usize, f64)> = Vec::with_capacity(norm_rows.len().saturating_sub(1));
    for (j, row) in norm_rows.iter().enumerate() {
        if j == self_idx {
            continue;
        }
        let dot: f64 = query.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
        sims.push((j, if dot.is_finite() { dot } else { -1.0 }));
    }
    sims.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    sims.into_iter().take(k).map(|(idx, _)| idx).collect()
}

/// Reasoning efficiency metric: `accuracy / log10(params)`.
#[inline]
pub fn reasoning_efficiency(acc: f64, params: usize) -> f64 {
    let denom = (params.max(2) as f64).log10().max(1e-6);
    acc / denom
}

#[derive(Clone, Debug)]
pub struct PlatonicBenchReport {
    pub family: ModelFamily,
    pub dataset_name: String,
    pub teacher_arch: String,
    pub student_arch: String,
    pub teacher_acc: f64,
    pub teacher_loss: f64,
    pub teacher_params: usize,
    pub student_raw_acc: f64,
    pub student_raw_loss: f64,
    pub student_platonic_acc: f64,
    pub student_platonic_loss: f64,
    pub student_params: usize,
    pub param_reduction_x: f64,
    pub cka_raw_vs_teacher: f64,
    pub cka_platonic_vs_teacher: f64,
    pub mknn_raw_vs_teacher: f64,
    pub mknn_platonic_vs_teacher: f64,
    pub teacher_efficiency: f64,
    pub student_raw_efficiency: f64,
    pub student_platonic_efficiency: f64,
    pub elapsed_ms: u64,
}

impl PlatonicBenchReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\n\
             \x20 \"family\": \"{}\",\n\
             \x20 \"dataset_name\": \"{}\",\n\
             \x20 \"teacher_arch\": \"{}\",\n\
             \x20 \"student_arch\": \"{}\",\n\
             \x20 \"teacher_acc\": {:.6},\n\
             \x20 \"teacher_loss\": {:.6},\n\
             \x20 \"teacher_params\": {},\n\
             \x20 \"student_raw_acc\": {:.6},\n\
             \x20 \"student_raw_loss\": {:.6},\n\
             \x20 \"student_platonic_acc\": {:.6},\n\
             \x20 \"student_platonic_loss\": {:.6},\n\
             \x20 \"student_params\": {},\n\
             \x20 \"param_reduction_x\": {:.4},\n\
             \x20 \"cka_raw_vs_teacher\": {:.6},\n\
             \x20 \"cka_platonic_vs_teacher\": {:.6},\n\
             \x20 \"mknn_raw_vs_teacher\": {:.6},\n\
             \x20 \"mknn_platonic_vs_teacher\": {:.6},\n\
             \x20 \"teacher_efficiency\": {:.6},\n\
             \x20 \"student_raw_efficiency\": {:.6},\n\
             \x20 \"student_platonic_efficiency\": {:.6},\n\
             \x20 \"elapsed_ms\": {}\n\
             }}\n",
            self.family.name(),
            json_escape(&self.dataset_name),
            json_escape(&self.teacher_arch),
            json_escape(&self.student_arch),
            self.teacher_acc,
            self.teacher_loss,
            self.teacher_params,
            self.student_raw_acc,
            self.student_raw_loss,
            self.student_platonic_acc,
            self.student_platonic_loss,
            self.student_params,
            self.param_reduction_x,
            self.cka_raw_vs_teacher,
            self.cka_platonic_vs_teacher,
            self.mknn_raw_vs_teacher,
            self.mknn_platonic_vs_teacher,
            self.teacher_efficiency,
            self.student_raw_efficiency,
            self.student_platonic_efficiency,
            self.elapsed_ms,
        )
    }
}

/// Runs a controlled Platonic Representation Alignment benchmark on `data`:
///   1. Trains a wider & deeper **Teacher** model of `family`.
///   2. Clones a compact **Student** seed into two identical-parameter students:
///      - `student_raw`: trained purely on hard ground-truth labels.
///      - `student_platonic`: trained with **Platonic Distillation** (task CE +
///        KL logit distillation + exact analytical Linear CKA / Gram-matrix
///        geometry alignment to the Teacher's penultimate representations).
///   3. Evaluates held-out test accuracy, Linear CKA, Mutual k-NN (`k=8`),
///      parameter reduction factor, and reasoning efficiency (`acc / log10(params)`).
pub fn run_platonic_benchmark(
    family: ModelFamily,
    data: &Dataset,
    seed: u64,
) -> PlatonicBenchReport {
    let start = Instant::now();
    let mut rng_teacher = Rng::new(seed ^ 0x91A7_0C01);
    let mut rng_student = Rng::new(seed ^ 0x57AD_E470);

    let (teacher_width, student_width, activation) = match family {
        ModelFamily::Mlp => (26usize, 10usize, Activation::Gelu),
        ModelFamily::Moe => (18usize, 6usize, Activation::Silu),
        ModelFamily::Conv1d => (22usize, 8usize, Activation::Silu),
    };

    let teacher_hp = HyperParams {
        lr: 0.022,
        l2: 1e-4,
        grad_clip: 5.0,
        ..HyperParams::default()
    };
    let student_hp = HyperParams {
        lr: 0.025,
        l2: 1e-4,
        grad_clip: 5.0,
        ..HyperParams::default()
    };

    let mut teacher = NeuralModel::new_seed_for_family(
        1,
        family,
        data.input_dim,
        teacher_width,
        data.num_classes,
        data.class_names.clone(),
        data.norm_mean.clone(),
        data.norm_std.clone(),
        activation,
        teacher_hp,
        &mut rng_teacher,
    );
    // Deepen Teacher with a residual representation layer (and extra MoE experts / Conv filters)
    // so the Teacher strictly exceeds the Student in both depth and capacity.
    teacher.insert_residual_layer(0, activation, &mut rng_teacher);
    if family == ModelFamily::Moe {
        if let Some(ref mut m) = teacher.moe {
            m.add_expert(&mut rng_teacher);
            m.add_expert(&mut rng_teacher);
        }
    } else if family == ModelFamily::Conv1d {
        teacher.add_conv_filter(&mut rng_teacher);
        teacher.add_conv_filter(&mut rng_teacher);
    }

    // Two students start from the EXACT same compact parameter seed for a controlled test.
    let mut student_raw = NeuralModel::new_seed_for_family(
        2,
        family,
        data.input_dim,
        student_width,
        data.num_classes,
        data.class_names.clone(),
        data.norm_mean.clone(),
        data.norm_std.clone(),
        activation,
        student_hp,
        &mut rng_student,
    );
    if family == ModelFamily::Mlp {
        student_raw.insert_residual_layer(0, activation, &mut rng_student);
    }
    let mut student_platonic = student_raw.clone();
    student_platonic.id = 3;

    // 1. Train Teacher (2-stage LR schedule for strong convergence).
    let train_split = &data.train;
    teacher.train_adam(train_split, 150, None);
    teacher.hparams.lr = 0.009;
    teacher.train_adam(train_split, 90, None);

    // Precompute Teacher's training logits & penultimate hidden manifold.
    let teacher_train_logits: Vec<Vec<f64>> = train_split
        .iter()
        .map(|s| teacher.predict_logits(&s.features))
        .collect();
    let teacher_train_feats = teacher.hidden_representations(train_split);

    // 2. Train Student Raw (labels only) with matched step budget.
    student_raw.train_adam(train_split, 140, None);
    student_raw.hparams.lr = 0.010;
    student_raw.train_adam(train_split, 90, None);

    // 3. Train Student Platonic (Phase 1: representation & KD alignment; Phase 2: manifold-preserving task polish).
    student_platonic.train_platonic_distill_adam(
        train_split,
        &teacher_train_logits,
        &teacher_train_feats,
        140,
        0.35,
        0.22,
        2.0,
    );
    student_platonic.hparams.lr = 0.010;
    student_platonic.train_platonic_distill_adam(
        train_split,
        &teacher_train_logits,
        &teacher_train_feats,
        90,
        0.18,
        0.10,
        1.5,
    );

    // 4. Held-out evaluation & Platonic manifold alignment measurement.
    let eval_split = if !data.test.is_empty() {
        &data.test
    } else if !data.val.is_empty() {
        &data.val
    } else {
        &data.train
    };

    let t_eval = teacher.evaluate(eval_split);
    let raw_eval = student_raw.evaluate(eval_split);
    let plat_eval = student_platonic.evaluate(eval_split);

    let t_feats = teacher.hidden_representations(eval_split);
    let raw_feats = student_raw.hidden_representations(eval_split);
    let plat_feats = student_platonic.hidden_representations(eval_split);

    let k_nn = 8usize.min(eval_split.len().saturating_sub(1)).max(1);
    let cka_raw_vs_teacher = linear_cka(&raw_feats, &t_feats);
    let cka_platonic_vs_teacher = linear_cka(&plat_feats, &t_feats);
    let mknn_raw_vs_teacher = mutual_knn(&raw_feats, &t_feats, k_nn);
    let mknn_platonic_vs_teacher = mutual_knn(&plat_feats, &t_feats, k_nn);

    let teacher_params = teacher.param_count();
    let student_params = student_platonic.param_count();
    let param_reduction_x = teacher_params as f64 / student_params.max(1) as f64;

    PlatonicBenchReport {
        family,
        dataset_name: data.name.clone(),
        teacher_arch: teacher.architecture_summary(),
        student_arch: student_platonic.architecture_summary(),
        teacher_acc: t_eval.accuracy,
        teacher_loss: t_eval.loss,
        teacher_params,
        student_raw_acc: raw_eval.accuracy,
        student_raw_loss: raw_eval.loss,
        student_platonic_acc: plat_eval.accuracy,
        student_platonic_loss: plat_eval.loss,
        student_params,
        param_reduction_x,
        cka_raw_vs_teacher,
        cka_platonic_vs_teacher,
        mknn_raw_vs_teacher,
        mknn_platonic_vs_teacher,
        teacher_efficiency: reasoning_efficiency(t_eval.accuracy, teacher_params),
        student_raw_efficiency: reasoning_efficiency(raw_eval.accuracy, student_params),
        student_platonic_efficiency: reasoning_efficiency(plat_eval.accuracy, student_params),
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::TaskKind;

    #[test]
    fn linear_cka_invariant_to_rotation_scaling_different_dims_and_zero_safe() {
        let mut rng = Rng::new(777);
        let n = 32;
        let feats_a: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![rng.normal(), rng.normal(), rng.normal()])
            .collect();

        // 3D orthogonal rotation matrix (rotation in x-y plane + reflection in z) + isotropic scaling 3.7
        let theta = 0.83_f64;
        let c = theta.cos();
        let s = theta.sin();
        let scale = 3.7_f64;
        let feats_rot_scaled: Vec<Vec<f64>> = feats_a
            .iter()
            .map(|v| {
                vec![
                    scale * (c * v[0] - s * v[1]) + 1.25, // also test translation invariance!
                    scale * (s * v[0] + c * v[1]) - 0.5,
                    scale * (-v[2]) + 4.0,
                ]
            })
            .collect();

        let cka_rot = linear_cka(&feats_a, &feats_rot_scaled);
        assert!(
            (cka_rot - 1.0).abs() < 1e-9,
            "CKA must equal 1.0 under orthogonal rotation, translation & isotropic scaling, got {cka_rot}"
        );

        // Embedding into higher dimension d_b = 6 != d_a = 3 via isometric padding (zero cols + orthonormal mix)
        let feats_higher_dim: Vec<Vec<f64>> = feats_rot_scaled
            .iter()
            .map(|v| vec![v[0], 0.0, v[1], 0.0, v[2], 0.0])
            .collect();
        let cka_diff_dim = linear_cka(&feats_a, &feats_higher_dim);
        assert!(
            (cka_diff_dim - 1.0).abs() < 1e-9,
            "CKA must equal 1.0 when d_a != d_b under isometric embedding, got {cka_diff_dim}"
        );

        // Zero vectors must not produce NaN.
        let zeros = vec![vec![0.0; 4]; n];
        let cka_zero = linear_cka(&feats_a, &zeros);
        assert!(cka_zero.is_finite() && cka_zero == 0.0);
        assert_eq!(linear_cka(&zeros, &zeros), 0.0);
        assert_eq!(linear_cka(&[], &[]), 0.0);
    }

    #[test]
    fn mutual_knn_identity_scaling_bounds_and_edge_cases() {
        let mut rng = Rng::new(9001);
        let n = 24;
        let feats_a: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![rng.normal(), rng.normal(), rng.normal(), rng.normal()])
            .collect();
        let feats_scaled: Vec<Vec<f64>> = feats_a
            .iter()
            .map(|v| v.iter().map(|&x| x * 5.25).collect())
            .collect();

        let mknn_same = mutual_knn(&feats_a, &feats_scaled, 6);
        assert!(
            (mknn_same - 1.0).abs() < 1e-9,
            "Mutual k-NN must equal 1.0 for identical/positively-scaled spaces, got {mknn_same}"
        );

        let feats_rand: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![rng.normal(), rng.normal()])
            .collect();
        let mknn_rand = mutual_knn(&feats_a, &feats_rand, 6);
        assert!(
            mknn_rand.is_finite() && (0.0..=1.0).contains(&mknn_rand),
            "Mutual k-NN must stay in [0.0, 1.0], got {mknn_rand}"
        );

        // Small N and zero vectors guard
        let zeros = vec![vec![0.0; 3]; 5];
        let z = mutual_knn(&zeros, &zeros, 3);
        assert!(z.is_finite() && (0.0..=1.0).contains(&z));
        assert_eq!(mutual_knn(&feats_a[..1], &feats_a[..1], 4), 0.0);
        assert_eq!(mutual_knn(&feats_a, &feats_a, 0), 0.0);
    }

    #[test]
    fn platonic_benchmark_runs_cleanly_and_achieves_compression_and_alignment() {
        let data = Dataset::generate(TaskKind::BitLogic, 42);
        let rep = run_platonic_benchmark(ModelFamily::Moe, &data, 42);

        assert!(rep.teacher_params > rep.student_params);
        assert!(
            rep.param_reduction_x > 1.5,
            "expected param_reduction_x > 1.5, got {}",
            rep.param_reduction_x
        );
        assert!(rep.cka_raw_vs_teacher.is_finite() && (0.0..=1.0).contains(&rep.cka_raw_vs_teacher));
        assert!(
            rep.cka_platonic_vs_teacher.is_finite()
                && (0.0..=1.0).contains(&rep.cka_platonic_vs_teacher)
        );
        assert!(rep.mknn_raw_vs_teacher.is_finite() && (0.0..=1.0).contains(&rep.mknn_raw_vs_teacher));
        assert!(
            rep.mknn_platonic_vs_teacher.is_finite()
                && (0.0..=1.0).contains(&rep.mknn_platonic_vs_teacher)
        );
        assert!(rep.student_platonic_acc.is_finite() && rep.student_platonic_acc > 0.5);
        assert!(
            rep.cka_platonic_vs_teacher >= rep.cka_raw_vs_teacher - 0.05,
            "expected Platonic distillation CKA ({:.4}) to align closely with Teacher vs raw ({:.4})",
            rep.cka_platonic_vs_teacher,
            rep.cka_raw_vs_teacher
        );
    }
}
