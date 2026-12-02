//! GroMo Dynamic Neural Architecture Growth (`growingnet/gromo`, Verbockhaven et al., TMLR 2024).
//!
//! Pure zero-dependency `std`-only Rust implementation of:
//! 1. Exact **Expressivity Bottleneck Matrix** calculation for dense hidden layers of
//!    [`NeuralModel`]: given incoming activations `X` (`N x d_in`) and next-layer
//!    pre-activation loss gradients `G` (`N x d_out`), forms `M = (1/N) G^T X` (`d_out x d_in`).
//! 2. Deterministic **top-k SVD via power iteration + Gram-Schmidt deflation** with
//!    strict zero-norm and finiteness guards.
//! 3. Autonomous bottleneck spotting (`bottleneck_norm = ||M||_F`) across all hidden layers.
//! 4. Function-preserving SVD-initialized neuron growth (`v_r` incoming, `-gamma * u_r`
//!    outgoing) with deterministic 1D validation line search over
//!    `gamma in [0.02, 0.05, 0.12, 0.25]`, brief Adam refinement, and an
//!    **Immutable Tier-0 no-regression validation gate** with clean rollback.

use crate::dataset::Sample;
use crate::model::NeuralModel;

/// Deterministic 1D line-search grid for GroMo outgoing scaling factor `gamma`.
pub const GROMO_GAMMA_GRID: [f64; 4] = [0.02, 0.05, 0.12, 0.25];

/// Expressivity bottleneck matrix `M = (1/N) G^T X` for a single hidden layer.
#[derive(Clone, Debug)]
pub struct BottleneckMatrix {
    pub layer_idx: usize,
    /// `d_out` (next layer output dimension).
    pub rows: usize,
    /// `d_in` (current layer input dimension).
    pub cols: usize,
    /// Row-major `rows x cols` matrix `M = (1/N) G^T X`.
    pub matrix: Vec<f64>,
    /// Frobenius norm `||M||_F`.
    pub bottleneck_norm: f64,
}

/// Per-layer expressivity bottleneck summary produced by [`spot_expressivity_bottleneck`].
#[derive(Clone, Debug)]
pub struct LayerBottleneckReport {
    pub layer_idx: usize,
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub next_out_dim: usize,
    pub bottleneck_norm: f64,
    pub top_singular_value: f64,
}

/// Complete audit record of one [`gromo_grow_layer`] growth attempt.
#[derive(Clone, Debug)]
pub struct GroMoGrowthStep {
    pub layer_idx: usize,
    pub requested_neurons: usize,
    pub added_neurons: usize,
    pub bottleneck_norm: f64,
    pub singular_values: Vec<f64>,
    pub best_gamma: f64,
    pub params_before: usize,
    pub params_after: usize,
    pub train_loss_before: f64,
    pub svd_init_train_loss: f64,
    pub val_loss_before: f64,
    pub val_loss_after: f64,
    pub val_acc_before: f64,
    pub val_acc_after: f64,
    pub accepted: bool,
    pub reason: String,
    pub train_steps_executed: usize,
}

/// Summary of an autonomous multi-step GroMo growth run.
#[derive(Clone, Debug)]
pub struct GroMoReport {
    pub initial_params: usize,
    pub final_params: usize,
    pub initial_arch: String,
    pub final_arch: String,
    pub initial_val_acc: f64,
    pub final_val_acc: f64,
    pub initial_val_loss: f64,
    pub final_val_loss: f64,
    pub bottleneck_scan: Vec<LayerBottleneckReport>,
    pub steps: Vec<GroMoGrowthStep>,
    pub accepted_steps: usize,
}

/// Computes the exact GroMo **Expressivity Bottleneck Matrix**
/// `M = (1/N) G^T X` (`d_out x d_in`) for hidden layer `layer_idx` of `model`.
pub fn compute_layer_bottleneck_matrix(
    model: &NeuralModel,
    layer_idx: usize,
    samples: &[Sample],
) -> Result<BottleneckMatrix, String> {
    let (xs, gs, d_in, d_out) = model.collect_layer_io_and_next_pre_grads(layer_idx, samples)?;
    let n = xs.len();
    let mut matrix = vec![0.0; d_out * d_in];
    let inv_n = 1.0 / (n as f64).max(1.0);

    for (x, g) in xs.iter().zip(gs.iter()) {
        for r in 0..d_out {
            let gr = g[r];
            if !gr.is_finite() || gr == 0.0 {
                continue;
            }
            let row_off = r * d_in;
            for c in 0..d_in {
                let xc = x[c];
                if xc.is_finite() {
                    matrix[row_off + c] += gr * xc;
                }
            }
        }
    }

    let mut sq_sum = 0.0;
    for v in &mut matrix {
        *v *= inv_n;
        if !v.is_finite() {
            *v = 0.0;
        }
        sq_sum += (*v) * (*v);
    }
    let bottleneck_norm = sq_sum.sqrt();

    Ok(BottleneckMatrix {
        layer_idx,
        rows: d_out,
        cols: d_in,
        matrix,
        bottleneck_norm: if bottleneck_norm.is_finite() {
            bottleneck_norm
        } else {
            0.0
        },
    })
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn orthogonalize_against(vec: &mut [f64], basis: &[Vec<f64>]) {
    // Two-pass classical/modified Gram-Schmidt for high numerical orthogonality.
    for _ in 0..2 {
        for b in basis {
            let proj = dot(vec, b);
            if proj.is_finite() {
                for (vi, &bi) in vec.iter_mut().zip(b.iter()) {
                    *vi -= proj * bi;
                }
            }
        }
    }
}

fn normalize_checked(vec: &mut [f64]) -> Option<f64> {
    if !vec.iter().all(|v| v.is_finite()) {
        return None;
    }
    let norm = l2_norm(vec);
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    let inv = 1.0 / norm;
    for v in vec.iter_mut() {
        *v *= inv;
    }
    Some(norm)
}

fn mat_vec(mat: &[f64], rows: usize, cols: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut s = 0.0;
        for c in 0..cols {
            s += row[c] * v[c];
        }
        out[r] = if s.is_finite() { s } else { 0.0 };
    }
    out
}

fn mat_t_vec(mat: &[f64], rows: usize, cols: usize, u: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cols];
    for r in 0..rows {
        let ur = u[r];
        if !ur.is_finite() || ur == 0.0 {
            continue;
        }
        let row = &mat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c] += row[c] * ur;
        }
    }
    for v in &mut out {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    out
}

/// Deterministic **top-k Singular Value Decomposition** of row-major matrix `mat`
/// (`rows x cols`) via power iteration + modified Gram-Schmidt deflation.
///
/// Returns `(u_vecs, singular_values, v_vecs)` sorted in descending singular value order,
/// with strict zero-norm and finiteness guards (never emits NaN or Inf; returns empty
/// vectors cleanly for zero or degenerate matrices).
pub fn top_k_svd(
    mat: &[f64],
    rows: usize,
    cols: usize,
    k: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let rank_cap = rows.min(cols).min(k);
    if rank_cap == 0 || mat.len() != rows * cols {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Sanitize input matrix into working deflated copy.
    let mut work: Vec<f64> = mat
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();

    let mut u_vecs: Vec<Vec<f64>> = Vec::with_capacity(rank_cap);
    let mut s_vals: Vec<f64> = Vec::with_capacity(rank_cap);
    let mut v_vecs: Vec<Vec<f64>> = Vec::with_capacity(rank_cap);

    const MAX_POWER_ITERS: usize = 160;
    const ZERO_TOL: f64 = 1e-12;

    for comp in 0..rank_cap {
        let work_norm = l2_norm(&work);
        if !work_norm.is_finite() || work_norm <= ZERO_TOL {
            break;
        }

        // Choose a deterministic initial vector not orthogonal to the residual range.
        let mut v = vec![0.0; cols];
        let mut found_init = false;
        // First try deterministic trigonometric pattern seeded by component index.
        for c in 0..cols {
            let phase = ((comp + 1) as f64) * 1.618_033_988_75 + ((c + 1) as f64) * 0.732_050_8;
            v[c] = phase.sin() + 0.35 * (phase * 1.7).cos();
        }
        orthogonalize_against(&mut v, &v_vecs);
        if normalize_checked(&mut v).is_some() {
            let probe = mat_vec(&work, rows, cols, &v);
            if l2_norm(&probe) > ZERO_TOL {
                found_init = true;
            }
        }

        // Fallback: try columns of work^T / canonical basis vectors until one has nonzero image.
        if !found_init {
            for basis_idx in 0..cols {
                v.fill(0.0);
                v[basis_idx] = 1.0;
                orthogonalize_against(&mut v, &v_vecs);
                if normalize_checked(&mut v).is_some() {
                    let probe = mat_vec(&work, rows, cols, &v);
                    if l2_norm(&probe) > ZERO_TOL {
                        found_init = true;
                        break;
                    }
                }
            }
        }
        if !found_init {
            break;
        }

        let mut converged_valid = false;
        for _ in 0..MAX_POWER_ITERS {
            let mut u_next = mat_vec(&work, rows, cols, &v);
            orthogonalize_against(&mut u_next, &u_vecs);
            let Some(u_norm) = normalize_checked(&mut u_next) else {
                converged_valid = false;
                break;
            };
            if u_norm <= ZERO_TOL {
                converged_valid = false;
                break;
            }

            let mut v_next = mat_t_vec(&work, rows, cols, &u_next);
            orthogonalize_against(&mut v_next, &v_vecs);
            let Some(v_norm) = normalize_checked(&mut v_next) else {
                converged_valid = false;
                break;
            };
            if v_norm <= ZERO_TOL {
                converged_valid = false;
                break;
            }

            let align = dot(&v, &v_next).abs();
            v = v_next;
            converged_valid = true;
            if 1.0 - align < 1e-13 {
                break;
            }
        }

        if !converged_valid {
            break;
        }

        // Final Rayleigh projection for exact singular value and consistent sign of u.
        let mut av = mat_vec(&work, rows, cols, &v);
        orthogonalize_against(&mut av, &u_vecs);
        let Some(sigma) = normalize_checked(&mut av) else {
            break;
        };
        if !sigma.is_finite() || sigma <= ZERO_TOL {
            break;
        }
        let u = av;

        // Rank-1 deflation: work <- work - sigma * u * v^T.
        for r in 0..rows {
            let s_ur = sigma * u[r];
            let row_off = r * cols;
            for c in 0..cols {
                work[row_off + c] -= s_ur * v[c];
            }
        }

        u_vecs.push(u);
        s_vals.push(sigma);
        v_vecs.push(v);
    }

    (u_vecs, s_vals, v_vecs)
}

/// Scans all dense hidden layers of `model`, computing each layer's expressivity
/// bottleneck matrix `M_l = (1/N) G^T X`, Frobenius norm `||M_l||_F`, and top singular value
/// `sigma_1`, returning `(reports, matrices, backprop_passes)` where `backprop_passes` is the
/// exact number of full-dataset forward+backward passes performed (1 per hidden layer scanned).
pub fn spot_expressivity_bottleneck_with_matrices(
    model: &NeuralModel,
    samples: &[Sample],
) -> (Vec<LayerBottleneckReport>, Vec<Option<BottleneckMatrix>>, usize) {
    let n_hidden = model.num_hidden_layers();
    let mut reports = Vec::with_capacity(n_hidden);
    let mut matrices = Vec::with_capacity(n_hidden);
    let mut backprop_passes = 0usize;
    for l_idx in 0..n_hidden {
        let in_dim = model.layers[l_idx].in_dim;
        let hidden_dim = model.layers[l_idx].out_dim;
        let next_out_dim = model.layers[l_idx + 1].out_dim;
        match compute_layer_bottleneck_matrix(model, l_idx, samples) {
            Ok(bm) => {
                backprop_passes = backprop_passes.saturating_add(1);
                let (_, sigmas, _) = top_k_svd(&bm.matrix, bm.rows, bm.cols, 1);
                let top_s = sigmas.first().copied().unwrap_or(0.0);
                reports.push(LayerBottleneckReport {
                    layer_idx: l_idx,
                    in_dim,
                    hidden_dim,
                    next_out_dim,
                    bottleneck_norm: bm.bottleneck_norm,
                    top_singular_value: top_s,
                });
                matrices.push(Some(bm));
            }
            Err(_) => {
                reports.push(LayerBottleneckReport {
                    layer_idx: l_idx,
                    in_dim,
                    hidden_dim,
                    next_out_dim,
                    bottleneck_norm: 0.0,
                    top_singular_value: 0.0,
                });
                matrices.push(None);
            }
        }
    }
    (reports, matrices, backprop_passes)
}

/// Scans all dense hidden layers of `model`, returning `(reports, backprop_passes)` where
/// `backprop_passes` is the exact number of full-dataset forward+backward passes executed.
pub fn spot_expressivity_bottleneck_with_passes(
    model: &NeuralModel,
    samples: &[Sample],
) -> (Vec<LayerBottleneckReport>, usize) {
    let (reports, _, passes) = spot_expressivity_bottleneck_with_matrices(model, samples);
    (reports, passes)
}

/// Scans all dense hidden layers of `model`, computing each layer's expressivity
/// bottleneck norm `||M_l||_F` and top singular value `sigma_1`.
/// Returns reports ordered by `layer_idx` (`0..model.num_hidden_layers()`).
pub fn spot_expressivity_bottleneck(
    model: &NeuralModel,
    samples: &[Sample],
) -> Vec<LayerBottleneckReport> {
    spot_expressivity_bottleneck_with_passes(model, samples).0
}

/// Picks the hidden layer with the largest expressivity bottleneck norm `||M_l||_F`
/// that still has width headroom (`hidden_dim + new_neurons <= 64`).
pub fn select_top_bottleneck_layer(
    reports: &[LayerBottleneckReport],
    new_neurons: usize,
) -> Option<usize> {
    reports
        .iter()
        .filter(|r| r.hidden_dim + new_neurons <= 64 && r.bottleneck_norm.is_finite())
        .max_by(|a, b| {
            a.bottleneck_norm
                .partial_cmp(&b.bottleneck_norm)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|r| r.layer_idx)
}

fn outputs_are_finite(model: &NeuralModel, samples: &[Sample]) -> bool {
    samples
        .iter()
        .all(|s| model.predict_logits(&s.features).iter().all(|v| v.is_finite()))
}

fn build_gromo_neuron_weights(
    u_vecs: &[Vec<f64>],
    v_vecs: &[Vec<f64>],
    new_neurons: usize,
    gamma: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let rank = u_vecs.len().min(v_vecs.len());
    let mut in_rows = Vec::with_capacity(new_neurons);
    let mut out_cols = Vec::with_capacity(new_neurons);

    for r in 0..new_neurons {
        let sv_idx = r % rank;
        let cycle = r / rank;
        // First cycle: incoming = +v_r, outgoing = -gamma * u_r (exact GroMo SVD step).
        // Extra neurons beyond rank_cap alternate sign (-v_r, +gamma * u_r) so asymmetric
        // activations (ReLU/GELU/SiLU) cover both half-spaces with strictly aligned descent.
        let sign = if cycle % 2 == 0 { 1.0 } else { -1.0 };
        let scale = 1.0 / ((cycle as f64) + 1.0).sqrt();

        let in_row: Vec<f64> = v_vecs[sv_idx].iter().map(|&x| sign * x).collect();
        let out_col: Vec<f64> = u_vecs[sv_idx]
            .iter()
            .map(|&y| -sign * gamma * scale * y)
            .collect();
        in_rows.push(in_row);
        out_cols.push(out_col);
    }
    (in_rows, out_cols)
}

/// Performs one GroMo SVD-initialized neuron growth step on `model.layers[layer_idx]`:
/// 1. Computes expressivity bottleneck matrix `M = (1/N) G^T X` and top-k SVD.
/// 2. Runs deterministic 1D validation line search over `gamma in [0.02, 0.05, 0.12, 0.25]`
///    initializing each new neuron with incoming `v_r` and outgoing `-gamma * u_r` while
///    preserving all existing weights bit-for-bit.
/// 3. Runs brief Adam refinement on `samples` (checkpointing best validation state).
/// 4. Enforces an **Immutable Tier-0 no-regression validation check** — rolls back cleanly
///    to the pre-growth snapshot if validation fails to improve!
pub fn gromo_grow_layer(
    model: &mut NeuralModel,
    layer_idx: usize,
    new_neurons: usize,
    samples: &[Sample],
    val_samples: &[Sample],
) -> GroMoGrowthStep {
    gromo_grow_layer_with_precomputed_bottleneck(
        model,
        layer_idx,
        new_neurons,
        samples,
        val_samples,
        None,
    )
}

/// Performs one GroMo SVD-initialized neuron growth step on `model.layers[layer_idx]`,
/// optionally reusing a `precomputed_bottleneck` matrix already computed during bottleneck
/// spotting so no redundant full-dataset backprop pass is executed.
///
/// `GroMoGrowthStep.train_steps_executed` strictly counts EVERY full-dataset forward+backward
/// pass performed inside this call (the bottleneck pass if not precomputed + every actual Adam
/// refinement step executed prior to any early divergence exit).
pub fn gromo_grow_layer_with_precomputed_bottleneck(
    model: &mut NeuralModel,
    layer_idx: usize,
    new_neurons: usize,
    samples: &[Sample],
    val_samples: &[Sample],
    precomputed_bottleneck: Option<BottleneckMatrix>,
) -> GroMoGrowthStep {
    let params_before = model.param_count();
    let eval_val = if val_samples.is_empty() {
        samples
    } else {
        val_samples
    };
    let train_before = model.evaluate(samples);
    let val_before = model.evaluate(eval_val);

    let fail_step = |reason: String| GroMoGrowthStep {
        layer_idx,
        requested_neurons: new_neurons,
        added_neurons: 0,
        bottleneck_norm: 0.0,
        singular_values: Vec::new(),
        best_gamma: 0.0,
        params_before,
        params_after: params_before,
        train_loss_before: train_before.loss,
        svd_init_train_loss: train_before.loss,
        val_loss_before: val_before.loss,
        val_loss_after: val_before.loss,
        val_acc_before: val_before.accuracy,
        val_acc_after: val_before.accuracy,
        accepted: false,
        reason,
        train_steps_executed: 0,
    };

    if new_neurons == 0 || layer_idx >= model.num_hidden_layers() || samples.is_empty() {
        return fail_step("invalid layer_idx, zero new_neurons, or empty samples".to_string());
    }

    let expected_cols = model.layers[layer_idx].in_dim;
    let expected_rows = model.layers[layer_idx + 1].out_dim;
    let valid_precomputed = precomputed_bottleneck.filter(|bm| {
        bm.layer_idx == layer_idx
            && bm.rows == expected_rows
            && bm.cols == expected_cols
            && bm.matrix.len() == expected_rows * expected_cols
    });

    let (bottleneck, mut train_steps_executed) = match valid_precomputed {
        Some(bm) => (bm, 0usize),
        None => match compute_layer_bottleneck_matrix(model, layer_idx, samples) {
            Ok(b) => (b, 1usize), // 1 full bottleneck gradient pass
            Err(e) => return fail_step(e),
        },
    };

    let (u_vecs, s_vals, v_vecs) = top_k_svd(
        &bottleneck.matrix,
        bottleneck.rows,
        bottleneck.cols,
        new_neurons,
    );
    if u_vecs.is_empty() || v_vecs.is_empty() {
        return GroMoGrowthStep {
            bottleneck_norm: bottleneck.bottleneck_norm,
            train_steps_executed,
            ..fail_step("bottleneck matrix has zero numerical rank".to_string())
        };
    }

    let backup = model.clone();

    // Deterministic 1D validation line search over gamma in [0.02, 0.05, 0.12, 0.25].
    let mut best_init_model: Option<NeuralModel> = None;
    let mut best_gamma = GROMO_GAMMA_GRID[0];
    let mut best_init_val_loss = f64::INFINITY;
    let mut best_init_val_acc = -1.0;

    for &gamma in &GROMO_GAMMA_GRID {
        let mut cand = backup.clone();
        let (in_rows, out_cols) = build_gromo_neuron_weights(&u_vecs, &v_vecs, new_neurons, gamma);
        if cand
            .expand_hidden_layer_with_weights(layer_idx, &in_rows, &out_cols)
            .is_err()
        {
            continue;
        }
        if !outputs_are_finite(&cand, eval_val) {
            continue;
        }
        let m_val = cand.evaluate(eval_val);
        if !m_val.loss.is_finite() {
            continue;
        }
        let better = m_val.loss + 1e-9 < best_init_val_loss
            || ((m_val.loss - best_init_val_loss).abs() <= 1e-9
                && m_val.accuracy > best_init_val_acc);
        if better {
            best_init_val_loss = m_val.loss;
            best_init_val_acc = m_val.accuracy;
            best_gamma = gamma;
            best_init_model = Some(cand);
        }
    }

    let Some(mut grown) = best_init_model else {
        return GroMoGrowthStep {
            bottleneck_norm: bottleneck.bottleneck_norm,
            singular_values: s_vals,
            train_steps_executed,
            ..fail_step("all gamma line-search expansions failed capacity/finiteness guard".to_string())
        };
    };

    let svd_init_train_loss = grown.evaluate(samples).loss;

    // Brief Adam refinement with intermediate validation checkpointing so Adam never overshoots,
    // billing every single executed refinement gradient step accurately even on early exit.
    let mut best_refined = grown.clone();
    let mut best_refined_val = grown.evaluate(eval_val);
    let refine_lr = (grown.hparams.lr * 0.75).clamp(0.004, 0.03);
    let orig_lr = grown.hparams.lr;
    grown.hparams.lr = refine_lr;

    let mut diverged = false;
    for _round in 0..5 {
        for _ in 0..5 {
            let before_adam = grown.adam_step;
            let step_loss = grown.train_adam(samples, 1, None);
            let ran = grown.adam_step.saturating_sub(before_adam) as usize;
            train_steps_executed = train_steps_executed.saturating_add(ran);
            if !step_loss.is_finite() || !grown.flatten_params().iter().all(|v| v.is_finite()) {
                diverged = true;
                break;
            }
        }
        if diverged || !outputs_are_finite(&grown, eval_val) {
            break;
        }
        let cur_val = grown.evaluate(eval_val);
        if cur_val.loss.is_finite()
            && (cur_val.accuracy > best_refined_val.accuracy + 1e-9
                || (cur_val.accuracy >= best_refined_val.accuracy - 1e-9
                    && cur_val.loss < best_refined_val.loss - 1e-7))
        {
            best_refined_val = cur_val;
            best_refined = grown.clone();
        }
    }
    best_refined.hparams.lr = orig_lr;

    // Immutable Tier-0 no-regression validation check.
    let improved = best_refined_val.loss.is_finite()
        && outputs_are_finite(&best_refined, eval_val)
        && ((best_refined_val.accuracy > val_before.accuracy + 1e-9
            && best_refined_val.loss <= val_before.loss + 0.03)
            || (best_refined_val.accuracy >= val_before.accuracy - 1e-9
                && best_refined_val.loss < val_before.loss - 1e-6));

    if improved {
        best_refined.generation += 1;
        best_refined.lineage.push(format!(
            "gromo(L{}+{},||M||={:.3},gamma={:.2},val={:.1}%/{:.4})",
            layer_idx,
            new_neurons,
            bottleneck.bottleneck_norm,
            best_gamma,
            best_refined_val.accuracy * 100.0,
            best_refined_val.loss
        ));
        let params_after = best_refined.param_count();
        *model = best_refined;
        GroMoGrowthStep {
            layer_idx,
            requested_neurons: new_neurons,
            added_neurons: new_neurons,
            bottleneck_norm: bottleneck.bottleneck_norm,
            singular_values: s_vals,
            best_gamma,
            params_before,
            params_after,
            train_loss_before: train_before.loss,
            svd_init_train_loss,
            val_loss_before: val_before.loss,
            val_loss_after: best_refined_val.loss,
            val_acc_before: val_before.accuracy,
            val_acc_after: best_refined_val.accuracy,
            accepted: true,
            reason: format!(
                "Tier-0 PASS: val_loss {:.4}->{:.4}, val_acc {:.1}%->{:.1}%",
                val_before.loss,
                best_refined_val.loss,
                val_before.accuracy * 100.0,
                best_refined_val.accuracy * 100.0
            ),
            train_steps_executed,
        }
    } else {
        // Clean rollback to pre-growth model snapshot.
        *model = backup;
        GroMoGrowthStep {
            layer_idx,
            requested_neurons: new_neurons,
            added_neurons: 0,
            bottleneck_norm: bottleneck.bottleneck_norm,
            singular_values: s_vals,
            best_gamma,
            params_before,
            params_after: params_before,
            train_loss_before: train_before.loss,
            svd_init_train_loss,
            val_loss_before: val_before.loss,
            val_loss_after: best_refined_val.loss,
            val_acc_before: val_before.accuracy,
            val_acc_after: best_refined_val.accuracy,
            accepted: false,
            reason: format!(
                "Tier-0 ROLLBACK: val did not improve ({:.1}%/{:.4} -> {:.1}%/{:.4})",
                val_before.accuracy * 100.0,
                val_before.loss,
                best_refined_val.accuracy * 100.0,
                best_refined_val.loss
            ),
            train_steps_executed,
        }
    }
}

/// Runs `steps` autonomous GroMo growth cycles: spots the highest expressivity bottleneck
/// hidden layer each cycle and attempts SVD-initialized growth of `neurons_per_step` units.
pub fn run_gromo_autonomous_growth(
    model: &mut NeuralModel,
    steps: usize,
    neurons_per_step: usize,
    samples: &[Sample],
    val_samples: &[Sample],
) -> GroMoReport {
    let eval_val = if val_samples.is_empty() {
        samples
    } else {
        val_samples
    };
    let initial_params = model.param_count();
    let initial_arch = model.architecture_summary();
    let init_val = model.evaluate(eval_val);
    let (initial_scan, initial_matrices, initial_passes) =
        spot_expressivity_bottleneck_with_matrices(model, samples);

    let mut step_logs = Vec::with_capacity(steps);
    let mut accepted_steps = 0usize;
    let mut cached_first = Some((initial_scan.clone(), initial_matrices, initial_passes));

    for _ in 0..steps {
        let (scan, mut matrices, scan_passes) = match cached_first.take() {
            Some(first) => first,
            None => spot_expressivity_bottleneck_with_matrices(model, samples),
        };
        let Some(target_layer) = select_top_bottleneck_layer(&scan, neurons_per_step) else {
            break;
        };
        let precomputed = matrices.get_mut(target_layer).and_then(Option::take);
        let mut step = gromo_grow_layer_with_precomputed_bottleneck(
            model,
            target_layer,
            neurons_per_step,
            samples,
            eval_val,
            precomputed,
        );
        step.train_steps_executed = step.train_steps_executed.saturating_add(scan_passes);
        if step.accepted {
            accepted_steps += 1;
        }
        step_logs.push(step);
    }

    let final_val = model.evaluate(eval_val);
    GroMoReport {
        initial_params,
        final_params: model.param_count(),
        initial_arch,
        final_arch: model.architecture_summary(),
        initial_val_acc: init_val.accuracy,
        final_val_acc: final_val.accuracy,
        initial_val_loss: init_val.loss,
        final_val_loss: final_val.loss,
        bottleneck_scan: initial_scan,
        steps: step_logs,
        accepted_steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::{build_pow_dataset, BlockHeader};
    use crate::model::{Activation, HyperParams};
    use crate::rng::Rng;

    #[test]
    fn top_k_svd_recovers_known_rank2_matrix_and_handles_zero_safely() {
        // Construct exact rank-2 matrix A = 5.0 * u1 v1^T + 2.0 * u2 v2^T (4 x 5).
        let rows = 4usize;
        let cols = 5usize;
        let u1 = [0.5, 0.5, 0.5, 0.5];
        let u2 = [0.5, -0.5, 0.5, -0.5];
        let v1 = [1.0, 0.0, 0.0, 0.0, 0.0];
        let v2 = [0.0, 0.6, 0.8, 0.0, 0.0];
        let s1_true = 5.0;
        let s2_true = 2.0;

        let mut mat = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                mat[r * cols + c] = s1_true * u1[r] * v1[c] + s2_true * u2[r] * v2[c];
            }
        }

        let (us, sigmas, vs) = top_k_svd(&mat, rows, cols, 3);
        assert_eq!(sigmas.len(), 2, "rank-2 matrix should yield exactly 2 nonzero singular values");
        assert!((sigmas[0] - s1_true).abs() < 1e-6, "s1={} != 5.0", sigmas[0]);
        assert!((sigmas[1] - s2_true).abs() < 1e-6, "s2={} != 2.0", sigmas[1]);

        // Reconstruct and verify Frobenius residual < 1e-6.
        let mut resid_sq = 0.0;
        for r in 0..rows {
            for c in 0..cols {
                let mut approx = 0.0;
                for k in 0..sigmas.len() {
                    approx += sigmas[k] * us[k][r] * vs[k][c];
                }
                let diff = mat[r * cols + c] - approx;
                resid_sq += diff * diff;
            }
        }
        let residual = resid_sq.sqrt();
        assert!(residual < 1e-6, "SVD reconstruction residual too large: {residual}");

        // Verify orthonormality of singular vectors.
        assert!(dot(&us[0], &us[1]).abs() < 1e-6);
        assert!(dot(&vs[0], &vs[1]).abs() < 1e-6);
        assert!((l2_norm(&us[0]) - 1.0).abs() < 1e-6);
        assert!((l2_norm(&vs[1]) - 1.0).abs() < 1e-6);

        // Zero matrix must be handled cleanly with zero NaNs.
        let zeros = vec![0.0; rows * cols];
        let (zu, zs, zv) = top_k_svd(&zeros, rows, cols, 2);
        assert!(zu.is_empty() && zs.is_empty() && zv.is_empty());
        assert!(zs.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gromo_grow_layer_expands_params_and_svd_init_reduces_r4_pow_loss() {
        let template = BlockHeader::build_candidate_template(1, 12, 42);
        let ds = build_pow_dataset(&template, 4, false, 360, 42);

        // Start intentionally narrow (width=2) so a genuine expressivity bottleneck exists on R=4 PoW.
        let mut rng = Rng::new(77);
        let mut model = NeuralModel::new_seed(
            0,
            ds.input_dim,
            2,
            ds.num_classes,
            Activation::Tanh,
            HyperParams {
                lr: 0.02,
                l2: 1e-4,
                ..HyperParams::default()
            },
            &mut rng,
        );
        model.attach_dataset_metadata(&ds);
        model.train_adam(&ds.train, 8, None);

        let scan = spot_expressivity_bottleneck(&model, &ds.train);
        assert_eq!(scan.len(), 1);
        assert!(scan[0].bottleneck_norm > 0.0 && scan[0].bottleneck_norm.is_finite());

        let params_before = model.param_count();
        let step = gromo_grow_layer(&mut model, 0, 4, &ds.train, &ds.val);

        assert!(step.bottleneck_norm > 0.0);
        assert!(!step.singular_values.is_empty());
        assert!(
            step.svd_init_train_loss < step.train_loss_before,
            "GroMo SVD initialization should strictly reduce training loss on R=4 PoW: before={:.6}, svd_init={:.6}",
            step.train_loss_before,
            step.svd_init_train_loss
        );
        assert!(step.accepted, "expected GroMo growth on narrow R=4 model to pass Tier-0 gate: {}", step.reason);
        assert_eq!(step.train_steps_executed, 26, "expected 1 bottleneck pass + 25 Adam refinement steps");
        assert!(model.param_count() > params_before);
        assert_eq!(model.layers[0].out_dim, 6);

        // Verify all outputs remain strictly finite on test set.
        for s in &ds.test {
            let logits = model.predict_logits(&s.features);
            assert!(logits.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn spot_bottleneck_counts_exact_backprop_passes_and_precomputed_avoids_double_pass() {
        let template = BlockHeader::build_candidate_template(1, 12, 99);
        let ds = build_pow_dataset(&template, 4, false, 120, 99);
        let mut rng = Rng::new(123);

        // 1-hidden-layer MLP -> exactly 1 full-dataset backprop pass on spot.
        let mut model1 = NeuralModel::new_seed(
            0,
            ds.input_dim,
            4,
            ds.num_classes,
            Activation::Tanh,
            HyperParams::default(),
            &mut rng,
        );
        model1.train_adam(&ds.train, 4, None);
        let (rep1, mut mats1, passes1) =
            spot_expressivity_bottleneck_with_matrices(&model1, &ds.train);
        assert_eq!(rep1.len(), 1);
        assert_eq!(passes1, 1);
        let (rep1_p, passes1_p) = spot_expressivity_bottleneck_with_passes(&model1, &ds.train);
        assert_eq!(rep1_p.len(), 1);
        assert_eq!(passes1_p, 1);

        // Empty sample slice executes 0 backprop passes.
        let (_, empty_passes) = spot_expressivity_bottleneck_with_passes(&model1, &[]);
        assert_eq!(empty_passes, 0);

        // Precomputed bottleneck avoids recomputing the bottleneck matrix (25 Adam steps vs 26).
        let mut clone_pre = model1.clone();
        let mut clone_fresh = model1.clone();
        let pre_bm = mats1[0].take();
        let step_pre = gromo_grow_layer_with_precomputed_bottleneck(
            &mut clone_pre,
            0,
            2,
            &ds.train,
            &ds.val,
            pre_bm,
        );
        let step_fresh = gromo_grow_layer(&mut clone_fresh, 0, 2, &ds.train, &ds.val);
        assert_eq!(step_pre.train_steps_executed, 25);
        assert_eq!(step_fresh.train_steps_executed, 26);
        assert_eq!(clone_pre.flatten_params(), clone_fresh.flatten_params());

        // 2-hidden-layer MLP -> exactly 2 full-dataset backprop passes on spot.
        let mut model2 = model1;
        assert!(model2.insert_residual_layer(0, Activation::Silu, &mut rng));
        assert_eq!(model2.num_hidden_layers(), 2);
        let (rep2, passes2) = spot_expressivity_bottleneck_with_passes(&model2, &ds.train);
        assert_eq!(rep2.len(), 2);
        assert_eq!(passes2, 2);
    }
}
