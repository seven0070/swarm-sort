# `swarm-sort` (v0.5 — Live-Researched AI Model Builder, Code Factory & Kaggle GPU Bridge)

A zero-dependency pure-Rust **Swarm Sort** engine that researches your requested AI topic live across **arXiv**, **Hugging Face Hub**, **GitHub**, and **Kaggle Datasets**, discovers and validates open datasets from **Hugging Face** and **Kaggle**, plans a model blueprint, and builds a complete, trained, runnable AI model — either locally in pure Rust, via synthesized **Python/Rust Code Factory**, or directly on **Kaggle Cloud GPUs (`NvidiaTeslaT4` T4 × 2 / `TpuV5E8`)** with a **Multi-Round Cloud Feedback Loop** and an immutable local **Tier-0 Critic**.

## What `v0.5.0` Does End-to-End

1. **Live World Research Stage (`research` & `--live-research`)** — [src/research_web.rs](src/research_web.rs)
   - Queries **arXiv** (`export.arxiv.org`), **Hugging Face Hub** (`/api/models` + `/api/datasets`), **Kaggle Datasets** (`kaggle datasets list`), and **GitHub Search** in parallel.
   - Distills papers, SOTA models, datasets, and repos through `argon` (Researcher via NVIDIA NIM / Token Harbor, with Local TCB fallback) into `out/research_dossier.json` and feeds insights into `neon` (Blueprint Planner), the Code Factory, and Kaggle GPU rounds.

2. **Public Dataset Discovery & Auto-Loader (`fetch-data`, `--auto-data`, `--hf-dataset`, `--kaggle-dataset`)** — [src/data_hub.rs](src/data_hub.rs)
   - Supports **both** Hugging Face Datasets Server (`datasets-server.huggingface.co`) and **Kaggle Datasets** (`kaggle datasets download --unzip`, plus zero-bandwidth native `/kaggle/input/<slug>` mounting for Kaggle GPU runs).
   - Enforces Tier-0 data hygiene: drops monotonic leakage ID columns (`Id`, `id`, `patient_id`, `index`), deterministically encodes low-cardinality categorical columns, fits z-score normalization strictly on the Train split, and validates every local file through `Dataset::from_csv` or `TextCorpus::from_file`.

3. **Kaggle Cloud GPU Swarm Sort Bridge & Multi-Round Feedback Loop (`kaggle-build`, `kaggle-probe`, `kaggle-status`, `kaggle-pull`, `--backend kaggle`)** — [src/kaggle_bridge.rs](src/kaggle_bridge.rs)
   - Generates private (`is_private: true`) Kaggle GPU bundles (`kernel-metadata.json` + `train_swarm_gpu.py`) defaulting to **`NvidiaTeslaT4` (T4 × 2 GPU)** (override with `--accelerator cpu|TpuV5E8`).
   - Runs a real **PyTorch CUDA/AMP Odd-Even Parallel Pairwise Swarm Sort** on Kaggle across 4 GPU architectures:
     - **`mlp`**: Deep Residual Tabular MLP (LayerNorm + SiLU + Dropout)
     - **`moe`**: Sparse Top-K Mixture-of-Experts with auxiliary load-balancing loss
     - **`conv1d`**: Multi-Scale 1D-CNN + Squeeze-Excite Residual Blocks
     - **`transformer`**: Modern Causal Transformer LM (**RMSNorm + RoPE + SwiGLU + SDPA + AMP**)
   - Applies pre-flight Tier-0 safety filtering + local `python3 -m py_compile`, pushes via `kaggle kernels push`, polls `kaggle kernels status`, captures logs, downloads `best_model.pt` + `metrics.json` + `lineage.json` + `infer.py`, and audits every run through the **Immutable Local Tier-0 Critic** (`tier0_verification.json`).
   - Supports `--rounds N` Multi-Round Cloud Feedback Loops: feeds Round `k`'s real Kaggle GPU test/val metrics back into `neon` to redesign Round `k+1` and promotes the strictly best verified checkpoint to `<out_dir>/champion/`.

4. **Native Pure-Rust Multi-Architecture Builder + Inference (`build`, `predict`, `generate`)**
   - **MLP (`--arch mlp`)**, **Mixture-of-Experts (`--arch moe`)**, **1D ConvNet (`--arch conv1d`)**, and **Causal Self-Attention Transformer LM (`--arch transformer`)** with exact analytical Adam backprop, dynamic growth, IEEE-754 mantissa bit-sensitivity scan & refinement, JSON checkpoint export/reload, and live `predict` / `generate` inference.

5. **Code-Synthesizing Swarm Sort Factory (`factory`)** — [src/factory.rs](src/factory.rs)
   - Evolves standalone runnable **Python** or **Rust** AI model projects under an immutable Tier-0 Code Critic (static safety → compile/syntax → unit tests → real Train/Val execution → strict no-regression ranking).

## Quick Start

```bash
# Run all unit, gradient, safety, research, data-hub, Kaggle bridge, and factory tests
cargo test

# 1. Verify NVIDIA NIM + Token Harbor + Kaggle GPU Bridge connectivity
cargo run --release -- probe
cargo run --release -- kaggle-probe

# 2. Full Kaggle T4x2 GPU Swarm Sort build with Live World Research + native Kaggle dataset mount
cargo run --release -- kaggle-build \
  --request "build a sparse MoE heart failure risk classifier on Kaggle GPU" \
  --live-research --auto-data --arch moe --rounds 2 --out-dir out/kaggle_heart_moe

# 3. Train a Modern RoPE + SwiGLU Causal Transformer LM on Kaggle T4x2 GPU
cargo run --release -- kaggle-build \
  --request "build a causal transformer language model for short stories" \
  --arch transformer --hf-dataset roneneldan/TinyStories --out-dir out/kaggle_stories_lm

# 4. Dry-run any Kaggle GPU bundle locally (pre-flight Tier-0 safety + py_compile, zero GPU quota used)
cargo run --release -- kaggle-build \
  --request "build a multi-scale conv1d signal classifier" \
  --arch conv1d --dry-run --out-dir out/kaggle_dryrun

# 5. Pull & locally Tier-0 verify any completed Kaggle kernel run
cargo run --release -- kaggle-status <user/slug> -v
cargo run --release -- kaggle-pull <user/slug> --out-dir out/kaggle_pulled

# 6. Local Pure-Rust Build directly from a Kaggle Dataset or Hugging Face Dataset
cargo run --release -- build \
  --kaggle-dataset andrewmvd/heart-failure-clinical-data \
  --arch moe --export out/local_heart_moe.json
```

## Security & Secret Hygiene

- API keys (`NVIDIA_NIM_API_KEY`, `TOKEN_HARBOR_API_KEY`) are loaded from environment variables or gitignored `.env` (see `.env.example`) and passed to `curl` via stdin (`--config -`).
- Kaggle credentials live exclusively in `~/.kaggle/access_token` (`chmod 600`) or `KAGGLE_API_TOKEN` and are never passed on CLI arguments or written into generated notebooks (enforced by `validate_kaggle_script_safety`).
- Use `--offline` for 100% local deterministic LLM fallback (`local-tcb`).
