# `swarm-sort` (v0.4 — Live-Researched AI Model Builder & Code-Synthesizing Swarm Sort)

A zero-dependency pure-Rust **Swarm Sort** engine that researches your requested AI topic live across **arXiv**, **Hugging Face Hub**, and **GitHub**, discovers and validates open datasets from **Hugging Face Datasets Server**, plans a model blueprint, and builds a complete, trained, runnable AI model from inside an **Odd-Even Parallel Pairwise Swarm Sort** powered by an auto-scaling **Elemental Swarm** (`neon`, `carbon`, `argon`, `hydrogen`, `helium`, `lithium`, `boron`, `silicon`, ...) across **NVIDIA NIM**, **Token Harbor**, and deterministic **Local Rust TCB**.

## What `v0.4.0` Does End-to-End

1. **Live World Research Stage (`research` & `--live-research`)** — [src/research_web.rs](src/research_web.rs)
   - Queries **arXiv** (`export.arxiv.org`), **Hugging Face Hub** (`/api/models` + `/api/datasets`), and **GitHub Search** in parallel.
   - Distills papers, SOTA models, and repos through `argon` (Researcher via NVIDIA NIM / Token Harbor, with Local TCB fallback) into `out/research_dossier.json` and feeds insights directly into `neon` (Blueprint Planner) and the Code Factory.

2. **Public Dataset Discovery & Auto-Loader (`fetch-data`, `--auto-data`, `--hf-dataset`)** — [src/data_hub.rs](src/data_hub.rs)
   - Streams real open tabular & text datasets directly from **Hugging Face Datasets Server** (`datasets-server.huggingface.co`) into local cached `.csv` or `.txt` files (`out/datasets/`).
   - Enforces Tier-0 data hygiene: skips gated datasets, drops monotonic leakage ID columns (`Id`, `id`, `index`), fits z-score normalization strictly on the Train split, and verifies every file through `Dataset::from_csv` or `TextCorpus::from_file`.

3. **Native Multi-Architecture Builder + Inference (`build`, `predict`, `generate`)**
   - **MLP (`--arch mlp`)**, **Mixture-of-Experts (`--arch moe`)**, **1D ConvNet (`--arch conv1d`)**, and **Causal Self-Attention Transformer LM (`--arch transformer`)** with exact analytical Adam backprop, dynamic width/depth/expert/filter/block growth, IEEE-754 mantissa bit-sensitivity scan & refinement, JSON checkpoint export/reload, and live `predict` / `generate` inference.

4. **Code-Synthesizing Swarm Sort Factory (`factory`)** — [src/factory.rs](src/factory.rs)
   - Evolves standalone runnable **Python** or **Rust** AI model projects under an immutable Tier-0 Code Critic (static safety filter → compile/syntax → unit tests → real Train/Val execution → strict no-regression ranking).

*(On hold by design until blueprint alignment: GPU / Kaggle Training Bridge.)*

## Quick Start

```bash
# Run all 23 unit, gradient, safety, research, data-hub, and factory tests
cargo test

# 1. Run standalone Live World Research on any AI topic
cargo run --release -- research --request "mixture of experts medical heart failure diagnosis"

# 2. Full pipeline: Live Research + Auto Public HF Dataset + MoE Swarm Sort + Export
cargo run --release -- build \
  --request "build an MoE model for heart failure medical diagnosis" \
  --live-research --auto-data --export out/heart_moe.json

# 3. Full pipeline: Live Research + Public HF TinyStories + Causal Transformer LM + Generate
cargo run --release -- build \
  --request "build a tiny transformer language model for short stories" \
  --live-research --auto-data --max-rows 40 --export out/stories_lm.json
cargo run --release -- generate --model out/stories_lm.json --prompt "Once upon a " --tokens 100

# 4. Train directly on any open Hugging Face dataset by ID (auto-drops Id leakage columns)
cargo run --release -- build --hf-dataset scikit-learn/iris --arch mlp --export out/iris_mlp.json
cargo run --release -- predict --model out/iris_mlp.json --input "5.1,3.5,1.4,0.2"

# 5. Synthesize a standalone Python or Rust AI model project informed by live research
cargo run --release -- factory \
  --request "build a residual clinical risk classifier in python" \
  --live-research --auto-data --lang python --out-dir out/clinical_factory
```

## Two-Provider + Local Elemental Swarm Routing

API keys are loaded exclusively from environment variables or gitignored `.env` (see `.env.example`) and passed to `curl` via stdin (`--config -`). Use `--offline` for 100% local deterministic execution.
