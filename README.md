# `swarm-sort` (v0.6 — Frontier Inference, Selective Quantization, DSpine & Kaggle GPU Bridge)

A zero-dependency pure-Rust **Swarm Sort** engine (`std`-only) that researches your requested AI topic live across **arXiv**, **Hugging Face Hub**, **GitHub**, and **Kaggle Datasets**, discovers and validates open datasets, plans a model blueprint across **NVIDIA NIM** (Nemotron + **Kimi-K3.1-Pro**) & **Token Harbor**, and builds, quantizes, and serves complete trained AI models — locally in pure Rust, via synthesized **Python/Rust Code Factory**, or on **Kaggle Cloud GPUs (`NvidiaTeslaT4` T4 × 2 / `TpuV5E8`)**.

## What `v0.6.0` Adds & Does End-to-End

1. **Frontier Kimi-K3.1-Pro NVIDIA NIM Routing (`src/providers.rs`, `src/roster.rs`)**
   - Extends fast-JSON `chat_template_kwargs: {"enable_thinking": false}` handling to `kimi-k3` alongside `nemotron-3` (preserving `reasoning_content` fallback).
   - Adds `NVIDIA_NIM_KIMI_MODEL` (default `moonshotai/kimi-k3.1-pro`) as a specialist/backup route on `neon`, `argon`, and `boron`.

2. **Selective Precision MoE/Model Quantization (`quant-bench`, `src/model.rs`)**
   - Implements Kimi-K3.1-Pro `kda-all` selective precision: for **MoE**, quantizes **only** routed expert weights while keeping routers, biases, and output layers at 100% FP64/FP32; for **MLP/Conv1D**, quantizes hidden dense weights while keeping input stems, output heads, and biases at full precision.
   - Supports **Bonsai Ternary 1.58-bit** (`ternary158`), **EXL3 Block-32 2-bit** (`int2_exl3`), and **`llm.asm` Block-32 INT8** (`int8_block32`), reporting effective bits-per-weight (`eff_bpw`), BF16 compression ratio (`compression_x`), accuracy/loss parity, and exact output `logit_cosine`.

3. **DSpine Adjacent Causal Speculative Drafting (`generate --speculative`, `src/transformer.rs`)**
   - Adds lossless parallel `k`-token speculative decoding (`TransformerLm::generate_speculative`) using a shallow-layer early-exit + adjacent causal predecessor feature injection drafter (inspired by DSpine, arXiv:2609.36173), guaranteeing **100% exact greedy token parity** with standard autoregressive decoding.

4. **Kaggle Cloud GPU Bridge v0.6 (`kaggle-build`, `kaggle-probe`, `kaggle-status`, `kaggle-pull`, `src/kaggle_bridge.rs`)**
   - **`SparseMoENet`**: adds a dedicated full-precision **Shared Expert** (`self.shared_expert`) alongside routed experts (`self.experts`) and runs a post-training **Selective Routed-Expert Quantization Parity Bench** (`Int2` + `Ternary 1.58-bit` + `Block-INT8`), emitting `eff_bpw`, `compression_x`, `quant_test_metric`, and `quant_logit_cosine` in `metrics.json`.
   - **`ModernCausalTransformerLM`**: adds **DSpine Layer-Wise Gated Adjacent Causal Injection** (`self.dspine_proj` + zero-initialized `self.dspine_gate`), layer-wise output-embedding auxiliary supervision (`0.08 * sum_l CE(lm_head(norm_f(h_l)), targets)`), and a post-training `k=4` **DSpine Speculative Verification Benchmark** emitting `dspine_avg_accepted_len`, `dspine_exact_parity`, and `dspine_speedup_x`.
   - Backward-compatible `metrics.json` parser & Immutable Local Tier-0 Critic (`tier0_verification.json`).

5. **Live World Research, Public Dataset Hub, Native Pure-Rust Builder & Code Factory**
   - Parallel live queries across arXiv, Hugging Face, Kaggle Datasets, and GitHub (`research`, `--live-research`), zero-leakage train-only dataset normalization (`fetch-data`, `--auto-data`), native pure-Rust MLP/MoE/Conv1D/Transformer LM Swarm Sort (`build`, `predict`, `generate`), and standalone Python/Rust Code Factory (`factory`).

## Quick Start

```bash
# Run all unit, gradient, selective quantization, DSpine parity, safety & bridge tests
cargo test

# 1. Verify NVIDIA NIM (Nemotron + Kimi-K3.1-Pro) + Token Harbor + Kaggle Bridge connectivity
cargo run --release -- probe

# 2. Build a local pure-Rust MoE model and benchmark Selective Precision Quantization
cargo run --release -- build --arch moe --task bitlogic --export out/moe_bitlogic.json
cargo run --release -- quant-bench --model out/moe_bitlogic.json --task bitlogic
cargo run --release -- quant-bench --model out/moe_bitlogic.json --task bitlogic --quant int2

# 3. Build a local pure-Rust Transformer LM and run DSpine lossless speculative generation
cargo run --release -- build --arch transformer --export out/champion_lm.json
cargo run --release -- generate --model out/champion_lm.json --prompt "swarm " --tokens 48 --speculative

# 4. Dry-run or push a v0.6 Kaggle T4x2 GPU Shared-Expert MoE or DSpine Transformer build
cargo run --release -- kaggle-build \
  --request "build a sparse MoE heart failure risk classifier on Kaggle GPU" \
  --live-research --auto-data --arch moe --rounds 2 --out-dir out/kaggle_heart_moe

cargo run --release -- kaggle-build \
  --request "build a causal transformer language model for short stories" \
  --arch transformer --hf-dataset roneneldan/TinyStories --dry-run --out-dir out/kaggle_dspine_lm
```

## Security & Secret Hygiene

- API keys (`NVIDIA_NIM_API_KEY`, `TOKEN_HARBOR_API_KEY`) are loaded from environment variables or gitignored `.env` (see `.env.example`) and passed to `curl` via stdin (`--config -`).
- Kaggle credentials live exclusively in `~/.kaggle/access_token` (`chmod 600`) or `KAGGLE_API_TOKEN` and are never passed on CLI arguments or written into generated notebooks (enforced by `validate_kaggle_script_safety`).
- Use `--offline` for 100% local deterministic LLM fallback (`local-tcb`).
