# `swarm-sort` (v0.8 — Autonomous Bitcoin PoW Explorer & Reduced-Round SHA-256 Cryptanalysis, Platonic Reasoning Core, Frontier Inference & Kaggle GPU Bridge)

A zero-dependency pure-Rust **Swarm Sort** engine (`std`-only) that researches your requested AI topic live across **arXiv**, **Hugging Face Hub**, **GitHub**, and **Kaggle Datasets**, discovers and validates open datasets, measures **Platonic representation alignment**, runs a **weight-tied looped small reasoning core with entropy-gated external tools**, explores **Bitcoin proof-of-work block headers & reduced-round SHA-256 neural cryptanalysis 100% locally**, and builds, quantizes, and serves complete trained AI models — locally in pure Rust, via synthesized **Python/Rust Code Factory**, or on **Kaggle Cloud GPUs (`NvidiaTeslaT4` T4 × 2 / `TpuV5E8`)**.

## What `v0.8.0` Adds

1. **Bit-Exact FIPS 180-4 SHA-256, Bitcoin 80-Byte Block Header & Avalanche Ladder (`btc-pow`, `src/btc_pow.rs`)**
   - Implements pure-Rust zero-dependency `sha256`, `sha256d`, Bitcoin Block 0 midstate optimization + reduced-round Block 1 compression (`sha256_header_reduced_rounds`), exact 80-byte `BlockHeader` serialization, compact `nBits` 256-bit target verification, and bit-exact Bitcoin Genesis Block #0 (`000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f`, `43` leading zero bits, `0x1d00ffff` target).
   - Trains Swarm Sort `MoE`/`MLP`/`Conv1d` models on 36-bit header/nonce features across the **Cryptographic Avalanche Ladder** (`R=4`, `R=5`, `R=6`, `R=8`, and `Full 64-round Bitcoin SHA-256d`), demonstrating genuine reduced-round cryptanalysis at `R=4` and the honest cryptographic avalanche wall at full 64-round SHA-256d.
   - Runs an **Autonomous Candidate Block Header Generator & AI-Guided Nonce Explorer** verified by the immutable `BlockHeader::pow_hash()` Tier-0 Verifier head-to-head against a sequential SHA-256d brute-force baseline, exporting reloadable `btc_pow_full64_model.json`, `btc_pow_reduced_r4_model.json`, and `btc_pow_benchmark.json`.
   - Enforces a hard local-only spec guard (`ResolvedPlan::BtcPowModel` in `src/spec.rs`) so Bitcoin PoW workloads are **never** routed or pushed to Kaggle GPUs.

## What `v0.7.0` & `v0.6.0` Foundations Provide

1. **Platonic Representation Alignment Engine (`platonic-bench`, `src/platonic.rs`, `src/model.rs`)**
   - Inspired by *The Platonic Representation Hypothesis* (arXiv:2405.07987), implements exact **Linear CKA** (`linear_cka`, rotation/scale-invariant and works cleanly when `d_a != d_b`) and Section 2.1 **Mutual k-NN** (`mutual_knn` on L2-normalized cosine neighborhoods).
   - Adds `NeuralModel::hidden_representations` and controlled Teacher-vs-Student **Platonic Distillation** (task CE + KL logit distillation + exact analytical Linear CKA / Gram-matrix geometry alignment), measuring accuracy, CKA, Mutual k-NN, parameter reduction, and reasoning efficiency (`acc / log10(params)`).

2. **Weight-Tied Looped Small Reasoning Core & Entropy-Gated Tool Runtime (`reason`, `src/reasoning_core.rs`)**
   - Wraps a single weight-tied compact `TransformerBlock` executed iteratively for `1..=max_loops` thinking steps with fixed-capacity loop-step embeddings and a learned residual loop gate — preserving the **exact same parameter count** regardless of loop count.
   - Tracks normalized predictive Shannon entropy `H_norm = -sum(p * ln(p)) / ln(V)` and latent delta `||h^(k) - h^(k-1)||_2` per loop with adaptive early halting (`H_norm < halt_threshold && delta < 0.02`).
   - Offloads uncertain or exact-compute queries to real deterministic tools instead of hallucinating: `CALC` (safe pure-Rust recursive-descent math parser `eval_math_expr`), `KNOWLEDGE_SEARCH` (local verified KB + optional live arXiv/HF/GitHub/Kaggle research), `MODEL_INFER` (exported `NeuralModel` JSON live inference), and `TIER0_VERIFY`, with pure `--offline` Local TCB synthesis or optional grounded `neon`/`argon` synthesis.

3. **Kaggle Cloud Bridge `PlatonicCore` (`kaggle-build --arch platonic`, `src/kaggle_bridge.rs`)**
   - Adds `KaggleModelArch::PlatonicCore` (`platonic` / `looped` / `reasoning` / `platonic-core`) backed by **`PlatonicLoopedReasoningLM`**: 1 shared `ModernTransformerBlock` looped `max(3, depth)` times with `loop_emb`, zero-init `loop_gates`, and DSpine layer-wise gated adjacent causal injection (~3×–4× smaller than an unrolled baseline LM).
   - Evaluates exact PyTorch/NumPy `platonic_cka`, `platonic_mutual_knn`, `loop_depth`, `param_compression_vs_baseline`, `mean_entropy`, `uncertainty_fetch_rate`, and DSpine `k=4` speculative verification, with backward-compatible `metrics.json` parsing and Tier-0 CPU budget clamping.

4. **v0.6 Foundations Preserved**
   - Frontier **Kimi-K3.1-Pro + Nemotron** NVIDIA NIM & Token Harbor routing, **Selective Precision MoE/Model Quantization** (`quant-bench`: `ternary158`, `int2_exl3`, `int8_block32`), **DSpine lossless `k`-token speculative drafting** (`generate --speculative`), live multi-source research (`research`), public dataset hub (`fetch-data`), and Python/Rust Code Factory (`factory`).

## Quick Start

```bash
# Run all unit, Bitcoin PoW/SHA-256, Platonic CKA/mKNN, Looped Reasoning Core, quantization & bridge tests
cargo test

# 0. Run Autonomous Bitcoin PoW Explorer & Reduced-Round SHA-256 Neural Cryptanalysis (100% local)
cargo run --release -- btc-pow --arch moe --difficulty-bits 12 --blocks 3 --offline --out-dir out/btc_pow_model
# Or via natural-language request (strictly guarded to local BtcPowModel, never Kaggle):
cargo run --release -- build --request "build an AI model to explore Bitcoin proof-of-work headers and nonces" --offline
# Live inference on the exported 36-feature full-64-round PoW policy model:
cargo run --release -- predict --model out/btc_pow_model/btc_pow_full64_model.json

# 1. Run Platonic Representation Alignment benchmark (Teacher vs Raw Student vs Platonic-Distilled Student)
cargo run --release -- platonic-bench --task bitlogic --arch moe
cargo run --release -- platonic-bench --task spirals --arch mlp

# 2. Run Weight-Tied Looped Small Reasoning Core with Entropy-Gated Tools (100% offline deterministic)
cargo run --release -- reason \
  --request "Compute (42.5 * 8) + sqrt(144) and explain how a small reasoning core avoids hallucinating arithmetic" \
  --loops 4 --entropy-thresh 0.45 --offline --export out/reasoning_trace.json

# 3. Dry-run or push a v0.7 Kaggle Platonic Looped Reasoning LM build
cargo run --release -- kaggle-build \
  --request "build a weight-tied platonic looped reasoning language model" \
  --arch platonic --dry-run --out-dir out/kaggle_platonic_core

# 4. Selective Precision MoE Quantization & DSpine Speculative Generation
cargo run --release -- build --arch moe --task bitlogic --export out/moe_bitlogic.json
cargo run --release -- quant-bench --model out/moe_bitlogic.json --task bitlogic
cargo run --release -- build --arch transformer --export out/champion_lm.json
cargo run --release -- generate --model out/champion_lm.json --prompt "swarm " --tokens 48 --speculative
```

## Security & Secret Hygiene

- API keys (`NVIDIA_NIM_API_KEY`, `TOKEN_HARBOR_API_KEY`) are loaded from environment variables or gitignored `.env` (see `.env.example`) and passed to `curl` via stdin (`--config -`).
- Kaggle credentials live exclusively in `~/.kaggle/access_token` (`chmod 600`) or `KAGGLE_API_TOKEN` and are never passed on CLI arguments or written into generated notebooks (enforced by `validate_kaggle_script_safety`).
- Use `--offline` for 100% local deterministic reasoning & Local TCB fallback (`local-tcb`).
