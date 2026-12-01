# `swarm-sort` (v0.3 — Request-Driven AI Model Builder & Code-Synthesizing Swarm Sort)

A zero-dependency pure-Rust **Swarm Sort** engine that takes a plain-English AI model request (`--request "..."`) + optional data (`--data <csv|txt>`), plans a blueprint, and builds a complete, trained, runnable AI model from inside an **Odd-Even Parallel Pairwise Swarm Sort** powered by an auto-scaling **Elemental Swarm** (`neon`, `carbon`, `argon`, `hydrogen`, `helium`, `lithium`, `boron`, `silicon`, ...) across **NVIDIA NIM**, **Token Harbor**, and deterministic **Local Rust TCB**.

## What `v0.3` Builds End-to-End

1. **Native Multi-Architecture Models (`build` + `predict` / `generate`)**
   - **MLP (`--arch mlp`)** — Dynamic residual multi-layer perceptron (`relu`/`tanh`/`gelu`/`silu`, `+R` skips)
   - **Mixture-of-Experts (`--arch moe`)** — Learned softmax router + parallel expert FFNs (grows experts inside Swarm Sort)
   - **1D ConvNet (`--arch conv1d`)** — Learned 1D sliding convolution filters + global mean/max pooling (grows filters inside Swarm Sort; includes 1D `waveforms` signal benchmark)
   - **Causal Transformer LM (`--arch transformer`)** — Pure-Rust Pre-RMSNorm, Causal Multi-Head Self-Attention, GELU FFN, dynamic block & FFN growth, IEEE-754 bit-sensitivity scan & refinement, JSON checkpoint export, and autoregressive text generation (`generate`)
   - **Custom Data Loaders (`--data`)** — Tabular `.csv` loader (auto-header, string/int labels, train-only zero-leakage z-score normalization saved into the checkpoint) and `.txt` corpus loader for LM training
   - **Live Inference CLI** — `predict` (single vector or batch CSV with human class names & probabilities) and `generate` (prompt-conditioned autoregressive text sampling)

2. **Full Code-Synthesizing Swarm Sort (`factory`)**
   - Spawns $N$ isolated runnable AI model projects (**Python** or **Rust**), evolves their source files pairwise via **NVIDIA NIM + Token Harbor** (with local code-evolution fallback), gates every candidate under an **Immutable Tier-0 Code Critic** (static safety filter → compile/syntax check → unit tests → real Train/Val execution → strict no-regression score), bubbles Rank `#0` upward, and exports a standalone runnable package (`model.py`/`src/model.rs`, trained checkpoint, `infer.py`, `metrics.json`, `lineage.json`, `README.md`).

3. **Request-Driven Unified Blueprint Planner (`--request "..."`)**
   - Translates plain-English requests into the right engine (`mlp`, `moe`, `conv1d`, `transformer`, or `factory`) using `neon` (Architect) with deterministic local fallback.

## Quick Start

```bash
# Run all unit, finite-difference gradient, JSON round-trip, safety, and factory tests
cargo test

# Verify live NVIDIA NIM + Token Harbor connectivity
cargo run --release -- probe

# 1. Build a native MoE model from a natural-language request + run live prediction
cargo run --release -- build --request "build an MoE neural model for 5-bit parity logic" --export out/moe.json
cargo run --release -- predict --model out/moe.json --input "1,-1,1,-1,1"

# 2. Build a native 1D ConvNet for waveforms
cargo run --release -- build --request "build a 1D conv signal classifier" --export out/conv.json

# 3. Build a native Causal Transformer Language Model + generate text
cargo run --release -- build --request "build a tiny transformer language model" --export out/lm.json
cargo run --release -- generate --model out/lm.json --prompt "swarm " --tokens 100 --temp 0.7

# 4. Build a tabular model from your own CSV file
cargo run --release -- build --request "build a tabular classifier" --data my_data.csv --export out/csv_model.json

# 5. Run the Code-Synthesizing Swarm Sort Factory (standalone Python or Rust project)
cargo run --release -- factory --request "build a deep residual classifier in python" --lang python --out-dir out/my_py_model
cargo run --release -- factory --request "build a fast residual classifier in rust" --lang rust --out-dir out/my_rs_model
```

## Two-Provider + Local Elemental Swarm Routing

API keys are loaded exclusively from environment variables or gitignored `.env` (see `.env.example`) and passed to `curl` via stdin (`--config -`). Per-route circuit breakers fail over automatically across providers without disabling healthy routes, and `--offline` runs 100% locally on deterministic Rust TCB.

| Agent | Role | Primary Route | Failover Chain |
| --- | --- | --- | --- |
| `neon` | Architect | `nvidia-nim/nvidia/nemotron-3-ultra-550b-a55b` | `nemotron-3.5-super-vl-120b-a12b` → `deepseek-v4.1-flash:free` → `local-tcb` |
| `carbon` | Fast Builder | `token-harbor/deepseek-v4.1-flash:free` | `nemotron-3.5-lightning-30b-a3b` → `deepseek-v4-flash:free` → `local-tcb` |
| `argon` | Bit Researcher | `nvidia-nim/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `nemotron-3.5-super-vl-120b-a12b` → `deepseek-v4.1-flash:free` → `local-tcb` |
| `hydrogen` | Read-Only Auditor | `token-harbor/mimo-v2.6-flash:free` | `nemotron-3.5-bolt-e4b` → `mimo-v2.5:free` → `local-tcb` |
| `helium` | Read-Only Scout | `nvidia-nim/nvidia/nemotron-3.5-bolt-e4b` | `mimo-v2.5:free` → `local-tcb` |
| `lithium` | Optimizer Tuner | `token-harbor/deepseek-v4-flash:free` | `nemotron-3.5-lightning-30b-a3b` → `local-tcb` |
| `boron` | Pairwise Graft | `nvidia-nim/nvidia/nemotron-3.5-super-vl-120b-a12b` | `deepseek-v4.1-flash:free` → `local-tcb` |
| `silicon` | Low-Bit Specialist | `nvidia-nim/nvidia/nemotron-3.5-lightning-30b-a3b` | `mimo-v2.6-flash:free` → `local-tcb` |
