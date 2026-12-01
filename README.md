# `swarm-sort` (v1.0.0 — Autonomous Continuously Evolving Pure-Rust AI Model-Building System)

A 100% zero-dependency pure-Rust (`std`-only) **Autonomous Recursive AI Model-Building System** capable of self-directed research, empirical limitation diagnosis, independent multi-domain experimentation, architectural mutation (`Mlp` / `Moe` / `Conv1d`), recursive meta-learning (`MetaEvolutionPolicy` UCB1), persistent cross-generation & multi-process knowledge retention (`--state-dir`), and strict zero-leakage independent unseen validation including **100% local Bitcoin PoW mining** — alongside **GroMo**, **NEAT**, **Avalanche EWC+Replay**, **ShinkaEvolve**, **Platonic representation alignment**, **weight-tied looped reasoning**, and the **Kaggle Cloud GPU Bridge**.

## What `v1.0.0` Adds

1. **Autonomous Multi-Generation Closed-Loop Engine (`evolve` / `autonomous`, `src/autonomous_loop.rs`)**
   - Executes continuous generations (`Gen 1 → Gen N`, resuming seamlessly across separate CLI invocations via `--state-dir`) through a closed scientific loop: **Inner-Val Self-Diagnosis → Self-Directed Research → Independent Experiment Arena → Strict Tier-0 Inner-Val Ratchet → Recursive Meta-Policy Adaptation → Read-Only Unseen Validation → Atomic Disk Persistence**.
   - Enforces a local-only routing guard (`ResolvedPlan::AutonomousEvolution` in `src/spec.rs`) so autonomous runs involving Bitcoin mining never route to Kaggle GPUs.
2. **Strict Zero-Leakage Independent Unseen Benchmark Suite (`src/unseen_bench.rs`)**
   - All model selection, promotion ratcheting, diagnosis, research memory, and MetaEvolutionPolicy updates read strictly from inner-validation splits (`inner_val`).
   - Evaluates promoted champions strictly read-only on untouched holdout sets across 4 domains (`Spirals`, `BitLogic`, `Waveforms`, and `Bitcoin R=4 PoW`) plus a **Fresh Per-Generation Novel Unseen Challenge** (and fresh unseen full 64-round regtest block headers at `height = 10_000 + gen * 1000`).
   - Enforces **mathematical nonce-space disjointness** for Bitcoin PoW: all training, inner-validation, Avalanche continual learning, and ShinkaEvolve evolution nonces satisfy `(nonce & 0x8000_0000) == 0`, while read-only Independent Unseen Validation nonces satisfy `(nonce & 0x8000_0000) != 0` (0% overlap by construction).
3. **Self-Diagnosis & Self-Directed Research Engine (`src/self_research.rs`)**
   - Ranks genuine empirical limitations (`WaveformTemporalGap`, `ManifoldUnderfitting`, `ManifoldOverfitting`, `BitLogicNonlinearityGap`, `BtcReducedRoundCeiling`, `CatastrophicForgetting`, `SearchPolicySelectivityGap`) and always reports `Full64CryptographicWall` honestly.
   - Consults persistent `research_memory` to avoid repeating recently failed hypotheses and emits targeted `ExperimentDirective`s (e.g., autonomously mutating flat `Waveforms` MLPs into shift-invariant `Conv1d`).
4. **Persistent Cross-Generation Knowledge Ledger & Recursive `MetaEvolutionPolicy` (`src/knowledge_store.rs`)**
   - Tracks UCB1 statistics over all 7 evolution operators (`gromo_svd_growth`, `arch_mutate_moe`, `arch_mutate_conv1d`, `arch_mutate_residual_mlp`, `neat_topology_continuation`, `avalanche_ewc_replay`, `shinka_policy_continuation`) and adapts `gromo_add_neurons`, `ewc_lambda`, `neat_gens_per_cycle`, `shinka_iters_per_cycle`, `swarm_passes`, and `preferred_general_family` recursively across generations.
   - Persists `knowledge_ledger.json`, `manifold_champion.json`, `bitlogic_champion.json`, `waveforms_champion.json`, `btc_champion_model.json`, `neat_champion_genome.json`, `shinka_archive.json`, `gen_NNNN/generation_report.json`, and `unseen_benchmark_report.md` to `--state-dir`.
5. **True Multi-Process Continuation (`src/neat.rs` & `src/shinka_evolve.rs`)**
   - Adds strict validated `NeatGenome::from_json` + `NeatEngine::evolve_from_seed` and `ShinkaArchive::from_json` + `ShinkaEngine::evolve_continuing` so subsequent CLI invocations resume directly from the exact persisted topology, innovation markers, and multi-island program archive.

## What `v0.9.0` Adds

1. **GroMo Dynamic Neural Growth (`src/gromo.rs`, `growingnet/gromo`, TMLR 2024)**
   - Computes exact per-layer **Expressivity Bottleneck Matrices** `M = (1/N) G^T X`, deterministic **top-k SVD via power iteration + Gram-Schmidt deflation**, autonomous bottleneck spotting (`||M||_F`), and function-preserving neuron expansion (`v_r` incoming, `-gamma * u_r` outgoing) with 1D validation line search over `gamma in [0.02, 0.05, 0.12, 0.25]`, brief Adam refinement, and an **Immutable Tier-0 no-regression rollback gate**.
2. **NEAT Structural Neuroevolution (`src/neat.rs`, `neat-python`)**
   - Full acyclic DAG `NeatGenome` with generation-scoped `InnovationTracker`, strict cycle prevention (`would_create_cycle`), function-preserving `mutate_add_node`, `mutate_add_connection`, `mutate_weights`, `toggle_connection`, exact compatibility distance `delta = c1*E/N + c2*D/N + c3*W_bar`, aligned gene `crossover`, speciation with fitness sharing, and evolved 36-bit feature importance extraction.
3. **Avalanche Continual Learning (`src/avalanche_cl.rs`, `ContinualAI/avalanche`)**
   - 4-experience sequential Bitcoin PoW stream (`R=4 Template A -> R=4 Template B -> R=5 Template C -> Full 64-round SHA-256d Template D`) comparing **Naive Continual** vs. **Empirical-Fisher EWC + Reservoir Experience Replay** with exact `4 x 4` retention matrices `R[t][j]`, Average Accuracy, Backward Transfer (BWT), and Average Forgetting reduction.
4. **ShinkaEvolve Algorithmic Self-Improvement (`src/shinka_evolve.rs`, `SakanaAI/ShinkaEvolve`, ICLR 2026)**
   - Multi-island `ShinkaArchive` with Power-Law/UCB parent sampling, periodic elite migration, behavioral novelty distance rejection, online NIM/Token Harbor or offline deterministic policy mutation, and a **Dual-Regime Tier-0 Verifier** (`R=4` top-k hit-rate enrichment + real full 64-round Bitcoin `SHA-256d` regtest discovery).
5. **Unified Self-Evolving Organism CLI (`btc-evolve`, `src/btc_evolve.rs`)**
   - Orchestrates Genesis Block #0 check → NEAT → GroMo → Avalanche → ShinkaEvolve → verified regtest block discovery strictly locally (enforced by `ResolvedPlan::BtcEvolveOrganism` in `src/spec.rs`, NEVER Kaggle!), exporting `btc_evolved_model.json`, `neat_champion_genome.json`, `shinka_archive.json`, and `btc_evolve_report.json`.

## What `v0.8.0`, `v0.7.0` & `v0.6.0` Foundations Provide

1. **Bit-Exact FIPS 180-4 SHA-256, Bitcoin 80-Byte Block Header & Avalanche Ladder (`btc-pow`, `src/btc_pow.rs`)**
   - Implements pure-Rust zero-dependency `sha256`, `sha256d`, Bitcoin Block 0 midstate optimization + reduced-round Block 1 compression (`sha256_header_reduced_rounds`), exact 80-byte `BlockHeader` serialization, compact `nBits` 256-bit target verification, and bit-exact Bitcoin Genesis Block #0 (`000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f`, `43` leading zero bits, `0x1d00ffff` target).
   - Trains Swarm Sort `MoE`/`MLP`/`Conv1d` models on 36-bit header/nonce features across the **Cryptographic Avalanche Ladder** (`R=4`, `R=5`, `R=6`, `R=8`, and `Full 64-round Bitcoin SHA-256d`), demonstrating genuine reduced-round cryptanalysis at `R=4` and the honest cryptographic avalanche wall at full 64-round SHA-256d.
   - Enforces a hard local-only spec guard (`ResolvedPlan::BtcPowModel` & `ResolvedPlan::BtcEvolveOrganism` in `src/spec.rs`) so Bitcoin PoW workloads are **never** routed or pushed to Kaggle GPUs.

2. **Platonic Representation Alignment Engine (`platonic-bench`, `src/platonic.rs`, `src/model.rs`)**
   - Inspired by *The Platonic Representation Hypothesis* (arXiv:2405.07987), implements exact **Linear CKA** (`linear_cka`, rotation/scale-invariant and works cleanly when `d_a != d_b`) and Section 2.1 **Mutual k-NN** (`mutual_knn` on L2-normalized cosine neighborhoods).
   - Adds `NeuralModel::hidden_representations` and controlled Teacher-vs-Student **Platonic Distillation** (task CE + KL logit distillation + exact analytical Linear CKA / Gram-matrix geometry alignment), measuring accuracy, CKA, Mutual k-NN, parameter reduction, and reasoning efficiency (`acc / log10(params)`).

3. **Weight-Tied Looped Small Reasoning Core & Entropy-Gated Tool Runtime (`reason`, `src/reasoning_core.rs`)**
   - Wraps a single weight-tied compact `TransformerBlock` executed iteratively for `1..=max_loops` thinking steps with fixed-capacity loop-step embeddings and a learned residual loop gate — preserving the **exact same parameter count** regardless of loop count.
   - Tracks normalized predictive Shannon entropy `H_norm = -sum(p * ln(p)) / ln(V)` and latent delta `||h^(k) - h^(k-1)||_2` per loop with adaptive early halting (`H_norm < halt_threshold && delta < 0.02`).
   - Offloads uncertain or exact-compute queries to real deterministic tools instead of hallucinating: `CALC` (safe pure-Rust recursive-descent math parser `eval_math_expr`), `KNOWLEDGE_SEARCH` (local verified KB + optional live arXiv/HF/GitHub/Kaggle research), `MODEL_INFER` (exported `NeuralModel` JSON live inference), and `TIER0_VERIFY`, with pure `--offline` Local TCB synthesis or optional grounded `neon`/`argon` synthesis.

4. **Kaggle Cloud Bridge `PlatonicCore` (`kaggle-build --arch platonic`, `src/kaggle_bridge.rs`)**
   - Adds `KaggleModelArch::PlatonicCore` (`platonic` / `looped` / `reasoning` / `platonic-core`) backed by **`PlatonicLoopedReasoningLM`**: 1 shared `ModernTransformerBlock` looped `max(3, depth)` times with `loop_emb`, zero-init `loop_gates`, and DSpine layer-wise gated adjacent causal injection (~3×–4× smaller than an unrolled baseline LM).
   - Evaluates exact PyTorch/NumPy `platonic_cka`, `platonic_mutual_knn`, `loop_depth`, `param_compression_vs_baseline`, `mean_entropy`, `uncertainty_fetch_rate`, and DSpine `k=4` speculative verification, with backward-compatible `metrics.json` parsing and Tier-0 CPU budget clamping.

5. **v0.6 Foundations Preserved**
   - Frontier **Kimi-K3.1-Pro + Nemotron** NVIDIA NIM & Token Harbor routing, **Selective Precision MoE/Model Quantization** (`quant-bench`: `ternary158`, `int2_exl3`, `int8_block32`), **DSpine lossless `k`-token speculative drafting** (`generate --speculative`), live multi-source research (`research`), public dataset hub (`fetch-data`), and Python/Rust Code Factory (`factory`).

## Quick Start

```bash
# Run all unit & integration tests (v1.0.0 autonomous evolution, zero-leakage unseen benchmarks, persistence, GroMo, NEAT, Avalanche, ShinkaEvolve, Bitcoin PoW, Platonic & Bridge)
cargo test

# 0. Run v1.0.0 Autonomous Multi-Generation Self-Evolving AI System (persists & resumes across separate runs!)
cargo run --release -- evolve --generations 3 --difficulty-bits 12 --blocks 2 --offline --state-dir out/autonomous_swarm
# Resume seamlessly from Gen 3 -> Gen 4 & Gen 5 reloading all persisted champions, NEAT genome, ShinkaArchive & MetaPolicy:
cargo run --release -- evolve --generations 2 --difficulty-bits 12 --blocks 2 --offline --state-dir out/autonomous_swarm
# Or trigger via natural-language request (strictly guarded to local AutonomousEvolution, never Kaggle):
cargo run --release -- build --request "Build a fully autonomous, continuously evolving AI model-building system with self-directed research, recursive self-improvement, persistent knowledge retention, and validation on unseen problems including Bitcoin mining" --offline

# 0a. Run v0.9 Self-Evolving Bitcoin PoW AI Organism (100% local: GroMo + NEAT + Avalanche + ShinkaEvolve)
cargo run --release -- btc-evolve --difficulty-bits 12 --blocks 3 --offline --out-dir out/btc_evolve_model
# Live inference on the exported 36-feature evolved neural model:
cargo run --release -- predict --model out/btc_evolve_model/btc_evolved_model.json
# Or via natural-language request (strictly guarded to local BtcEvolveOrganism, never Kaggle):
cargo run --release -- build --request "build a self-evolving bitcoin PoW organism with GroMo, NEAT, Avalanche and ShinkaEvolve" --offline

# 0b. Run v0.8 Autonomous Bitcoin PoW Explorer & Cryptographic Avalanche Ladder (100% local)
cargo run --release -- btc-pow --arch moe --difficulty-bits 12 --blocks 3 --offline --out-dir out/btc_pow_model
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
