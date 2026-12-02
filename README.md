# `swarm-sort` (v4.0.0 — Open-Ended Recursively Self-Improving AI & Live Bitcoin Mainnet System)

A 100% zero-dependency, `#![forbid(unsafe_code)]` pure-Rust (`std`-only) **Open-Ended Recursively Self-Improving AI Model-Building & Live Bitcoin Mainnet System** combining DreamCoder-style hierarchical macro-primitive invention, evolved differentiable losses & gated residual blocks, live `rustc -O -D warnings` compiled-kernel binary execution, cryptographically chained version-controlled engine self-modification with automatic SHA-256 rollback (`EnginePatchVcs`), 6-domain unfamiliar continual learning (`Graph -> Chaos -> CellularAutomaton -> DynamicalControl -> ProtocolAnomaly -> Radial`), statistically powered 24-task blind unseen generalization (with exact gradient-step parity, exact integer-DP Wilcoxon signed-rank tests, closed-loop RK2 physics control rollouts, and 6 unseen continuous nonlinear ODE regression systems), stagnation-breaking open-ended multi-era curriculum escalation (empirically verified across **10,000 continuous neural-training generations** with 3-file live SHA-256 chaos recovery and **100,000 continuous core-evolution endurance generations** with flat OS `VmRSS`), and **100% local Operational Live Bitcoin Mainnet Mining** (live Stratum v1 pool connectivity with BIP-320 version-rolling & concurrent `clean_jobs=true` stale-work swaps, real BIP-141/144 raw mempool SegWit block assembly, 16-lane dual-accumulator safe-Rust SIMD `SHA-256d`, real Linux power-sensor auditing, and local OpenSSL AVX2 baseline comparison).

## What `v4.0.0` Adds

1. **Hierarchical Primitive Discovery, Live Compiled-Kernel Execution & Version-Controlled Auto-Rollback (`src/primitive_discovery.rs`, hardened `src/self_modify.rs`)**
   - **Dead-Code Elimination & Non-Myopic Policy Sanitization**: `eliminate_dead_code` (bit-exact IEEE-754 parity) and `sanitize_selection_policy` prevent degenerate dead-register `mean_gain`-only collapse.
   - **DreamCoder-Style Hierarchical `MacroPrimitiveLibrary`**: mines connected 2..=5 op sub-DAGs into depth-1 macros, composes depth `2..=4` higher-order macros, and synthesizes composed `ExprProgram`s with protected depth-1 slot floors.
   - **4th Open-Ended Primitive Family**: `EvolvedLossExpr` (sign-safe differentiable loss/gradient-shaping equations with exact analytical backprop for MLP/MoE/Conv1D) and `EvolvedLayerBlock` / `EvolvedGatedNet`.
   - **Live `CompiledKernelRunner`**: strict TCB separation (`rustc --crate-type lib -O -D warnings` + trusted `#![forbid(unsafe_code)]` binary driver speaking framed little-endian IEEE-754 stdin/stdout inside `env_clear()` with binary SHA-256 verification and `0.0e0` bit-exact parity).
   - **Version-Controlled Engine Self-Modification (`EnginePatchVcs`)**: real LCS unified diffs, cryptographic `commit_chain_sha256` hash chain, 4 independent gates (hardened static security audit blocking char/string literals, all `!` macro invocations, `use{...}` brace-import aliases, and standalone `std`/`core`/`alloc` tokens; isolated `rustc -O -D warnings` compile; 128-bit per-invocation nonced single-line parity verification; real measured `inner_val` regression gate), >512-commit archive compaction, atomic promotion, and automatic SHA-256-verified rollback.
2. **6 Unfamiliar Domains & Statistically Powered 24-Task Blind Unseen Suite (`src/unfamiliar_domains.rs`)**
   - Adds 4 non-mathematical-classification unfamiliar domains (zero external AI models, zero task-specific hardcoding): **`CellularAutomatonReasoning`** (elementary 1D CA Rules 30/54/90/110/150/184), **`DynamicalControlPolicy`** (2D RK2 damped inverted-pendulum/cart-stabilizer with real closed-loop physics rollouts), **`NonlinearSystemRegression`** (continuous ODE system identification: Lotka-Volterra, Damped Duffing, Van der Pol, Chemical Kinetics, evaluated by RMSE & $R^2$), and **`ProtocolAnomalyStream`** (byte-stream/telemetry burst/entropy/framing anomaly detection).
   - **6-Domain Continual Learning (`Graph -> Chaos -> CA -> Control -> Anomaly -> Radial`)**: Naive vs. Universal Empirical-Fisher EWC + Balanced Multi-Class Replay.
   - **24-Task Compute-Matched Blind Unseen Suite**: exact gradient-step parity (unconditionally billing every GroMo bottleneck pass and actual training step), equal 2-hidden-layer baseline capacity, exact paired Student-$t$, exact integer-DP Wilcoxon signed-rank test ($m \le 25$), Cohen's $d$, 95% bootstrap CI, and bit-for-bit zero-leakage invariance proofs.
3. **Stagnation-Breaking Open-Ended Auto-Curriculum & 10,000 / 100,000-Generation Sustained Evolution (`src/sustained_evo.rs`, `endurance-100k`)**
   - **`OpenEndedCurriculumManager` & `StagnationResolver`**: retires saturated/stagnant curriculum slots into an $O(1)$-bounded Long-Term Retention Bank (`<= 8` slots) and escalates across unfamiliar domains & higher dimensions (`curriculum_state.json` SHA-256-tracked for exact cross-process crash recovery), paired with per-species `MapElitesGrid`s and real OS `/proc/self/status` `VmRSS`/`VmHWM` telemetry.
   - **`swarm-sort endurance-100k`**: verifies 100,000 continuous core-evolution generations across 40 shifting optimization regimes with flat OS `VmRSS` and zero NaN/Inf errors.
4. **Operational Live Stratum v1 Pool Mining, Real BIP-141 SegWit Assembly & 16-Lane SIMD (`src/btc_live_pool.rs`, `btc-pool`)**
   - **Live Stratum v1 Pool Client (`run_live_stratum_mining_session`)**: real TCP connectivity (verified live against `public-pool.io:21496`), BIP-320 `mining.configure`, exact negotiated `extranonce2_size` (`1..=32`), method-first message dispatch, dedicated background reader thread with atomic `clean_epoch` stale-work swaps on `clean_jobs=true` and `set_version_mask`, live share submission, and strict resolved-IP live-vs-local segregation.
   - **Real BIP-141/144 Raw Mempool SegWit Block Assembly**: fetches real serialized live mainnet mempool transactions, validates BIP-144 (rejecting superfluous empty witnesses, duplicates, null-prevouts, and `> MAX_MONEY`), sums real fees into BIP-34+BIP-141 coinbase with exact witness commitment, and builds full multi-tx consensus blocks.
   - **16-Lane Dual-Accumulator Safe-Rust SIMD `SHA-256d`** (`MultiThreadSimdLane16Bip320`, 8th engine in `btc_arch_evolve`), real local OpenSSL AVX2 assembly baseline comparison, strictly segregated loopback Stratum+RPC verification, and **100% honest Linux hardware power sensor auditing** (`measured_watts = None` whenever KVM/container lacks RAPL/hwmon/discharging battery sensors).

## What `v3.0.0` Adds

1. **Open-Ended Symbolic Expression-VM Engine Evolution (`src/expr_vm.rs`)**
   - Breaks out of closed predefined enums by evolving arbitrary acyclic register-VM mathematical DAGs (`1..=24` SSA instructions over 19 finite, zero-division-safe ops) for three engine-level artifacts:
     - **`EvolvedUpdateRule`**: open-ended neural optimizer equations over 8 inputs (`g, m, v, w, lr, step_frac, grad_norm, param_norm -> delta_w`), head-to-head benchmarked vs. `baseline_adam` strictly on `inner_val`.
     - **`EvolvedActivationExpr` & `EvolvedActivationNet`**: open-ended differentiable 1D activations `f(x)` trained with exact analytical backpropagation in a 2-hidden-layer MLP against a matched-size standard `Tanh` network strictly on `inner_val`.
     - **`EngineSelectionExpr`**: self-improving evolutionary operator selection policy (`win_rate, mean_gain, trials_norm, log_total, cost_ratio, recency -> priority`), evaluated against UCB1 on live past `inner_val` operator outcomes and used **LIVE** inside the Experiment Arena to close the engine-level recursive loop.
   - Persists `expr_engine_archive.json` inside `--state-dir` under full SHA-256 checkpointing & chaos recovery with strict zero-leakage guarantees.
2. **Sandboxed `rustc` Code Synthesis, Security Audit & Atomic Rollback (`src/self_modify.rs`)**
   - Emits standalone `#![forbid(unsafe_code)]` pure-Rust source code for the top discovered optimizer equation, differentiable activation, and engine selection policy.
   - Enforces a strict static security boundary gate (blocking `std::process`, `std::net`, `std::fs`, `std::env`, `std::ffi`, `asm!`, `unsafe`, `extern`, `include_str!`, etc.) before compiling via `rustc --edition 2021 -O -D warnings`.
   - Executes the compiled verification binary inside an `env_clear()` sandbox to independently verify bit-exact parity (`max_abs_diff < 1e-9`) and measure native compiled-vs-VM speedup, promoting verified modules into `<state_dir>/verified_modules/` and `synthesized_modules_registry.json` (also SHA-256 checkpoint-tracked), or rolling back atomically on any failure. Disable optionally with `--no-self-modify`.
3. **4-Domain Unfamiliar Cross-Domain Continual Learning & Strict Compute-Matched 8-Task Blind Unseen Transfer (`src/continual_general.rs`)**
   - Introduces two genuinely unfamiliar zero-leakage `16D -> 4C` domains: **`GraphNeighborhoodTopology`** (random vertex-permuted 4×4 weighted adjacency graphs: `star_hub`, `cycle_ring`, `bipartite_split`, `dense_clique`) and **`ChaoticDynamicalSystem`** (16-step nonlinear trajectories: `logistic_periodic`, `logistic_chaotic`, `henon_attractor`, `damped_oscillator`).
   - Benchmarks **Naive Continual** vs. **Universal Empirical-Fisher EWC + Multi-Class Balanced Reservoir Replay** across 4 distinct domains (`Graph -> Chaos -> Temporal -> Radial`) and exports `general_continual_report.json`.
   - Runs a strict 3-way **8-Task Blind Unseen Suite** (`SingleShotStatic` vs. `ComputeMatchedBaseline` Best-of-5 at **exact gradient-step parity** vs. `EvolvedV3System` combining `AlgorithmLibrary`, `EvolvedUpdateRule`, `EvolvedActivationNet`, and `OperatorLibrary`), exporting exact paired Student-t two-tailed `p`-values to `compute_matched_blind_report.json`.
4. **Live Bitcoin Mainnet Mining Integration, Wallet Payout Decoders & Statistical Hypothesis Testing (`btc-mainnet`, `src/btc_mainnet_live.rs`)**
   - Pure-Rust BIP-173 Bech32 (`P2WPKH`, `P2WSH`), BIP-350 Bech32m (`P2TR` Taproot), and Base58Check (`P2PKH`, `P2SH`) address-to-`scriptPubKey` decoders (`--btc-wallet`), exact Bitcoin Core halving subsidy schedule, and full serialized block hex encoding for `submitblock`.
   - Supports three live Mainnet block-template acquisition paths: **Bitcoin Core JSON-RPC** (`--btc-rpc-url`/`--btc-rpc-user`/`--btc-rpc-pass` via `curl --config -` stdin), **Stratum v1 TCP** (`--stratum-url`/`--stratum-user`/`--stratum-pass`), and **Live Mainnet Public Tip + Mempool** (`blockstream.info` with `mempool.space` fallback and transparent `--offline` anchor to verified Mainnet Block `#840,000`).
   - Executes real multi-threaded full 64-round `SHA-256d` mining (rolling `nonce`, `extraNonce2`, and BIP-320 `nVersion`) with honest target verification, `N * 2^-k` share bucket telemetry, 6-strategy statistical hypothesis testing (exact two-proportion `z`-test via `erfc` and Chi-squared geometric leading-zero goodness-of-fit against sequential brute-force), energy telemetry (`nJ/H`, `J/MH`, `kH/J`), AI inference overhead %, and a CPU/GPU/ASIC hardware comparison table — exported to `btc_live_mainnet_report.json` and `btc_live_mainnet_report.md` (strictly local-only, guarded from Kaggle).

## What `v2.0.0` Adds

1. **Production Autonomous Recursive Swarm Orchestrator (`evolve`, `src/autonomous_v2.rs`)**
   - Scales cleanly across hundreds to thousands of generations (`--generations 1..=100_000`) with bounded rolling memory caps, adaptive Pareto compute budgeting (`--budget-ms`), automatic checkpoint cadencing (`--checkpoint-every`), and seamless multi-process resume (`--state-dir`).
   - Preserves legacy v1.0 loop access via `swarm-sort evolve-v1` while routing `evolve` and `build --request` (`ResolvedPlan::AutonomousEvolution`) to the v2.0.0 engine strictly locally (never Kaggle).
2. **Zero-Hardcoding Procedural Problem Generator & Blind Transfer Suite (`src/problem_gen.rs`)**
   - Procedurally generates balanced, well-conditioned unseen classification problems of arbitrary dimension (`D in [4, 20]`, `K in [2, 5]`) across 5 mathematical concept families (`RandomTeacherMlp`, `NonlinearRadialManifold`, `ModularParityInteraction`, `ShiftedTemporalSignal`, `PiecewisePolynomial`) plus optional arbitrary user CSV ingestion (`--dataset <PATH.csv>`), using strictly train-only z-score normalization and purely data-driven `DatasetProfile` architecture selection.
   - Evaluates end-of-run generalization on brand-new never-seen blind transfer tasks (`--blind-tasks 6`) comparing **Swarm Sort v2.0 Evolved Builder** head-to-head against a standard `Mlp + Adam` baseline strictly read-only on untouched holdouts.
3. **Symbolic Learning Algorithm Discovery (`src/algo_synth.rs`)**
   - Evolves complete symbolic optimizer programs combining 6 analytical gradient transforms (`AdamNormalized`, `LionSignMomentum`, `NesterovAdaptive`, `TanhClippedAdam`, `RmsPropMomentum`, `SignTrustRatio`), 3 weight-decay modes (`DecoupledAdamW`, `CoupledL2`, `SpectralScaled`), 5 LR schedules, 3 batch curricula, Lookahead synchronization, annealed SGLD noise, and label smoothing — empirically benchmarking every novel candidate head-to-head against `baseline_adam` strictly on `inner_val`.
4. **Dynamic Evolutionary Operator Creation (`src/op_evolution.rs`)**
   - Synthesizes and evolves multi-step composite evolutionary pipelines (`1..=4` atomic primitives: `GroMoExpand`, `InsertResidual`, `SwitchFamily`, `AddMoeExpert`, `AddConvFilter`, `SwapHiddenActivation`, `PruneSmallWeights`, `PerturbWeights`, `MantissaRefine`, `TrainWithAlgo`) using sub-pipeline crossover, mutation, UCB1-Pareto selection, and elite-protected pruning.
5. **SHA-256 Checksummed Checkpoints, Chaos Failure Recovery & Pareto Resource Optimizer (`src/recovery.rs`)**
   - Atomically persists every tracked ledger, library, and champion artifact under FIPS 180-4 SHA-256 manifests (`checkpoints/gen_NNNNNN/manifest.json` + `active_manifest.json`).
   - On startup, automatically detects truncated, missing, or tampered files, preserves forensic evidence under `quarantine/incident_*`, restores the newest SHA-256-verified checkpoint, logs an immutable entry to `recovery_journal.log`, and resumes evolution without crashing.
6. **Bitcoin Mainnet Compatibility & Full 64-Round `SHA-256d` Architecture Shootout (`btc-bench`, `src/btc_mainnet.rs`, `src/btc_arch_evolve.rs`)**
   - Verifies 4 canonical Bitcoin Mainnet historical blocks bit-for-bit (`#0` Genesis, `#170` Satoshi→Hal Finney, `#210,000` 1st Halving, `#840,000` 4th Halving w/ BIP-320 version rolling), implements BIP-34 coinbase height encoding, pairwise Merkle roots, Stratum v1 `mining.notify`/`mining.submit`, and BIP-22 `getblocktemplate`/`submitblock` wire compatibility.
   - Evolves and benchmarks 7 bit-exact `#![forbid(unsafe_code)]` full 64-round `SHA-256d` computational architectures (Naive scalar → Midstate → 3-round Chunk 1 precomputation + Round-61 `H7` early-abort → 4/8-lane SoA auto-vectorized SIMD → Multi-threaded 8-lane BIP-320 → `NeuralGuidedHybrid`), measuring real hashrate, speedup, energy efficiency (`J/MH`, `kH/J` via Intel RAPL or transparent `/proc/self/stat` proxy), neural inference overhead %, verified high-difficulty regtest blocks, and honest Mainnet Block #840,000 ETA mathematics.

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
# Run all 170 unit & integration tests (plus optional live mainnet test via `-- --ignored`)
RUSTFLAGS="-D warnings" cargo test --release --no-run && cargo test --release --lib
RUSTFLAGS="-D warnings -C target-cpu=native" cargo build --release

# 0. Run v4.0.0 Open-Ended Recursively Self-Improving Swarm (Hierarchical Macros, VCS Auto-Rollback, 6-Domain CL, 24-Task Blind+ODE+Control & Live BTC Mainnet!)
./target/release/swarm-sort evolve --gens 1000 --budget-ms 20 --state-dir out/autonomous_v4 --btc-wallet bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4 --verbose
# Resume seamlessly across separate runs (with automatic SHA-256 corruption detection & chaos recovery), offline mode, or attach any custom CSV:
./target/release/swarm-sort evolve --gens 1000 --dataset path/to/your_data.csv --budget-ms 20 --offline --state-dir out/autonomous_v4

# 0a. Run 100,000-Generation Core Endurance & OS VmRSS Stability Benchmark:
./target/release/swarm-sort endurance-100k --gens 100000 --out out/endurance_100k --seed 42 --verbose

# 0b. Run Operational Live Stratum v1 Mainnet Pool Mining, Real BIP-141 SegWit Assembly, OpenSSL Baseline & Loopback RPC+Stratum Verification:
./target/release/swarm-sort btc-pool --stratum-url public-pool.io:21496 --stratum-secs 30 --suggest-diff 0.01 --btc-wallet bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4 --out out/btc_live_pool

# 0c. Run standalone Live Bitcoin Mainnet Mining & 6-Strategy Statistical Hypothesis Test (100% local, safe Rust, zero unsafe):
./target/release/swarm-sort btc-mainnet --hashes 5000000 --stat-hashes 262144 --btc-wallet bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4 --out-dir out/btc_mainnet
# Connect directly to your own Bitcoin Core node or Stratum v1 pool (prefer BTC_RPC_PASS / STRATUM_PASS env vars over argv):
# BTC_RPC_PASS=<secret> ./target/release/swarm-sort btc-mainnet --btc-rpc-url http://127.0.0.1:8332 --btc-rpc-user rpcuser --btc-wallet <YOUR_ADDR>
# STRATUM_PASS=x ./target/release/swarm-sort btc-pool --stratum-url pool.example.com:3333 --stratum-user <YOUR_ADDR>.worker1 --btc-wallet <YOUR_ADDR>

# 0b. Run standalone 6-Engine Full 64-Round Bitcoin SHA-256d Micro-Arch Shootout:
cargo run --release -- btc-bench --difficulty-bits 16 --blocks 2 --hashes 60000 --out-dir out/btc_bench
# Or trigger via natural-language request (strictly guarded to local AutonomousEvolution, never Kaggle):
cargo run --release -- build --request "Build an engine-level recursive self-improvement system with open-ended autonomous learning, live block-template mainnet mining, and wallet reward payout" --offline
# Legacy v1.0 loop remains available via:
cargo run --release -- evolve-v1 --generations 3 --difficulty-bits 12 --blocks 2 --offline --state-dir out/autonomous_swarm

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
