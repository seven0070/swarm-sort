# `swarm-sort` (Rust Prototype v0.2)

A zero-dependency pure-Rust prototype of **Hybrid Elemental Swarm Sort**: an odd-even parallel pairwise sorting engine where **each pair dispatches a specialist agent (`neon`, `carbon`, `argon`, `hydrogen`, + auto-scaled elemental cells)** backed by **NVIDIA NIM**, **Token Harbor**, and a deterministic **Local Rust TCB** to research every bit, execute one model-building work order, pass an immutable Tier-0 Critic gate, and bubble the strongest AI model to **Rank `#0`**.

## Two-Provider + Local Elemental Swarm Routing

API keys are loaded exclusively from environment variables or a gitignored `.env` file (see `.env.example`) and passed to `curl` via stdin (`--config -`), never on the command line or in logs. Per-route circuit breakers automatically fail over on `402`/`404`/timeouts without disabling healthy models on the same provider.

| Agent | Role | Primary Route (Verified Live) | Cross-Provider Failover |
| --- | --- | --- | --- |
| `neon` | Architect (`grow_depth`, `grow_width`) | `nvidia-nim/nvidia/nemotron-3-ultra-550b-a55b` | `nemotron-3.5-super-vl-120b-a12b` → `token-harbor/deepseek-v4.1-flash:free` → `local-tcb` |
| `carbon` | Fast Builder (`hard_train`, `tune_hp`) | `token-harbor/deepseek-v4.1-flash:free` | `nvidia-nim/nemotron-3.5-lightning-30b-a3b` → `deepseek-v4-flash:free` → `local-tcb` |
| `argon` | Bit Researcher (`bit_refine`, `grow_depth`) | `nvidia-nim/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `nemotron-3.5-super-vl-120b-a12b` → `deepseek-v4.1-flash:free` → `local-tcb` |
| `hydrogen` | Read-Only Auditor (`swap_act`, `pair_graft`) | `token-harbor/mimo-v2.6-flash:free` | `nvidia-nim/nemotron-3.5-bolt-e4b` → `mimo-v2.5:free` → `local-tcb` |
| `helium` | Read-Only Scout (`hard_train`, `swap_act`) | `nvidia-nim/nvidia/nemotron-3.5-bolt-e4b` | `token-harbor/mimo-v2.5:free` → `local-tcb` |
| `lithium` | HP / Width Tuner (`tune_hp`, `grow_width`) | `token-harbor/deepseek-v4-flash:free` | `nvidia-nim/nemotron-3.5-lightning-30b-a3b` → `local-tcb` |
| `boron` | Pairwise Graft (`pair_graft`, `grow_width`) | `nvidia-nim/nvidia/nemotron-3.5-super-vl-120b-a12b` | `token-harbor/deepseek-v4.1-flash:free` → `local-tcb` |
| `silicon` | Low-Bit Specialist (`bit_refine`, `grow_depth`) | `nvidia-nim/nvidia/nemotron-3.5-lightning-30b-a3b` | `token-harbor/mimo-v2.6-flash:free` → `local-tcb` |

- Optional Token Harbor overrides (`TOKEN_HARBOR_ARCHITECT_MODEL=qwen3.8-27b`, `TOKEN_HARBOR_RESEARCHER_MODEL=inkling-2-small`) prepend directly onto `neon` and `argon` when enabled on your Token Harbor plan/balance.
- **`--roster auto` (default)** automatically selects `core4`, `elemental8`, or `dynamic` (`nitrogen`, `oxygen`, `fluorine`, ...) based on workload and `--swarm-size`.
- **Immutable Tier-0 Critic**: Every LLM directive is strictly schema-validated and clamped; the Rust Critic evaluates solely on Validation with a no-regression gate so no LLM can ever introduce a regression.

## Quick Start

```bash
# 1. Run all unit, gradient-check, parser, roster, and determinism tests
cargo test

# 2. Verify live connectivity & available models on both providers
cargo run --release -- --probe

# 3. Run Hybrid Swarm Sort live across NVIDIA NIM + Token Harbor
cargo run --release -- --task spirals --roster auto --llm-calls 18 --verbose

# 4. Run strictly offline on deterministic Local TCB
cargo run --release -- --task bitlogic --swarm-size 10 --roster auto --offline
```
