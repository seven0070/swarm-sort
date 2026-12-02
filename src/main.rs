#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use swarm_sort::autonomous_loop::{run_autonomous_evolution, AutonomousConfig};
use swarm_sort::autonomous_v2::{run_autonomous_v2, AutonomousV2Config};
use swarm_sort::btc_arch_evolve::{evolve_btc_mining_architectures, BtcArchEvolveConfig};
use swarm_sort::btc_evolve::{run_btc_evolve_organism, BtcEvolveConfig};
use swarm_sort::btc_live_pool::{
    assemble_full_segwit_mainnet_block, fetch_live_mainnet_mempool_txs,
    is_local_or_private_endpoint, measure_local_openssl_sha256_baseline,
    probe_hardware_power_sensors, run_live_stratum_mining_session,
    verify_stratum_and_rpc_end_to_end_loopback, AssembledFullBlock, LiveStratumPoolConfig,
    LiveStratumSessionReport, ProtocolLoopbackReport,
};
use swarm_sort::btc_mainnet_live::{
    address_to_script_pubkey, fetch_live_mainnet_tip_template, format_hashrate_units,
    run_live_mainnet_mining_benchmark, LiveMainnetMiningConfig, DEFAULT_AI_EVAL_HASHES,
    DEFAULT_BENCHMARK_WALLET, DEFAULT_LIVE_HASHES_BUDGET, DEFAULT_STAT_HASHES_PER_STRATEGY,
    MAX_LIVE_HASHES_BUDGET, MAX_STAT_HASHES_PER_STRATEGY, MIN_LIVE_HASHES_BUDGET,
    MIN_STAT_HASHES_PER_STRATEGY,
};
use swarm_sort::btc_pow::{run_btc_pow_pipeline, BtcPowConfig};
use swarm_sort::data_hub::{
    auto_discover_and_fetch_dataset, auto_discover_kaggle_dataset_ref, fetch_hf_dataset_to_local,
    fetch_kaggle_dataset_to_local, DatasetDownloadKind, FetchedDataset,
};
use swarm_sort::dataset::{Dataset, TaskKind, TextCorpus};
use swarm_sort::factory::{FactoryLang, SwarmFactoryEngine};
use swarm_sort::kaggle_bridge::{
    check_kaggle_status, fetch_kaggle_logs, probe_kaggle, pull_and_verify_kaggle_outputs,
    run_kaggle_build, KaggleAccelerator, KaggleBuildConfig, KaggleModelArch,
};
use swarm_sort::model::{ModelFamily, NeuralModel, QuantMode};
use swarm_sort::platonic::run_platonic_benchmark;
use swarm_sort::providers::{load_dotenv_if_present, ProviderPool};
use swarm_sort::reasoning_core::{reason_with_tools, ReasoningConfig};
use swarm_sort::research_web::{run_live_research, ResearchDossier};
use swarm_sort::researcher::WorkKind;
use swarm_sort::rng::Rng;
use swarm_sort::roster::RosterMode;
use swarm_sort::spec::{
    is_autonomous_evolution_request, is_btc_pow_request, plan_blueprint, BuildBackend,
    RequestedArch, ResolvedPlan,
};
use swarm_sort::sustained_evo::{run_endurance_100k_generations, Endurance100kConfig};
use swarm_sort::swarm_sort::{SwarmConfig, SwarmSortEngine};
use swarm_sort::transformer::{SwarmSortLmEngine, TransformerLm};

enum CommandMode {
    Build,
    Evolve,
    EvolveV1,
    Endurance100k,
    BtcPool,
    BtcMainnet,
    BtcBench,
    BtcPow,
    BtcEvolve,
    Predict,
    Generate,
    QuantBench,
    Reason,
    PlatonicBench,
    Factory,
    Research,
    FetchData,
    Probe,
    KaggleProbe,
    KaggleBuild,
    KaggleStatus,
    KagglePull,
}

struct CliArgs {
    mode: CommandMode,
    // Build / Factory / Research / Kaggle options
    request: Option<String>,
    data_path: Option<String>,
    hf_dataset: Option<String>,
    kaggle_dataset: Option<String>,
    data_kind: Option<DatasetDownloadKind>,
    auto_data: bool,
    live_research: bool,
    max_rows: usize,
    task: Option<TaskKind>,
    backend: BuildBackend,
    arch: RequestedArch,
    factory_lang: Option<FactoryLang>,
    swarm_size: usize,
    passes: Option<usize>,
    seed: u64,
    roster_mode: RosterMode,
    offline: bool,
    llm_calls: Option<usize>,
    timeout_secs: u64,
    export_path: Option<String>,
    out_dir: String,
    out_dir_explicit: bool,
    dump_roster_path: Option<String>,
    verbose: bool,
    // Kaggle GPU Bridge options
    accelerator: KaggleAccelerator,
    kaggle_private: bool,
    kaggle_internet: bool,
    kaggle_rounds: usize,
    kaggle_epochs: Option<usize>,
    kaggle_slug: Option<String>,
    kaggle_kernel_ref: Option<String>,
    kaggle_timeout_secs: u64,
    kaggle_poll_secs: u64,
    dry_run: bool,
    // Predict / Generate / QuantBench options
    model_path: Option<String>,
    input_vec: Option<String>,
    input_csv: Option<String>,
    prompt: String,
    tokens: usize,
    temperature: f64,
    top_k: usize,
    speculative: bool,
    draft_k: usize,
    quant_mode: Option<QuantMode>,
    // v0.7 Platonic Looped Reasoning Core options
    loops: usize,
    entropy_thresh: f64,
    // v0.8 Autonomous Bitcoin PoW Explorer & Reduced-Round Cryptanalysis options
    difficulty_bits: u32,
    btc_blocks: usize,
    btc_samples: usize,
    // v0.9 Self-Evolving Bitcoin PoW AI Organism options (NEAT + GroMo + Avalanche + ShinkaEvolve)
    neat_gens: usize,
    gromo_steps: usize,
    shinka_iters: usize,
    shinka_islands: usize,
    // v1.0 / v2.0 / v3.0 Autonomous Multi-Generation Self-Evolving AI System options
    generations: usize,
    generations_explicit: bool,
    difficulty_bits_explicit: bool,
    state_dir: String,
    state_dir_explicit: bool,
    dataset_csv: Option<String>,
    budget_ms: f64,
    checkpoint_every: usize,
    bench_hashes: u64,
    bench_hashes_explicit: bool,
    blind_tasks: usize,
    // v3.0 / v4.0 Live Bitcoin Mainnet, Stratum Pool, Endurance & Self-Modification options
    btc_wallet: Option<String>,
    btc_rpc_url: Option<String>,
    btc_rpc_user: Option<String>,
    btc_rpc_pass: Option<String>,
    stratum_url: Option<String>,
    stratum_user: Option<String>,
    stratum_pass: Option<String>,
    stat_hashes: u64,
    no_self_modify: bool,
    stratum_secs: u64,
    suggest_diff: Option<f64>,
    no_escalate: bool,
    no_large_blind: bool,
}

fn validate_cli_http_url(url: &str, flag: &str) -> Result<(), String> {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace()) {
        return Err(format!("{flag} contains forbidden whitespace or control characters"));
    }
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(|| format!("{flag} must start with http:// or https://"))?;
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return Err(format!("{flag} is missing a host authority"));
    }
    if authority.contains('@') {
        return Err(format!(
            "{flag} must not contain embedded '@' credentials in URL authority (use --btc-rpc-user / BTC_RPC_PASS env var instead)"
        ));
    }
    Ok(())
}

fn validate_cli_stratum_endpoint(endpoint: &str) -> Result<(), String> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace()) {
        return Err("--stratum-url contains forbidden whitespace or control characters".to_string());
    }
    if trimmed.contains('@') {
        return Err(
            "--stratum-url must not contain embedded '@' credentials (use --stratum-user / STRATUM_PASS env var instead)"
                .to_string(),
        );
    }
    Ok(())
}

fn parse_args() -> Result<CliArgs, String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut mode = CommandMode::Build;
    let mut i = 0;

    if let Some(first) = raw_args.first() {
        match first.as_str() {
            "build" => {
                mode = CommandMode::Build;
                i = 1;
            }
            "evolve" | "autonomous" | "autonomous-evolve" | "evolve-v2" | "evolve-v3"
            | "evolve-v4" => {
                mode = CommandMode::Evolve;
                i = 1;
            }
            "evolve-v1" | "autonomous-v1" => {
                mode = CommandMode::EvolveV1;
                i = 1;
            }
            "endurance-100k" | "endurance" => {
                mode = CommandMode::Endurance100k;
                i = 1;
            }
            "btc-pool" | "stratum-mine" | "live-pool" => {
                mode = CommandMode::BtcPool;
                i = 1;
            }
            "btc-mainnet" | "mainnet-mine" | "mainnet" => {
                mode = CommandMode::BtcMainnet;
                i = 1;
            }
            "btc-bench" | "btc-shootout" | "btc-mainnet-bench" => {
                mode = CommandMode::BtcBench;
                i = 1;
            }
            "btc-pow" | "btc" | "pow" => {
                mode = CommandMode::BtcPow;
                i = 1;
            }
            "btc-evolve" | "evolve-btc" | "btc-organism" => {
                mode = CommandMode::BtcEvolve;
                i = 1;
            }
            "predict" | "infer" => {
                mode = CommandMode::Predict;
                i = 1;
            }
            "generate" | "gen" | "chat" => {
                mode = CommandMode::Generate;
                i = 1;
            }
            "quant-bench" | "quant" => {
                mode = CommandMode::QuantBench;
                i = 1;
            }
            "reason" | "think" => {
                mode = CommandMode::Reason;
                i = 1;
            }
            "platonic-bench" | "platonic" => {
                mode = CommandMode::PlatonicBench;
                i = 1;
            }
            "factory" | "synth" => {
                mode = CommandMode::Factory;
                i = 1;
            }
            "research" => {
                mode = CommandMode::Research;
                i = 1;
            }
            "fetch-data" | "data" => {
                mode = CommandMode::FetchData;
                i = 1;
            }
            "probe" => {
                mode = CommandMode::Probe;
                i = 1;
            }
            "kaggle-probe" => {
                mode = CommandMode::KaggleProbe;
                i = 1;
            }
            "kaggle-build" | "kaggle-run" => {
                mode = CommandMode::KaggleBuild;
                i = 1;
            }
            "kaggle-status" => {
                mode = CommandMode::KaggleStatus;
                i = 1;
            }
            "kaggle-pull" => {
                mode = CommandMode::KagglePull;
                i = 1;
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            _ => {}
        }
    }

    let mut request: Option<String> = None;
    let mut data_path: Option<String> = None;
    let mut hf_dataset: Option<String> = None;
    let mut kaggle_dataset: Option<String> = None;
    let mut data_kind: Option<DatasetDownloadKind> = None;
    let mut auto_data = false;
    let mut live_research = false;
    let mut max_rows = 200usize;
    let mut task: Option<TaskKind> = None;
    let mut backend = BuildBackend::Auto;
    let mut arch = RequestedArch::Auto;
    let mut factory_lang: Option<FactoryLang> = None;
    let mut swarm_size = 6usize;
    let mut swarm_size_explicit = false;
    let mut passes: Option<usize> = None;
    let mut seed = 42u64;
    let mut roster_mode = RosterMode::Auto;
    let mut offline = false;
    let mut llm_calls: Option<usize> = Some(16);
    let mut timeout_secs = 20u64;
    let mut export_path: Option<String> = None;
    let mut no_export = false;
    let mut out_dir = "out/factory_model".to_string();
    let mut out_dir_explicit = false;
    let mut dump_roster_path: Option<String> = None;
    let mut verbose = false;
    let mut accelerator = KaggleAccelerator::NvidiaTeslaT4;
    let mut kaggle_private = true;
    let mut kaggle_internet = true;
    let mut kaggle_rounds = 1usize;
    let mut kaggle_epochs: Option<usize> = None;
    let mut kaggle_slug: Option<String> = None;
    let mut kaggle_kernel_ref: Option<String> = None;
    let mut kaggle_timeout_secs = 900u64;
    let mut kaggle_poll_secs = 10u64;
    let mut dry_run = false;
    let mut model_path: Option<String> = None;
    let mut input_vec: Option<String> = None;
    let mut input_csv: Option<String> = None;
    let mut prompt = "swarm ".to_string();
    let mut tokens = 96usize;
    let mut temperature = 0.7f64;
    let mut top_k = 8usize;
    let mut speculative = false;
    let mut draft_k = 4usize;
    let mut quant_mode: Option<QuantMode> = None;
    let mut loops = 4usize;
    let mut entropy_thresh = 0.45f64;
    let mut difficulty_bits = 12u32;
    let mut difficulty_bits_explicit = false;
    let mut btc_blocks = 3usize;
    let mut btc_blocks_explicit = false;
    let mut btc_samples = 600usize;
    let mut btc_samples_explicit = false;
    let mut neat_gens = 8usize;
    let mut gromo_steps = 2usize;
    let mut shinka_iters = 8usize;
    let mut shinka_islands = 2usize;
    let mut generations = 3usize;
    let mut generations_explicit = false;
    let mut state_dir = "out/autonomous_swarm".to_string();
    let mut state_dir_explicit = false;
    let mut dataset_csv: Option<String> = None;
    let mut budget_ms = 50.0f64;
    let mut checkpoint_every = 0usize;
    let mut bench_hashes = 60_000u64;
    let mut bench_hashes_explicit = false;
    let mut blind_tasks = 6usize;
    let mut btc_wallet: Option<String> = None;
    let mut btc_rpc_url: Option<String> = None;
    let mut btc_rpc_user: Option<String> = None;
    let mut btc_rpc_pass: Option<String> = None;
    let mut stratum_url: Option<String> = None;
    let mut stratum_user: Option<String> = None;
    let mut stratum_pass: Option<String> = None;
    let mut stat_hashes = DEFAULT_STAT_HASHES_PER_STRATEGY;
    let mut no_self_modify = false;
    let mut stratum_secs = 25u64;
    let mut stratum_secs_explicit = false;
    let mut suggest_diff: Option<f64> = Some(0.01);
    let mut no_escalate = false;
    let mut no_large_blind = false;

    // Allow positional <user/slug> right after `kaggle-status` or `kaggle-pull`.
    if matches!(mode, CommandMode::KaggleStatus | CommandMode::KagglePull) {
        if let Some(arg) = raw_args.get(i) {
            if !arg.starts_with('-') && arg.contains('/') {
                kaggle_kernel_ref = Some(arg.clone());
                i += 1;
            }
        }
    }
    // Allow optional positional query right after `reason`.
    if matches!(mode, CommandMode::Reason) {
        if let Some(arg) = raw_args.get(i) {
            if !arg.starts_with('-') {
                request = Some(arg.clone());
                i += 1;
            }
        }
    }

    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "--probe" => mode = CommandMode::Probe,
            "--request" | "-r" => {
                i += 1;
                request = Some(raw_args.get(i).ok_or("--request requires text")?.clone());
            }
            "--data" => {
                i += 1;
                data_path = Some(raw_args.get(i).ok_or("--data requires a file path")?.clone());
            }
            "--hf-dataset" => {
                i += 1;
                hf_dataset = Some(raw_args.get(i).ok_or("--hf-dataset requires owner/name")?.clone());
            }
            "--kaggle-dataset" => {
                i += 1;
                kaggle_dataset = Some(
                    raw_args
                        .get(i)
                        .ok_or("--kaggle-dataset requires owner/slug")?
                        .clone(),
                );
            }
            "--kind" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--kind requires tabular|text")?;
                data_kind = Some(DatasetDownloadKind::from_str(v)?);
            }
            "--auto-data" => auto_data = true,
            "--live-research" => live_research = true,
            "--max-rows" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--max-rows requires a number")?;
                max_rows = v.parse::<usize>().map_err(|_| format!("invalid --max-rows '{v}'"))?;
            }
            "--task" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--task requires a value")?;
                task = Some(TaskKind::from_str(v)?);
            }
            "--backend" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--backend requires auto|native|factory|kaggle")?;
                backend = BuildBackend::from_str(v)?;
            }
            "--arch" | "--family" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--arch requires auto|mlp|moe|conv1d|transformer|platonic")?;
                arch = RequestedArch::from_str(v)?;
            }
            "--lang" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--lang requires python|rust")?;
                factory_lang = Some(FactoryLang::from_str(v)?);
            }
            "--swarm-size" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--swarm-size requires a number")?;
                swarm_size = v.parse::<usize>().map_err(|_| format!("invalid --swarm-size '{v}'"))?;
                if swarm_size < 2 {
                    return Err("--swarm-size must be >= 2".to_string());
                }
                swarm_size_explicit = true;
            }
            "--passes" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--passes requires a number")?;
                let p = v.parse::<usize>().map_err(|_| format!("invalid --passes '{v}'"))?;
                if p == 0 {
                    return Err("--passes must be >= 1".to_string());
                }
                passes = Some(p);
            }
            "--seed" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--seed requires a number")?;
                seed = v.parse::<u64>().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--roster" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--roster requires auto|core4|elemental8|dynamic")?;
                roster_mode = RosterMode::from_str(v)?;
            }
            "--offline" => offline = true,
            "--llm-calls" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--llm-calls requires a number or 'all'")?;
                if v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("unlimited") {
                    llm_calls = None;
                } else {
                    llm_calls = Some(v.parse::<usize>().map_err(|_| format!("invalid --llm-calls '{v}'"))?);
                }
            }
            "--timeout" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--timeout requires seconds")?;
                timeout_secs = v.parse::<u64>().map_err(|_| format!("invalid --timeout '{v}'"))?;
            }
            "--export" => {
                i += 1;
                export_path = Some(raw_args.get(i).ok_or("--export requires a path")?.clone());
            }
            "--no-export" => no_export = true,
            "--out-dir" | "--out" => {
                i += 1;
                out_dir = raw_args.get(i).ok_or("--out-dir requires a directory")?.clone();
                out_dir_explicit = true;
            }
            "--dump-roster" => {
                i += 1;
                dump_roster_path = Some(raw_args.get(i).ok_or("--dump-roster requires a path")?.clone());
            }
            "--accelerator" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--accelerator requires NvidiaTeslaT4|cpu|TpuV5E8")?;
                accelerator = KaggleAccelerator::from_str(v)?;
            }
            "--public" => kaggle_private = false,
            "--no-internet" => kaggle_internet = false,
            "--rounds" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--rounds requires a number")?;
                kaggle_rounds = v.parse::<usize>().map_err(|_| format!("invalid --rounds '{v}'"))?.max(1);
            }
            "--epochs" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--epochs requires a number")?;
                kaggle_epochs = Some(v.parse::<usize>().map_err(|_| format!("invalid --epochs '{v}'"))?.max(1));
            }
            "--slug" => {
                i += 1;
                kaggle_slug = Some(raw_args.get(i).ok_or("--slug requires a kernel slug")?.clone());
            }
            "--kernel-ref" => {
                i += 1;
                kaggle_kernel_ref = Some(
                    raw_args
                        .get(i)
                        .ok_or("--kernel-ref requires user/slug")?
                        .clone(),
                );
            }
            "--kaggle-timeout" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--kaggle-timeout requires seconds")?;
                kaggle_timeout_secs = v.parse::<u64>().map_err(|_| format!("invalid --kaggle-timeout '{v}'"))?;
            }
            "--poll-secs" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--poll-secs requires seconds")?;
                kaggle_poll_secs = v.parse::<u64>().map_err(|_| format!("invalid --poll-secs '{v}'"))?;
            }
            "--dry-run" => dry_run = true,
            "--model" => {
                i += 1;
                model_path = Some(raw_args.get(i).ok_or("--model requires a JSON path")?.clone());
            }
            "--input" => {
                i += 1;
                input_vec = Some(raw_args.get(i).ok_or("--input requires comma-separated numbers")?.clone());
            }
            "--input-csv" => {
                i += 1;
                input_csv = Some(raw_args.get(i).ok_or("--input-csv requires a CSV path")?.clone());
            }
            "--prompt" => {
                i += 1;
                prompt = raw_args.get(i).ok_or("--prompt requires text")?.clone();
            }
            "--tokens" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--tokens requires a number")?;
                tokens = v.parse::<usize>().map_err(|_| format!("invalid --tokens '{v}'"))?;
            }
            "--temp" | "--temperature" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--temp requires a float")?;
                let parsed = v.parse::<f64>().map_err(|_| format!("invalid --temp '{v}'"))?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(format!("--temp must be finite and >= 0 (got '{v}')"));
                }
                temperature = parsed;
            }
            "--top-k" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--top-k requires a number")?;
                top_k = v.parse::<usize>().map_err(|_| format!("invalid --top-k '{v}'"))?;
            }
            "--speculative" | "--dspine" => speculative = true,
            "--draft-k" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--draft-k requires a number")?;
                draft_k = v.parse::<usize>().map_err(|_| format!("invalid --draft-k '{v}'"))?.max(1);
            }
            "--quant" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--quant requires none|ternary|int2|int8|all")?;
                if v.eq_ignore_ascii_case("all") {
                    quant_mode = None;
                } else {
                    quant_mode = Some(QuantMode::from_str(v)?);
                }
            }
            "--loops" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--loops requires a number")?;
                loops = v.parse::<usize>().map_err(|_| format!("invalid --loops '{v}'"))?.max(1);
            }
            "--entropy-thresh" | "--entropy-threshold" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--entropy-thresh requires a float in [0, 1]")?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --entropy-thresh '{v}'"))?;
                if !parsed.is_finite() {
                    return Err(format!("non-finite --entropy-thresh '{v}'"));
                }
                entropy_thresh = parsed.clamp(0.0, 1.0);
            }
            "--difficulty-bits" | "--difficulty" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--difficulty-bits requires an integer in 4..=20")?;
                difficulty_bits = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --difficulty-bits '{v}'"))?
                    .clamp(4, 20);
                difficulty_bits_explicit = true;
            }
            "--blocks" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--blocks requires an integer in 1..=64")?;
                btc_blocks = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --blocks '{v}'"))?
                    .clamp(1, 64);
                btc_blocks_explicit = true;
            }
            "--samples" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--samples requires a number")?;
                btc_samples = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --samples '{v}'"))?
                    .max(40);
                btc_samples_explicit = true;
            }
            "--neat-gens" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--neat-gens requires a number")?;
                neat_gens = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --neat-gens '{v}'"))?
                    .max(2);
            }
            "--gromo-steps" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--gromo-steps requires a number")?;
                gromo_steps = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --gromo-steps '{v}'"))?
                    .max(1);
            }
            "--shinka-iters" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--shinka-iters requires a number")?;
                shinka_iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --shinka-iters '{v}'"))?
                    .max(2);
            }
            "--islands" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--islands requires a number in 1..=8")?;
                shinka_islands = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --islands '{v}'"))?
                    .clamp(1, 8);
            }
            "--generations" | "--gens" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--generations requires a positive integer")?;
                generations = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --generations '{v}'"))?
                    .clamp(1, 100_000);
                generations_explicit = true;
            }
            "--state-dir" => {
                i += 1;
                state_dir = raw_args
                    .get(i)
                    .ok_or("--state-dir requires a directory path")?
                    .clone();
                state_dir_explicit = true;
            }
            "--dataset" => {
                i += 1;
                dataset_csv = Some(
                    raw_args
                        .get(i)
                        .ok_or("--dataset requires a CSV path")?
                        .clone(),
                );
            }
            "--budget-ms" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--budget-ms requires a float in 5.0..=10000.0")?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --budget-ms '{v}'"))?;
                if !parsed.is_finite() {
                    return Err(format!("non-finite --budget-ms '{v}'"));
                }
                budget_ms = parsed.clamp(5.0, 10_000.0);
            }
            "--checkpoint-every" | "--checkpoint-interval" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--checkpoint-every requires a non-negative integer")?;
                checkpoint_every = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --checkpoint-every '{v}'"))?;
            }
            "--hashes" | "--bench-hashes" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--hashes requires an integer in 1024..=100000000")?;
                bench_hashes = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --hashes '{v}'"))?
                    .clamp(1_024, 100_000_000);
                bench_hashes_explicit = true;
            }
            "--blind-tasks" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--blind-tasks requires an integer in 1..=50")?;
                blind_tasks = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --blind-tasks '{v}'"))?
                    .clamp(1, 50);
            }
            "--btc-wallet" | "--wallet" => {
                i += 1;
                btc_wallet = Some(
                    raw_args
                        .get(i)
                        .ok_or("--btc-wallet requires a Bitcoin address (Bech32/Bech32m/Base58Check)")?
                        .clone(),
                );
            }
            "--btc-rpc-url" => {
                i += 1;
                let url = raw_args
                    .get(i)
                    .ok_or("--btc-rpc-url requires an http(s):// Bitcoin Core JSON-RPC URL")?
                    .clone();
                validate_cli_http_url(&url, "--btc-rpc-url")?;
                btc_rpc_url = Some(url);
            }
            "--btc-rpc-user" => {
                i += 1;
                btc_rpc_user = Some(
                    raw_args
                        .get(i)
                        .ok_or("--btc-rpc-user requires an RPC username")?
                        .clone(),
                );
            }
            "--btc-rpc-pass" => {
                i += 1;
                btc_rpc_pass = Some(
                    raw_args
                        .get(i)
                        .ok_or("--btc-rpc-pass requires an RPC password")?
                        .clone(),
                );
                eprintln!(
                    "warning: --btc-rpc-pass passed via CLI argv may be visible via /proc/<pid>/cmdline; prefer setting the BTC_RPC_PASS environment variable instead."
                );
            }
            "--stratum-url" => {
                i += 1;
                let ep = raw_args
                    .get(i)
                    .ok_or("--stratum-url requires HOST:PORT")?
                    .clone();
                validate_cli_stratum_endpoint(&ep)?;
                stratum_url = Some(ep);
            }
            "--stratum-user" => {
                i += 1;
                stratum_user = Some(
                    raw_args
                        .get(i)
                        .ok_or("--stratum-user requires a Stratum worker identifier")?
                        .clone(),
                );
            }
            "--stratum-pass" => {
                i += 1;
                stratum_pass = Some(
                    raw_args
                        .get(i)
                        .ok_or("--stratum-pass requires a Stratum password")?
                        .clone(),
                );
                eprintln!(
                    "warning: --stratum-pass passed via CLI argv may be visible via /proc/<pid>/cmdline; prefer setting the STRATUM_PASS environment variable instead."
                );
            }
            "--stat-hashes" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--stat-hashes requires an integer in 4096..=2000000")?;
                stat_hashes = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --stat-hashes '{v}'"))?
                    .clamp(MIN_STAT_HASHES_PER_STRATEGY, MAX_STAT_HASHES_PER_STRATEGY);
            }
            "--no-self-modify" => no_self_modify = true,
            "--stratum-secs" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--stratum-secs requires an integer in 1..=3600")?;
                stratum_secs = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --stratum-secs '{v}'"))?
                    .clamp(1, 3600);
                stratum_secs_explicit = true;
            }
            "--suggest-diff" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("--suggest-diff requires a positive float or 'none'")?;
                if v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("off") {
                    suggest_diff = None;
                } else {
                    let parsed = v
                        .parse::<f64>()
                        .map_err(|_| format!("invalid --suggest-diff '{v}'"))?;
                    if !parsed.is_finite() || parsed <= 0.0 {
                        return Err(format!("--suggest-diff must be finite and > 0 (got '{v}')"));
                    }
                    suggest_diff = Some(parsed);
                }
            }
            "--no-escalate" => no_escalate = true,
            "--no-large-blind" => no_large_blind = true,
            "-v" | "--verbose" => verbose = true,
            unknown => return Err(format!("unknown argument '{unknown}' (try --help)")),
        }
        i += 1;
    }

    if no_export {
        export_path = None;
    }
    if matches!(mode, CommandMode::KaggleBuild | CommandMode::BtcPow) && !swarm_size_explicit {
        swarm_size = 4;
    }
    if matches!(mode, CommandMode::BtcPow) && !out_dir_explicit {
        out_dir = "out/btc_pow_model".to_string();
    }
    if matches!(mode, CommandMode::BtcEvolve) {
        if !out_dir_explicit {
            out_dir = "out/btc_evolve_model".to_string();
        }
        if !btc_samples_explicit {
            btc_samples = 400;
        }
    }
    if matches!(mode, CommandMode::Evolve) {
        if !state_dir_explicit {
            state_dir = "out/autonomous_v2".to_string();
        }
        if !difficulty_bits_explicit {
            difficulty_bits = 16;
        }
        if !generations_explicit {
            generations = 20;
        }
        if !btc_blocks_explicit {
            btc_blocks = 2;
        }
    }
    if matches!(mode, CommandMode::EvolveV1) && !btc_blocks_explicit {
        btc_blocks = 2;
    }
    if matches!(mode, CommandMode::Endurance100k) {
        if !generations_explicit {
            generations = 100_000;
        }
        if !out_dir_explicit {
            out_dir = "out/endurance_100k".to_string();
        }
    }
    if matches!(mode, CommandMode::BtcPool) {
        if !out_dir_explicit {
            out_dir = "out/btc_live_pool".to_string();
        }
        if !stratum_secs_explicit {
            stratum_secs = 25;
        }
    }
    if matches!(mode, CommandMode::BtcMainnet) {
        if !out_dir_explicit {
            out_dir = "out/btc_mainnet".to_string();
        }
        if !bench_hashes_explicit {
            bench_hashes = DEFAULT_LIVE_HASHES_BUDGET;
        }
    }
    if matches!(mode, CommandMode::BtcBench) {
        if !out_dir_explicit {
            out_dir = "out/btc_bench".to_string();
        }
        if !difficulty_bits_explicit {
            difficulty_bits = 16;
        }
        if !btc_blocks_explicit {
            btc_blocks = 2;
        }
    }

    if btc_rpc_pass.is_none() {
        btc_rpc_pass = std::env::var("BTC_RPC_PASS").ok().filter(|s| !s.is_empty());
    }
    if stratum_pass.is_none() {
        stratum_pass = std::env::var("STRATUM_PASS").ok().filter(|s| !s.is_empty());
    }

    Ok(CliArgs {
        mode,
        request,
        data_path,
        hf_dataset,
        kaggle_dataset,
        data_kind,
        auto_data,
        live_research,
        max_rows,
        task,
        backend,
        arch,
        factory_lang,
        swarm_size,
        passes,
        seed,
        roster_mode,
        offline,
        llm_calls,
        timeout_secs,
        export_path,
        out_dir,
        out_dir_explicit,
        dump_roster_path,
        verbose,
        accelerator,
        kaggle_private,
        kaggle_internet,
        kaggle_rounds,
        kaggle_epochs,
        kaggle_slug,
        kaggle_kernel_ref,
        kaggle_timeout_secs,
        kaggle_poll_secs,
        dry_run,
        model_path,
        input_vec,
        input_csv,
        prompt,
        tokens,
        temperature,
        top_k,
        speculative,
        draft_k,
        quant_mode,
        loops,
        entropy_thresh,
        difficulty_bits,
        btc_blocks,
        btc_samples,
        neat_gens,
        gromo_steps,
        shinka_iters,
        shinka_islands,
        generations,
        generations_explicit,
        difficulty_bits_explicit,
        state_dir,
        state_dir_explicit,
        dataset_csv,
        budget_ms,
        checkpoint_every,
        bench_hashes,
        bench_hashes_explicit,
        blind_tasks,
        btc_wallet,
        btc_rpc_url,
        btc_rpc_user,
        btc_rpc_pass,
        stratum_url,
        stratum_user,
        stratum_pass,
        stat_hashes,
        no_self_modify,
        stratum_secs,
        suggest_diff,
        no_escalate,
        no_large_blind,
    })
}

fn print_help() {
    println!(
        "swarm-sort v4.0.0 — Hierarchical Primitive Discovery, Sustained Evolution & Live Mainnet Pure-Rust AI System\n\
         (Macro-Primitive Discovery & Depth>=2 Composition, DCE, Evolved Loss, Compiled-Kernel Native Execution &\n\
          VCS Auto-Rollback, 6-Domain Continual Learning, 24-Task Statistically Powered Blind Unseen Suite + ODE\n\
          Regression + Closed-Loop Control, 10k/100k Sustained Evolution, Live Stratum v1 Mainnet Pool Mining,\n\
          Real BIP-141 SegWit Assembly, 16-Lane Safe-Rust BIP-320 SIMD, SHA-256 Chaos Recovery)\n\
         \n\
         SUBCOMMANDS:\n\
           evolve          Run v4.0.0 Unified Recursive Swarm (1..=100,000 gens, macros, loss exprs, rustc VCS rollback, 6-domain CL, 24-task blind suite & live BTC; alias: evolve-v4)\n\
           endurance-100k  Run 100,000-generation sustained-evolution endurance benchmark with regime shifts, MAP-Elites & OS RSS audit (alias: endurance)\n\
           btc-pool        Run operational Live Stratum v1 Mainnet Pool session + real BIP-141 mempool SegWit assembly + loopback RPC/Stratum verification (aliases: stratum-mine, live-pool)\n\
           btc-mainnet     Run standalone Live Bitcoin Mainnet full 64-round SHA-256d mining, wallet payout scriptPubKey, 6-strategy z/p/Chi^2 test & CPU/GPU/ASIC table (alias: mainnet-mine)\n\
           btc-bench       Run standalone Mainnet-Compatible Full 64-Round Bitcoin SHA-256d 8-Engine Micro-Arch Shootout incl. 16-lane BIP-320 (100% safe Rust)\n\
           evolve-v1       Run legacy v1.0.0 Autonomous Multi-Generation Loop (4 built-in domains)\n\
           build           Plan & build an AI model from --request / --data / --auto-data (default)\n\
           btc-evolve      Run local-only v0.9 Self-Evolving Bitcoin PoW AI Organism (NEAT + GroMo + Avalanche + ShinkaEvolve)\n\
           btc-pow         Run local-only Bitcoin PoW Header/Nonce Explorer & Reduced-Round SHA-256 Neural Cryptanalysis\n\
           reason          Run Weight-Tied Looped Small Reasoning Core + Entropy-Gated Tool/Knowledge Runtime\n\
           platonic-bench  Benchmark Platonic Representation Alignment (Linear CKA, Mutual k-NN, Student vs Teacher)\n\
           quant-bench     Benchmark selective precision quantization (ternary158 / int2 / int8) on an exported model\n\
           kaggle-build    Train & evolve a PyTorch GPU model on Kaggle T4x2 + Multi-Round Cloud Feedback\n\
           kaggle-probe    Verify Kaggle CLI, authenticated account, datasets & kernel readiness\n\
           kaggle-status   Check live status & logs of a Kaggle kernel (<user/slug>)\n\
           kaggle-pull     Download Kaggle kernel outputs & run local Immutable Tier-0 Critic\n\
           research        Run Live World Research Stage (arXiv + HF + GitHub + Kaggle + argon)\n\
           fetch-data      Discover or download a public HF or Kaggle dataset with Tier-0 validation\n\
           predict         Run live inference on an exported MLP / MoE / Conv1d model JSON\n\
           generate        Generate text from an exported Transformer LM JSON (supports --speculative DSpine)\n\
           factory         Run Code-Synthesizing Swarm Sort to emit a standalone Python or Rust project\n\
           probe           Check NVIDIA NIM + Token Harbor + Kaggle connectivity\n\
         \n\
         AUTONOMOUS v4.0.0, ENDURANCE & LIVE BITCOIN POOL FLAGS (100% local, never Kaggle):\n\
           --generations <N>                       Generations to execute per run, 1..=100000 (default: 20 evolve, 100000 endurance-100k)\n\
           --state-dir <DIR>                       SHA-256 checkpointed state & report dir (default: out/autonomous_v2)\n\
           --dataset <PATH.csv>                    Optional arbitrary CSV task appended to procedural curriculum\n\
           --budget-ms <F64>                       Pareto compute budget ms/gen, 5.0..=10000.0 (default: 50.0)\n\
           --checkpoint-every <N>                  Checkpoint & deep-audit interval (0=auto: 2/10/50/250/1000)\n\
           --no-self-modify                        Skip end-of-run sandboxed `rustc -O -D warnings` compilation & VCS step\n\
           --no-escalate                           Disable open-ended curriculum escalation in long (>=100 gen) runs\n\
           --no-large-blind                        Skip end-of-run 24-task blind unseen suite (keep 8-task compute-matched)\n\
           --btc-wallet <ADDRESS>                  Bitcoin payout wallet (Bech32 P2WPKH/P2WSH, Bech32m P2TR, Base58 P2PKH/P2SH)\n\
           --btc-rpc-url <URL>                     Optional Bitcoin Core JSON-RPC URL (`getblocktemplate` / `submitblock`)\n\
           --btc-rpc-user <USER>                   Optional Bitcoin Core JSON-RPC username (passed via curl stdin)\n\
           --btc-rpc-pass <PASS>                   Optional Bitcoin Core JSON-RPC password (passed via curl stdin; fallback env: BTC_RPC_PASS)\n\
           --stratum-url <HOST:PORT>               Stratum v1 TCP pool endpoint (btc-pool default: public-pool.io:21496)\n\
           --stratum-user <WORKER>                 Stratum v1 worker username (btc-pool default: <wallet>.swarm4)\n\
           --stratum-pass <PASS>                   Stratum v1 worker password (fallback env: STRATUM_PASS; never printed)\n\
           --stratum-secs <N>                      Live Stratum pool mining session duration in seconds for `btc-pool`, 1..=3600 (default: 25)\n\
           --suggest-diff <F64|none>               Optional Stratum `mining.suggest_difficulty` value for `btc-pool` (default: 0.01)\n\
           --hashes <U64>                          Full 64-round SHA-256d hashes (`btc-mainnet`: default 2000000; `btc-bench`: default 60000)\n\
           --stat-hashes <U64>                     Hashes per strategy in 6-strategy z/p/Chi^2 test, 4096..=2000000 (default: 262144)\n\
           --blind-tasks <N>                       Brand-new unseen blind transfer tasks to benchmark at end (default: 6)\n\
           --difficulty-bits <N>                   Full 64-round regtest Bitcoin difficulty bits, 4..=20 (default: 16 evolve/btc-bench, 12 legacy)\n\
           --blocks <N>                            Verified Bitcoin blocks to mine in audit/shootout (default: 2)\n\
           --live-research                         Enable live arXiv/HF/GitHub/Kaggle self-directed research when online\n\
           --offline                               100% deterministic local-only execution (uses verified Block #840,000 mainnet anchor)\n\
         \n\
         SELF-EVOLVING BITCOIN POW ORGANISM FLAGS (v0.9, 100% local):\n\
           --neat-gens <N>                         NEAT structural neuroevolution generations (default: 8)\n\
           --gromo-steps <N>                       GroMo SVD dynamic neural growth steps (default: 2)\n\
           --shinka-iters <N>                      ShinkaEvolve policy self-improvement iterations (default: 8)\n\
           --islands <N>                           ShinkaEvolve multi-island archive count, 1..=8 (default: 2)\n\
           --samples <N>                           Balanced 50/50 dataset size per experience / rung (default: 400 btc-evolve / 600 btc-pow)\n\
           --out-dir <DIR>                         Output directory for exported artifacts (default: out/btc_mainnet / out/btc_evolve_model)\n\
         \n\
         PLATONIC REASONING CORE FLAGS (v0.7):\n\
           --loops <N>                             Weight-tied latent thinking loops for `reason` (default: 4)\n\
           --entropy-thresh <F>                    Normalized entropy threshold to trigger external fetch (default: 0.45)\n\
           --export <PATH>                         Export ReasoningTrace or PlatonicBenchReport JSON\n\
         \n\
         FRONTIER INFERENCE & QUANTIZATION FLAGS (v0.6):\n\
           --quant <ternary|int2|int8|all>         Selective quantization mode for `quant-bench` (default: all)\n\
           --speculative                           Use DSpine k-token lossless speculative drafting in `generate`\n\
           --draft-k <K>                           Draft length for `--speculative` (default: 4)\n\
         \n\
         KAGGLE GPU BRIDGE FLAGS (v0.7):\n\
           --kaggle-dataset <owner/slug>           Attach Kaggle dataset to GPU kernel (or fetch locally)\n\
           --accelerator <NvidiaTeslaT4|cpu|TpuV5E8> Kaggle hardware target (default: NvidiaTeslaT4)\n\
           --rounds <N>                            Multi-Round Cloud Feedback Loop rounds (default: 1)\n\
           --epochs <N>                            Epochs / steps per Swarm Sort pair step on GPU\n\
           --slug <SLUG>                           Custom Kaggle kernel slug (private by default)\n\
           --public                                Make Kaggle kernel public (default: private)\n\
           --dry-run                               Generate & py_compile Kaggle bundle without pushing\n\
           --kaggle-timeout <SECS>                 Max Kaggle run time in seconds (default: 900)\n\
           --poll-secs <SECS>                      Status polling interval in seconds (default: 10)\n\
         \n\
         RESEARCH, DATA & BUILD OPTIONS:\n\
           --request <TEXT>                        Describe the AI model or reasoning query\n\
           --live-research                         Query live arXiv, HF, GitHub & Kaggle before building/reasoning\n\
           --auto-data                             Auto-discover & attach/download a matching public dataset\n\
           --hf-dataset <owner/name>               Use a public Hugging Face dataset\n\
           --data <PATH>                           Local dataset (.csv for tabular, .txt for LM)\n\
           --task <spirals|bitlogic|waveforms>     Built-in benchmark task for `build`, `quant-bench`, or `platonic-bench`\n\
           --arch <auto|mlp|moe|conv1d|transformer|platonic> Target architecture (default: auto)\n\
           --backend <auto|native|factory|kaggle>  Execution target (default: auto)\n\
           --lang <python|rust>                    Target language for factory mode\n\
           --swarm-size <N>                        Models in the Swarm Sort line\n\
           --passes <P>                            Odd-even parallel sort passes\n\
           --roster <auto|core4|elemental8|dynamic> Elemental swarm topology (default: auto)\n\
           --llm-calls <N|all>                     Live cloud LLM call cap (default: 16)\n\
           --offline                               Skip cloud LLM APIs (deterministic local-tcb only)\n\
           --out-dir <DIR>                         Output directory for factory / Kaggle / btc-pow / btc-mainnet runs\n\
           -v, --verbose                           Print detailed step / Kaggle log output"
    );
}

fn print_research_dossier(d: &ResearchDossier) {
    println!("==========================================================================");
    println!("  LIVE WORLD RESEARCH STAGE (arXiv + Hugging Face + GitHub + Kaggle)");
    println!("==========================================================================");
    println!("  Query:        \"{}\"", d.query_used);
    println!("  Distilled by: {}", d.distilled_by);
    if let Some(arch) = &d.recommended_arch {
        println!("  Rec. Arch:    {arch}");
    }
    if let Some(ds) = &d.recommended_dataset_id {
        println!("  Top Data ID:  {ds}");
    }
    if !d.papers.is_empty() {
        println!("\n  [arXiv Papers ({})]", d.papers.len());
        for p in d.papers.iter().take(4) {
            let date: String = p.published.chars().take(10).collect();
            println!("    - [{date}] {} ({})", p.title, p.url);
        }
    }
    if !d.hf_models.is_empty() {
        println!("\n  [Hugging Face SOTA Models ({})]", d.hf_models.len());
        for m in d.hf_models.iter().take(4) {
            println!("    - {} [{}] ({} dl, {} likes)", m.id, m.pipeline_tag, m.downloads, m.likes);
        }
    }
    if !d.hf_datasets.is_empty() {
        println!("\n  [Open Hugging Face Datasets ({})]", d.hf_datasets.len());
        for ds in d.hf_datasets.iter().take(5) {
            println!("    - {} ({} dl, {} likes)", ds.id, ds.downloads, ds.likes);
        }
    }
    if !d.kaggle_datasets.is_empty() {
        println!("\n  [Kaggle Public Datasets ({})]", d.kaggle_datasets.len());
        for kd in d.kaggle_datasets.iter().take(5) {
            println!(
                "    - {} ({} dl, usability={:.2}) — {}",
                kd.ref_id, kd.downloads, kd.usability, kd.title
            );
        }
    }
    if !d.github_repos.is_empty() {
        println!("\n  [GitHub Implementations ({})]", d.github_repos.len());
        for r in d.github_repos.iter().take(3) {
            println!("    - {} ({}*) — {}", r.full_name, r.stars, r.description);
        }
    }
    if !d.key_insights.is_empty() {
        println!("\n  [Distilled Research Insights]");
        for ins in &d.key_insights {
            println!("    * {ins}");
        }
    }
    println!("==========================================================================\n");
}

fn print_fetched_dataset(f: &FetchedDataset) {
    println!("=== PUBLIC DATASET ACQUIRED (Tier-0 Validated) ===");
    println!("  Source:    {} (config={}, split={})", f.source_url, f.config, f.split);
    println!("  Local:     {} ({} rows, {} bytes)", f.local_path.display(), f.row_count, f.char_count);
    if let Some(tgt) = &f.target_column {
        println!("  Features:  [{}] -> Target: {tgt}", f.feature_columns.join(", "));
    } else {
        println!("  Text Col:  [{}]", f.feature_columns.join(", "));
    }
    if !f.dropped_id_columns.is_empty() {
        println!("  Hygiene:   dropped leakage ID column(s) {:?}", f.dropped_id_columns);
    }
    println!();
}

fn run_kaggle_probe() {
    let rep = probe_kaggle();
    println!("==========================================================================");
    println!("  SWARM SORT v0.6 — Kaggle GPU & Datasets Bridge Probe");
    println!("==========================================================================");
    println!(
        "  CLI Binary:  {} ({})",
        rep.cli_path.as_deref().unwrap_or("NOT FOUND"),
        rep.cli_version.as_deref().unwrap_or("unknown")
    );
    println!(
        "  Account:     {}",
        rep.username.as_deref().unwrap_or("UNAUTHENTICATED")
    );
    println!(
        "  Kernels API: {} (recent kernels visible: {})",
        if rep.kernels_accessible { "ONLINE" } else { "UNREACHABLE" },
        rep.recent_kernel_count
    );
    println!(
        "  Datasets:    {} (sample: {})",
        if rep.datasets_accessible { "ONLINE" } else { "UNREACHABLE" },
        rep.sample_dataset_ref.as_deref().unwrap_or("none")
    );
    println!("  Default GPU: NvidiaTeslaT4 (T4 x2, private=true; override --accelerator cpu|TpuV5E8)");
    if let Some(err) = rep.error {
        println!("  Detail:      {err}");
    }
    println!("==========================================================================");
}

fn run_probe(pool: &ProviderPool) {
    println!("==========================================================================");
    println!("  SWARM SORT v0.6 — Provider Connectivity Probe (Token Harbor + NVIDIA NIM)");
    println!("==========================================================================");
    for rep in pool.probe_all() {
        let status_label = if !rep.configured {
            "NOT SET"
        } else if rep.reachable {
            "ONLINE"
        } else {
            "OFFLINE / ERROR"
        };
        println!(
            "  {:<13} | {:<15} | HTTP {:<3} | {:>4} ms | {}",
            rep.provider.name(),
            status_label,
            rep.http_status,
            rep.latency_ms,
            rep.base_url
        );
        if !rep.sample_models.is_empty() {
            println!("    sample models: {}", rep.sample_models.join(", "));
        }
        if let Some(err) = rep.error {
            println!("    detail: {err}");
        }
    }
    println!("==========================================================================");
    run_kaggle_probe();
}

fn resolve_kaggle_arch(req: &str, arch_hint: RequestedArch, dossier: Option<&ResearchDossier>) -> KaggleModelArch {
    match arch_hint {
        RequestedArch::Mlp => KaggleModelArch::Mlp,
        RequestedArch::Moe => KaggleModelArch::Moe,
        RequestedArch::Conv1d => KaggleModelArch::Conv1d,
        RequestedArch::TransformerLm => KaggleModelArch::TransformerLm,
        RequestedArch::PlatonicCore => KaggleModelArch::PlatonicCore,
        RequestedArch::Auto => {
            let low = req.to_ascii_lowercase();
            if low.contains("platonic") || low.contains("looped") || low.contains("small reasoning") {
                return KaggleModelArch::PlatonicCore;
            }
            if low.contains("transformer")
                || low.contains("language model")
                || low.contains("story")
                || low.contains("stories")
                || low.contains("text gen")
                || low.contains("gpt")
                || low.contains("llm")
            {
                return KaggleModelArch::TransformerLm;
            }
            if low.contains("moe") || low.contains("expert") || low.contains("router") {
                return KaggleModelArch::Moe;
            }
            if low.contains("conv") || low.contains("cnn") || low.contains("wave") || low.contains("signal") || low.contains("audio") {
                return KaggleModelArch::Conv1d;
            }
            if let Some(rec) = dossier.and_then(|d| d.recommended_arch.as_deref()) {
                if let Ok(parsed) = KaggleModelArch::from_str(rec) {
                    return parsed;
                }
            }
            KaggleModelArch::Mlp
        }
    }
}

fn run_kaggle_build_cmd(
    request: &str,
    explicit_arch: Option<KaggleModelArch>,
    dossier: Option<&ResearchDossier>,
    args: &CliArgs,
    pool: &ProviderPool,
) -> Result<(), String> {
    if args.btc_wallet.is_some() || args.btc_rpc_url.is_some() || args.stratum_url.is_some() {
        return Err(
            "refusing to run Bitcoin mainnet/wallet/RPC/Stratum workload on Kaggle (Kaggle AUP prohibits crypto mining). Use local `swarm-sort btc-mainnet` or `swarm-sort evolve` instead."
                .to_string(),
        );
    }
    for (field, val) in [
        ("request", Some(request)),
        ("slug", args.kaggle_slug.as_deref()),
        ("kaggle-dataset", args.kaggle_dataset.as_deref()),
        ("hf-dataset", args.hf_dataset.as_deref()),
        ("data", args.data_path.as_deref()),
        ("dataset", args.dataset_csv.as_deref()),
    ] {
        if let Some(s) = val {
            if is_btc_pow_request(s) || is_autonomous_evolution_request(s) {
                return Err(format!(
                    "refusing to run local-only PoW/autonomous-evolution workload on Kaggle (matched --{field}; Kaggle AUP prohibits crypto mining). Use local `swarm-sort evolve`, `swarm-sort btc-mainnet`, or `swarm-sort btc-pow` instead."
                ));
            }
        }
    }

    let arch = explicit_arch.unwrap_or_else(|| resolve_kaggle_arch(request, args.arch, dossier));
    let mut kaggle_ds = args.kaggle_dataset.clone();
    let mut hf_ds = args.hf_dataset.clone();

    if kaggle_ds.is_none() && hf_ds.is_none() && args.data_path.is_none() && args.auto_data {
        let kind = if arch.is_lm() {
            DatasetDownloadKind::TextCorpus
        } else {
            DatasetDownloadKind::TabularCsv
        };
        match auto_discover_kaggle_dataset_ref(request, kind, dossier) {
            Ok(kref) => {
                println!("Auto-discovered Kaggle dataset for native GPU mount: {kref}");
                kaggle_ds = Some(kref);
            }
            Err(e) => {
                if arch.is_lm() {
                    println!("Kaggle text auto-discovery note ({e}); falling back to Hugging Face TinyStories inside Kaggle GPU");
                    hf_ds = Some("roneneldan/TinyStories".to_string());
                } else {
                    eprintln!("warning: --auto-data Kaggle discovery note: {e}");
                }
            }
        }
    }

    let out_dir = if args.out_dir_explicit {
        PathBuf::from(&args.out_dir)
    } else {
        PathBuf::from("out/kaggle_run")
    };

    let cfg = KaggleBuildConfig {
        request: request.to_string(),
        arch,
        accelerator: args.accelerator,
        is_private: args.kaggle_private,
        enable_internet: args.kaggle_internet,
        kaggle_dataset: kaggle_ds,
        hf_dataset: hf_ds,
        local_data_path: args.data_path.as_ref().map(PathBuf::from),
        slug: args.kaggle_slug.clone(),
        swarm_size: args.swarm_size,
        passes: args.passes.unwrap_or(4),
        epochs_per_step: args.kaggle_epochs,
        rounds: args.kaggle_rounds,
        timeout_secs: args.kaggle_timeout_secs,
        poll_interval_secs: args.kaggle_poll_secs,
        dry_run: args.dry_run,
        out_dir,
        seed: args.seed,
        research_brief: dossier.map(ResearchDossier::prompt_brief),
        verbose: args.verbose,
    };

    let summary = run_kaggle_build(&cfg, dossier, pool)?;
    println!("==========================================================================");
    println!("  KAGGLE GPU BRIDGE SUMMARY ({} rounds, arch={}, accel={})", summary.rounds.len(), summary.arch.name(), summary.accelerator.name());
    println!("==========================================================================");
    for r in &summary.rounds {
        print!("  Round {}: {} | status={}", r.round, r.kernel_ref, r.status.label());
        if let Some(ref v) = r.verdict {
            if let Some(ref m) = v.metrics {
                println!(
                    " | Tier0={} | test {}: Swarm {:.4} vs Base {:.4} (gain {:+.4}) | GPU={} | params={} | {:.1}s",
                    if v.passed { "PASS" } else { "FAIL" },
                    m.metric_name,
                    m.swarm_test_metric,
                    m.baseline_test_metric,
                    m.gain_vs_baseline,
                    m.gpu_name,
                    m.param_count,
                    m.elapsed_secs
                );
                if let (Some(bpw), Some(cx)) = (m.eff_bpw, m.compression_x) {
                    let qm = m.quant_mode.as_deref().unwrap_or("selective");
                    let q_metric = m
                        .quant_test_metric
                        .map(|v| format!(" | quant_metric={v:.4}"))
                        .unwrap_or_default();
                    let q_cos = m
                        .quant_logit_cosine
                        .map(|v| format!(" | logit_cos={v:.4}"))
                        .unwrap_or_default();
                    println!(
                        "           quant[{qm}]: eff_bpw={bpw:.2} ({cx:.2}x vs BF16){q_metric}{q_cos}"
                    );
                }
                if let (Some(acc_len), Some(spd)) = (m.dspine_avg_accepted_len, m.dspine_speedup_x) {
                    let parity = m
                        .dspine_exact_parity
                        .map(|p| if p { "EXACT" } else { "DIFF" })
                        .unwrap_or("n/a");
                    println!(
                        "           dspine[k=4]: avg_accepted_len={acc_len:.2} | speedup={spd:.2}x | parity={parity}"
                    );
                }
                if m.platonic_cka.is_some() || m.loop_depth.is_some() {
                    let loops = m
                        .loop_depth
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "n/a".to_string());
                    let cka = m
                        .platonic_cka
                        .map(|v| format!("{v:.4}"))
                        .unwrap_or_else(|| "n/a".to_string());
                    let mknn = m
                        .platonic_mutual_knn
                        .map(|v| format!("{v:.4}"))
                        .unwrap_or_else(|| "n/a".to_string());
                    let save = m
                        .param_compression_vs_baseline
                        .map(|v| format!("{v:.2}x"))
                        .unwrap_or_else(|| "n/a".to_string());
                    let fr = m
                        .uncertainty_fetch_rate
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "n/a".to_string());
                    println!(
                        "           platonic[loops={loops}, cka={cka}, mknn={mknn}, param_save={save}, fetch_rate={fr}]"
                    );
                }
                if !m.sample_output.is_empty() {
                    println!("           sample: {}", m.sample_output);
                }
            } else {
                println!(" | Tier0=FAIL ({})", v.reasons.join("; "));
            }
        } else {
            println!();
        }
    }
    if let (Some(cr), Some(cdir)) = (summary.champion_round, &summary.champion_dir) {
        println!("  Champion: Round {cr} artifacts saved at {}", cdir.display());
    }
    println!("  Run Dir:  {}", summary.out_dir.display());
    println!("==========================================================================");
    Ok(())
}

fn run_kaggle_status_cmd(args: &CliArgs) -> Result<(), String> {
    let kref = args
        .kaggle_kernel_ref
        .as_deref()
        .ok_or("kaggle-status requires <user/slug> (or --kernel-ref <user/slug>)")?;
    let (st, raw) = check_kaggle_status(kref)?;
    println!("Kernel: {kref}");
    println!("Status: {} ({raw})", st.label());
    if args.verbose {
        if let Some(logs) = fetch_kaggle_logs(kref) {
            println!("\n--- Kaggle Execution Logs ---\n{logs}");
        }
    }
    Ok(())
}

fn run_kaggle_pull_cmd(args: &CliArgs) -> Result<(), String> {
    let kref = args
        .kaggle_kernel_ref
        .as_deref()
        .ok_or("kaggle-pull requires <user/slug> (or --kernel-ref <user/slug>)")?;
    let dst = if args.out_dir_explicit {
        PathBuf::from(&args.out_dir)
    } else {
        PathBuf::from("out/kaggle_pulled")
    };
    let verdict = pull_and_verify_kaggle_outputs(kref, &dst)?;
    println!("Pulled Kaggle artifacts for '{kref}' into {}", dst.display());
    println!("Tier-0 Verdict: {} (beat_baseline={}, ckpt={} bytes)", if verdict.passed { "PASS" } else { "FAIL" }, verdict.beat_baseline, verdict.checkpoint_bytes);
    for r in &verdict.reasons {
        println!("  - {r}");
    }
    Ok(())
}

fn run_predict(args: &CliArgs) -> Result<(), String> {
    let model_path = args.model_path.as_deref().unwrap_or("out/champion_model.json");
    let raw = fs::read_to_string(model_path)
        .map_err(|e| format!("could not read model '{model_path}': {e}"))?;
    let model = NeuralModel::from_json(&raw)?;

    println!(
        "Loaded model: {} [family={}, params={}]",
        model.architecture_summary(),
        model.family.name(),
        model.param_count()
    );
    if let Some(vec_str) = &args.input_vec {
        let vals: Result<Vec<f64>, _> = vec_str.split(',').map(|s| s.trim().parse::<f64>()).collect();
        let features = vals.map_err(|_| format!("invalid --input '{vec_str}'"))?;
        let pred = model.predict_raw(&features)?;
        let probs_str: Vec<String> = pred
            .probabilities
            .iter()
            .map(|(lbl, p)| format!("{lbl}={:.3}", p))
            .collect();
        println!(
            "Prediction: {} (class #{}, confidence={:.1}%) | [{}]",
            pred.class_name,
            pred.class_index,
            pred.confidence * 100.0,
            probs_str.join(", ")
        );
        return Ok(());
    }

    if let Some(csv_path) = &args.input_csv {
        let text = fs::read_to_string(csv_path)
            .map_err(|e| format!("could not read '{csv_path}': {e}"))?;
        let mut count = 0usize;
        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            let parsed: Result<Vec<f64>, _> = parts
                .iter()
                .take(model.input_dim)
                .map(|s| s.parse::<f64>())
                .collect();
            let Ok(feats) = parsed else {
                if line_idx == 0 {
                    continue;
                }
                return Err(format!("line {}: invalid numeric input", line_idx + 1));
            };
            if feats.len() != model.input_dim {
                continue;
            }
            let pred = model.predict_raw(&feats)?;
            count += 1;
            println!("row {:>3} -> {} ({:.1}%)", count, pred.class_name, pred.confidence * 100.0);
        }
        println!("Predicted {count} rows.");
        return Ok(());
    }

    let sample: Vec<f64> = (0..model.input_dim)
        .map(|i| if i % 2 == 0 { 0.35 } else { -0.45 })
        .collect();
    let pred = model.predict_raw(&sample)?;
    println!(
        "Sample input {:?} -> {} (confidence={:.1}%)",
        sample,
        pred.class_name,
        pred.confidence * 100.0
    );
    Ok(())
}

fn run_generate(args: &CliArgs) -> Result<(), String> {
    let model_path = args.model_path.as_deref().unwrap_or("out/champion_lm.json");
    let raw = fs::read_to_string(model_path)
        .map_err(|e| format!("could not read LM checkpoint '{model_path}': {e}"))?;
    let lm = TransformerLm::from_json(&raw)?;
    println!(
        "Loaded Transformer LM: {} (params={})",
        lm.architecture_summary(),
        lm.param_count()
    );
    if args.speculative {
        let res = lm.generate_speculative(&args.prompt, args.tokens, args.draft_k);
        println!(
            "Prompt: {:?} | mode=DSpine-speculative (k={}) | tokens={} | draft_steps={} | avg_accepted_len={:.2} | greedy_parity={}",
            args.prompt,
            args.draft_k,
            res.tokens_generated,
            res.draft_steps,
            res.avg_accepted_len,
            if res.exact_greedy_parity { "EXACT" } else { "DIFF" }
        );
        println!("--------------------------------------------------------------------------");
        println!("{}", res.text);
        println!("--------------------------------------------------------------------------");
        return Ok(());
    }
    let mut rng = Rng::new(args.seed);
    println!(
        "Prompt: {:?} | tokens={} | temp={:.2} | top_k={}",
        args.prompt, args.tokens, args.temperature, args.top_k
    );
    println!("--------------------------------------------------------------------------");
    let generated = lm.generate(&args.prompt, args.tokens, args.temperature, args.top_k, &mut rng);
    println!("{generated}");
    println!("--------------------------------------------------------------------------");
    Ok(())
}

fn run_quant_bench(args: &CliArgs) -> Result<(), String> {
    let model_path = args.model_path.as_deref().unwrap_or("out/champion_model.json");
    let raw = fs::read_to_string(model_path)
        .map_err(|e| format!("could not read model '{model_path}': {e}"))?;
    let model = NeuralModel::from_json(&raw)?;

    let task = if let Some(dp) = &args.data_path {
        TaskKind::Csv(dp.clone())
    } else if let Some(t) = &args.task {
        t.clone()
    } else if model.family == ModelFamily::Conv1d || model.input_dim == 16 {
        TaskKind::Waveforms
    } else if model.input_dim == 5 {
        TaskKind::BitLogic
    } else {
        TaskKind::Spirals
    };
    let dataset = Dataset::load(&task, args.seed)?;
    if dataset.input_dim != model.input_dim {
        return Err(format!(
            "dataset '{}' has input_dim={} but model '{}' expects input_dim={}",
            dataset.name, dataset.input_dim, model_path, model.input_dim
        ));
    }

    let modes: Vec<QuantMode> = match args.quant_mode {
        Some(m) => vec![m],
        None => vec![
            QuantMode::Ternary158,
            QuantMode::Int2Exl3,
            QuantMode::Int8Block32,
        ],
    };

    println!("==========================================================================");
    println!("  SWARM SORT v0.6 — Selective Precision Quantization Benchmark");
    println!("==========================================================================");
    println!(
        "  Model:   {} [family={}, params={}]",
        model.architecture_summary(),
        model.family.name(),
        model.param_count()
    );
    println!(
        "  Dataset: {} [{}] (test={})",
        dataset.name,
        task.name(),
        dataset.test.len()
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "  {:<13} | {:>10} | {:>10} | {:>7} | {:>7} | {:>13} | {:>13} | {:>8}",
        "Mode", "Compressed", "Protected", "EffBPW", "CompX", "Acc Pre->Post", "Loss Pre->Post", "LogitCos"
    );
    println!("--------------------------------------------------------------------------");
    for mode in modes {
        let rep = model.benchmark_selective_quantization(mode, &dataset);
        println!(
            "  {:<13} | {:>10} | {:>10} | {:>7.2} | {:>6.2}x | {:>5.1}%->{:>5.1}% | {:>5.3}->{:>6.3} | {:>8.4}",
            rep.mode.name(),
            rep.compressed_params,
            rep.protected_params,
            rep.eff_bpw,
            rep.compression_x,
            rep.pre_acc * 100.0,
            rep.post_acc * 100.0,
            rep.pre_loss,
            rep.post_loss,
            rep.logit_cosine
        );
    }
    println!("==========================================================================");
    Ok(())
}

fn run_reason_cmd(args: &CliArgs, pool: &ProviderPool) -> Result<(), String> {
    let query = args
        .request
        .as_deref()
        .unwrap_or("Compute (42.5 * 8) + sqrt(144) and explain how a small reasoning core avoids hallucinating arithmetic");

    let parsed_input_vec = if let Some(ref vec_str) = args.input_vec {
        let vals: Result<Vec<f64>, _> = vec_str
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect();
        Some(vals.map_err(|_| format!("invalid --input '{vec_str}'"))?)
    } else {
        None
    };

    let cfg = ReasoningConfig {
        max_loops: args.loops.max(1),
        entropy_threshold: args.entropy_thresh,
        halt_threshold: (args.entropy_thresh * 0.55).clamp(0.10, 0.35),
        live_research: args.live_research && !args.offline,
        model_path: args.model_path.clone(),
        input_vec: parsed_input_vec,
        timeout_secs: args.timeout_secs,
        seed: args.seed,
    };

    let trace = reason_with_tools(query, &cfg, pool);

    println!("==========================================================================");
    println!("  SWARM SORT v0.7 — Platonic Looped Small Reasoning Core & Tool Runtime");
    println!("==========================================================================");
    println!("  Query:       \"{}\"", trace.query);
    println!(
        "  Core:        Weight-Tied Looped Transformer (params={} | loops={}/{} | halted_early={})",
        trace.core_params, trace.loops_executed, trace.max_loops, trace.halted_early
    );
    println!(
        "  Gate:        entropy_thresh={:.2} | uncertainty_triggered={} | tier0_verified={}",
        cfg.entropy_threshold,
        trace.uncertainty_triggered,
        if trace.tier0_verified { "PASS" } else { "FAIL" }
    );
    println!("--------------------------------------------------------------------------");
    println!("  [Latent Thinking Trajectory]");
    for (idx, (&h, &d)) in trace
        .loop_entropies
        .iter()
        .zip(trace.loop_deltas.iter())
        .enumerate()
    {
        println!(
            "    loop {:>2}/{} | H_norm={:.4} | delta_L2={:.5}",
            idx + 1,
            trace.max_loops,
            h,
            d
        );
    }
    println!("\n  [External Tool & Verification Runtime ({} call(s))]", trace.tool_calls.len());
    for tc in &trace.tool_calls {
        let status = if tc.ok { "OK" } else { "ERR" };
        println!(
            "    - {:<16} [{} | {:>3}ms] in=\"{}\" -> {}",
            tc.tool, status, tc.latency_ms, tc.input, tc.output
        );
    }
    println!("\n  [Grounded Answer (synthesized_by={})]", trace.synthesized_by);
    for line in trace.grounded_answer.lines() {
        println!("    {line}");
    }
    println!("--------------------------------------------------------------------------");
    println!(
        "  Tier-0 Verified: {} | Elapsed: {} ms",
        if trace.tier0_verified { "PASS" } else { "FAIL" },
        trace.elapsed_ms
    );
    println!("==========================================================================");

    if let Some(ref exp) = args.export_path {
        write_artifact_file(exp, &trace.to_json(), "reasoning trace");
    }
    Ok(())
}

fn run_platonic_bench_cmd(args: &CliArgs) -> Result<(), String> {
    let family = match args.arch {
        RequestedArch::Mlp => ModelFamily::Mlp,
        RequestedArch::Moe => ModelFamily::Moe,
        RequestedArch::Conv1d => ModelFamily::Conv1d,
        _ => ModelFamily::Moe,
    };
    let task = if let Some(ref dp) = args.data_path {
        TaskKind::Csv(dp.clone())
    } else if let Some(ref t) = args.task {
        t.clone()
    } else if family == ModelFamily::Conv1d {
        TaskKind::Waveforms
    } else {
        TaskKind::BitLogic
    };
    let dataset = Dataset::load(&task, args.seed)?;
    let rep = run_platonic_benchmark(family, &dataset, args.seed);

    println!("==========================================================================");
    println!("  SWARM SORT v0.7 — Platonic Representation Alignment Benchmark");
    println!("  (Linear CKA & Mutual k-NN, inspired by arXiv:2405.07987)");
    println!("==========================================================================");
    println!(
        "  Dataset:   {} [{}] (train={}, val={}, test={})",
        rep.dataset_name,
        task.name(),
        dataset.train.len(),
        dataset.val.len(),
        dataset.test.len()
    );
    println!("  Family:    {} | Seed: {} | Runtime: {} ms", rep.family.name(), args.seed, rep.elapsed_ms);
    println!("  Teacher:   {} ({} params)", rep.teacher_arch, rep.teacher_params);
    println!(
        "  Student:   {} ({} params | {:.2}x parameter reduction)",
        rep.student_arch, rep.student_params, rep.param_reduction_x
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "  {:<18} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>12}",
        "Model", "Params", "TestAcc", "Loss", "LinCKA", "mKNN@8", "Acc/log10(P)"
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "  {:<18} | {:>7} | {:>6.1}% | {:>7.4} | {:>7} | {:>7} | {:>12.4}",
        "Teacher (Large)",
        rep.teacher_params,
        rep.teacher_acc * 100.0,
        rep.teacher_loss,
        "1.0000",
        "1.0000",
        rep.teacher_efficiency
    );
    println!(
        "  {:<18} | {:>7} | {:>6.1}% | {:>7.4} | {:>7.4} | {:>7.4} | {:>12.4}",
        "Student (Raw)",
        rep.student_params,
        rep.student_raw_acc * 100.0,
        rep.student_raw_loss,
        rep.cka_raw_vs_teacher,
        rep.mknn_raw_vs_teacher,
        rep.student_raw_efficiency
    );
    println!(
        "  {:<18} | {:>7} | {:>6.1}% | {:>7.4} | {:>7.4} | {:>7.4} | {:>12.4}",
        "Student (Platonic)",
        rep.student_params,
        rep.student_platonic_acc * 100.0,
        rep.student_platonic_loss,
        rep.cka_platonic_vs_teacher,
        rep.mknn_platonic_vs_teacher,
        rep.student_platonic_efficiency
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "  Platonic Gain vs Raw: acc {:+.1}% | CKA {:+.4} | mKNN {:+.4} | Eff {:+.4} ({:.2}x smaller than Teacher)",
        (rep.student_platonic_acc - rep.student_raw_acc) * 100.0,
        rep.cka_platonic_vs_teacher - rep.cka_raw_vs_teacher,
        rep.mknn_platonic_vs_teacher - rep.mknn_raw_vs_teacher,
        rep.student_platonic_efficiency - rep.student_raw_efficiency,
        rep.param_reduction_x
    );
    println!("==========================================================================");

    if let Some(ref exp) = args.export_path {
        write_artifact_file(exp, &rep.to_json(), "platonic benchmark report");
    }
    Ok(())
}

fn run_btc_pow_cmd(
    family_override: Option<ModelFamily>,
    existing_dossier: Option<&ResearchDossier>,
    args: &CliArgs,
    pool: &ProviderPool,
) -> Result<(), String> {
    let family = family_override.unwrap_or(match args.arch {
        RequestedArch::Mlp => ModelFamily::Mlp,
        RequestedArch::Conv1d => ModelFamily::Conv1d,
        RequestedArch::Moe | RequestedArch::Auto => ModelFamily::Moe,
        RequestedArch::TransformerLm | RequestedArch::PlatonicCore => ModelFamily::Moe,
    });
    let out_dir = if args.out_dir_explicit {
        args.out_dir.clone()
    } else {
        "out/btc_pow_model".to_string()
    };

    if let Some(d) = existing_dossier {
        let dossier_path = format!("{out_dir}/research_dossier.json");
        write_artifact_file(&dossier_path, &d.to_json(), "research dossier");
    } else if args.live_research && !args.offline {
        let q = args
            .request
            .as_deref()
            .unwrap_or("reduced-round SHA-256 neural cryptanalysis Bitcoin proof-of-work");
        let dossier = run_live_research(q, pool, args.timeout_secs);
        print_research_dossier(&dossier);
        let dossier_path = format!("{out_dir}/research_dossier.json");
        write_artifact_file(&dossier_path, &dossier.to_json(), "research dossier");
    }

    let cfg = BtcPowConfig {
        family,
        difficulty_bits: args.difficulty_bits.clamp(4, 20),
        num_blocks: args.btc_blocks.max(1),
        n_samples: args.btc_samples.max(40),
        swarm_size: args.swarm_size.max(2),
        passes: args.passes.unwrap_or(4).max(1),
        seed: args.seed,
        roster_mode: args.roster_mode,
    };

    println!("==========================================================================");
    println!("  SWARM SORT v0.8 — Autonomous Bitcoin PoW Explorer & SHA-256 Cryptanalysis");
    println!("  (100% Local Zero-Dependency Rust — NEVER routed to Kaggle GPUs)");
    println!("==========================================================================");
    println!(
        "  Config:   family={} | difficulty={} bits | blocks={} | samples={} | swarm={} | passes={} | seed={}",
        cfg.family.name(),
        cfg.difficulty_bits,
        cfg.num_blocks,
        cfg.n_samples,
        cfg.swarm_size,
        cfg.passes,
        cfg.seed
    );
    println!("--------------------------------------------------------------------------");

    let output = run_btc_pow_pipeline(&cfg, pool);
    let rep = &output.report;

    println!(
        "  [Genesis Block #0 Tier-0 Check] {} | lz={} bits (target=32) | {}",
        if rep.genesis_verified { "PASS" } else { "FAIL" },
        rep.genesis_leading_zero_bits,
        rep.genesis_hash
    );

    println!("\n  [Cryptographic Avalanche Ladder — 36-bit Header/Nonce Features]");
    println!("  ------------------------------------------------------------------------");
    println!(
        "  {:<24} | {:>6} | {:>7} | {:>7} | {:>7} | {:>6} | {}",
        "Rung", "Rounds", "TestAcc", "Edge", "Loss", "Params", "Champion Arch"
    );
    println!("  ------------------------------------------------------------------------");
    for pt in &rep.avalanche_ladder {
        println!(
            "  {:<24} | {:>6} | {:>6.1}% | {:>+6.1}% | {:>7.4} | {:>6} | {}",
            pt.label,
            pt.rounds,
            pt.test_acc * 100.0,
            pt.edge_over_random * 100.0,
            pt.test_loss,
            pt.param_count,
            pt.arch_summary
        );
    }

    println!(
        "\n  [Autonomous PoW Block Explorer — AI-Guided vs. Brute-Force ({}-bit target)]",
        rep.difficulty_bits
    );
    println!("  ------------------------------------------------------------------------");
    for b in &rep.discovered_blocks {
        println!(
            "  Block #{} | bits=0x{:08x} | lz={} | target={} | nonce={} | p_hit={:.3}",
            b.height,
            b.bits_compact,
            b.leading_zero_bits,
            if b.meets_compact_target { "PASS" } else { "FAIL" },
            b.valid_nonce,
            b.ai_predicted_hit_prob
        );
        println!("    pow_hash:   {}", b.pow_hash_hex);
        println!(
            "    AI-Guided:  {} attempts in {:.2} ms | Brute-Force: {} attempts in {:.2} ms (nonce={})",
            b.attempts, b.elapsed_ms, b.bruteforce_attempts, b.bruteforce_elapsed_ms, b.bruteforce_nonce
        );
    }

    println!("\n  ------------------------------------------------------------------------");
    println!(
        "  Mean Attempts : AI-Guided {:.1} vs Brute-Force {:.1} (theory E[attempts]={})",
        rep.ai_mean_attempts,
        rep.bruteforce_mean_attempts,
        1u64 << rep.difficulty_bits
    );
    println!(
        "  Throughput    : AI-Guided {:.0} H/s vs Brute-Force {:.0} H/s",
        rep.ai_hashes_per_sec, rep.bruteforce_hashes_per_sec
    );
    println!("  Verdict       : {}", rep.honest_verdict);
    println!("  Total Runtime : {:.1} ms", rep.total_elapsed_ms);
    println!("==========================================================================");

    let full64_path = format!("{out_dir}/btc_pow_full64_model.json");
    let r4_path = format!("{out_dir}/btc_pow_reduced_r4_model.json");
    let bench_path = format!("{out_dir}/btc_pow_benchmark.json");
    write_artifact_file(
        &full64_path,
        &output.full64_model.to_json(),
        "full 64-round Bitcoin PoW policy model",
    );
    write_artifact_file(
        &r4_path,
        &output.reduced_r4_model.to_json(),
        "reduced-round (R=4) SHA-256 neural cryptanalysis model",
    );
    write_artifact_file(
        &bench_path,
        &rep.to_json(),
        "Bitcoin PoW benchmark report",
    );
    Ok(())
}

fn run_btc_evolve_cmd(
    existing_dossier: Option<&ResearchDossier>,
    args: &CliArgs,
    pool: &ProviderPool,
) -> Result<(), String> {
    let out_dir = if args.out_dir_explicit {
        args.out_dir.clone()
    } else {
        "out/btc_evolve_model".to_string()
    };

    if let Some(d) = existing_dossier {
        let dossier_path = format!("{out_dir}/research_dossier.json");
        write_artifact_file(&dossier_path, &d.to_json(), "research dossier");
    } else if args.live_research && !args.offline {
        let q = args
            .request
            .as_deref()
            .unwrap_or("GroMo NEAT Avalanche continual learning ShinkaEvolve Bitcoin SHA-256");
        let dossier = run_live_research(q, pool, args.timeout_secs);
        print_research_dossier(&dossier);
        let dossier_path = format!("{out_dir}/research_dossier.json");
        write_artifact_file(&dossier_path, &dossier.to_json(), "research dossier");
    }

    let cfg = BtcEvolveConfig {
        difficulty_bits: args.difficulty_bits.clamp(4, 20),
        num_blocks: args.btc_blocks.max(1),
        neat_gens: args.neat_gens.max(2),
        gromo_steps: args.gromo_steps.max(1),
        shinka_iters: args.shinka_iters.max(2),
        islands: args.shinka_islands.clamp(1, 8),
        n_samples: args.btc_samples.max(80),
        seed: args.seed,
    };

    println!("==========================================================================");
    println!("  SWARM SORT v0.9 — Self-Evolving Bitcoin PoW AI Organism");
    println!("  (GroMo + NEAT + Avalanche EWC/Replay + ShinkaEvolve | 100% Local Rust)");
    println!("==========================================================================");
    println!(
        "  Config:   diff={} bits | blocks={} | samples={} | neat_gens={} | gromo_steps={} | shinka_iters={} | islands={} | seed={}",
        cfg.difficulty_bits,
        cfg.num_blocks,
        cfg.n_samples,
        cfg.neat_gens,
        cfg.gromo_steps,
        cfg.shinka_iters,
        cfg.islands,
        cfg.seed
    );
    println!("--------------------------------------------------------------------------");

    let out = run_btc_evolve_organism(&cfg, pool);
    let rep = &out.report;

    println!(
        "  [0. Genesis Block #0 Tier-0 Check] {} | lz={} bits (target=32) | {}",
        if rep.genesis_verified { "PASS" } else { "FAIL" },
        rep.genesis_leading_zero_bits,
        rep.genesis_hash
    );

    println!("\n  [1. NEAT Structural Neuroevolution (neat-python)]");
    println!(
        "    Species Peak : {} | Global Innovations: {} | Hidden Nodes: {} | Enabled Conns: {}",
        rep.neat.peak_species_count,
        rep.neat.total_innovations,
        rep.neat.champion.hidden_node_count(),
        rep.neat.champion.enabled_connection_count()
    );
    println!(
        "    Val Fitness  : Gen0 {:.4} ({:.1}% acc) -> Champion {:.4} ({:.1}% acc, loss={:.4})",
        rep.neat.gen0_val_fitness,
        rep.neat.gen0_val_acc * 100.0,
        rep.neat.final_val_fitness,
        rep.neat.final_val_acc * 100.0,
        rep.neat.final_val_loss
    );
    let mut ranked_bits: Vec<(usize, f64)> = rep
        .neat
        .active_input_importance
        .iter()
        .copied()
        .enumerate()
        .collect();
    ranked_bits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_bits: Vec<String> = ranked_bits
        .iter()
        .take(5)
        .map(|(idx, w)| format!("f{idx}({:.2})", w))
        .collect();
    println!("    Top 5 Active Bits : {}", top_bits.join(", "));

    println!("\n  [2. GroMo Dynamic Neural Growth (growingnet/gromo)]");
    println!(
        "    Architecture : {} ({} params) -> {} ({} params)",
        rep.gromo.initial_arch,
        rep.gromo.initial_params,
        rep.gromo.final_arch,
        rep.gromo.final_params
    );
    println!(
        "    Val Metrics  : acc {:.1}% -> {:.1}% | loss {:.4} -> {:.4} | accepted={}/{}",
        rep.gromo.initial_val_acc * 100.0,
        rep.gromo.final_val_acc * 100.0,
        rep.gromo.initial_val_loss,
        rep.gromo.final_val_loss,
        rep.gromo.accepted_steps,
        rep.gromo.steps.len()
    );
    for (idx, st) in rep.gromo.steps.iter().enumerate() {
        println!(
            "    Step {} [L{}] | ||M||_F={:.4} | gamma={:.2} | svd_train_loss {:.4}->{:.4} | {}",
            idx + 1,
            st.layer_idx,
            st.bottleneck_norm,
            st.best_gamma,
            st.train_loss_before,
            st.svd_init_train_loss,
            st.reason
        );
    }

    println!("\n  [3. Avalanche Continual Learning (ContinualAI/avalanche — 4 Bitcoin Experiences)]");
    println!(
        "    Naive Continual      : avg_acc={:>5.1}% | BWT={:>+6.1}% | avg_forgetting={:>5.1}%",
        rep.avalanche.naive.avg_accuracy * 100.0,
        rep.avalanche.naive.backward_transfer * 100.0,
        rep.avalanche.naive.avg_forgetting * 100.0
    );
    println!(
        "    Avalanche EWC+Replay : avg_acc={:>5.1}% | BWT={:>+6.1}% | avg_forgetting={:>5.1}%",
        rep.avalanche.ewc_replay.avg_accuracy * 100.0,
        rep.avalanche.ewc_replay.backward_transfer * 100.0,
        rep.avalanche.ewc_replay.avg_forgetting * 100.0
    );
    println!(
        "    Retention Gain       : forgetting_reduction={:+.1}% | avg_acc_gain={:+.1}% | BWT_gain={:+.1}%",
        rep.avalanche.forgetting_reduction * 100.0,
        rep.avalanche.accuracy_gain * 100.0,
        rep.avalanche.bwt_gain * 100.0
    );
    println!("    EWC+Replay Retention Matrix R[t][j]:");
    for (t, row) in rep.avalanche.ewc_replay.retention_matrix.iter().enumerate() {
        let cells: Vec<String> = row.iter().map(|v| format!("{:>5.1}%", v * 100.0)).collect();
        println!("      After Exp {t}: [ {} ]", cells.join(" | "));
    }

    println!("\n  [4. ShinkaEvolve Algorithmic Self-Improvement (SakanaAI/ShinkaEvolve)]");
    println!(
        "    Archive      : {} islands | archived={} | evaluated={} | migrations={} | dup_rejected={}",
        rep.shinka.archive.num_islands,
        rep.shinka.archive.total_archived(),
        rep.shinka.archive.total_evaluated,
        rep.shinka.archive.migrations_count,
        rep.shinka.archive.rejected_duplicates
    );
    println!(
        "    Score Gain   : {:.4} -> {:.4} | R=4 Enrichment: {:.2}x -> {:.2}x",
        rep.shinka.initial_best_score,
        rep.shinka.final_best_score,
        rep.shinka.initial_best_r4_enrichment,
        rep.shinka.final_best_r4_enrichment
    );
    println!(
        "    Champion     : {} [{}] ({})",
        rep.shinka.champion.name,
        rep.shinka.champion.proposed_by,
        rep.shinka.champion.code_spec()
    );

    println!(
        "\n  [5. Autonomous Regtest PoW Discovery — Evolved Organism vs. Brute-Force ({}-bit)]",
        rep.config.difficulty_bits
    );
    for b in &rep.discovered_blocks {
        println!(
            "    Block #{} | bits=0x{:08x} | lz={} | target={} | nonce={} | attempts={} ({:.2}ms) vs BF={} ({:.2}ms)",
            b.height,
            b.bits_compact,
            b.leading_zero_bits,
            if b.meets_compact_target { "PASS" } else { "FAIL" },
            b.valid_nonce,
            b.attempts,
            b.elapsed_ms,
            b.bruteforce_attempts,
            b.bruteforce_elapsed_ms
        );
        println!("      pow_hash: {}", b.pow_hash_hex);
    }

    println!("\n  ------------------------------------------------------------------------");
    println!("  Verdict       : {}", rep.honest_verdict);
    println!("  Total Runtime : {:.1} ms", rep.total_elapsed_ms);
    println!("==========================================================================");

    let model_path = format!("{out_dir}/btc_evolved_model.json");
    let neat_path = format!("{out_dir}/neat_champion_genome.json");
    let shinka_path = format!("{out_dir}/shinka_archive.json");
    let report_path = format!("{out_dir}/btc_evolve_report.json");

    write_artifact_file(
        &model_path,
        &out.evolved_model.to_json(),
        "GroMo+Avalanche evolved neural model",
    );
    write_artifact_file(
        &neat_path,
        &out.neat_champion.to_json(),
        "NEAT champion genome",
    );
    write_artifact_file(
        &shinka_path,
        &out.shinka_archive.to_json(),
        "ShinkaEvolve multi-island archive",
    );
    write_artifact_file(
        &report_path,
        &rep.to_json(),
        "Self-Evolving Bitcoin organism report",
    );
    Ok(())
}

fn run_autonomous_evolve_v1_cmd(args: &CliArgs, pool: &ProviderPool) -> Result<(), String> {
    let state_dir = if args.state_dir_explicit {
        PathBuf::from(&args.state_dir)
    } else if args.out_dir_explicit {
        PathBuf::from(&args.out_dir)
    } else {
        PathBuf::from(&args.state_dir)
    };
    let blocks_per_gen = if matches!(args.mode, CommandMode::EvolveV1) {
        args.btc_blocks.max(1)
    } else {
        args.btc_blocks.min(2).max(1)
    };
    let cfg = AutonomousConfig {
        generations: args.generations.max(1),
        state_dir: state_dir.clone(),
        difficulty_bits: args.difficulty_bits.clamp(4, 20),
        blocks_per_gen,
        live_research: args.live_research && !args.offline,
        seed: args.seed,
        verbose: args.verbose,
    };

    println!("==========================================================================");
    println!("  SWARM SORT v1.0.0 — Autonomous Continuously Evolving Recursive AI System");
    println!("  (Zero-Leakage Unseen Validation | GroMo + NEAT + Avalanche + Shinka + SwarmSort)");
    println!("==========================================================================");
    println!(
        "  Config     : gens={} | state_dir={} | btc_diff={}b | blocks/gen={} | live_research={} | seed={}",
        cfg.generations,
        cfg.state_dir.display(),
        cfg.difficulty_bits,
        cfg.blocks_per_gen,
        cfg.live_research,
        cfg.seed
    );
    println!("--------------------------------------------------------------------------");

    let rep = run_autonomous_evolution(&cfg, pool)?;

    println!(
        "  [Tier-0 Genesis Block #0] {} | lz={} bits (target=32) | {}",
        if rep.genesis_verified { "PASS" } else { "FAIL" },
        rep.genesis_leading_zero_bits,
        rep.genesis_hash
    );
    println!(
        "  [Persistence] {} -> Executing Generations {}..={} (total history: {} gens)",
        if rep.resumed_from_generation > 0 {
            format!("RESUMED from Gen {}", rep.resumed_from_generation)
        } else {
            "FRESH INIT (Gen 0)".to_string()
        },
        rep.start_generation,
        rep.end_generation,
        rep.ledger.generation_history.len()
    );

    for gr in &rep.generation_reports {
        let s = &gr.record.unseen_scores;
        println!("\n  ------------------------------------------------------------------------");
        println!(
            "  [GENERATION {}] elapsed={:.1}ms | promoted={}/{} | composite_unseen={:.4} | novel_unseen={:.1}%",
            gr.generation,
            gr.record.elapsed_ms,
            gr.record.promotions_accepted,
            gr.record.experiments_tested,
            s.composite_unseen_score,
            gr.novel_scores.mean_novel_acc * 100.0
        );
        println!("    Diagnosed Limitations:");
        for d in gr.diagnoses.iter().take(4) {
            println!(
                "      - {:<26} [sev={:.2}] -> {}",
                d.kind.name(),
                d.severity,
                d.evidence
            );
        }
        if !gr.research_brief.directives.is_empty() {
            println!(
                "    Self-Directed Research Directives (live={}):",
                gr.research_brief.live_research_used
            );
            for dir in &gr.research_brief.directives {
                println!(
                    "      * [{}] op={} (prio={:.2}) — {}",
                    dir.domain, dir.operator, dir.priority, dir.research_source
                );
            }
        }
        println!("    Experiment Arena (Tier-0 Inner-Val Ratchet; Unseen Holdout Read-Only):");
        for ao in &gr.arena_outcomes {
            let tag = if ao.promoted { "PROMOTE" } else { "REJECT " };
            println!(
                "      [{tag}] {:<9} | {:<28} | {:<26} | {}",
                ao.domain, ao.candidate_name, ao.operator, ao.detail
            );
        }
        println!(
            "    Fresh Novel Challenge : manifold={:.1}% | bitlogic={:.1}% | waveforms={:.1}% | btc_r4={:.1}% | mean={:.1}%",
            gr.novel_scores.manifold_acc * 100.0,
            gr.novel_scores.bitlogic_acc * 100.0,
            gr.novel_scores.waveforms_acc * 100.0,
            gr.novel_scores.btc_r4_acc * 100.0,
            gr.novel_scores.mean_novel_acc * 100.0
        );
        println!(
            "    Bitcoin 64-Round Mine : {} verified block(s) @ {}-bit | org avg {:.0} ({:.0} H/s) vs BF {:.0} ({:.0} H/s)",
            gr.discovered_blocks.len(),
            cfg.difficulty_bits,
            s.full64_avg_attempts,
            s.full64_hashes_per_sec,
            s.full64_bf_avg_attempts,
            s.full64_bf_hashes_per_sec
        );
        if args.verbose {
            for b in &gr.discovered_blocks {
                println!(
                    "      Block #{} | lz={} | target={} | nonce={} | hash={}",
                    b.height,
                    b.leading_zero_bits,
                    if b.meets_compact_target { "PASS" } else { "FAIL" },
                    b.valid_nonce,
                    b.pow_hash_hex
                );
            }
        }
    }

    println!("\n==========================================================================");
    println!("  CROSS-GENERATION UNSEEN BENCHMARK PROGRESSION (Zero-Leakage Holdouts)");
    println!("==========================================================================");
    println!(
        "  {:>3} | {:>8} | {:>8} | {:>9} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7} | {:>9}",
        "Gen", "Manifold", "BitLogic", "Waveforms", "BTC_NN", "BTC_NEAT", "Shinka", "AvForg", "Novel", "Composite"
    );
    println!("  ------------------------------------------------------------------------");
    for rec in &rep.ledger.generation_history {
        let s = &rec.unseen_scores;
        println!(
            "  {:>3} | {:>7.1}% | {:>7.1}% | {:>8.1}% | {:>7.1}% | {:>7.1}% | {:>7.2}x | {:>6.1}% | {:>6.1}% | {:>9.4}",
            rec.generation,
            s.manifold_unseen_acc * 100.0,
            s.bitlogic_unseen_acc * 100.0,
            s.waveforms_unseen_acc * 100.0,
            s.btc_r4_neural_unseen_acc * 100.0,
            s.btc_r4_neat_unseen_acc * 100.0,
            s.shinka_unseen_enrichment,
            s.avalanche_avg_forgetting * 100.0,
            rec.novel_unseen_acc * 100.0,
            s.composite_unseen_score
        );
    }

    println!("\n  [Recursive MetaEvolutionPolicy (UCB1 Operator Ledger)]");
    let mp = &rep.ledger.meta_policy;
    println!(
        "    Hyperparams : gromo_add={} | ewc_lambda={:.2} | neat_gens={} | shinka_iters={} | swarm_passes={} | pref={}",
        mp.gromo_add_neurons,
        mp.ewc_lambda,
        mp.neat_gens_per_cycle,
        mp.shinka_iters_per_cycle,
        mp.swarm_passes,
        mp.preferred_general_family.name()
    );
    let total_trials = mp.total_trials();
    for st in &mp.operator_stats {
        println!(
            "    - {:<26} | tries={:>2} | wins={:>2} ({:>5.1}%) | gain={:>+7.4} | ucb1={:.4}",
            st.name,
            st.attempts,
            st.verified_wins,
            st.win_rate() * 100.0,
            st.total_unseen_gain,
            st.ucb1_score(total_trials)
        );
    }

    println!("\n  ------------------------------------------------------------------------");
    println!("  Verdict       : {}", rep.honest_verdict);
    println!("  Total Runtime : {:.1} ms", rep.total_elapsed_ms);
    println!("  State Dir     : {}", rep.state_dir.display());
    println!(
        "  Artifacts     : knowledge_ledger.json, unseen_benchmark_report.md, gen_{:04}/generation_report.json,",
        rep.end_generation
    );
    println!("                  manifold_champion.json, bitlogic_champion.json, waveforms_champion.json,");
    println!("                  btc_champion_model.json, neat_champion_genome.json, shinka_archive.json");
    println!("==========================================================================");
    Ok(())
}

fn run_autonomous_evolve_v2_cmd(args: &CliArgs, pool: &ProviderPool) -> Result<(), String> {
    let state_dir = if args.state_dir_explicit {
        PathBuf::from(&args.state_dir)
    } else if args.out_dir_explicit {
        PathBuf::from(&args.out_dir)
    } else {
        PathBuf::from("out/autonomous_v2")
    };
    let generations = if args.generations_explicit {
        args.generations.clamp(1, 100_000)
    } else if matches!(args.mode, CommandMode::Evolve) {
        args.generations.clamp(1, 100_000)
    } else {
        20
    };
    let difficulty_bits = if args.difficulty_bits_explicit {
        args.difficulty_bits.clamp(4, 20)
    } else {
        16
    };
    let blocks_per_audit = if matches!(args.mode, CommandMode::Evolve) {
        args.btc_blocks.max(1)
    } else {
        args.btc_blocks.min(2).max(1)
    };
    let custom_csv = args
        .dataset_csv
        .as_deref()
        .or_else(|| args.data_path.as_deref().filter(|p| p.ends_with(".csv")))
        .map(PathBuf::from);
    let btc_wallet = args
        .btc_wallet
        .clone()
        .unwrap_or_else(|| DEFAULT_BENCHMARK_WALLET.to_string());
    let _validated_wallet = address_to_script_pubkey(&btc_wallet)
        .map_err(|e| format!("invalid --btc-wallet '{btc_wallet}': {e}"))?;
    let live_mainnet_hashes = if args.bench_hashes_explicit {
        args.bench_hashes
            .clamp(MIN_LIVE_HASHES_BUDGET, MAX_LIVE_HASHES_BUDGET)
    } else {
        DEFAULT_LIVE_HASHES_BUDGET
    };

    let cfg = AutonomousV2Config {
        generations,
        state_dir: state_dir.clone(),
        custom_csv,
        budget_ms_per_gen: args.budget_ms,
        checkpoint_interval: args.checkpoint_every,
        difficulty_bits,
        blocks_per_audit,
        btc_bench_hashes: args.bench_hashes,
        blind_transfer_tasks: args.blind_tasks,
        live_research: args.live_research && !args.offline,
        seed: args.seed,
        verbose: args.verbose,
        enable_rustc_self_modify: !args.no_self_modify,
        btc_wallet,
        btc_rpc_url: args.btc_rpc_url.clone(),
        btc_rpc_user: args.btc_rpc_user.clone(),
        btc_rpc_pass: args.btc_rpc_pass.clone(),
        stratum_url: args.stratum_url.clone(),
        stratum_user: args.stratum_user.clone(),
        stratum_pass: args.stratum_pass.clone(),
        live_mainnet_hashes,
        mainnet_stat_hashes: args
            .stat_hashes
            .clamp(MIN_STAT_HASHES_PER_STRATEGY, MAX_STAT_HASHES_PER_STRATEGY),
        mainnet_online: !args.offline,
        enable_curriculum_escalation: !args.no_escalate,
        enable_large_24task_blind_suite: !args.no_large_blind,
        enable_live_mempool_assembly: !args.offline,
    };

    println!("==========================================================================");
    println!("  SWARM SORT v4.0.0 — Hierarchical Primitives, Sustained Evolution & Live BTC");
    println!("  (Macros+Loss+VCS | 6-Domain CL | 24-Task Blind+ODE+Ctrl | 16-Lane BIP-320)");
    println!("==========================================================================");
    println!(
        "  Config      : gens={} | state_dir={} | budget={:.1}ms/gen | rustc_mod={} | escalate={} | blind24={} | online={} | seed={}",
        cfg.generations,
        cfg.state_dir.display(),
        cfg.budget_ms_per_gen,
        cfg.enable_rustc_self_modify,
        cfg.enable_curriculum_escalation,
        cfg.enable_large_24task_blind_suite,
        cfg.mainnet_online,
        cfg.seed
    );
    if let Some(ref csv) = cfg.custom_csv {
        println!("  Custom CSV  : {}", csv.display());
    }
    println!("--------------------------------------------------------------------------");

    let rep = run_autonomous_v2(&cfg, pool)?;

    // 1. Mainnet 4-Block Verification
    println!(
        "\n  [1. Bitcoin Mainnet 4-Block Historical Verification (#0, #170, #210k, #840k)] {}",
        if rep.mainnet_verification.all_verified { "PASS (4/4)" } else { "FAIL" }
    );
    for b in &rep.mainnet_verification.blocks {
        println!(
            "    - #{:<7} ({}) | lz={:>2}b | diff={:>14.2} | {} | {}",
            b.height,
            b.date_utc,
            b.leading_zero_bits,
            b.difficulty,
            if b.verified { "VERIFIED" } else { "FAIL" },
            b.computed_hash
        );
    }

    // 2. Chaos Failure Recovery Status & Persistence
    println!(
        "\n  [2. Startup SHA-256 Integrity & Chaos Recovery] {} | {}",
        if rep.recovery_report.recovered { "RECOVERED" } else { "CLEAN" },
        rep.recovery_report.summary
    );
    println!(
        "    Persistence : {} -> Generations {}..={} | Curriculum: {} tasks ({})",
        if rep.resumed_from_generation > 0 {
            format!("RESUMED from Gen {}", rep.resumed_from_generation)
        } else {
            "FRESH INIT (Gen 0)".to_string()
        },
        rep.start_generation,
        rep.end_generation,
        rep.curriculum_task_ids.len(),
        rep.curriculum_task_ids.join(", ")
    );
    println!(
        "    Telemetry   : exp={} | promos={} | rej={} | est_FLOPs={:.3e} | peak_params={} | step_scale={:.3}",
        rep.ledger.total_experiments,
        rep.ledger.total_promotions,
        rep.ledger.total_rejections,
        rep.resource_optimizer.total_flops_estimated as f64,
        rep.resource_optimizer.peak_params_observed,
        rep.resource_optimizer.current_train_steps_scale
    );

    // 3. Cross-Generation Progression Table
    println!("\n  [3. Cross-Generation Progression (Strict Zero-Leakage Read-Only Unseen Holdouts)]");
    println!(
        "    {:>5} | {:>8} | {:>9} | {:>8} | {:>8} | {:>7} | {:>7} | {:>6} | {:>6} | {:>6}",
        "Gen", "InnerVal", "UnseenAcc", "UnLoss", "BTC_R4", "NEAT", "Shinka", "AvForg", "Algos", "Ops"
    );
    println!("    ----------------------------------------------------------------------------------");
    let ckpts = &rep.ledger.checkpoint_history;
    let stride = if ckpts.len() > 16 { (ckpts.len() / 12).max(1) } else { 1 };
    for (idx, c) in ckpts.iter().enumerate() {
        if idx == 0 || idx + 1 == ckpts.len() || idx % stride == 0 {
            println!(
                "    {:>5} | {:>7.1}% | {:>8.1}% | {:>8.4} | {:>7.1}% | {:>6.1}% | {:>6.2}x | {:>5.1}% | {:>6} | {:>6}",
                c.generation,
                c.mean_inner_val_acc * 100.0,
                c.mean_unseen_acc * 100.0,
                c.mean_unseen_loss,
                c.btc_r4_unseen_acc * 100.0,
                c.btc_neat_unseen_acc * 100.0,
                c.shinka_unseen_enrich,
                c.avalanche_forgetting * 100.0,
                c.algos_discovered,
                c.ops_created
            );
        }
    }

    // 4. Open-Ended Symbolic ExprProgram Engine Evolution
    let best_rule = rep.expr_archive.best_update_rule();
    let best_act = rep.expr_archive.best_activation();
    let best_pol = rep.expr_archive.best_selection_policy();
    println!(
        "\n  [4. Open-Ended ExprProgram Engine Evolution] (rules=+{}, acts=+{}, policies=+{})",
        rep.expr_archive.total_rules_invented,
        rep.expr_archive.total_acts_invented,
        rep.expr_archive.total_policies_invented
    );
    println!(
        "    Best Optimizer  : {} (tries={}, wins={}) -> {}",
        best_rule.name,
        best_rule.trials,
        best_rule.wins_vs_adam,
        best_rule.formula()
    );
    println!(
        "    Best Activation : {} (tries={}, wins={}) -> {}",
        best_act.name,
        best_act.trials,
        best_act.wins,
        best_act.formula()
    );
    println!(
        "    Best Sel Policy : {} (tries={}, wins={}) -> {}",
        best_pol.name,
        best_pol.trials,
        best_pol.wins,
        best_pol.formula()
    );

    // 5. Sandboxed rustc Self-Modification & Verification
    println!(
        "\n  [5. Sandboxed rustc Self-Modification] (promoted={}, rolled_back={}, sec_rejections={})",
        rep.module_registry.total_promoted,
        rep.module_registry.total_rolled_back,
        rep.module_registry.total_security_rejections
    );
    if rep.newly_synthesized_modules.is_empty() {
        println!("    Skipped (--no-self-modify enabled).");
    } else {
        for m in &rep.newly_synthesized_modules {
            println!(
                "    - #{:<3} {:<16} {:<24} | sec={} | rustc={} | diff={:.1e} | {:.2}ns vs VM {:.2}ns ({:.2}x) | {}",
                m.id,
                m.kind,
                m.name,
                if m.security_passed { "PASS" } else { "FAIL" },
                if m.compiled_ok { "OK" } else { "ERR" },
                m.max_abs_diff,
                m.compiled_ns_per_eval,
                m.vm_ns_per_eval,
                m.compiled_speedup_x,
                if m.promoted { "PROMOTED" } else { "ROLLED_BACK" }
            );
        }
    }

    // 6. Symbolic Learning Algorithms & Created Evolutionary Operators
    println!(
        "\n  [6. Symbolic Learning Algorithms & Evolutionary Operators] (algos=+{} active={}, ops=+{} active={})",
        rep.algo_library.total_discovered,
        rep.algo_library.algorithms.len(),
        rep.op_library.total_created,
        rep.op_library.operators.len()
    );
    let top_algo = rep.algo_library.best_algorithm();
    println!(
        "    Top Algo : #{} {} (tries={}, wins={}) -> {}",
        top_algo.id,
        top_algo.name,
        top_algo.trials,
        top_algo.wins_vs_adam,
        top_algo.formula_spec()
    );
    for o in rep.op_library.select_proven_elites(2) {
        println!(
            "    Top Op   : #{} {} (tries={}, wins={}, {:.1}ms) -> {}",
            o.id,
            o.name,
            o.trials,
            o.verified_wins,
            o.avg_cost_ms,
            o.pipeline_spec()
        );
    }

    // 7. 4-Domain Unfamiliar Cross-Domain Continual Learning
    let gc = &rep.general_continual;
    println!("\n  [7. 4-Domain Unfamiliar Cross-Domain Continual Learning (Graph->Chaos->Temporal->Radial)]");
    println!(
        "    Naive Continual   : avg_acc={:.2}% | forgetting={:.2}% | BWT={:+.2}%",
        gc.naive_avg_acc * 100.0,
        gc.naive_forgetting * 100.0,
        gc.naive_bwt * 100.0
    );
    println!(
        "    EWC + Replay      : avg_acc={:.2}% | forgetting={:.2}% | BWT={:+.2}% (forgetting_reduction={:+.2}%, acc_gain={:+.2}%)",
        gc.ewc_replay_avg_acc * 100.0,
        gc.ewc_replay_forgetting * 100.0,
        gc.ewc_replay_bwt * 100.0,
        gc.forgetting_reduction * 100.0,
        gc.avg_acc_gain * 100.0
    );

    // 8. Strict Compute-Matched 8-Task Blind Unseen Generalization Suite
    let cmb = &rep.compute_matched_blind;
    println!(
        "\n  [8. Strict Compute-Matched 8-Task Blind Unseen Suite (Exact Step Parity: {}=={} steps)]",
        cmb.compute_matched_total_steps, cmb.evolved_total_steps
    );
    println!(
        "    Mean Unseen Acc   : SingleShot {:.2}% ({} steps) | ComputeMatched Best-of-5 {:.2}% | Evolved v3.0 {:.2}%",
        cmb.single_shot_mean_acc * 100.0,
        cmb.single_shot_total_steps,
        cmb.compute_matched_mean_acc * 100.0,
        cmb.evolved_mean_acc * 100.0
    );
    println!(
        "    vs SingleShot     : delta={:+.2}% | t={:+.3} | p={:.5} | W/T/L={}/{}/{}",
        cmb.stats_vs_single_shot.mean_delta * 100.0,
        cmb.stats_vs_single_shot.t_stat,
        cmb.stats_vs_single_shot.p_value_two_tailed,
        cmb.stats_vs_single_shot.wins,
        cmb.stats_vs_single_shot.ties,
        cmb.stats_vs_single_shot.losses
    );
    println!(
        "    vs ComputeMatched : delta={:+.2}% | t={:+.3} | p={:.5} | W/T/L={}/{}/{}",
        cmb.stats_vs_compute_matched.mean_delta * 100.0,
        cmb.stats_vs_compute_matched.t_stat,
        cmb.stats_vs_compute_matched.p_value_two_tailed,
        cmb.stats_vs_compute_matched.wins,
        cmb.stats_vs_compute_matched.ties,
        cmb.stats_vs_compute_matched.losses
    );

    // 9. Live Bitcoin Mainnet Mining & 6-Strategy Statistical Hypothesis Test
    let lm = &rep.live_mainnet_report;
    let btc = &rep.btc_shootout;
    println!("\n  [9. Live Bitcoin Mainnet Full 64-Round Mining & 6-Strategy Statistical Test]");
    println!(
        "    Candidate Block : #{} via {} (live={}, mempool_txs={}, nBits=0x{:08x}, diff={:.2})",
        lm.template.height,
        lm.template.source,
        lm.template.fetched_live,
        lm.template.mempool_txids_included,
        lm.template.bits,
        lm.template.mainnet_difficulty
    );
    println!(
        "    Wallet Payout   : {} ({}/{}) -> scriptPubKey={}",
        lm.template.wallet.address,
        lm.template.wallet.kind,
        lm.template.wallet.network,
        lm.template.wallet.script_pubkey_hex()
    );
    println!(
        "    Live Session    : {} hashes -> {} ({:.2} ns/H, {:.2} nJ/H, {:.2} kH/J) | Best lz={}b | Mainnet Blocks={}",
        lm.live_hashes_executed,
        lm.live_formatted_hashrate,
        lm.live_ns_per_hash,
        lm.live_energy.nanojoules_per_hash,
        lm.live_energy.kh_per_joule,
        lm.best_live_hash.leading_zero_bits,
        lm.valid_mainnet_blocks_discovered
    );
    println!(
        "    Best Live Hash  : {}",
        lm.best_live_hash.hash_hex
    );
    println!(
        "    Hypothesis Test : 6 strategies vs Sequential Brute-Force -> any_beats_bruteforce={}",
        lm.any_strategy_beats_bruteforce
    );
    println!(
        "    8-Engine Bench  : {} ({:.2} MH/s, {:.2}x vs naive, bit-exact={}, {} regtest blocks @ {}b)",
        btc.winner.config.name,
        btc.winner.hashrate_hps / 1_000_000.0,
        btc.winner.speedup_vs_naive,
        btc.all_engines_bit_exact,
        btc.mined_blocks.len(),
        btc.config.difficulty_bits
    );

    // 9b. v4.0.0 Highlights (Macros, Loss, VCS Rollback, 6-Domain CL, 24-Task Blind, SegWit & Loopback)
    println!("\n  [9b. v4.0.0 Primitives, VCS Auto-Rollback, 6-Domain CL, 24-Task Blind & SegWit]");
    println!(
        "    Macros & Loss   : discovered={} | composed={} | max_depth={} | loss_exprs={} | MAP-Elites={}/{} | esc={} (max_era={}) | peak_RSS={} KiB",
        rep.macro_library.total_discovered,
        rep.macro_library.total_composed,
        rep.macro_library.max_depth(),
        rep.ledger.total_loss_exprs_discovered,
        rep.map_elites_occupied,
        rep.map_elites_total_cells,
        rep.curriculum_escalations,
        rep.curriculum_max_era,
        rep.ledger.peak_rss_kib
    );
    if let Some((k_diff, k_nat, k_vm)) = rep.compiled_kernel_parity {
        println!(
            "    CompiledKernel  : 256-row live native batch parity max_abs_diff={:.2e} (native={:.3}ms, vm={:.3}ms)",
            k_diff, k_nat, k_vm
        );
    }
    if !rep.vcs_commits.is_empty() {
        println!(
            "    EnginePatchVcs  : promos={} | rollbacks={} | sha256_chain={}",
            rep.ledger.total_vcs_promotions,
            rep.ledger.total_vcs_rollbacks,
            if rep.vcs_chain_verified { "VERIFIED" } else { "UNVERIFIED" }
        );
    }
    let s6 = &rep.six_domain_continual;
    println!(
        "    6-Domain CL     : Naive avg={:.2}% forg={:.2}% -> EWC+Replay avg={:.2}% forg={:.2}% (forg_red={:+.2}%, acc_gain={:+.2}%)",
        s6.naive_avg_acc * 100.0,
        s6.naive_forgetting * 100.0,
        s6.ewc_replay_avg_acc * 100.0,
        s6.ewc_replay_forgetting * 100.0,
        s6.forgetting_reduction * 100.0,
        s6.avg_acc_gain * 100.0
    );
    if let Some(ref l24) = rep.large_24task_blind {
        println!(
            "    24-Task Blind   : Single={:.2}% | Matched={:.2}% | Evolved={:.2}% ({}=={} steps) | d={:+.3} | wilcox_p={:.4} | Ctrl={:.2} (rand {:.2}) | RegR2={:.4}",
            l24.single_shot_mean_acc * 100.0,
            l24.compute_matched_mean_acc * 100.0,
            l24.evolved_mean_acc * 100.0,
            l24.compute_matched_total_steps,
            l24.evolved_total_steps,
            l24.stats_vs_compute_matched.cohens_d,
            l24.stats_vs_compute_matched.wilcoxon_p_two_tailed,
            l24.control_suite.evolved_mean_reward,
            l24.control_suite.random_policy_mean_reward,
            l24.regression_benchmark.evolved_mean_r2
        );
    }
    if let Some(ref blk) = rep.full_segwit_block {
        println!(
            "    BIP-141 Block   : #{} | txs={} (segwit={}) | fees={} sats | weight={} WU | size={} B",
            blk.height,
            blk.tx_count,
            blk.segwit_tx_count,
            blk.total_fees_sats,
            blk.total_weight_wu,
            blk.total_size_bytes
        );
    }
    if let Some(ref lb) = rep.protocol_loopback {
        println!(
            "    Loopback Check  : passed={} (is_live_mainnet_pool={}) | shares={} | stale_swap={} | rpc_submit={}",
            lb.all_protocol_checks_passed,
            lb.is_live_mainnet_pool,
            lb.stratum_server_verified_shares,
            lb.stratum_stale_swap_verified,
            lb.rpc_submitblock_status
        );
    }

    // 10. Explicit Scientific, Cryptographic & Hardware Limitations
    println!("\n  [10. Explicit Scientific, Cryptographic & Hardware Limitations]");
    println!("    - {}", lm.scientific_verdict);
    println!("    - {}", btc.cryptographic_limitations);
    println!("    - Scope: Acyclic <=24-op ExprPrograms compiled in env_clear() rustc sandbox; CPU-only models (<=2,500 params) ~7-8 orders below SHA-256 ASICs.");

    println!("\n  ------------------------------------------------------------------------");
    println!("  Total Runtime : {:.2} s ({:.1} ms)", rep.total_elapsed_ms / 1000.0, rep.total_elapsed_ms);
    println!("  State Dir     : {}", rep.state_dir.display());
    println!("  Artifacts     : v2_ledger.json, active_manifest.json, checkpoints/gen_{:06}/,", rep.end_generation);
    println!("                  expr_engine_archive.json, macro_primitives_library.json, engine_vcs/,");
    println!("                  synthesized_modules_registry.json, verified_modules/, curriculum_escalation_report.json,");
    println!("                  six_domain_continual_report.json, large_24task_blind_report.json, compute_matched_blind_report.json,");
    println!("                  btc_live_mainnet_report.json, btc_full_segwit_block.json, btc_protocol_loopback_report.json,");
    println!("                  btc_mining_shootout.json, production_benchmark_report.md");
    println!("==========================================================================");
    Ok(())
}

fn run_endurance_100k_cmd(args: &CliArgs) -> Result<(), String> {
    let gens = args.generations.clamp(100, 100_000);
    let checkpoint_every = if args.checkpoint_every > 0 {
        args.checkpoint_every
    } else {
        (gens / 20).clamp(50, 5_000)
    };
    let regime_shift_every = (gens / 40).clamp(25, 2_500);
    let cfg = Endurance100kConfig {
        generations: gens,
        checkpoint_every,
        regime_shift_every,
        seed: args.seed,
        verbose: args.verbose,
    };

    println!("==========================================================================");
    println!("  SWARM SORT v4.0.0 — 100,000-Generation Sustained-Evolution Endurance Bench");
    println!("  (Open-Ended Regime Shifts | MAP-Elites | Macro Primitives | OS RSS Audit)");
    println!("==========================================================================");
    println!(
        "  Config : gens={} | ckpt_every={} | regime_shift_every={} | seed={} | out={}",
        cfg.generations, cfg.checkpoint_every, cfg.regime_shift_every, cfg.seed, args.out_dir
    );
    println!("--------------------------------------------------------------------------");

    let rep = run_endurance_100k_generations(&cfg);

    println!(
        "  Completed   : {} gens across {} regimes in {:.2} s ({:.0} gens/sec)",
        rep.generations_completed,
        rep.regimes_traversed,
        rep.elapsed_ms / 1000.0,
        rep.gens_per_sec
    );
    println!(
        "  Stability   : NaN/Inf errors={} | RSS init={} KiB -> final={} KiB (peak={} KiB, delta={:+} KiB)",
        rep.nan_or_inf_errors,
        rep.initial_rss_kib,
        rep.final_rss_kib,
        rep.peak_rss_kib,
        rep.rss_growth_kib
    );
    println!(
        "  Discovery   : rules=+{} | acts=+{} | policies=+{} | macros=+{} (composed={}, max_depth={}) | algos=+{} | ops=+{}",
        rep.total_expr_rules_invented,
        rep.total_expr_acts_invented,
        rep.total_expr_policies_invented,
        rep.total_macros_discovered,
        rep.total_macros_composed,
        rep.max_macro_depth,
        rep.total_algos_discovered,
        rep.total_ops_created
    );
    println!(
        "  MAP-Elites  : occupied={}/{} | insertions={} | diversity_entropy={:.4} | stagnation_interventions={}",
        rep.map_elites_occupied,
        rep.map_elites_total_cells,
        rep.map_elites_insertions,
        rep.final_diversity_entropy,
        rep.stagnation_interventions
    );
    println!(
        "  Fitness     : mean regime fitness {:.4} -> {:.4}",
        rep.initial_mean_regime_fitness, rep.final_mean_regime_fitness
    );
    println!("  Best Rule   : {}", rep.best_rule_formula);
    println!("  Best Act    : {}", rep.best_act_formula);
    println!("  Best Policy : {}", rep.best_policy_formula);
    println!("  Honesty     : {}", rep.honesty_note);

    let json_path = format!("{}/endurance_100k_report.json", args.out_dir);
    let md_path = format!("{}/endurance_100k_report.md", args.out_dir);
    write_artifact_file(&json_path, &rep.to_json(), "100k endurance JSON report");
    write_artifact_file(&md_path, &rep.to_markdown(), "100k endurance Markdown report");
    println!("==========================================================================");
    Ok(())
}

fn build_btc_pool_markdown(
    session: &LiveStratumSessionReport,
    segwit_block: Option<&AssembledFullBlock>,
    loopback: &ProtocolLoopbackReport,
) -> String {
    let mut md = String::with_capacity(8192);
    md.push_str("# Swarm Sort v4.0.0 — Live Stratum v1 Mainnet Pool, BIP-141 SegWit Assembly & Loopback Report\n\n");

    md.push_str("## 1. Live Stratum v1 Mainnet Pool Session\n\n");
    md.push_str(&format!("- **Pool Endpoint**: `{}` (`is_live_mainnet_pool={}`)\n", session.pool_endpoint, session.is_live_mainnet_pool));
    md.push_str(&format!("- **Connection / Auth**: connected=`{}`, authorized=`{}`\n", session.connected, session.authorized));
    md.push_str(&format!(
        "- **BIP-320 Version Rolling**: active=`{}`, mask=`0x{:08x}`\n",
        session.version_rolling_active, session.version_rolling_mask
    ));
    md.push_str(&format!(
        "- **Pool Work & Stale-Work Handling**: negotiated_diff=`{:.6}`, jobs_received=`{}`, clean_jobs=`{}`, stale_work_swaps=`{}`\n",
        session.negotiated_difficulty,
        session.jobs_received,
        session.clean_jobs_received,
        session.stale_work_swaps
    ));
    md.push_str(&format!(
        "- **Mining Engine & Throughput**: `{}` | `{}` hashes in `{:.2} s` -> **{}**\n",
        session.engine_used,
        session.total_hashes,
        session.duration_secs,
        format_hashrate_units(session.sustained_hashrate_hps)
    ));
    md.push_str(&format!(
        "- **Shares & Best Hash**: submitted=`{}`, accepted=`{}`, rejected=`{}`, best_diff=`{:.6}`, best_lz=`{}` bits, best_hash=`{}`\n",
        session.shares_submitted,
        session.shares_accepted,
        session.shares_rejected,
        session.best_share_difficulty,
        session.best_leading_zeros,
        session.best_hash_hex
    ));
    md.push_str(&format!(
        "- **Mainnet Blocks & Actual BTC Earnings**: valid_mainnet_blocks=`{}`, actual_btc_earnings=`{:.8} BTC`\n",
        session.valid_mainnet_blocks, session.actual_btc_earnings_btc
    ));
    md.push_str(&format!("- **Honest Verdict**: {}\n\n", session.honest_verdict));

    md.push_str("## 2. Honest Hardware Power Audit & Local OpenSSL AVX2 Baseline\n\n");
    let pa = &session.power_audit;
    md.push_str(&format!(
        "- **Physical Hardware Sensors**: rapl=`{}`, hwmon=`{}`, power_supply=`{}`, any_available=`{}` ({})\n",
        pa.rapl_available,
        pa.hwmon_power_available,
        pa.power_supply_available,
        pa.hardware_power_sensor_available,
        pa.sensor_details
    ));
    md.push_str(&format!(
        "- **Measured Hardware Energy**: watts=`{}`, joules=`{}`\n",
        pa.measured_watts
            .map(|w| format!("{w:.3} W"))
            .unwrap_or_else(|| "UNAVAILABLE (no physical sensor exposed)".to_string()),
        pa.measured_joules
            .map(|j| format!("{j:.4} J"))
            .unwrap_or_else(|| "UNAVAILABLE".to_string()),
    ));
    md.push_str(&format!(
        "- **OS CPU & Memory Accounting**: wall=`{:.2}s`, user_cpu=`{:.2}s`, sys_cpu=`{:.2}s`, cpu_util=`{:.1}%`, H/cpu_s=`{}`, peak_RSS=`{} KiB`\n",
        pa.wall_seconds,
        pa.user_cpu_seconds,
        pa.sys_cpu_seconds,
        pa.cpu_utilization_pct,
        format_hashrate_units(pa.hashes_per_cpu_second),
        pa.peak_rss_kib
    ));
    md.push_str(&format!(
        "- **Unverified Nominal TDP Model**: `{:.1} W` -> `{:.2} nJ/H` (*{}*)\n",
        pa.unverified_tdp_model_watts, pa.unverified_tdp_model_nj_per_hash, pa.unverified_tdp_model_note
    ));
    if let Some(ref ssl) = session.openssl_baseline {
        md.push_str(&format!(
            "- **Local OpenSSL Baseline (`{}`)**: 64B equiv=`{:.2} MH/s`, asymptotic=`{:.2} MH/s` ({})\n",
            ssl.openssl_version,
            ssl.equiv_midstate_sha256d_mhps_from_64b,
            ssl.equiv_midstate_sha256d_mhps_asymptotic,
            ssl.methodology_note
        ));
    }
    md.push('\n');

    md.push_str("## 3. Real BIP-141 Live Mainnet Mempool Raw-Tx Full SegWit Block Assembly\n\n");
    if let Some(blk) = segwit_block {
        md.push_str(&format!(
            "- **Height**: `#{}` | **Transactions**: `{}` (`{}` SegWit) | **Weight**: `{} WU` / `4,000,000 WU` | **Size**: `{} bytes`\n",
            blk.height, blk.tx_count, blk.segwit_tx_count, blk.total_weight_wu, blk.total_size_bytes
        ));
        md.push_str(&format!(
            "- **Payout**: subsidy=`{} sats` + fees=`{} sats` = **`{} sats`**\n",
            blk.subsidy_sats, blk.total_fees_sats, blk.total_payout_sats
        ));
        md.push_str(&format!("- **Coinbase TXID**: `{}`\n", blk.coinbase_txid_hex));
        md.push_str(&format!("- **Merkle Root**: `{}`\n", blk.merkle_root_display_hex));
        md.push_str(&format!("- **BIP-141 Witness Root**: `{}`\n\n", blk.witness_merkle_root_hex));
    } else {
        md.push_str("_Live mempool raw-transaction assembly skipped or unavailable (offline/network unavailable)._\n\n");
    }

    md.push_str("## 4. End-to-End Local Loopback Protocol Verification (Explicitly Segregated from Mainnet)\n\n");
    md.push_str(&format!("- **Live Mainnet Pool?**: `{}`\n", loopback.is_live_mainnet_pool));
    md.push_str(&format!(
        "- **All Checks Passed**: `{}` | **Server-Verified Shares**: `{}` | **Mid-Session `clean_jobs` Stale Swap**: `{}`\n",
        loopback.all_protocol_checks_passed,
        loopback.stratum_server_verified_shares,
        loopback.stratum_stale_swap_verified
    ));
    md.push_str(&format!(
        "- **Bitcoin Core JSON-RPC**: auth=`{}`, fresh_tip_ok=`{}`, advanced_tip_stale_detected=`{}`, gbt_height=`#{}`, submitblock=`{}`\n",
        loopback.rpc_auth_verified,
        loopback.rpc_fresh_tip_not_stale,
        loopback.rpc_advanced_tip_detected_stale,
        loopback.rpc_gbt_height,
        loopback.rpc_submitblock_status
    ));
    md.push_str(&format!("- **Disclaimer**: {}\n", loopback.disclaimer));
    md
}

fn run_btc_pool_cmd(args: &CliArgs) -> Result<(), String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 16);
    let host_port = args
        .stratum_url
        .clone()
        .unwrap_or_else(|| "public-pool.io:21496".to_string());
    validate_cli_stratum_endpoint(&host_port)?;
    let wallet = args
        .btc_wallet
        .clone()
        .unwrap_or_else(|| DEFAULT_BENCHMARK_WALLET.to_string());
    // Fail fast on invalid payout wallet address BEFORE launching the live Stratum session.
    let _validated_wallet = address_to_script_pubkey(&wallet)
        .map_err(|e| format!("invalid --btc-wallet '{wallet}': {e}"))?;
    let worker = args
        .stratum_user
        .clone()
        .unwrap_or_else(|| format!("{wallet}.swarm4"));
    let password = args.stratum_pass.clone().unwrap_or_else(|| "x".to_string());
    let duration_secs = args.stratum_secs.clamp(1, 3600) as f64;
    let connect_timeout = args.timeout_secs.clamp(5, 30);

    println!("==========================================================================");
    println!("  SWARM SORT v4.0.0 — Operational Live Stratum v1 Pool & BIP-141 SegWit");
    println!("  (16-Lane Safe-Rust BIP-320 | Honest Power Audit | OpenSSL Baseline)");
    println!("==========================================================================");
    println!(
        "  Config : pool={} | worker={} | duration={}s | suggest_diff={:?} | threads={} | online={}",
        host_port,
        worker,
        args.stratum_secs,
        args.suggest_diff,
        threads,
        !args.offline
    );
    println!("--------------------------------------------------------------------------");

    // 1. Live Stratum v1 Pool Session
    let session = if args.offline {
        LiveStratumSessionReport {
            pool_endpoint: host_port.clone(),
            connected: false,
            authorized: false,
            version_rolling_active: false,
            version_rolling_mask: 0,
            negotiated_difficulty: 0.0,
            jobs_received: 0,
            stale_work_swaps: 0,
            clean_jobs_received: 0,
            duration_secs: 0.0,
            total_hashes: 0,
            sustained_hashrate_hps: 0.0,
            engine_used: "16lane_bip320_safe_rust".to_string(),
            best_share_difficulty: 0.0,
            best_leading_zeros: 0,
            best_hash_hex: String::new(),
            shares_submitted: 0,
            shares_accepted: 0,
            shares_rejected: 0,
            rejection_reasons: vec!["offline mode enabled (--offline)".to_string()],
            valid_mainnet_blocks: 0,
            actual_btc_earnings_btc: 0.0,
            power_audit: probe_hardware_power_sensors(),
            openssl_baseline: measure_local_openssl_sha256_baseline(),
            is_live_mainnet_pool: false,
            honest_verdict: "Offline mode (--offline): skipped live TCP Stratum pool session; local loopback protocol verification still executed below.".to_string(),
        }
    } else {
        let pool_cfg = LiveStratumPoolConfig {
            host_port: host_port.clone(),
            worker: worker.clone(),
            password,
            duration_secs,
            max_hashes: None,
            num_threads: threads,
            suggest_difficulty: args.suggest_diff,
            connect_timeout_secs: connect_timeout,
            measure_openssl_baseline: true,
            seed: args.seed,
        };
        match run_live_stratum_mining_session(&pool_cfg) {
            Ok(rep) => rep,
            Err(e) => LiveStratumSessionReport {
                pool_endpoint: host_port.clone(),
                connected: false,
                authorized: false,
                version_rolling_active: false,
                version_rolling_mask: 0,
                negotiated_difficulty: 0.0,
                jobs_received: 0,
                stale_work_swaps: 0,
                clean_jobs_received: 0,
                duration_secs: 0.0,
                total_hashes: 0,
                sustained_hashrate_hps: 0.0,
                engine_used: "16lane_bip320_safe_rust".to_string(),
                best_share_difficulty: 0.0,
                best_leading_zeros: 0,
                best_hash_hex: String::new(),
                shares_submitted: 0,
                shares_accepted: 0,
                shares_rejected: 0,
                rejection_reasons: vec![e.clone()],
                valid_mainnet_blocks: 0,
                actual_btc_earnings_btc: 0.0,
                power_audit: probe_hardware_power_sensors(),
                openssl_baseline: measure_local_openssl_sha256_baseline(),
                is_live_mainnet_pool: !is_local_or_private_endpoint(&host_port),
                honest_verdict: format!("Live Stratum TCP pool session failed to complete: {e}"),
            },
        }
    };

    println!("  [1. Live Stratum v1 Mainnet Pool Session]");
    println!(
        "    Pool         : {} | connected={} | authorized={} | bip320={} (mask=0x{:08x})",
        session.pool_endpoint,
        session.connected,
        session.authorized,
        session.version_rolling_active,
        session.version_rolling_mask
    );
    println!(
        "    Work         : diff={:.6} | jobs={} | clean_jobs={} | stale_swaps={}",
        session.negotiated_difficulty,
        session.jobs_received,
        session.clean_jobs_received,
        session.stale_work_swaps
    );
    println!(
        "    Throughput   : {} hashes in {:.2}s -> {} ({})",
        session.total_hashes,
        session.duration_secs,
        format_hashrate_units(session.sustained_hashrate_hps),
        session.engine_used
    );
    println!(
        "    Shares       : submitted={} | accepted={} | rejected={} | best_diff={:.6} (lz={}b) | blocks={} | btc={:.8}",
        session.shares_submitted,
        session.shares_accepted,
        session.shares_rejected,
        session.best_share_difficulty,
        session.best_leading_zeros,
        session.valid_mainnet_blocks,
        session.actual_btc_earnings_btc
    );
    println!(
        "    Power Audit  : hw_sensor={} | measured_W={:?} | cpu_util={:.1}% | peak_RSS={} KiB | nominal_TDP={:.1}W ({:.2} nJ/H)",
        session.power_audit.hardware_power_sensor_available,
        session.power_audit.measured_watts,
        session.power_audit.cpu_utilization_pct,
        session.power_audit.peak_rss_kib,
        session.power_audit.unverified_tdp_model_watts,
        session.power_audit.unverified_tdp_model_nj_per_hash
    );
    if let Some(ref ssl) = session.openssl_baseline {
        println!(
            "    OpenSSL Ref  : {} | 64B equiv={:.2} MH/s | asymptotic={:.2} MH/s",
            ssl.openssl_version,
            ssl.equiv_midstate_sha256d_mhps_from_64b,
            ssl.equiv_midstate_sha256d_mhps_asymptotic
        );
    }

    // 2. Real Live Mainnet Raw Mempool Fetch + BIP-141 Full SegWit Block Assembly
    //    Strictly gated on `tpl.fetched_live` so live mempool txs are NEVER mixed onto
    //    the offline Block #840,000 fallback anchor!
    let tpl = fetch_live_mainnet_tip_template(&wallet, !args.offline, connect_timeout)?;
    let segwit_block = if !args.offline && tpl.fetched_live {
        match fetch_live_mainnet_mempool_txs(8) {
            Ok(txs) if !txs.is_empty() => match assemble_full_segwit_mainnet_block(
                tpl.height,
                &tpl.prev_hash_display,
                tpl.bits,
                tpl.curtime,
                &tpl.wallet.script_pubkey,
                &txs,
                b"swarm-sort-v4.0",
            ) {
                Ok(blk) => Some(blk),
                Err(err) => {
                    eprintln!("warning: BIP-141 SegWit block assembly failed: {err}");
                    None
                }
            },
            Ok(_) => None,
            Err(err) => {
                eprintln!("warning: live mainnet mempool tx fetch failed: {err}");
                None
            }
        }
    } else {
        None
    };

    println!("\n  [2. Real BIP-141 Live Mainnet Mempool SegWit Block Assembly]");
    if let Some(ref blk) = segwit_block {
        println!(
            "    Assembled    : #{} | txs={} (segwit={}) | fees={} sats | payout={} sats | weight={} WU | size={} B",
            blk.height,
            blk.tx_count,
            blk.segwit_tx_count,
            blk.total_fees_sats,
            blk.total_payout_sats,
            blk.total_weight_wu,
            blk.total_size_bytes
        );
        println!("    Witness Root : {}", blk.witness_merkle_root_hex);
    } else {
        println!("    Skipped or no raw mempool transactions fetched (offline or upstream unavailable).");
    }

    // 3. End-to-End Local Loopback Protocol Verification (Explicitly Segregated from Mainnet)
    let loopback = verify_stratum_and_rpc_end_to_end_loopback()?;
    println!("\n  [3. Local Loopback Stratum v1 + Bitcoin Core RPC Verification (is_live_mainnet_pool=false)]");
    println!(
        "    Result       : all_passed={} | server_verified_shares={} | stale_swap={} | rpc_auth={} | stale_tip_detect={} | submitblock={}",
        loopback.all_protocol_checks_passed,
        loopback.stratum_server_verified_shares,
        loopback.stratum_stale_swap_verified,
        loopback.rpc_auth_verified,
        loopback.rpc_advanced_tip_detected_stale,
        loopback.rpc_submitblock_status
    );

    println!("\n  [4. Honest Verdict]");
    println!("    - {}", session.honest_verdict);

    let pool_json_path = format!("{}/btc_live_pool_report.json", args.out_dir);
    let pool_md_path = format!("{}/btc_live_pool_report.md", args.out_dir);
    let loopback_json_path = format!("{}/btc_protocol_loopback_report.json", args.out_dir);
    let md = build_btc_pool_markdown(&session, segwit_block.as_ref(), &loopback);
    write_artifact_file(&pool_json_path, &session.to_json(), "live Stratum pool JSON report");
    write_artifact_file(&pool_md_path, &md, "live Stratum pool Markdown report");
    if let Some(ref blk) = segwit_block {
        let blk_json_path = format!("{}/btc_full_segwit_block.json", args.out_dir);
        write_artifact_file(&blk_json_path, &blk.to_json(), "BIP-141 full SegWit block JSON");
    }
    write_artifact_file(
        &loopback_json_path,
        &loopback.to_json(),
        "loopback Stratum+RPC protocol report",
    );
    println!("==========================================================================");
    if !loopback.all_protocol_checks_passed {
        return Err(format!(
            "local loopback Stratum/RPC protocol verification failed (shares={}, stale_swap={}, rpc_auth={}, stale_tip_detect={}, submitblock={})",
            loopback.stratum_server_verified_shares,
            loopback.stratum_stale_swap_verified,
            loopback.rpc_auth_verified,
            loopback.rpc_advanced_tip_detected_stale,
            loopback.rpc_submitblock_status
        ));
    }
    Ok(())
}

fn run_btc_mainnet_cmd(args: &CliArgs) -> Result<(), String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 16);
    let wallet_address = args
        .btc_wallet
        .clone()
        .unwrap_or_else(|| DEFAULT_BENCHMARK_WALLET.to_string());
    let cfg = LiveMainnetMiningConfig {
        wallet_address,
        rpc_url: args.btc_rpc_url.clone(),
        rpc_user: args.btc_rpc_user.clone(),
        rpc_pass: args.btc_rpc_pass.clone(),
        stratum_url: args.stratum_url.clone(),
        stratum_worker: args.stratum_user.clone(),
        stratum_password: args.stratum_pass.clone(),
        live_hashes_budget: args
            .bench_hashes
            .clamp(MIN_LIVE_HASHES_BUDGET, MAX_LIVE_HASHES_BUDGET),
        stat_hashes_per_strategy: args
            .stat_hashes
            .clamp(MIN_STAT_HASHES_PER_STRATEGY, MAX_STAT_HASHES_PER_STRATEGY),
        ai_eval_hashes: DEFAULT_AI_EVAL_HASHES,
        online: !args.offline,
        seed: args.seed,
        threads,
        timeout_secs: args.timeout_secs.clamp(2, 30),
    };

    println!("==========================================================================");
    println!("  SWARM SORT v4.0.0 — Live Bitcoin Mainnet Full 64-Round Mining & Audit");
    println!("  (100% Pure Safe Rust | #![forbid(unsafe_code)] | Zero External Crates)");
    println!("==========================================================================");
    println!(
        "  Config : live_hashes={} | stat_hashes={} | online={} | threads={} | seed={}",
        cfg.live_hashes_budget, cfg.stat_hashes_per_strategy, cfg.online, cfg.threads, cfg.seed
    );
    println!("--------------------------------------------------------------------------");

    let rep = run_live_mainnet_mining_benchmark(&cfg)?;

    println!(
        "  [1. Live Mainnet Template & Wallet Payout]\n    Source       : {} (fetched_live={})",
        rep.template.source, rep.template.fetched_live
    );
    println!(
        "    Height       : #{} | Subsidy: {:.8} BTC ({} sats) | Mempool Txids: {}",
        rep.template.height,
        rep.template.coinbase_value_sats as f64 / 1e8,
        rep.template.coinbase_value_sats,
        rep.template.mempool_txids_included
    );
    println!("    Prev Hash    : {}", rep.template.prev_hash_display);
    println!(
        "    Target       : nBits=0x{:08x} | Mainnet Diff={:.2} | E[hashes/block]={:.4e}",
        rep.template.bits, rep.template.mainnet_difficulty, rep.template.expected_hashes_to_block
    );
    println!(
        "    Wallet       : {} ({}/{}){}",
        rep.template.wallet.address,
        rep.template.wallet.kind,
        rep.template.wallet.network,
        if rep.is_default_benchmark_wallet {
            " [default benchmark address]"
        } else {
            ""
        }
    );
    println!(
        "    scriptPubKey : {}",
        rep.template.wallet.script_pubkey_hex()
    );
    println!(
        "    Hist Verify  : {}/{} canonical Mainnet blocks (#0, #170, #210k, #840k) verified",
        rep.historical_verification.verified_count, rep.historical_verification.total_count
    );

    println!("\n  [2. Live Mainnet Full 64-Round SHA-256d Mining Session]");
    println!(
        "    Executed     : {} hashes in {:.2} ms -> {} ({:.2} ns/hash)",
        rep.live_hashes_executed,
        rep.live_elapsed_ms,
        rep.live_formatted_hashrate,
        rep.live_ns_per_hash
    );
    println!(
        "    Rolled Space : extraNonce2={} slices | BIP-320 nVersion={} variants",
        rep.extra_nonce2_slices_tested, rep.bip320_versions_tested
    );
    println!(
        "    Energy       : {:.3e} J/H ({:.2} nJ/H, {:.4} J/MH, {:.2} kH/J) via {}",
        rep.live_energy.joules_per_hash,
        rep.live_energy.nanojoules_per_hash,
        rep.live_energy.joules_per_mh,
        rep.live_energy.kh_per_joule,
        rep.live_energy.energy_source
    );
    println!(
        "    Best Hash    : {} (lz={}b, nonce={}, extraNonce2={}, ver=0x{:08x}, meets_target={})",
        rep.best_live_hash.hash_hex,
        rep.best_live_hash.leading_zero_bits,
        rep.best_live_hash.nonce,
        rep.best_live_hash.extra_nonce2,
        rep.best_live_hash.version,
        rep.best_live_hash.meets_mainnet_target
    );
    if let Some(ref st) = rep.rpc_submission_status {
        println!("    RPC Submit   : {st}");
    }
    println!("    Share Buckets (Observed vs N * 2^-k):");
    for sb in &rep.share_buckets {
        println!(
            "      lz >= {:>2}b : obs={:>7} | exp={:>9.2} | obs/exp={:.4} | z={:+.3}",
            sb.leading_zero_bits,
            sb.observed_count,
            sb.expected_count,
            sb.ratio_obs_to_exp,
            sb.z_score
        );
    }

    println!("\n  [3. 6-Strategy Statistical Hypothesis Test vs. Conventional Sequential Brute-Force]");
    println!(
        "    {:<32} | {:>8} | {:>6} | {:>7} | {:>6} | {:>9} | {:>6} | {:>12} | {:>6}",
        "Strategy", "Hashes", ">=8b", "z-stat", "p-val", "Chi2(df)", "Beats?", "Hashrate", "AI%"
    );
    println!("    -----------------------------------------------------------------------------------------------------------");
    for st in &rep.strategy_tests {
        println!(
            "    {:<32} | {:>8} | {:>6} | {:>+7.3} | {:>6.4} | {:>5.2}({}) | {:>6} | {:>12} | {:>5.1}%",
            st.name,
            st.hashes_tested,
            st.shares_8bit,
            st.z_statistic,
            st.p_value_two_tailed,
            st.chi_squared_stat,
            st.chi_squared_df,
            if st.statistically_significant_improvement { "YES" } else { "NO" },
            st.formatted_hashrate,
            st.ai_overhead_pct
        );
    }

    println!("\n  [4. Actual Hashrate, Energy & CPU / GPU / ASIC Reference Comparison]");
    println!(
        "    {:<40} | {:<13} | {:>12} | {:>9} | {:>8} | {:>6} | {:>11}",
        "Engine / Hardware", "Origin", "Hashrate", "nJ/H", "kH/J", "AI%", "ETA (yrs)"
    );
    println!("    ---------------------------------------------------------------------------------------------------------------");
    for row in &rep.hardware_comparison {
        println!(
            "    {:<40} | {:<13} | {:>12} | {:>9.3} | {:>8.2} | {:>5.1}% | {:>11.3e}",
            row.label,
            if row.is_measured_local { "Measured (VM)" } else { "Published Ref" },
            row.formatted_hashrate,
            row.nanojoules_per_hash,
            row.kh_per_joule,
            row.ai_overhead_pct,
            row.expected_mainnet_block_eta_years
        );
    }

    println!("\n  [5. Honest Scientific Verdict & Cryptographic Limitations]");
    println!("    - {}", rep.scientific_verdict);
    println!("    - Total Runtime : {:.1} ms", rep.total_elapsed_ms);

    let json_path = args
        .export_path
        .clone()
        .unwrap_or_else(|| format!("{}/btc_live_mainnet_report.json", args.out_dir));
    let md_path = format!("{}/btc_live_mainnet_report.md", args.out_dir);
    write_artifact_file(&json_path, &rep.to_json(), "live Bitcoin Mainnet JSON report");
    write_artifact_file(&md_path, &rep.to_markdown(), "live Bitcoin Mainnet Markdown report");
    println!("==========================================================================");
    Ok(())
}

fn run_btc_bench_cmd(args: &CliArgs) -> Result<(), String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 8);
    let cfg = BtcArchEvolveConfig {
        difficulty_bits: args.difficulty_bits.clamp(8, 20),
        num_blocks: args.btc_blocks.clamp(1, 64),
        bench_hashes: args.bench_hashes.clamp(1_024, 100_000_000),
        iters: 6,
        seed: args.seed,
        threads,
    };

    println!("==========================================================================");
    println!("  SWARM SORT v4.0.0 — Mainnet-Compatible Full 64-Round Bitcoin SHA-256d Shootout");
    println!("  (8 Engines incl. 16-Lane BIP-320 | 100% Pure Safe Rust | Zero Dependencies)");
    println!("==========================================================================");
    println!(
        "  Config : diff={}b | blocks={} | hashes/arch={} | iters={} | threads={} | seed={}",
        cfg.difficulty_bits, cfg.num_blocks, cfg.bench_hashes, cfg.iters, cfg.threads, cfg.seed
    );
    println!("--------------------------------------------------------------------------");

    let rep = evolve_btc_mining_architectures(&cfg);

    println!(
        "  [Mainnet Historical Verification] {} ({}/{})",
        if rep.mainnet_verification.all_verified { "PASS" } else { "FAIL" },
        rep.mainnet_verification.verified_count,
        rep.mainnet_verification.total_count
    );
    for b in &rep.mainnet_verification.blocks {
        println!(
            "    - #{:<7} ({}) | lz={:>2}b | diff={:>14.2} | {} | {}",
            b.height,
            b.date_utc,
            b.leading_zero_bits,
            b.difficulty,
            if b.verified { "VERIFIED" } else { "FAIL" },
            b.computed_hash
        );
    }

    println!(
        "\n  [Architecture Shootout] Tier-0 Bit-Exactness: {} ({} nonces + 4 mainnet blocks)",
        if rep.all_engines_bit_exact { "PASS" } else { "FAIL" },
        rep.tier0_equivalence_nonces
    );
    println!(
        "    {:<42} | {:>10} | {:>7} | {:>8} | {:>8} | {:>8}",
        "Architecture", "Hashrate", "Speedup", "ns/hash", "J/MH", "Neural%"
    );
    println!("    -------------------------------------------------------------------------------------------");
    for bm in &rep.baseline_benchmarks {
        println!(
            "    {:<42} | {:>7.2} MH | {:>6.2}x | {:>8.1} | {:>8.2} | {:>7.2}%",
            bm.config.name,
            bm.hashrate_hps / 1_000_000.0,
            bm.speedup_vs_naive,
            bm.ns_per_hash,
            bm.energy.joules_per_mh,
            bm.neural_overhead_pct
        );
    }
    println!(
        "\n  Winner          : {} ({:.2} MH/s, {:.2}x vs naive, {:.2} J/MH, {:.1} kH/J, source={})",
        rep.winner.config.name,
        rep.winner.hashrate_hps / 1_000_000.0,
        rep.winner.speedup_vs_naive,
        rep.winner.energy.joules_per_mh,
        rep.winner.energy.kh_per_joule,
        rep.winner.energy.source
    );
    println!(
        "  Mainnet #840k   : diff={:.2e} | E[hashes]={:.3e} | ETA={:.3e} years",
        rep.mainnet_block840k_difficulty,
        rep.mainnet_block840k_expected_hashes,
        rep.winner_mainnet_eta_years
    );
    println!("\n  [Verified High-Difficulty Regtest Blocks ({} @ {}-bit)]", rep.mined_blocks.len(), rep.config.difficulty_bits);
    for mb in &rep.mined_blocks {
        println!(
            "    Block #{} | lz={}b | target={} | winner {:.2} MH/s vs naive {:.2} MH/s ({:.2}x) | {}",
            mb.height,
            mb.winner_leading_zero_bits,
            if mb.winner_meets_compact_target { "PASS" } else { "FAIL" },
            mb.winner_hashrate_hps / 1_000_000.0,
            mb.naive_hashrate_hps / 1_000_000.0,
            mb.mining_hashrate_speedup,
            mb.winner_pow_hash_hex
        );
    }
    println!("\n  [Honest Scientific & Cryptographic Analysis]");
    println!("    - {}", rep.neural_overhead_analysis);
    println!("    - {}", rep.cryptographic_limitations);
    println!("  Total Runtime   : {:.1} ms", rep.total_elapsed_ms);

    let out_path = args
        .export_path
        .clone()
        .unwrap_or_else(|| format!("{}/btc_mining_shootout.json", args.out_dir));
    write_artifact_file(&out_path, &rep.to_json(), "Bitcoin SHA-256d shootout JSON");
    println!("==========================================================================");
    Ok(())
}

fn run_native_vector(
    family: ModelFamily,
    task: &TaskKind,
    args: &CliArgs,
    pool: &ProviderPool,
) -> Result<(), String> {
    let start = Instant::now();
    let dataset = Dataset::load(task, args.seed)?;
    let passes = args.passes.unwrap_or(10);

    println!("==========================================================================");
    println!(
        "  SWARM SORT v0.6 — Native {} Builder (Hybrid Elemental Swarm)",
        family.name().to_uppercase()
    );
    println!("==========================================================================");
    println!(
        "Task:      {} [{}] | Split: train={} val={} test={}",
        dataset.name,
        task.name(),
        dataset.train.len(),
        dataset.val.len(),
        dataset.test.len()
    );
    println!(
        "Swarm:     {} slots | Passes: {} | Family: {} | Seed: {}",
        args.swarm_size, passes, family.name(), args.seed
    );
    println!(
        "Providers: Token Harbor={} | NVIDIA NIM={} | Fallback=local-tcb",
        pool.token_harbor.key_status(),
        pool.nvidia_nim.key_status()
    );
    println!("--------------------------------------------------------------------------");

    let engine = SwarmSortEngine::new(SwarmConfig {
        swarm_size: args.swarm_size,
        passes,
        seed: args.seed,
        warmup_steps: 25,
        roster_mode: args.roster_mode,
        family,
    });
    let result = engine.run(&dataset, pool);
    let elapsed = start.elapsed();

    println!("Roster:    {}", result.roster.resolution_reason);
    println!(
        "Initial best seed: val_acc={:.1}%  val_loss={:.4}\n",
        result.initial_best_val_acc * 100.0,
        result.initial_best_val_loss
    );

    println!(
        "{:>4} | {:>6} | {:>5} | {:>3} | {:>7} | {:>7} | {:>8} | {:>6} | {}",
        "Pass", "Accept", "Swaps", "LLM", "Leader", "ValAcc", "ValLoss", "Params", "Leader Arch"
    );
    println!("--------------------------------------------------------------------------");
    for ps in &result.pass_history {
        println!(
            "{:>4} | {:>3}/{:<2} | {:>5} | {:>3} | #{:<6} | {:>6.1}% | {:>8.4} | {:>6} | {}",
            ps.pass,
            ps.accepts,
            ps.reports.len(),
            ps.swaps,
            ps.llm_guided_count,
            ps.leader_id,
            ps.leader_val_acc * 100.0,
            ps.leader_val_loss,
            ps.leader_params,
            ps.leader_arch
        );
        if args.verbose {
            for r in &ps.reports {
                let status = if r.accepted { "ACCEPT" } else { "REJECT" };
                let swap_tag = if r.swapped { "SWAP" } else { "keep" };
                println!(
                    "     pair({},{}) slot {} (m#{}) | {:<8} [{}] | {:<24} | {} ({:+.4}) | {}",
                    r.left_slot,
                    r.right_slot,
                    r.target_slot,
                    r.target_model_id,
                    r.agent_name,
                    if r.llm_guided { &r.route_used } else { "local-tcb" },
                    r.work_label,
                    status,
                    r.score_after - r.score_before,
                    swap_tag
                );
            }
        }
    }

    println!("\n=== ELEMENTAL SWARM AGENT PERFORMANCE ===");
    for (name, st) in result.agent_ledger.sorted_rows() {
        println!(
            "  {:<10} ({:<16}) | runs={:<3} | accepted={:<3} ({:>5.1}%) | llm={:<2} | gain={:+.4}",
            name,
            st.role_name,
            st.attempts,
            st.accepts,
            st.accept_rate() * 100.0,
            st.llm_calls,
            st.total_gain
        );
    }

    println!("\n=== RESEARCHER WORK LEDGER ===");
    for kind in WorkKind::ALL {
        let s = result.ledger.stats[kind.index()];
        println!(
            "  {:<12} | attempts={:<3} | accepted={:<3} ({:>5.1}%) | total_gain={:+.4}",
            kind.name(),
            s.attempts,
            s.accepts,
            s.accept_rate() * 100.0,
            s.total_gain
        );
    }

    if !result.provider_telemetry.is_empty() {
        println!("\n=== CLOUD PROVIDER TELEMETRY ===");
        for (route, st) in &result.provider_telemetry {
            println!(
                "  {:<50} | calls={:<3} | ok={:<3} | fail={:<2} | avg={}ms",
                route, st.calls, st.successes, st.failures, st.avg_latency_ms()
            );
        }
    }

    let champion = &result.swarm[0];
    println!("\n=== CHAMPION LINEAGE ===");
    for step in &champion.model.lineage {
        println!("  -> {step}");
    }

    println!("\n==========================================================================");
    println!("  HELD-OUT TEST RESULT  (Runtime: {:.2}s)", elapsed.as_secs_f64());
    println!("--------------------------------------------------------------------------");
    println!(
        "  Baseline (no sort) : test_acc={:>5.1}% ({}/{}) | test_loss={:.4} | params={:<4} | {}",
        result.baseline_test.accuracy * 100.0,
        result.baseline_test.correct,
        result.baseline_test.total,
        result.baseline_test.loss,
        result.baseline_params,
        result.baseline_arch
    );
    println!(
        "  Swarm Sort #1      : test_acc={:>5.1}% ({}/{}) | test_loss={:.4} | params={:<4} | {}",
        result.champion_test.accuracy * 100.0,
        result.champion_test.correct,
        result.champion_test.total,
        result.champion_test.loss,
        champion.score.params,
        champion.model.architecture_summary()
    );
    println!(
        "  Delta vs Baseline  : {:+.1}% accuracy | {:+.4} loss",
        (result.champion_test.accuracy - result.baseline_test.accuracy) * 100.0,
        result.champion_test.loss - result.baseline_test.loss
    );
    println!("==========================================================================");

    let export_target = args.export_path.as_deref().unwrap_or("out/champion_model.json");
    write_artifact_file(export_target, &champion.model.to_json(), "champion AI model");
    if let Some(rp) = &args.dump_roster_path {
        write_artifact_file(rp, &result.roster.to_json(), "swarm roster");
    }
    Ok(())
}

fn run_native_lm(
    corpus_path: Option<&str>,
    d_model: usize,
    n_heads: usize,
    ctx_len: usize,
    args: &CliArgs,
    pool: &ProviderPool,
) -> Result<(), String> {
    let start = Instant::now();
    let corpus = match corpus_path {
        Some(p) => TextCorpus::from_file(Path::new(p))?,
        None => TextCorpus::builtin_sample(),
    };
    let passes = args.passes.unwrap_or(6);

    println!("==========================================================================");
    println!("  SWARM SORT v0.6 — Native Causal Transformer LM Builder (Pure Rust)");
    println!("==========================================================================");
    println!(
        "Corpus:    {} | vocab={} | tokens train={} val={} test={}",
        corpus.name,
        corpus.vocab_size(),
        corpus.train_tokens.len(),
        corpus.val_tokens.len(),
        corpus.test_tokens.len()
    );
    println!(
        "Swarm:     {} slots | Passes: {} | d_model={} heads={} ctx={} | Seed: {}",
        args.swarm_size, passes, d_model, n_heads, ctx_len, args.seed
    );
    println!("--------------------------------------------------------------------------");

    let engine = SwarmSortLmEngine {
        swarm_size: args.swarm_size,
        passes,
        seed: args.seed,
        d_model,
        n_heads,
        ctx_len,
        roster_mode: args.roster_mode,
    };
    let res = engine.run(&corpus, pool);
    let elapsed = start.elapsed();

    println!("Roster:    {}", res.roster.resolution_reason);
    println!("Initial best seed Val PPL: {:.2}\n", res.initial_val_ppl);
    println!(
        "{:>4} | {:>6} | {:>5} | {:>3} | {:>7} | {:>7} | {:>8} | {:>6} | {}",
        "Pass", "Accept", "Swaps", "LLM", "Leader", "ValPPL", "ValLoss", "Params", "Leader Arch"
    );
    println!("--------------------------------------------------------------------------");
    for ps in &res.pass_history {
        println!(
            "{:>4} | {:>3}/{:<2} | {:>5} | {:>3} | #{:<6} | {:>7.2} | {:>8.4} | {:>6} | {}",
            ps.pass,
            ps.accepts,
            ps.total_pairs,
            ps.swaps,
            ps.llm_calls,
            ps.leader_id,
            ps.leader_val_ppl,
            ps.leader_val_loss,
            ps.leader_params,
            ps.leader_arch
        );
    }

    println!("\n=== CHAMPION BIT-SENSITIVITY SCAN (Transformer Blocks) ===");
    for d in &res.champion_diagnostics {
        println!(
            "  Block B{} (d_ff={:<2}) | |grad|={:.4} | q4_dL={:.4} | q8_dL={:.5}",
            d.block_idx, d.d_ff, d.grad_norm, d.q4_loss_delta, d.q8_loss_delta
        );
    }

    println!("\n=== SAMPLE GENERATION (Autoregressive Top-K) ===");
    println!("{}", res.sample_generation);

    println!("\n==========================================================================");
    println!("  HELD-OUT TEST RESULT  (Runtime: {:.2}s)", elapsed.as_secs_f64());
    println!("--------------------------------------------------------------------------");
    println!(
        "  Baseline (no sort) : test_ppl={:>6.2} | test_loss={:.4} | params={:<5} | {}",
        res.baseline_test_ppl, res.baseline_test_loss, res.baseline_params, res.baseline_arch
    );
    println!(
        "  Swarm Sort LM #1   : test_ppl={:>6.2} | test_loss={:.4} | params={:<5} | {}",
        res.champion_test_ppl,
        res.champion_test_loss,
        res.swarm[0].score.params,
        res.swarm[0].model.architecture_summary()
    );
    println!(
        "  Delta vs Baseline  : {:+.2} perplexity | {:+.4} loss",
        res.champion_test_ppl - res.baseline_test_ppl,
        res.champion_test_loss - res.baseline_test_loss
    );
    println!("==========================================================================");

    let export_target = args.export_path.as_deref().unwrap_or("out/champion_lm.json");
    write_artifact_file(export_target, &res.swarm[0].model.to_json(), "Transformer LM");
    Ok(())
}

fn run_factory(
    request: &str,
    research_brief: Option<String>,
    lang: FactoryLang,
    data_csv: Option<String>,
    args: &CliArgs,
    pool: &ProviderPool,
) -> Result<(), String> {
    let start = Instant::now();
    let passes = args.passes.unwrap_or(3);
    let swarm_size = args.swarm_size.min(6);

    println!("==========================================================================");
    println!(
        "  SWARM SORT v0.6 — Code-Synthesizing AI Model Factory ({})",
        lang.name().to_uppercase()
    );
    println!("==========================================================================");
    println!("Request:   \"{request}\"");
    println!(
        "Swarm:     {} isolated projects | Passes: {} | Out: {}",
        swarm_size, passes, args.out_dir
    );
    println!("--------------------------------------------------------------------------");

    let engine = SwarmFactoryEngine {
        request: request.to_string(),
        research_brief,
        lang,
        data_csv,
        swarm_size,
        passes,
        seed: args.seed,
        roster_mode: args.roster_mode,
        out_dir: PathBuf::from(&args.out_dir),
    };
    let res = engine.run(pool)?;
    let elapsed = start.elapsed();

    println!("Roster:    {}", res.roster.resolution_reason);
    println!("\n=== CODE EVOLUTION LOG (Tier-0 Compile + Test + Val Gate) ===");
    for r in &res.reports {
        let st = if r.accepted { "ACCEPT" } else { "REJECT" };
        let sw = if r.swapped { "SWAP" } else { "keep" };
        println!(
            "  pair({},{}) | {:<8} [{}] | {} ({:+.4}) | {} | {}",
            r.left_slot,
            r.right_slot,
            r.agent_name,
            if r.llm_guided { &r.route_used } else { "local-tcb" },
            st,
            r.delta,
            sw,
            r.note
        );
    }

    println!("\n==========================================================================");
    println!(
        "  EXPORTED STANDALONE AI MODEL  (Runtime: {:.2}s)",
        elapsed.as_secs_f64()
    );
    println!("--------------------------------------------------------------------------");
    println!("  Directory  : {}", res.out_dir.display());
    println!("  Arch       : {} ({} params)", res.champion_test.arch_desc, res.champion_test.param_count);
    println!(
        "  Test Result: test_acc={:.1}% | test_loss={:.4}",
        res.champion_test.test_acc * 100.0,
        res.champion_test.test_loss
    );
    println!("  Live Infer : {}", res.sample_inference);
    println!("==========================================================================");
    Ok(())
}

fn write_artifact_file(path_str: &str, content: &str, label: &str) {
    let path = Path::new(path_str);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("warning: could not create dir for {label}: {e}");
                return;
            }
        }
    }
    match fs::write(path, content) {
        Ok(()) => println!("Exported {label} to {path_str}"),
        Err(e) => eprintln!("warning: failed to write {path_str}: {e}"),
    }
}

fn main() {
    load_dotenv_if_present(Path::new(".env"));

    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let llm_enabled = !args.offline && args.llm_calls != Some(0);
    let pool = ProviderPool::from_env(llm_enabled, args.llm_calls, args.timeout_secs);

    let outcome: Result<(), String> = match args.mode {
        CommandMode::Probe => {
            run_probe(&pool);
            Ok(())
        }
        CommandMode::KaggleProbe => {
            run_kaggle_probe();
            Ok(())
        }
        CommandMode::KaggleStatus => run_kaggle_status_cmd(&args),
        CommandMode::KagglePull => run_kaggle_pull_cmd(&args),
        CommandMode::KaggleBuild => {
            if args.btc_wallet.is_some()
                || args.btc_rpc_url.is_some()
                || args.stratum_url.is_some()
            {
                return fail_exit(
                    "Bitcoin mainnet/wallet/RPC/Stratum workloads are strictly local-only and never pushed to Kaggle — run `swarm-sort btc-mainnet` or `swarm-sort evolve` locally instead.",
                );
            }
            let req = args
                .request
                .as_deref()
                .unwrap_or("build a GPU-accelerated sparse MoE classifier on Kaggle");
            if is_btc_pow_request(req) || is_autonomous_evolution_request(req) {
                return fail_exit(
                    "Bitcoin PoW / autonomous recursive evolution workloads are strictly local-only and never pushed to Kaggle — run `swarm-sort evolve`, `swarm-sort btc-mainnet`, or `swarm-sort btc-pow` locally instead.",
                );
            }
            let dossier = if args.live_research {
                let d = run_live_research(req, &pool, args.timeout_secs);
                print_research_dossier(&d);
                write_artifact_file("out/research_dossier.json", &d.to_json(), "research dossier");
                Some(d)
            } else {
                None
            };
            run_kaggle_build_cmd(req, None, dossier.as_ref(), &args, &pool)
        }
        CommandMode::Evolve => run_autonomous_evolve_v2_cmd(&args, &pool),
        CommandMode::EvolveV1 => run_autonomous_evolve_v1_cmd(&args, &pool),
        CommandMode::Endurance100k => run_endurance_100k_cmd(&args),
        CommandMode::BtcPool => run_btc_pool_cmd(&args),
        CommandMode::BtcMainnet => run_btc_mainnet_cmd(&args),
        CommandMode::BtcBench => run_btc_bench_cmd(&args),
        CommandMode::BtcPow => run_btc_pow_cmd(None, None, &args, &pool),
        CommandMode::BtcEvolve => run_btc_evolve_cmd(None, &args, &pool),
        CommandMode::Predict => run_predict(&args),
        CommandMode::Generate => run_generate(&args),
        CommandMode::QuantBench => run_quant_bench(&args),
        CommandMode::Reason => run_reason_cmd(&args, &pool),
        CommandMode::PlatonicBench => run_platonic_bench_cmd(&args),
        CommandMode::Research => {
            let req = args
                .request
                .as_deref()
                .unwrap_or("mixture of experts neural architecture");
            let dossier = run_live_research(req, &pool, args.timeout_secs);
            print_research_dossier(&dossier);
            let export_path = args
                .export_path
                .as_deref()
                .unwrap_or("out/research_dossier.json");
            write_artifact_file(export_path, &dossier.to_json(), "research dossier");
            Ok(())
        }
        CommandMode::FetchData => {
            let kind = args.data_kind.unwrap_or(DatasetDownloadKind::TabularCsv);
            let cache_dir = Path::new("out/datasets");
            let fetched = if let Some(k_ref) = &args.kaggle_dataset {
                fetch_kaggle_dataset_to_local(k_ref, kind, args.max_rows, cache_dir)
            } else if let Some(ds_id) = &args.hf_dataset {
                fetch_hf_dataset_to_local(ds_id, kind, args.max_rows, cache_dir, args.timeout_secs)
            } else {
                let req = args.request.as_deref().unwrap_or("iris classification");
                let dossier = if args.live_research {
                    let d = run_live_research(req, &pool, args.timeout_secs);
                    print_research_dossier(&d);
                    Some(d)
                } else {
                    None
                };
                auto_discover_and_fetch_dataset(
                    req,
                    kind,
                    dossier.as_ref(),
                    args.max_rows,
                    cache_dir,
                    args.timeout_secs,
                )
            };
            fetched.map(|f| print_fetched_dataset(&f))
        }
        CommandMode::Factory => {
            let req = args
                .request
                .as_deref()
                .unwrap_or("build a compact high-accuracy nonlinear classifier");
            let dossier = if args.live_research {
                let d = run_live_research(req, &pool, args.timeout_secs);
                print_research_dossier(&d);
                write_artifact_file("out/research_dossier.json", &d.to_json(), "research dossier");
                Some(d)
            } else {
                None
            };
            let mut data_csv = args.data_path.clone().filter(|p| p.ends_with(".csv"));
            if data_csv.is_none() {
                if let Some(k_ref) = &args.kaggle_dataset {
                    match fetch_kaggle_dataset_to_local(
                        k_ref,
                        DatasetDownloadKind::TabularCsv,
                        args.max_rows,
                        Path::new("out/datasets"),
                    ) {
                        Ok(fd) => {
                            print_fetched_dataset(&fd);
                            data_csv = Some(fd.local_path.to_string_lossy().into_owned());
                        }
                        Err(e) => return fail_exit(&e),
                    }
                } else if let Some(ds_id) = &args.hf_dataset {
                    let f = fetch_hf_dataset_to_local(
                        ds_id,
                        DatasetDownloadKind::TabularCsv,
                        args.max_rows,
                        Path::new("out/datasets"),
                        args.timeout_secs,
                    );
                    match f {
                        Ok(fd) => {
                            print_fetched_dataset(&fd);
                            data_csv = Some(fd.local_path.to_string_lossy().into_owned());
                        }
                        Err(e) => return fail_exit(&e),
                    }
                } else if args.auto_data {
                    match auto_discover_and_fetch_dataset(
                        req,
                        DatasetDownloadKind::TabularCsv,
                        dossier.as_ref(),
                        args.max_rows,
                        Path::new("out/datasets"),
                        args.timeout_secs,
                    ) {
                        Ok(fd) => {
                            print_fetched_dataset(&fd);
                            data_csv = Some(fd.local_path.to_string_lossy().into_owned());
                        }
                        Err(e) => eprintln!("warning: --auto-data fallback ({e})"),
                    }
                }
            }
            let lang = args.factory_lang.unwrap_or(FactoryLang::Python);
            run_factory(
                req,
                dossier.as_ref().map(ResearchDossier::prompt_brief),
                lang,
                data_csv,
                &args,
                &pool,
            )
        }
        CommandMode::Build => {
            let req_text = args.request.clone();
            let dossier = if args.live_research {
                let q = req_text
                    .as_deref()
                    .unwrap_or("neural network model architecture");
                let d = run_live_research(q, &pool, args.timeout_secs);
                print_research_dossier(&d);
                write_artifact_file("out/research_dossier.json", &d.to_json(), "research dossier");
                Some(d)
            } else {
                None
            };

            if args.backend == BuildBackend::Kaggle && req_text.is_none() {
                run_kaggle_build_cmd(
                    "build a Kaggle GPU model with Swarm Sort",
                    None,
                    dossier.as_ref(),
                    &args,
                    &pool,
                )
            } else if let Some(req) = &req_text {
                let mut resolved_data = args.data_path.clone();
                let mut bp = plan_blueprint(
                    req,
                    resolved_data.as_deref(),
                    args.backend,
                    args.arch,
                    args.factory_lang,
                    dossier.as_ref(),
                    &pool,
                );
                println!("=== BLUEPRINT PLANNER ===");
                println!("  Request:    \"{}\"", bp.request);
                println!("  Planned by: {}", bp.planned_by);
                println!("  Decision:   {}\n", bp.rationale);

                if let ResolvedPlan::KaggleGpu { arch } = bp.plan {
                    run_kaggle_build_cmd(req, Some(arch), dossier.as_ref(), &args, &pool)
                } else if let ResolvedPlan::AutonomousEvolution = bp.plan {
                    run_autonomous_evolve_v2_cmd(&args, &pool)
                } else if let ResolvedPlan::BtcEvolveOrganism = bp.plan {
                    run_btc_evolve_cmd(dossier.as_ref(), &args, &pool)
                } else if let ResolvedPlan::BtcPowModel { family } = bp.plan {
                    run_btc_pow_cmd(Some(family), dossier.as_ref(), &args, &pool)
                } else {
                    let needed_kind = match bp.plan {
                        ResolvedPlan::NativeTransformerLm { .. } => DatasetDownloadKind::TextCorpus,
                        _ => DatasetDownloadKind::TabularCsv,
                    };

                    if resolved_data.is_none() {
                        if let Some(k_ref) = &args.kaggle_dataset {
                            match fetch_kaggle_dataset_to_local(
                                k_ref,
                                args.data_kind.unwrap_or(needed_kind),
                                args.max_rows,
                                Path::new("out/datasets"),
                            ) {
                                Ok(fd) => {
                                    print_fetched_dataset(&fd);
                                    resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                                }
                                Err(e) => return fail_exit(&e),
                            }
                        } else if let Some(ds_id) = &args.hf_dataset {
                            let f = fetch_hf_dataset_to_local(
                                ds_id,
                                args.data_kind.unwrap_or(needed_kind),
                                args.max_rows,
                                Path::new("out/datasets"),
                                args.timeout_secs,
                            );
                            match f {
                                Ok(fd) => {
                                    print_fetched_dataset(&fd);
                                    resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                                }
                                Err(e) => return fail_exit(&e),
                            }
                        } else if args.auto_data {
                            match auto_discover_and_fetch_dataset(
                                req,
                                args.data_kind.unwrap_or(needed_kind),
                                dossier.as_ref(),
                                args.max_rows,
                                Path::new("out/datasets"),
                                args.timeout_secs,
                            ) {
                                Ok(fd) => {
                                    print_fetched_dataset(&fd);
                                    resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                                }
                                Err(e) => eprintln!("warning: --auto-data fallback ({e})"),
                            }
                        }
                    }

                    // Attach downloaded dataset path into the resolved plan.
                    if let Some(ref dp) = resolved_data {
                        match &mut bp.plan {
                            ResolvedPlan::NativeVector { task, .. } => *task = TaskKind::Csv(dp.clone()),
                            ResolvedPlan::NativeTransformerLm { corpus_path, .. } => *corpus_path = Some(dp.clone()),
                            ResolvedPlan::CodeFactory { data_csv, .. } => {
                                if dp.ends_with(".csv") {
                                    *data_csv = Some(dp.clone());
                                }
                            }
                            ResolvedPlan::KaggleGpu { .. }
                            | ResolvedPlan::BtcPowModel { .. }
                            | ResolvedPlan::BtcEvolveOrganism
                            | ResolvedPlan::AutonomousEvolution => {}
                        }
                    }

                    match bp.plan {
                        ResolvedPlan::NativeVector { family, task } => {
                            let effective_task = args.task.as_ref().unwrap_or(&task);
                            run_native_vector(family, effective_task, &args, &pool)
                        }
                        ResolvedPlan::NativeTransformerLm {
                            corpus_path,
                            d_model,
                            n_heads,
                            ctx_len,
                        } => run_native_lm(corpus_path.as_deref(), d_model, n_heads, ctx_len, &args, &pool),
                        ResolvedPlan::CodeFactory { lang, data_csv } => run_factory(
                            req,
                            dossier.as_ref().map(ResearchDossier::prompt_brief),
                            lang,
                            data_csv,
                            &args,
                            &pool,
                        ),
                        ResolvedPlan::KaggleGpu { arch } => {
                            run_kaggle_build_cmd(req, Some(arch), dossier.as_ref(), &args, &pool)
                        }
                        ResolvedPlan::BtcPowModel { family } => {
                            run_btc_pow_cmd(Some(family), dossier.as_ref(), &args, &pool)
                        }
                        ResolvedPlan::BtcEvolveOrganism => {
                            run_btc_evolve_cmd(dossier.as_ref(), &args, &pool)
                        }
                        ResolvedPlan::AutonomousEvolution => {
                            run_autonomous_evolve_v2_cmd(&args, &pool)
                        }
                    }
                }
            } else if matches!(args.arch, RequestedArch::TransformerLm | RequestedArch::PlatonicCore) {
                let mut resolved_data = args.data_path.clone();
                if resolved_data.is_none() {
                    if let Some(k_ref) = &args.kaggle_dataset {
                        match fetch_kaggle_dataset_to_local(
                            k_ref,
                            DatasetDownloadKind::TextCorpus,
                            args.max_rows,
                            Path::new("out/datasets"),
                        ) {
                            Ok(fd) => {
                                print_fetched_dataset(&fd);
                                resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                            }
                            Err(e) => return fail_exit(&e),
                        }
                    } else if let Some(ds_id) = &args.hf_dataset {
                        match fetch_hf_dataset_to_local(
                            ds_id,
                            DatasetDownloadKind::TextCorpus,
                            args.max_rows,
                            Path::new("out/datasets"),
                            args.timeout_secs,
                        ) {
                            Ok(fd) => {
                                print_fetched_dataset(&fd);
                                resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                            }
                            Err(e) => return fail_exit(&e),
                        }
                    }
                }
                run_native_lm(resolved_data.as_deref(), 16, 2, 24, &args, &pool)
            } else {
                let mut resolved_data = args.data_path.clone();
                if resolved_data.is_none() {
                    if let Some(k_ref) = &args.kaggle_dataset {
                        match fetch_kaggle_dataset_to_local(
                            k_ref,
                            DatasetDownloadKind::TabularCsv,
                            args.max_rows,
                            Path::new("out/datasets"),
                        ) {
                            Ok(fd) => {
                                print_fetched_dataset(&fd);
                                resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                            }
                            Err(e) => return fail_exit(&e),
                        }
                    } else if let Some(ds_id) = &args.hf_dataset {
                        match fetch_hf_dataset_to_local(
                            ds_id,
                            DatasetDownloadKind::TabularCsv,
                            args.max_rows,
                            Path::new("out/datasets"),
                            args.timeout_secs,
                        ) {
                            Ok(fd) => {
                                print_fetched_dataset(&fd);
                                resolved_data = Some(fd.local_path.to_string_lossy().into_owned());
                            }
                            Err(e) => return fail_exit(&e),
                        }
                    }
                }
                let family = match args.arch {
                    RequestedArch::Moe => ModelFamily::Moe,
                    RequestedArch::Conv1d => ModelFamily::Conv1d,
                    _ => ModelFamily::Mlp,
                };
                let task = args.task.clone().unwrap_or_else(|| {
                    if let Some(dp) = &resolved_data {
                        TaskKind::Csv(dp.clone())
                    } else if family == ModelFamily::Conv1d {
                        TaskKind::Waveforms
                    } else {
                        TaskKind::Spirals
                    }
                });
                run_native_vector(family, &task, &args, &pool)
            }
        }
    };

    if let Err(e) = outcome {
        fail_exit(&e);
    }
}

fn fail_exit(msg: &str) {
    eprintln!("error: {msg}");
    std::process::exit(1);
}
