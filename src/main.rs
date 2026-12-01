use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use swarm_sort::dataset::{Dataset, TaskKind};
use swarm_sort::providers::{load_dotenv_if_present, ProviderPool};
use swarm_sort::researcher::WorkKind;
use swarm_sort::roster::RosterMode;
use swarm_sort::swarm_sort::{SwarmConfig, SwarmSortEngine};

struct CliArgs {
    task: TaskKind,
    swarm_size: usize,
    passes: usize,
    seed: u64,
    roster_mode: RosterMode,
    offline: bool,
    llm_calls: Option<usize>,
    timeout_secs: u64,
    probe: bool,
    export_path: Option<String>,
    dump_roster_path: Option<String>,
    verbose: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut task = TaskKind::Spirals;
    let mut swarm_size = 6usize;
    let mut passes = 14usize;
    let mut seed = 42u64;
    let mut roster_mode = RosterMode::Auto;
    let mut offline = false;
    let mut llm_calls: Option<usize> = Some(16);
    let mut timeout_secs = 20u64;
    let mut probe = false;
    let mut export_path: Option<String> = Some("out/champion_model.json".to_string());
    let mut dump_roster_path: Option<String> = None;
    let mut verbose = false;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "--task" => {
                i += 1;
                let val = args.get(i).ok_or("--task requires a value")?;
                task = TaskKind::from_str(val)?;
            }
            "--swarm-size" => {
                i += 1;
                let val = args.get(i).ok_or("--swarm-size requires a value")?;
                swarm_size = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --swarm-size '{val}'"))?;
                if swarm_size < 2 {
                    return Err("--swarm-size must be >= 2".to_string());
                }
            }
            "--passes" => {
                i += 1;
                let val = args.get(i).ok_or("--passes requires a value")?;
                passes = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --passes '{val}'"))?;
                if passes == 0 {
                    return Err("--passes must be >= 1".to_string());
                }
            }
            "--seed" => {
                i += 1;
                let val = args.get(i).ok_or("--seed requires a value")?;
                seed = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{val}'"))?;
            }
            "--roster" => {
                i += 1;
                let val = args.get(i).ok_or("--roster requires a value")?;
                roster_mode = RosterMode::from_str(val)?;
            }
            "--offline" => {
                offline = true;
            }
            "--llm-calls" => {
                i += 1;
                let val = args.get(i).ok_or("--llm-calls requires a number or 'all'")?;
                if val.eq_ignore_ascii_case("all") || val.eq_ignore_ascii_case("unlimited") {
                    llm_calls = None;
                } else {
                    let n = val
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --llm-calls '{val}'"))?;
                    llm_calls = Some(n);
                }
            }
            "--timeout" => {
                i += 1;
                let val = args.get(i).ok_or("--timeout requires seconds")?;
                timeout_secs = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --timeout '{val}'"))?;
            }
            "--probe" => {
                probe = true;
            }
            "--export" => {
                i += 1;
                let val = args.get(i).ok_or("--export requires a file path")?;
                export_path = Some(val.clone());
            }
            "--no-export" => {
                export_path = None;
            }
            "--dump-roster" => {
                i += 1;
                let val = args.get(i).ok_or("--dump-roster requires a file path")?;
                dump_roster_path = Some(val.clone());
            }
            "-v" | "--verbose" => {
                verbose = true;
            }
            unknown => {
                return Err(format!("unknown argument '{unknown}' (try --help)"));
            }
        }
        i += 1;
    }

    Ok(CliArgs {
        task,
        swarm_size,
        passes,
        seed,
        roster_mode,
        offline,
        llm_calls,
        timeout_secs,
        probe,
        export_path,
        dump_roster_path,
        verbose,
    })
}

fn print_help() {
    println!(
        "swarm-sort — Hybrid Multi-Provider Pairwise Swarm Sort AI Model Builder (v0.2)\n\
         \n\
         USAGE:\n\
           cargo run --release -- [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --task <spirals|bitlogic>           Benchmark dataset (default: spirals)\n\
           --swarm-size <N>                    Number of models in the sort line (default: 6)\n\
           --passes <P>                        Odd-even swarm sort passes (default: 14)\n\
           --seed <S>                          Deterministic PRNG seed (default: 42)\n\
           --roster <auto|core4|elemental8|dynamic>  Swarm agent topology (default: auto)\n\
           --llm-calls <N|all>                 Live LLM planning budget per run (default: 16)\n\
           --offline                           Run strictly on local Rust TCB (skip cloud APIs)\n\
           --timeout <SECS>                    HTTP timeout per LLM call (default: 20)\n\
           --probe                             Test Token Harbor + NVIDIA NIM API keys & models\n\
           --export <PATH>                     Export champion model JSON (default: out/champion_model.json)\n\
           --no-export                         Skip exporting champion model JSON\n\
           --dump-roster <PATH>                Export resolved elemental swarm roster JSON\n\
           -v, --verbose                       Print every pair's Agent/Route/Builder/Critic step\n\
           -h, --help                          Show this help message\n\
         \n\
         ENVIRONMENT VARIABLES (read from shell or gitignored .env):\n\
           TOKEN_HARBOR_API_KEY   (endpoint default: https://tokenharbor.ai/v1)\n\
           NVIDIA_NIM_API_KEY     (endpoint default: https://integrate.api.nvidia.com/v1)"
    );
}

fn run_probe(pool: &ProviderPool) {
    println!("==========================================================================");
    println!("  SWARM SORT — Provider Connectivity Probe (Token Harbor + NVIDIA NIM)");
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

    if args.probe {
        run_probe(&pool);
        return;
    }

    let start = Instant::now();
    let dataset = Dataset::generate(args.task, args.seed);

    println!("==========================================================================");
    println!("  SWARM SORT v0.2 — Hybrid Elemental Pairwise AI Model Builder (Rust)");
    println!("==========================================================================");
    println!(
        "Task:      {} [{}] | Split: train={} val={} test={}",
        dataset.name,
        args.task.name(),
        dataset.train.len(),
        dataset.val.len(),
        dataset.test.len()
    );
    println!(
        "Swarm:     {} slots | Passes: {} (parallel even+odd pairs) | Seed: {}",
        args.swarm_size, args.passes, args.seed
    );
    println!(
        "Providers: Token Harbor={} ({}) | NVIDIA NIM={} ({}) | Fallback=local-tcb",
        pool.token_harbor.key_status(),
        pool.token_harbor.base_url,
        pool.nvidia_nim.key_status(),
        pool.nvidia_nim.base_url
    );
    let budget_str = match (llm_enabled, pool.has_any_cloud_key(), args.llm_calls) {
        (false, _, _) => "offline (local-tcb only)".to_string(),
        (true, false, _) => "no API keys set (running local-tcb fallback)".to_string(),
        (true, true, None) => "live hybrid (unlimited LLM calls)".to_string(),
        (true, true, Some(n)) => format!("live hybrid (up to {n} LLM calls, rest local-tcb)"),
    };
    println!("Mode:      {budget_str}");
    println!("--------------------------------------------------------------------------");

    let engine = SwarmSortEngine::new(SwarmConfig {
        swarm_size: args.swarm_size,
        passes: args.passes,
        seed: args.seed,
        warmup_steps: 25,
        roster_mode: args.roster_mode,
    });
    let result = engine.run(&dataset, &pool);
    let elapsed = start.elapsed();

    println!("Roster:    {}", result.roster.resolution_reason);
    for a in &result.roster.agents {
        let chain: Vec<String> = a.routes.iter().map(|r| r.label()).collect();
        println!(
            "  {:<10} ({:<16}) -> {}",
            a.name,
            a.role.name(),
            chain.join(" -> ")
        );
    }

    println!(
        "\nInitial best seed: val_acc={:.1}%  val_loss={:.4}\n",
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
                let llm_tag = if r.llm_guided {
                    format!("{} ({}ms)", r.route_used, r.llm_latency_ms)
                } else {
                    "local-tcb".to_string()
                };
                println!(
                    "     pair({},{}) slot {} (m#{}) | {:<8} [{}] | {:<24} | {} ({:+.4}) | {} | {}",
                    r.left_slot,
                    r.right_slot,
                    r.target_slot,
                    r.target_model_id,
                    r.agent_name,
                    llm_tag,
                    r.work_label,
                    status,
                    r.score_after - r.score_before,
                    swap_tag,
                    r.rationale
                );
            }
        }
    }

    println!("\n=== FINAL SORTED SWARM LEADERBOARD (Rank #0 = Built Champion) ===");
    for (rank, cand) in result.swarm.iter().enumerate() {
        println!(
            "  Rank #{rank} (m#{:<2}, gen {:<2}) | score={:>7.4} | val_acc={:>5.1}% | val_loss={:.4} | params={:<4} | {}",
            cand.model.id,
            cand.model.generation,
            cand.score.composite,
            cand.score.val_acc * 100.0,
            cand.score.val_loss,
            cand.score.params,
            cand.model.architecture_summary()
        );
    }

    println!("\n=== ELEMENTAL SWARM AGENT PERFORMANCE ===");
    for (name, st) in result.agent_ledger.sorted_rows() {
        println!(
            "  {:<10} ({:<16}) | runs={:<3} | accepted={:<3} ({:>5.1}%) | llm={:<2} | gain={:+.4} | last={}",
            name,
            st.role_name,
            st.attempts,
            st.accepts,
            st.accept_rate() * 100.0,
            st.llm_calls,
            st.total_gain,
            st.last_route
        );
    }

    println!("\n=== RESEARCHER WORK LEDGER ===");
    for kind in WorkKind::ALL {
        let s = result.ledger.stats[kind.index()];
        println!(
            "  {:<12} | attempts={:<3} | accepted={:<3} ({:>5.1}%) | total_gain={:+.4} | best={:+.4}",
            kind.name(),
            s.attempts,
            s.accepts,
            s.accept_rate() * 100.0,
            s.total_gain,
            s.best_gain
        );
    }

    if !result.provider_telemetry.is_empty() || !result.tripped_providers.is_empty() {
        println!("\n=== CLOUD PROVIDER TELEMETRY ===");
        for (route, st) in &result.provider_telemetry {
            println!(
                "  {:<48} | calls={:<3} | ok={:<3} | fail={:<2} | 429={:<2} | avg={}ms",
                route,
                st.calls,
                st.successes,
                st.failures,
                st.rate_limits,
                st.avg_latency_ms()
            );
        }
        for (prov, reason) in &result.tripped_providers {
            println!("  [failover notice] {} tripped: {}", prov.name(), reason);
        }
    }

    let champion = &result.swarm[0];
    println!("\n=== CHAMPION BIT-SENSITIVITY SCAN (Every Layer Researched) ===");
    for d in &result.champion_diagnostics {
        let res_tag = if d.residual { "+R" } else { "" };
        println!(
            "  L{} ({:>2}->{:<2} {:<5}{:<2}) | |grad|={:.4} | w_rms={:.3} | dead={:>4.0}% | q4_dL={:.4} | q8_dL={:.5}",
            d.layer_idx,
            d.in_dim,
            d.out_dim,
            d.activation.name(),
            res_tag,
            d.grad_norm,
            d.weight_rms,
            d.dead_neuron_ratio * 100.0,
            d.q4_loss_delta,
            d.q8_loss_delta
        );
    }

    println!("\n=== CHAMPION LINEAGE (Built From Inside Sort) ===");
    for step in &champion.model.lineage {
        println!("  -> {step}");
    }

    println!("\n==========================================================================");
    println!(
        "  HELD-OUT TEST RESULT  (Runtime: {:.2}s)",
        elapsed.as_secs_f64()
    );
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

    if let Some(path_str) = args.export_path {
        write_artifact_file(&path_str, &champion.model.to_json(), "champion AI model");
    }
    if let Some(roster_path) = args.dump_roster_path {
        write_artifact_file(&roster_path, &result.roster.to_json(), "swarm roster");
    }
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
