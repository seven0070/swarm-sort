use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use swarm_sort::data_hub::{
    auto_discover_and_fetch_dataset, fetch_hf_dataset_to_local, DatasetDownloadKind, FetchedDataset,
};
use swarm_sort::dataset::{Dataset, TaskKind, TextCorpus};
use swarm_sort::factory::{FactoryLang, SwarmFactoryEngine};
use swarm_sort::model::{ModelFamily, NeuralModel};
use swarm_sort::providers::{load_dotenv_if_present, ProviderPool};
use swarm_sort::research_web::{run_live_research, ResearchDossier};
use swarm_sort::researcher::WorkKind;
use swarm_sort::rng::Rng;
use swarm_sort::roster::RosterMode;
use swarm_sort::spec::{plan_blueprint, BuildBackend, RequestedArch, ResolvedPlan};
use swarm_sort::swarm_sort::{SwarmConfig, SwarmSortEngine};
use swarm_sort::transformer::{SwarmSortLmEngine, TransformerLm};

enum CommandMode {
    Build,
    Predict,
    Generate,
    Factory,
    Research,
    FetchData,
    Probe,
}

struct CliArgs {
    mode: CommandMode,
    // Build / Factory / Research options
    request: Option<String>,
    data_path: Option<String>,
    hf_dataset: Option<String>,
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
    dump_roster_path: Option<String>,
    verbose: bool,
    // Predict / Generate options
    model_path: Option<String>,
    input_vec: Option<String>,
    input_csv: Option<String>,
    prompt: String,
    tokens: usize,
    temperature: f64,
    top_k: usize,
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
            "predict" | "infer" => {
                mode = CommandMode::Predict;
                i = 1;
            }
            "generate" | "gen" | "chat" => {
                mode = CommandMode::Generate;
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
    let mut data_kind: Option<DatasetDownloadKind> = None;
    let mut auto_data = false;
    let mut live_research = false;
    let mut max_rows = 200usize;
    let mut task: Option<TaskKind> = None;
    let mut backend = BuildBackend::Auto;
    let mut arch = RequestedArch::Auto;
    let mut factory_lang: Option<FactoryLang> = None;
    let mut swarm_size = 6usize;
    let mut passes: Option<usize> = None;
    let mut seed = 42u64;
    let mut roster_mode = RosterMode::Auto;
    let mut offline = false;
    let mut llm_calls: Option<usize> = Some(16);
    let mut timeout_secs = 20u64;
    let mut export_path: Option<String> = None;
    let mut no_export = false;
    let mut out_dir = "out/factory_model".to_string();
    let mut dump_roster_path: Option<String> = None;
    let mut verbose = false;
    let mut model_path: Option<String> = None;
    let mut input_vec: Option<String> = None;
    let mut input_csv: Option<String> = None;
    let mut prompt = "swarm ".to_string();
    let mut tokens = 96usize;
    let mut temperature = 0.7f64;
    let mut top_k = 8usize;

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
                let v = raw_args.get(i).ok_or("--backend requires auto|native|factory")?;
                backend = BuildBackend::from_str(v)?;
            }
            "--arch" | "--family" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--arch requires auto|mlp|moe|conv1d|transformer")?;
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
            "--out-dir" => {
                i += 1;
                out_dir = raw_args.get(i).ok_or("--out-dir requires a directory")?.clone();
            }
            "--dump-roster" => {
                i += 1;
                dump_roster_path = Some(raw_args.get(i).ok_or("--dump-roster requires a path")?.clone());
            }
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
                temperature = v.parse::<f64>().map_err(|_| format!("invalid --temp '{v}'"))?;
            }
            "--top-k" => {
                i += 1;
                let v = raw_args.get(i).ok_or("--top-k requires a number")?;
                top_k = v.parse::<usize>().map_err(|_| format!("invalid --top-k '{v}'"))?;
            }
            "-v" | "--verbose" => verbose = true,
            unknown => return Err(format!("unknown argument '{unknown}' (try --help)")),
        }
        i += 1;
    }

    if no_export {
        export_path = None;
    }

    Ok(CliArgs {
        mode,
        request,
        data_path,
        hf_dataset,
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
        dump_roster_path,
        verbose,
        model_path,
        input_vec,
        input_csv,
        prompt,
        tokens,
        temperature,
        top_k,
    })
}

fn print_help() {
    println!(
        "swarm-sort v0.4 — Live-Researched AI Model Builder & Code-Synthesizing Swarm Sort (Rust)\n\
         \n\
         SUBCOMMANDS:\n\
           build       Plan & build a whole AI model from --request / --data / --auto-data (default)\n\
           research    Run Live World Research Stage (arXiv + Hugging Face + GitHub + argon distillation)\n\
           fetch-data  Discover or download a public Hugging Face dataset with Tier-0 schema validation\n\
           predict     Run live inference on an exported MLP / MoE / Conv1d model JSON\n\
           generate    Generate text autoregressively from an exported Transformer LM JSON\n\
           factory     Run Code-Synthesizing Swarm Sort to emit a complete Python or Rust AI project\n\
           probe       Check live NVIDIA NIM + Token Harbor API connectivity & model catalogs\n\
         \n\
         KEY v0.4 RESEARCH & DATA FLAGS:\n\
           --live-research                         Query live arXiv, HF Hub & GitHub before planning/building\n\
           --auto-data                             Auto-discover & download a matching public HF dataset\n\
           --hf-dataset <owner/name>               Download & train directly on a public HF dataset\n\
           --max-rows <N>                          Max rows to stream from HF Datasets Server (default: 200)\n\
           --kind <tabular|text>                   Dataset mode for fetch-data\n\
         \n\
         BUILD / FACTORY OPTIONS:\n\
           --request <TEXT>                        Describe the AI model you want built\n\
           --data <PATH>                           Local dataset (.csv for tabular, .txt for LM)\n\
           --task <spirals|bitlogic|waveforms|CSV> Explicit built-in or CSV task\n\
           --arch <auto|mlp|moe|conv1d|transformer> Target architecture (default: auto)\n\
           --backend <auto|native|factory>         Native Rust engine or Code Factory (default: auto)\n\
           --lang <python|rust>                    Target language for factory mode\n\
           --swarm-size <N>                        Models in the Swarm Sort line (default: 6)\n\
           --passes <P>                            Odd-even parallel sort passes\n\
           --roster <auto|core4|elemental8|dynamic> Elemental swarm topology (default: auto)\n\
           --llm-calls <N|all>                     Live cloud LLM call cap (default: 16)\n\
           --offline                               Skip cloud APIs (deterministic local-tcb only)\n\
           --export <PATH>                         Export winning model or research dossier JSON\n\
           --out-dir <DIR>                         Output directory for factory projects\n\
           -v, --verbose                           Print every pair's Agent/Route/Critic step"
    );
}

fn print_research_dossier(d: &ResearchDossier) {
    println!("==========================================================================");
    println!("  LIVE WORLD RESEARCH STAGE (arXiv + Hugging Face Hub + GitHub)");
    println!("==========================================================================");
    println!("  Query:        \"{}\"", d.query_used);
    println!("  Distilled by: {}", d.distilled_by);
    if let Some(arch) = &d.recommended_arch {
        println!("  Rec. Arch:    {arch}");
    }
    if let Some(ds) = &d.recommended_dataset_id {
        println!("  Top HF Data:  {ds}");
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

fn run_probe(pool: &ProviderPool) {
    println!("==========================================================================");
    println!("  SWARM SORT v0.4 — Provider Connectivity Probe (Token Harbor + NVIDIA NIM)");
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
    let mut rng = Rng::new(args.seed);
    println!(
        "Loaded Transformer LM: {} (params={})",
        lm.architecture_summary(),
        lm.param_count()
    );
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
        "  SWARM SORT v0.4 — Native {} Builder (Hybrid Elemental Swarm)",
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
    println!("  SWARM SORT v0.4 — Native Causal Transformer LM Builder (Pure Rust)");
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
        "  SWARM SORT v0.4 — Code-Synthesizing AI Model Factory ({})",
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
        CommandMode::Predict => run_predict(&args),
        CommandMode::Generate => run_generate(&args),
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
            let fetched = if let Some(ds_id) = &args.hf_dataset {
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
                if let Some(ds_id) = &args.hf_dataset {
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

            // Determine blueprint first so we know whether auto-data should fetch Tabular CSV or Text Corpus.
            let mut resolved_data = args.data_path.clone();
            if let Some(req) = &req_text {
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

                let needed_kind = match bp.plan {
                    ResolvedPlan::NativeTransformerLm { .. } => DatasetDownloadKind::TextCorpus,
                    _ => DatasetDownloadKind::TabularCsv,
                };

                if resolved_data.is_none() {
                    if let Some(ds_id) = &args.hf_dataset {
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
                }
            } else if args.arch == RequestedArch::TransformerLm {
                if resolved_data.is_none() {
                    if let Some(ds_id) = &args.hf_dataset {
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
                if resolved_data.is_none() {
                    if let Some(ds_id) = &args.hf_dataset {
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
