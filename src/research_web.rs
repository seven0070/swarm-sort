//! Live World Research Stage (`v0.5`):
//! Fetches real, up-to-date public research in parallel across:
//!   - arXiv API (`export.arxiv.org`) — recent papers, dates, authors, abstracts
//!   - Hugging Face Hub API (`huggingface.co/api/models` & `/api/datasets`) — SOTA models & datasets
//!   - GitHub Search API (`api.github.com/search/repositories`) — top open-source implementations
//!   - Kaggle Datasets CLI (`kaggle datasets list`) — public ML datasets ready for GPU mounting
//!
//! Then distills findings via `argon` (Researcher) / `hydrogen` (Auditor) on NVIDIA NIM or
//! Token Harbor (with deterministic Local TCB fallback) into a structured `ResearchDossier`
//! that directly informs the Blueprint Planner (`neon`), Swarm Sort pairs, Code Factory, and Kaggle GPU Bridge.

use std::process::Command;
use std::thread;

use crate::data_hub::{search_kaggle_datasets, KaggleDatasetInfo};
use crate::model::split_top_level_objects;
use crate::providers::{
    extract_json_number_for_key, extract_json_string_for_key, json_escape, ProviderPool,
};
use crate::roster::{RosterMode, SwarmRoster};

#[derive(Clone, Debug)]
pub struct ArxivPaper {
    pub title: String,
    pub published: String,
    pub url: String,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct HfModelInfo {
    pub id: String,
    pub pipeline_tag: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Clone, Debug)]
pub struct HfDatasetInfo {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Clone, Debug)]
pub struct GithubRepoInfo {
    pub full_name: String,
    pub stars: u64,
    pub description: String,
    pub url: String,
}

#[derive(Clone, Debug)]
pub struct ResearchDossier {
    pub request: String,
    pub query_used: String,
    pub papers: Vec<ArxivPaper>,
    pub hf_models: Vec<HfModelInfo>,
    pub hf_datasets: Vec<HfDatasetInfo>,
    pub kaggle_datasets: Vec<KaggleDatasetInfo>,
    pub github_repos: Vec<GithubRepoInfo>,
    pub distilled_by: String,
    pub key_insights: Vec<String>,
    pub recommended_arch: Option<String>,
    pub recommended_dataset_id: Option<String>,
}

impl ResearchDossier {
    /// Compact summary injected into `neon` Blueprint Planner, Swarm Sort pair prompts, and Kaggle GPU rounds.
    pub fn prompt_brief(&self) -> String {
        let mut parts = Vec::new();
        if !self.papers.is_empty() {
            let titles: Vec<String> = self
                .papers
                .iter()
                .take(3)
                .map(|p| format!("{} ({})", truncate_chars(&p.title, 70), truncate_chars(&p.published, 10)))
                .collect();
            parts.push(format!("arXiv=[{}]", titles.join("; ")));
        }
        if !self.hf_models.is_empty() {
            let ms: Vec<String> = self
                .hf_models
                .iter()
                .take(3)
                .map(|m| format!("{}({})", m.id, m.pipeline_tag))
                .collect();
            parts.push(format!("HF_models=[{}]", ms.join(", ")));
        }
        if !self.kaggle_datasets.is_empty() {
            let ks: Vec<String> = self
                .kaggle_datasets
                .iter()
                .take(3)
                .map(|k| format!("{}({}dl)", k.ref_id, k.downloads))
                .collect();
            parts.push(format!("Kaggle_data=[{}]", ks.join(", ")));
        }
        if !self.github_repos.is_empty() {
            let rs: Vec<String> = self
                .github_repos
                .iter()
                .take(2)
                .map(|r| format!("{}({}*)", r.full_name, r.stars))
                .collect();
            parts.push(format!("GitHub=[{}]", rs.join(", ")));
        }
        if !self.key_insights.is_empty() {
            parts.push(format!("insights=[{}]", self.key_insights.join("; ")));
        }
        truncate_chars(&parts.join(" | "), 720)
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"request\": \"{}\",\n", json_escape(&self.request)));
        out.push_str(&format!("  \"query_used\": \"{}\",\n", json_escape(&self.query_used)));
        out.push_str(&format!("  \"distilled_by\": \"{}\",\n", json_escape(&self.distilled_by)));
        out.push_str(&format!(
            "  \"recommended_arch\": {},\n",
            opt_json_str(self.recommended_arch.as_deref())
        ));
        out.push_str(&format!(
            "  \"recommended_dataset_id\": {},\n",
            opt_json_str(self.recommended_dataset_id.as_deref())
        ));
        out.push_str("  \"key_insights\": [\n");
        for (i, ins) in self.key_insights.iter().enumerate() {
            let c = if i + 1 < self.key_insights.len() { "," } else { "" };
            out.push_str(&format!("    \"{}\"{c}\n", json_escape(ins)));
        }
        out.push_str("  ],\n");

        out.push_str("  \"papers\": [\n");
        for (i, p) in self.papers.iter().enumerate() {
            let c = if i + 1 < self.papers.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"title\":\"{}\",\"published\":\"{}\",\"url\":\"{}\",\"summary\":\"{}\"}}{c}\n",
                json_escape(&p.title),
                json_escape(&p.published),
                json_escape(&p.url),
                json_escape(&p.summary)
            ));
        }
        out.push_str("  ],\n");

        out.push_str("  \"hf_models\": [\n");
        for (i, m) in self.hf_models.iter().enumerate() {
            let c = if i + 1 < self.hf_models.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"id\":\"{}\",\"pipeline_tag\":\"{}\",\"downloads\":{},\"likes\":{}}}{c}\n",
                json_escape(&m.id),
                json_escape(&m.pipeline_tag),
                m.downloads,
                m.likes
            ));
        }
        out.push_str("  ],\n");

        out.push_str("  \"hf_datasets\": [\n");
        for (i, d) in self.hf_datasets.iter().enumerate() {
            let c = if i + 1 < self.hf_datasets.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"id\":\"{}\",\"downloads\":{},\"likes\":{}}}{c}\n",
                json_escape(&d.id),
                d.downloads,
                d.likes
            ));
        }
        out.push_str("  ],\n");

        out.push_str("  \"kaggle_datasets\": [\n");
        for (i, k) in self.kaggle_datasets.iter().enumerate() {
            let c = if i + 1 < self.kaggle_datasets.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"ref\":\"{}\",\"title\":\"{}\",\"size_bytes\":{},\"downloads\":{},\"votes\":{},\"usability\":{:.3}}}{c}\n",
                json_escape(&k.ref_id),
                json_escape(&k.title),
                k.size_bytes,
                k.downloads,
                k.votes,
                k.usability
            ));
        }
        out.push_str("  ],\n");

        out.push_str("  \"github_repos\": [\n");
        for (i, r) in self.github_repos.iter().enumerate() {
            let c = if i + 1 < self.github_repos.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"full_name\":\"{}\",\"stars\":{},\"url\":\"{}\",\"description\":\"{}\"}}{c}\n",
                json_escape(&r.full_name),
                r.stars,
                json_escape(&r.url),
                json_escape(&r.description)
            ));
        }
        out.push_str("  ]\n}\n");
        out
    }
}

/// Runs the parallel Live World Research Stage across arXiv, Hugging Face Hub, GitHub,
/// and Kaggle Datasets, then distills findings through `argon` (Researcher) with instant Local TCB fallback.
pub fn run_live_research(request: &str, pool: &ProviderPool, timeout_secs: u64) -> ResearchDossier {
    let query = extract_research_query(request);
    // Hugging Face & Kaggle search use stricter matching, so top 2 domain keywords give far richer hits.
    let hf_query: String = query
        .split_whitespace()
        .filter(|w| !matches!(*w, "moe" | "mlp" | "conv1d" | "neural" | "architecture" | "kaggle" | "gpu"))
        .take(2)
        .collect::<Vec<_>>()
        .join(" ");
    let hf_query = if hf_query.is_empty() {
        query.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
    } else {
        hf_query
    };
    let t = timeout_secs.clamp(4, 20);

    let (papers, hf_models, hf_datasets, kaggle_datasets, github_repos) = thread::scope(|scope| {
        let q1 = query.clone();
        let q2 = hf_query.clone();
        let q3 = hf_query.clone();
        let q4 = hf_query.clone();
        let q5 = hf_query.clone();
        let skip_kaggle = crate::spec::is_btc_pow_request(request)
            || crate::spec::is_btc_pow_request(&q4)
            || crate::spec::is_autonomous_evolution_request(request);
        let h_arxiv = scope.spawn(move || fetch_arxiv_papers(&q1, 5, t).unwrap_or_default());
        let h_hfm = scope.spawn(move || fetch_hf_models(&q2, 5, t).unwrap_or_default());
        let h_hfd = scope.spawn(move || fetch_hf_datasets(&q3, 8, t).unwrap_or_default());
        let h_kgd = scope.spawn(move || {
            if skip_kaggle {
                Vec::new()
            } else {
                search_kaggle_datasets(&q4, None, 5).unwrap_or_default()
            }
        });
        let h_gh = scope.spawn(move || fetch_github_repos(&q5, 5, t).unwrap_or_default());
        (
            h_arxiv.join().unwrap_or_default(),
            h_hfm.join().unwrap_or_default(),
            h_hfd.join().unwrap_or_default(),
            h_kgd.join().unwrap_or_default(),
            h_gh.join().unwrap_or_default(),
        )
    });

    let mut dossier = ResearchDossier {
        request: request.to_string(),
        query_used: query,
        papers,
        hf_models,
        hf_datasets,
        kaggle_datasets,
        github_repos,
        distilled_by: "local-tcb".to_string(),
        key_insights: Vec::new(),
        recommended_arch: None,
        recommended_dataset_id: None,
    };

    distill_research_dossier(&mut dossier, pool);
    dossier
}

/// Distills fetched arXiv/HF/GitHub/Kaggle findings via `argon` (Bit/Deep Researcher) on NVIDIA NIM
/// or Token Harbor, falling back to deterministic extraction when offline.
fn distill_research_dossier(dossier: &mut ResearchDossier, pool: &ProviderPool) {
    // Deterministic baseline insights always computed first.
    let mut local_insights = Vec::new();
    if let Some(top_paper) = dossier.papers.first() {
        local_insights.push(format!(
            "Top arXiv paper ({}): {}",
            truncate_chars(&top_paper.published, 10),
            truncate_chars(&top_paper.title, 90)
        ));
    }
    if let Some(top_model) = dossier.hf_models.first() {
        local_insights.push(format!(
            "Top HF model: {} ({} downloads, task={})",
            top_model.id, top_model.downloads, top_model.pipeline_tag
        ));
    }
    if let Some(top_k) = dossier.kaggle_datasets.first() {
        local_insights.push(format!(
            "Top Kaggle dataset: {} ({} downloads, usability={:.2})",
            top_k.ref_id, top_k.downloads, top_k.usability
        ));
    }
    if let Some(top_repo) = dossier.github_repos.first() {
        local_insights.push(format!(
            "Top GitHub repo: {} ({} stars)",
            top_repo.full_name, top_repo.stars
        ));
    }
    if let Some(top_ds) = dossier.hf_datasets.first() {
        dossier.recommended_dataset_id = Some(top_ds.id.clone());
    } else if let Some(top_k) = dossier.kaggle_datasets.first() {
        dossier.recommended_dataset_id = Some(top_k.ref_id.clone());
    }

    if pool.llm_enabled
        && pool.has_any_cloud_key()
        && (!dossier.papers.is_empty()
            || !dossier.hf_models.is_empty()
            || !dossier.kaggle_datasets.is_empty()
            || !dossier.github_repos.is_empty())
    {
        let roster = SwarmRoster::build(RosterMode::Core4, 4, 4, 4);
        // Agent index 2 is `argon` (BitResearcher).
        let argon = &roster.agents[2];
        let sys = "You are 'argon', Swarm Sort Lead Researcher. Distill live arXiv papers, Hugging Face models/datasets, and GitHub repos into concrete architectural guidance for building the user's AI model.\n\
                   Reply ONLY with compact JSON:\n\
                   {\"recommended_arch\":\"mlp|moe|conv1d|transformer\",\"insight_1\":\"short\",\"insight_2\":\"short\",\"insight_3\":\"short\"}";

        let paper_list: String = dossier
            .papers
            .iter()
            .take(4)
            .map(|p| {
                format!(
                    "- {} ({}): {}",
                    truncate_chars(&p.title, 80),
                    truncate_chars(&p.published, 10),
                    truncate_chars(&p.summary, 140)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let model_list: String = dossier
            .hf_models
            .iter()
            .take(4)
            .map(|m| format!("- {} ({}, {} dl)", m.id, m.pipeline_tag, m.downloads))
            .collect::<Vec<_>>()
            .join("\n");
        let repo_list: String = dossier
            .github_repos
            .iter()
            .take(3)
            .map(|r| {
                format!(
                    "- {} ({}*): {}",
                    r.full_name,
                    r.stars,
                    truncate_chars(&r.description, 90)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        let usr = format!(
            "USER REQUEST: \"{}\"\nARXIV:\n{}\nHF MODELS:\n{}\nGITHUB:\n{}",
            dossier.request, paper_list, model_list, repo_list
        );

        if let Some(resp) = pool.request_with_failover(&argon.routes, sys, &usr, 320, 0.2) {
            let mut distilled = Vec::new();
            for k in ["insight_1", "insight_2", "insight_3"] {
                if let Some(val) = extract_json_string_for_key(&resp.content, k) {
                    if !val.trim().is_empty() {
                        distilled.push(val);
                    }
                }
            }
            if let Some(arch) = extract_json_string_for_key(&resp.content, "recommended_arch") {
                let low = arch.to_ascii_lowercase();
                if matches!(low.as_str(), "mlp" | "moe" | "conv1d" | "transformer") {
                    dossier.recommended_arch = Some(low);
                }
            }
            if !distilled.is_empty() {
                dossier.key_insights = distilled;
                dossier.distilled_by = format!("argon via {}", resp.route_used.label());
                return;
            }
        }
    }

    dossier.key_insights = local_insights;
}

/// Extracts clean, high-signal search keywords from a natural-language user request.
pub fn extract_research_query(request: &str) -> String {
    const STOP: &[&str] = &[
        "a", "an", "the", "for", "of", "to", "in", "on", "with", "and", "or", "by", "from",
        "build", "create", "make", "me", "my", "please", "want", "need", "model", "ai",
        "using", "that", "can", "into", "about", "like", "based", "tiny", "small", "fast",
        "rust", "python", "standalone", "codebase",
    ];
    let mut terms: Vec<String> = Vec::new();
    for raw in request.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_') {
        let w = raw.trim().to_ascii_lowercase();
        if w.len() < 2 || STOP.contains(&w.as_str()) {
            continue;
        }
        if !terms.contains(&w) {
            terms.push(w);
        }
        if terms.len() >= 6 {
            break;
        }
    }
    if terms.is_empty() {
        "neural network architecture".to_string()
    } else {
        terms.join(" ")
    }
}

pub fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

pub fn http_get_public(url: &str, timeout_secs: u64) -> Result<String, String> {
    let out = Command::new("curl")
        .args([
            "-sS",
            "-L",
            "--max-time",
            &timeout_secs.to_string(),
            "-A",
            "swarm-sort/0.4",
            "-w",
            "\n%{http_code}",
            "--",
            url,
        ])
        .output()
        .map_err(|e| format!("curl spawn error: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let (body, code_str) = stdout.rsplit_once('\n').unwrap_or(("", stdout.trim()));
    let code = code_str.trim().parse::<u16>().unwrap_or(0);
    if !(200..300).contains(&code) {
        return Err(format!("HTTP {code}"));
    }
    Ok(body.to_string())
}

pub fn fetch_arxiv_papers(query: &str, max_results: usize, timeout_secs: u64) -> Result<Vec<ArxivPaper>, String> {
    let encoded = url_encode(query);
    let url = format!(
        "https://export.arxiv.org/api/query?search_query=all:{encoded}&sortBy=relevance&sortOrder=descending&start=0&max_results={max_results}"
    );
    let xml = http_get_public(&url, timeout_secs)?;
    Ok(parse_arxiv_atom(&xml))
}

pub fn parse_arxiv_atom(xml: &str) -> Vec<ArxivPaper> {
    let mut papers = Vec::new();
    let mut pos = 0;
    while let Some(start) = xml[pos..].find("<entry>") {
        let entry_start = pos + start + "<entry>".len();
        let Some(end_rel) = xml[entry_start..].find("</entry>") else {
            break;
        };
        let entry = &xml[entry_start..entry_start + end_rel];
        let title = extract_xml_tag(entry, "title").map(collapse_ws).unwrap_or_default();
        let published = extract_xml_tag(entry, "published").map(collapse_ws).unwrap_or_default();
        let url = extract_xml_tag(entry, "id").map(collapse_ws).unwrap_or_default();
        let summary = extract_xml_tag(entry, "summary")
            .map(|s| truncate_chars(&collapse_ws(s), 220))
            .unwrap_or_default();
        if !title.is_empty() {
            papers.push(ArxivPaper {
                title,
                published,
                url,
                summary,
            });
        }
        pos = entry_start + end_rel + "</entry>".len();
    }
    papers
}

fn extract_xml_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let s = xml.find(&open)? + open.len();
    let e = xml[s..].find(&close)?;
    Some(&xml[s..s + e])
}

pub fn fetch_hf_models(query: &str, limit: usize, timeout_secs: u64) -> Result<Vec<HfModelInfo>, String> {
    let encoded = url_encode(query);
    let url = format!(
        "https://huggingface.co/api/models?search={encoded}&sort=downloads&direction=-1&limit={limit}"
    );
    let body = http_get_public(&url, timeout_secs)?;
    Ok(parse_hf_models_json(&body))
}

pub fn parse_hf_models_json(body: &str) -> Vec<HfModelInfo> {
    let mut out = Vec::new();
    let inner = body.trim().trim_start_matches('[').trim_end_matches(']');
    for obj in split_top_level_objects(inner) {
        let Some(id) = extract_json_string_for_key(obj, "id") else {
            continue;
        };
        let pipeline_tag = extract_json_string_for_key(obj, "pipeline_tag")
            .unwrap_or_else(|| "general".to_string());
        let downloads = extract_json_number_for_key(obj, "downloads").unwrap_or(0.0).max(0.0) as u64;
        let likes = extract_json_number_for_key(obj, "likes").unwrap_or(0.0).max(0.0) as u64;
        out.push(HfModelInfo {
            id,
            pipeline_tag,
            downloads,
            likes,
        });
    }
    out
}

pub fn fetch_hf_datasets(query: &str, limit: usize, timeout_secs: u64) -> Result<Vec<HfDatasetInfo>, String> {
    let encoded = url_encode(query);
    let url = format!(
        "https://huggingface.co/api/datasets?search={encoded}&sort=downloads&direction=-1&limit={limit}"
    );
    let body = http_get_public(&url, timeout_secs)?;
    Ok(parse_hf_datasets_json(&body))
}

pub fn parse_hf_datasets_json(body: &str) -> Vec<HfDatasetInfo> {
    let mut out = Vec::new();
    let inner = body.trim().trim_start_matches('[').trim_end_matches(']');
    for obj in split_top_level_objects(inner) {
        // Skip gated or disabled datasets so auto-loader only picks truly open datasets.
        if obj.contains("\"disabled\":true") || obj.contains("\"gated\":\"manual\"") || obj.contains("\"gated\":\"auto\"") {
            continue;
        }
        let Some(id) = extract_json_string_for_key(obj, "id") else {
            continue;
        };
        let downloads = extract_json_number_for_key(obj, "downloads").unwrap_or(0.0).max(0.0) as u64;
        let likes = extract_json_number_for_key(obj, "likes").unwrap_or(0.0).max(0.0) as u64;
        out.push(HfDatasetInfo {
            id,
            downloads,
            likes,
        });
    }
    out
}

pub fn fetch_github_repos(query: &str, limit: usize, timeout_secs: u64) -> Result<Vec<GithubRepoInfo>, String> {
    let encoded = url_encode(&format!("{query} machine learning"));
    let url = format!(
        "https://api.github.com/search/repositories?q={encoded}&sort=stars&per_page={limit}"
    );
    let body = http_get_public(&url, timeout_secs)?;
    Ok(parse_github_search_json(&body))
}

pub fn parse_github_search_json(body: &str) -> Vec<GithubRepoInfo> {
    let mut out = Vec::new();
    let Some(items_pos) = body.find("\"items\"") else {
        return out;
    };
    let after = &body[items_pos..];
    let Some(arr_start) = after.find('[') else {
        return out;
    };
    let slice = &after[arr_start + 1..];
    for obj in split_top_level_objects(slice) {
        let Some(full_name) = extract_json_string_for_key(obj, "full_name") else {
            continue;
        };
        let stars = extract_json_number_for_key(obj, "stargazers_count").unwrap_or(0.0).max(0.0) as u64;
        let description = extract_json_string_for_key(obj, "description").unwrap_or_default();
        let url = extract_json_string_for_key(obj, "html_url")
            .unwrap_or_else(|| format!("https://github.com/{full_name}"));
        out.push(GithubRepoInfo {
            full_name,
            stars,
            description: truncate_chars(&collapse_ws(&description), 140),
            url,
        });
    }
    out
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}...")
    } else {
        taken
    }
}

fn opt_json_str(v: Option<&str>) -> String {
    match v {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_clean_research_keywords() {
        let q = extract_research_query("Please build me a tiny MoE transformer for medical heart failure diagnosis");
        assert!(q.contains("moe"));
        assert!(q.contains("heart"));
        assert!(!q.contains("please"));
        assert!(!q.contains("build"));
    }

    #[test]
    fn parses_arxiv_atom_entries() {
        let xml = r#"<feed>
            <entry>
                <id>http://arxiv.org/abs/2501.00001v1</id>
                <published>2025-01-15T12:00:00Z</published>
                <title>Swarm  Routing  in  MoE</title>
                <summary>We propose pairwise routing for sparse experts.</summary>
            </entry>
        </feed>"#;
        let papers = parse_arxiv_atom(xml);
        assert_eq!(papers.len(), 1);
        assert_eq!(papers[0].title, "Swarm Routing in MoE");
        assert_eq!(papers[0].published, "2025-01-15T12:00:00Z");
    }

    #[test]
    fn parses_hf_datasets_skipping_gated_entries() {
        let body = r#"[
            {"id":"org/gated_ds","gated":"auto","downloads":999,"likes":5},
            {"id":"scikit-learn/iris","gated":false,"downloads":5000,"likes":42}
        ]"#;
        let ds = parse_hf_datasets_json(body);
        assert_eq!(ds.len(), 1);
        assert_eq!(ds[0].id, "scikit-learn/iris");
        assert_eq!(ds[0].downloads, 5000);
    }
}
