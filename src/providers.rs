//! Zero-dependency multi-provider LLM client & telemetry router for Swarm Sort.
//!
//! Supports:
//! - Token Harbor (`https://tokenharbor.ai/v1`, key: `TOKEN_HARBOR_API_KEY`)
//!   Models: `mimo-v2.6-flash:free`, `deepseek-v4.1-flash:free`, `qwen3.8-27b`, `inkling-2-small`
//! - NVIDIA NIM (`https://integrate.api.nvidia.com/v1`, key: `NVIDIA_NIM_API_KEY` or `NVIDIA_API_KEY`)
//!   Models: Nemotron, Kimi-K3.1-Pro, DeepSeek-R1, Qwen Coder, Llama 3.3 (all env-configurable)
//! - Local TCB (`local-tcb`): deterministic Rust engine always available as zero-latency fallback
//!
//! Security:
//! - API keys are read exclusively from process environment (or gitignored `.env`).
//! - Keys are passed to `curl` via stdin (`--config -`), never on the command line.
//! - Keys are never printed or written into logs/exports.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProviderId {
    TokenHarbor,
    NvidiaNim,
    LocalTcb,
}

impl ProviderId {
    pub fn name(self) -> &'static str {
        match self {
            Self::TokenHarbor => "token-harbor",
            Self::NvidiaNim => "nvidia-nim",
            Self::LocalTcb => "local-tcb",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRoute {
    pub provider: ProviderId,
    pub model: String,
}

impl ModelRoute {
    pub fn new(provider: ProviderId, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }

    pub fn local() -> Self {
        Self {
            provider: ProviderId::LocalTcb,
            model: "rust-tcb-v1".to_string(),
        }
    }

    pub fn label(&self) -> String {
        format!("{}/{}", self.provider.name(), self.model)
    }
}

#[derive(Clone, Debug)]
pub struct ProviderEndpoint {
    pub provider: ProviderId,
    pub base_url: String,
    api_key: Option<String>,
}

impl ProviderEndpoint {
    pub fn is_configured(&self) -> bool {
        self.api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
    }

    pub fn key_status(&self) -> &'static str {
        if self.is_configured() {
            "configured"
        } else {
            "not set"
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RouteStats {
    pub calls: usize,
    pub successes: usize,
    pub failures: usize,
    pub rate_limits: usize,
    pub total_latency_ms: u64,
}

impl RouteStats {
    pub fn avg_latency_ms(&self) -> u64 {
        if self.calls == 0 {
            0
        } else {
            self.total_latency_ms / self.calls as u64
        }
    }
}

#[derive(Clone, Debug)]
pub struct LlmResponse {
    pub route_used: ModelRoute,
    pub content: String,
    pub latency_ms: u64,
}

#[derive(Clone, Debug)]
pub struct ProbeReport {
    pub provider: ProviderId,
    pub base_url: String,
    pub configured: bool,
    pub reachable: bool,
    pub http_status: u16,
    pub latency_ms: u64,
    pub sample_models: Vec<String>,
    pub error: Option<String>,
}

/// Loads `KEY=VALUE` entries from a local `.env` file if present, without overwriting
/// variables already set in the shell environment.
pub fn load_dotenv_if_present(path: &Path) {
    let Ok(contents) = fs::read_to_string(path) else {
        return;
    };
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line).trim();
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if !key.is_empty() && !val.is_empty() && env::var_os(key).is_none() {
                // SAFETY: called once during single-threaded CLI startup before worker threads spawn.
                unsafe {
                    env::set_var(key, val);
                }
            }
        }
    }
}

pub struct ProviderPool {
    pub token_harbor: ProviderEndpoint,
    pub nvidia_nim: ProviderEndpoint,
    pub timeout_secs: u64,
    pub llm_enabled: bool,
    /// Optional cap on live cloud LLM calls per run (None = unlimited).
    pub max_llm_calls: Option<usize>,
    used_llm_calls: AtomicUsize,
    /// Tracks failed providers (401/403) so invalid keys fail fast.
    tripped_providers: Mutex<HashMap<ProviderId, String>>,
    /// Tracks individual unavailable routes (402 plan restriction, 404 not found, timeout)
    /// without blocking other working models on the same provider.
    tripped_routes: Mutex<HashMap<String, String>>,
    telemetry: Mutex<HashMap<String, RouteStats>>,
}

impl ProviderPool {
    pub fn from_env(llm_enabled: bool, max_llm_calls: Option<usize>, timeout_secs: u64) -> Self {
        let th_url = env::var("TOKEN_HARBOR_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://tokenharbor.ai/v1".to_string());
        let th_key = env::var("TOKEN_HARBOR_API_KEY")
            .ok()
            .or_else(|| env::var("TH_API_KEY").ok())
            .filter(|s| !s.trim().is_empty());

        let nim_url = env::var("NVIDIA_NIM_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://integrate.api.nvidia.com/v1".to_string());
        let nim_key = env::var("NVIDIA_NIM_API_KEY")
            .ok()
            .or_else(|| env::var("NVIDIA_API_KEY").ok())
            .filter(|s| !s.trim().is_empty());

        Self {
            token_harbor: ProviderEndpoint {
                provider: ProviderId::TokenHarbor,
                base_url: th_url.trim_end_matches('/').to_string(),
                api_key: th_key,
            },
            nvidia_nim: ProviderEndpoint {
                provider: ProviderId::NvidiaNim,
                base_url: nim_url.trim_end_matches('/').to_string(),
                api_key: nim_key,
            },
            timeout_secs: timeout_secs.max(3),
            llm_enabled,
            max_llm_calls,
            used_llm_calls: AtomicUsize::new(0),
            tripped_providers: Mutex::new(HashMap::new()),
            tripped_routes: Mutex::new(HashMap::new()),
            telemetry: Mutex::new(HashMap::new()),
        }
    }

    pub fn has_any_cloud_key(&self) -> bool {
        self.token_harbor.is_configured() || self.nvidia_nim.is_configured()
    }

    pub fn is_provider_available(&self, provider: ProviderId) -> bool {
        match provider {
            ProviderId::LocalTcb => true,
            ProviderId::TokenHarbor => {
                self.token_harbor.is_configured() && !self.is_tripped(ProviderId::TokenHarbor)
            }
            ProviderId::NvidiaNim => {
                self.nvidia_nim.is_configured() && !self.is_tripped(ProviderId::NvidiaNim)
            }
        }
    }

    fn is_tripped(&self, provider: ProviderId) -> bool {
        self.tripped_providers
            .lock()
            .map(|m| m.contains_key(&provider))
            .unwrap_or(false)
    }

    fn is_route_tripped(&self, route: &ModelRoute) -> bool {
        self.tripped_routes
            .lock()
            .map(|m| m.contains_key(&route.label()))
            .unwrap_or(false)
    }

    fn trip_provider(&self, provider: ProviderId, reason: String) {
        if let Ok(mut m) = self.tripped_providers.lock() {
            m.entry(provider).or_insert(reason);
        }
    }

    fn trip_route(&self, route: &ModelRoute, reason: String) {
        if let Ok(mut m) = self.tripped_routes.lock() {
            m.entry(route.label()).or_insert(reason);
        }
    }

    pub fn tripped_reasons(&self) -> Vec<(ProviderId, String)> {
        let mut out: Vec<(ProviderId, String)> = self
            .tripped_providers
            .lock()
            .map(|m| m.iter().map(|(&k, v)| (k, v.clone())).collect())
            .unwrap_or_default();
        if let Ok(rm) = self.tripped_routes.lock() {
            for (route_label, reason) in rm.iter() {
                let prov = if route_label.starts_with("token-harbor") {
                    ProviderId::TokenHarbor
                } else if route_label.starts_with("nvidia-nim") {
                    ProviderId::NvidiaNim
                } else {
                    ProviderId::LocalTcb
                };
                out.push((prov, format!("{route_label}: {reason}")));
            }
        }
        out
    }

    fn endpoint(&self, provider: ProviderId) -> Option<&ProviderEndpoint> {
        match provider {
            ProviderId::TokenHarbor => Some(&self.token_harbor),
            ProviderId::NvidiaNim => Some(&self.nvidia_nim),
            ProviderId::LocalTcb => None,
        }
    }

    fn record_telemetry(&self, route: &ModelRoute, ok: bool, rate_limited: bool, latency_ms: u64) {
        if let Ok(mut map) = self.telemetry.lock() {
            let entry = map.entry(route.label()).or_default();
            entry.calls += 1;
            if ok {
                entry.successes += 1;
            } else {
                entry.failures += 1;
            }
            if rate_limited {
                entry.rate_limits += 1;
            }
            entry.total_latency_ms += latency_ms;
        }
    }

    pub fn telemetry_snapshot(&self) -> Vec<(String, RouteStats)> {
        let mut rows: Vec<(String, RouteStats)> = self
            .telemetry
            .lock()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        rows.sort_by(|a, b| b.1.calls.cmp(&a.1.calls).then_with(|| a.0.cmp(&b.0)));
        rows
    }

    /// Tries an agent's ordered fallback routes (Token Harbor <-> NVIDIA NIM).
    /// Returns `None` if LLM calls are disabled, budget is reached, or all cloud routes fail
    /// (in which case the caller cleanly falls back to `LocalTcb`).
    pub fn request_with_failover(
        &self,
        routes: &[ModelRoute],
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: usize,
        temperature: f64,
    ) -> Option<LlmResponse> {
        if !self.llm_enabled || !self.has_any_cloud_key() {
            return None;
        }

        // Atomically reserve a budget slot if a live call cap is configured.
        if let Some(cap) = self.max_llm_calls {
            let prev = self.used_llm_calls.fetch_add(1, Ordering::SeqCst);
            if prev >= cap {
                self.used_llm_calls.fetch_sub(1, Ordering::SeqCst);
                return None;
            }
        }

        for route in routes {
            if route.provider == ProviderId::LocalTcb {
                break;
            }
            if !self.is_provider_available(route.provider) || self.is_route_tripped(route) {
                continue;
            }
            let Some(ep) = self.endpoint(route.provider) else {
                continue;
            };
            let Some(api_key) = ep.api_key.as_deref() else {
                continue;
            };

            let t0 = Instant::now();
            match call_openai_chat(
                route.provider,
                &ep.base_url,
                api_key,
                &route.model,
                system_prompt,
                user_prompt,
                max_tokens,
                temperature,
                self.timeout_secs,
            ) {
                Ok(content) => {
                    let ms = t0.elapsed().as_millis() as u64;
                    self.record_telemetry(route, true, false, ms);
                    return Some(LlmResponse {
                        route_used: route.clone(),
                        content,
                        latency_ms: ms,
                    });
                }
                Err(CallError::Http { status, detail }) => {
                    let ms = t0.elapsed().as_millis() as u64;
                    let is_rl = status == 429;
                    self.record_telemetry(route, false, is_rl, ms);
                    if status == 401 || status == 403 {
                        self.trip_provider(
                            route.provider,
                            format!("HTTP {status} auth error ({detail})"),
                        );
                    } else if status == 402 || status == 404 {
                        self.trip_route(route, format!("HTTP {status} ({detail})"));
                    }
                    // Continue to next route in failover chain (second provider or alt model).
                }
                Err(CallError::Transport(msg)) => {
                    let ms = t0.elapsed().as_millis() as u64;
                    self.record_telemetry(route, false, false, ms);
                    // Trip just this model route on timeout; trip whole provider on DNS/refused.
                    if msg.contains("Could not resolve") || msg.contains("Failed to connect") {
                        self.trip_provider(route.provider, format!("transport error: {msg}"));
                    } else {
                        self.trip_route(route, format!("transport timeout/error: {msg}"));
                    }
                }
                Err(CallError::Parse(_)) => {
                    let ms = t0.elapsed().as_millis() as u64;
                    self.record_telemetry(route, false, false, ms);
                }
            }
        }

        None
    }

    /// Probes both Token Harbor and NVIDIA NIM `/models` endpoints to verify keys & live models.
    pub fn probe_all(&self) -> Vec<ProbeReport> {
        vec![
            probe_endpoint(&self.token_harbor, self.timeout_secs),
            probe_endpoint(&self.nvidia_nim, self.timeout_secs),
        ]
    }
}

enum CallError {
    Http { status: u16, detail: String },
    Transport(String),
    Parse(String),
}

fn needs_disable_thinking_kwargs(provider: ProviderId, model: &str) -> bool {
    provider == ProviderId::NvidiaNim
        && (model.contains("nemotron-3") || model.contains("kimi-k3"))
}

#[allow(clippy::too_many_arguments)]
fn call_openai_chat(
    provider: ProviderId,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
    temperature: f64,
    timeout_secs: u64,
) -> Result<String, CallError> {
    let url = format!("{base_url}/chat/completions");
    let extra_kwargs = if needs_disable_thinking_kwargs(provider, model) {
        ",\"chat_template_kwargs\":{\"enable_thinking\":false}"
    } else {
        ""
    };
    let body = format!(
        "{{\"model\":\"{}\",\"temperature\":{:.2},\"max_tokens\":{}{},\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
        json_escape(model),
        temperature,
        max_tokens,
        extra_kwargs,
        json_escape(system_prompt),
        json_escape(user_prompt),
    );

    let (status, response_body) = curl_request("POST", &url, api_key, Some(&body), timeout_secs)?;
    if !(200..300).contains(&status) {
        let snippet: String = response_body.chars().take(180).collect();
        return Err(CallError::Http {
            status,
            detail: snippet,
        });
    }

    extract_chat_content(&response_body)
        .ok_or_else(|| CallError::Parse("missing choices[0].message.content".to_string()))
}

fn probe_endpoint(ep: &ProviderEndpoint, timeout_secs: u64) -> ProbeReport {
    let Some(api_key) = ep.api_key.as_deref() else {
        return ProbeReport {
            provider: ep.provider,
            base_url: ep.base_url.clone(),
            configured: false,
            reachable: false,
            http_status: 0,
            latency_ms: 0,
            sample_models: Vec::new(),
            error: Some("API key environment variable not set".to_string()),
        };
    };

    let url = format!("{}/models", ep.base_url);
    let t0 = Instant::now();
    match curl_request("GET", &url, api_key, None, timeout_secs) {
        Ok((status, body)) => {
            let latency_ms = t0.elapsed().as_millis() as u64;
            if (200..300).contains(&status) {
                let mut models = extract_all_json_strings_for_key(&body, "id");
                models.truncate(12);
                ProbeReport {
                    provider: ep.provider,
                    base_url: ep.base_url.clone(),
                    configured: true,
                    reachable: true,
                    http_status: status,
                    latency_ms,
                    sample_models: models,
                    error: None,
                }
            } else {
                ProbeReport {
                    provider: ep.provider,
                    base_url: ep.base_url.clone(),
                    configured: true,
                    reachable: false,
                    http_status: status,
                    latency_ms,
                    sample_models: Vec::new(),
                    error: Some(body.chars().take(180).collect()),
                }
            }
        }
        Err(CallError::Transport(e)) => ProbeReport {
            provider: ep.provider,
            base_url: ep.base_url.clone(),
            configured: true,
            reachable: false,
            http_status: 0,
            latency_ms: t0.elapsed().as_millis() as u64,
            sample_models: Vec::new(),
            error: Some(e),
        },
        Err(CallError::Http { status, detail }) => ProbeReport {
            provider: ep.provider,
            base_url: ep.base_url.clone(),
            configured: true,
            reachable: false,
            http_status: status,
            latency_ms: t0.elapsed().as_millis() as u64,
            sample_models: Vec::new(),
            error: Some(detail),
        },
        Err(CallError::Parse(e)) => ProbeReport {
            provider: ep.provider,
            base_url: ep.base_url.clone(),
            configured: true,
            reachable: false,
            http_status: 0,
            latency_ms: t0.elapsed().as_millis() as u64,
            sample_models: Vec::new(),
            error: Some(e),
        },
    }
}

/// Invokes system `curl` with headers passed over stdin (`--config -`) so bearer keys
/// never appear in OS command-line arguments.
fn curl_request(
    method: &str,
    url: &str,
    api_key: &str,
    json_body: Option<&str>,
    timeout_secs: u64,
) -> Result<(u16, String), CallError> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "--max-time",
        &timeout_secs.to_string(),
        "-X",
        method,
        "-w",
        "\n%{http_code}",
        "--config",
        "-",
        "--",
        url,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| CallError::Transport(format!("failed to spawn curl: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        let mut cfg = format!(
            "header = \"Authorization: Bearer {}\"\nheader = \"Accept: application/json\"\n",
            curl_config_escape(api_key)
        );
        if let Some(body) = json_body {
            cfg.push_str("header = \"Content-Type: application/json\"\n");
            cfg.push_str(&format!("data-raw = \"{}\"\n", curl_config_escape(body)));
        }
        stdin
            .write_all(cfg.as_bytes())
            .map_err(|e| CallError::Transport(format!("failed writing curl config: {e}")))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| CallError::Transport(format!("curl wait error: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(CallError::Transport(if stderr.is_empty() {
            format!("curl exited with status {}", output.status)
        } else {
            stderr
        }));
    }

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let (body, code_str) = stdout
        .rsplit_once('\n')
        .unwrap_or(("", stdout.trim()));
    let status = code_str.trim().parse::<u16>().unwrap_or(0);
    Ok((status, body.to_string()))
}

fn curl_config_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            other => out.push(other),
        }
    }
    out
}

/// Extracts `choices[0].message.content` (or falls back to `reasoning_content`) from an OpenAI-compatible JSON response.
pub fn extract_chat_content(raw_json: &str) -> Option<String> {
    let start = raw_json.find("\"choices\"")?;
    let after_choices = &raw_json[start..];
    let msg_pos = after_choices.find("\"message\"")?;
    let after_msg = &after_choices[msg_pos..];
    extract_json_string_for_key(after_msg, "content")
        .filter(|s| !s.trim().is_empty())
        .or_else(|| extract_json_string_for_key(after_msg, "reasoning_content"))
}

/// Extracts the first JSON string value associated with `"key": "..."`.
pub fn extract_json_string_for_key(json: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with('"') {
                return parse_json_string(val).map(|(s, _)| s);
            }
        }
        search_from = abs;
    }
    None
}

/// Extracts the first JSON number value associated with `"key": <num>`.
pub fn extract_json_number_for_key(json: &str, key: &str) -> Option<f64> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            let end = val
                .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
                .unwrap_or(val.len());
            if end > 0 {
                if let Ok(num) = val[..end].parse::<f64>() {
                    if num.is_finite() {
                        return Some(num);
                    }
                }
            }
        }
        search_from = abs;
    }
    None
}

/// Extracts the first JSON boolean value associated with `"key": true|false`.
pub fn extract_json_bool_for_key(json: &str, key: &str) -> Option<bool> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with("true") {
                return Some(true);
            }
            if val.starts_with("false") {
                return Some(false);
            }
        }
        search_from = abs;
    }
    None
}

pub fn extract_all_json_strings_for_key(json: &str, key: &str) -> Vec<String> {
    let mut results = Vec::new();
    let pattern = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with('"') {
                if let Some((s, consumed)) = parse_json_string(val) {
                    results.push(s);
                    let offset = val.as_ptr() as usize - json.as_ptr() as usize;
                    search_from = offset + consumed;
                    continue;
                }
            }
        }
        search_from = abs;
    }
    results
}

fn parse_json_string(input: &str) -> Option<(String, usize)> {
    let mut chars = input.char_indices();
    let (_, first) = chars.next()?;
    if first != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, idx + 1)),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            hex.push(chars.next()?.1);
                        }
                        if let Ok(code) = u32::from_str_radix(&hex, 16) {
                            if let Some(decoded) = char::from_u32(code) {
                                out.push(decoded);
                            }
                        }
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_chat_completion_with_escaped_json() {
        let payload = r#"{
            "id": "chatcmpl-123",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "{\"action\":\"grow_depth\",\"layer_idx\":0,\"activation\":\"gelu\",\"reason\":\"L0\\nunder-depth\"}"
                }
            }]
        }"#;
        let content = extract_chat_content(payload).expect("should extract content");
        assert_eq!(
            extract_json_string_for_key(&content, "action").as_deref(),
            Some("grow_depth")
        );
        assert_eq!(
            extract_json_number_for_key(&content, "layer_idx"),
            Some(0.0)
        );
        assert_eq!(
            extract_json_string_for_key(&content, "activation").as_deref(),
            Some("gelu")
        );
    }

    #[test]
    fn extracts_model_ids_from_models_list() {
        let payload = r#"{"data":[{"id":"mimo-v2.6-flash:free"},{"id":"deepseek-v4.1-flash:free"},{"id":"inkling-2-small"}]}"#;
        let ids = extract_all_json_strings_for_key(payload, "id");
        assert_eq!(
            ids,
            vec!["mimo-v2.6-flash:free", "deepseek-v4.1-flash:free", "inkling-2-small"]
        );
    }

    #[test]
    fn nim_fast_json_kwargs_applies_to_nemotron3_and_kimi_k3() {
        assert!(needs_disable_thinking_kwargs(
            ProviderId::NvidiaNim,
            "nvidia/nemotron-3-ultra-550b-a55b"
        ));
        assert!(needs_disable_thinking_kwargs(
            ProviderId::NvidiaNim,
            "moonshotai/kimi-k3.1-pro"
        ));
        assert!(!needs_disable_thinking_kwargs(
            ProviderId::TokenHarbor,
            "moonshotai/kimi-k3.1-pro"
        ));
        assert!(!needs_disable_thinking_kwargs(
            ProviderId::NvidiaNim,
            "meta/llama-3.3-70b-instruct"
        ));

        // Verify reasoning_content fallback remains intact when content is empty.
        let reasoning_only = r#"{"choices":[{"message":{"role":"assistant","content":"","reasoning_content":"{\"action\":\"bit_refine\"}"}}]}"#;
        let extracted = extract_chat_content(reasoning_only).expect("reasoning fallback");
        assert_eq!(
            extract_json_string_for_key(&extracted, "action").as_deref(),
            Some("bit_refine")
        );
    }
}
