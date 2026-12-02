//! Operational Live Bitcoin Stratum v1 Pool Miner, 16-Lane Safe-Rust SIMD `SHA-256d` Kernel,
//! BIP-141 Full SegWit Mempool Block Assembler, & Honest Hardware Telemetry (`v4.0.0`).
//!
//! Pure zero-dependency, 100% safe (`#![forbid(unsafe_code)]`) `std`-only Rust module providing:
//! 1. **16-Lane Dual-Accumulator Safe-Rust SIMD `SHA-256d` Kernel** (`precomp3_h7_16lanes`,
//!    `mine_16lane_bip320_chunk`, `verify_16lane_bit_exact`): Chunk 0 midstate + 3-round Chunk 1
//!    invariant precomputation + Round-61 `H7` early-abort across `[u32; 16]` SoA lanes, arbitrary
//!    256-bit Stratum share targets, and sub-millisecond `AtomicBool` stale-work abort every
//!    4,096 hashes.
//! 2. **Real Linux Hardware Power Sensor Prober** (`HardwarePowerAudit`, `HardwarePowerProbe`):
//!    probes Intel RAPL (`/sys/class/powercap/intel-rapl*`), `hwmon` (`/sys/class/hwmon/*/power*_input`),
//!    and `power_supply` (`/sys/class/power_supply/*/power_now`), reads real OS user/sys CPU time
//!    from `/proc/self/stat` and peak RSS (`VmHWM`) from `/proc/self/status`, and strictly separates
//!    real hardware sensor joules/watts (`Option<f64>`) from clearly labeled unverified TDP models.
//! 3. **Real Local OpenSSL AVX2 Assembly Baseline** (`measure_local_openssl_sha256_baseline`):
//!    safely invokes `openssl speed -elapsed -seconds 1 sha256` with bounded timeout and converts
//!    single-buffer 64-byte and asymptotic throughput into equivalent 2-compression midstate
//!    `SHA-256d` MH/s for apples-to-apples CPU comparison.
//! 4. **Live Mainnet Raw Mempool Tx Parser & Full BIP-141 SegWit Block Builder**
//!    (`parse_raw_tx_txid_and_wtxid`, `fetch_live_mainnet_mempool_txs`,
//!    `assemble_full_segwit_mainnet_block`): genuine pure-Rust legacy + SegWit (`0x00, 0x01`)
//!    wire transaction parser, exact `txid`/`wtxid`/BIP-141 weight calculation, BIP-34 + BIP-141
//!    SegWit coinbase construction with witness reserved value and `OP_RETURN 0x24 0xaa21a9ed ...`
//!    witness commitment, and full raw SegWit block hex serialization.
//! 5. **Operational Live Stratum v1 Pool Miner** (`run_live_stratum_mining_session`,
//!    `share_target_from_difficulty`, `difficulty_from_hash_be`): concurrent dedicated background
//!    TCP reader thread + `Mutex<TcpStream>` writer + multi-threaded 16-lane BIP-320 hashing
//!    workers with real-time `mining.set_difficulty`, `mining.notify` (`clean_jobs`) stale-work
//!    abort, and live `mining.submit` share tracking.
//! 6. **Bitcoin Core JSON-RPC Stale-Work Watcher & End-to-End Loopback Verification**
//!    (`check_bitcoind_tip_stale`, `verify_stratum_and_rpc_end_to_end_loopback`): verifies the
//!    complete Stratum v1 + Bitcoin Core JSON-RPC wire protocols over real local loopback TCP
//!    sockets, explicitly marked `is_live_mainnet_pool: false`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::hint::black_box;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::btc_arch_evolve::{target_top_u32_and_bytes, Chunk1Precomp3};
use crate::btc_mainnet::{
    apply_bip320_version_roll, compact_bits_to_difficulty, compute_merkle_root,
    compute_merkle_root_from_branches, decode_hex_bytes, encode_bip34_height_script,
    encode_compact_size, parse_header_from_hex, stratum_hex_to_prev_hash_le, StratumJob,
    BIP320_VERSION_MASK, MAINNET_HISTORICAL_BLOCKS,
};
use crate::btc_mainnet_live::{
    block_subsidy_sats, fetch_bitcoind_getblocktemplate, format_hashrate_units,
    serialize_full_block_hex, submit_block_bitcoind_rpc,
};
use crate::btc_pow::{
    bytes_to_hex, compact_bits_to_target, decode_display_hex_to_internal,
    hash_internal_to_display_hex, sha256d, BlockHeader, GENESIS_BLOCK_HASH_HEX,
};
use crate::providers::json_escape;

/// Honest user-agent reported during Stratum v1 `mining.subscribe`.
pub const STRATUM_USER_AGENT: &str = "swarm-sort/4.0.0";

/// BIP-141 consensus maximum block weight (4,000,000 weight units).
pub const MAX_BLOCK_WEIGHT_WU: u64 = 4_000_000;

/// Bitcoin Core consensus `MAX_MONEY` (21,000,000 BTC in satoshis).
pub const MAX_MONEY_SATS: u64 = 2_100_000_000_000_000;

/// Exact Bitcoin Stratum v1 difficulty-1 target (`0x00000000ffff0000...` = `0xffff * 2^208`) as `f64`.
const DIFF1_TARGET_F64: f64 = 65_535.0 * 411_376_139_330_301_510_538_742_295_639_337_626_245_683_966_408_394_965_837_152_256.0;

fn fmt_json_f64(v: f64, decimals: usize) -> String {
    if !v.is_finite() {
        "null".to_string()
    } else {
        format!("{:.*}", decimals, v)
    }
}

fn fmt_json_opt_f64(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.*}", decimals, x),
        _ => "null".to_string(),
    }
}

// =============================================================================
// Compact Zero-Dependency Recursive-Descent JSON Parser (Internal)
// =============================================================================

#[derive(Clone, Debug)]
enum PoolJson {
    Null,
    Bool(bool),
    Num(f64, Option<u64>),
    Str(String),
    Arr(Vec<PoolJson>),
    Obj(Vec<(String, PoolJson)>),
}

impl PoolJson {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n, _) => Some(*n),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(_, Some(u)) => Some(*u),
            Self::Num(n, None) if n.is_finite() && *n >= 0.0 && *n <= (u64::MAX as f64) => {
                Some(n.round() as u64)
            }
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|u| u32::try_from(u).ok())
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[PoolJson]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&PoolJson> {
        match self {
            Self::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    fn to_compact_error_string(&self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => b.to_string(),
            Self::Num(n, _) => format!("{n}"),
            Self::Str(s) => s.clone(),
            Self::Arr(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(PoolJson::to_compact_error_string)
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            Self::Obj(entries) => {
                if let Some(m) = self.get("message").and_then(PoolJson::as_str) {
                    return m.to_string();
                }
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", v.to_compact_error_string()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
}

struct PoolJsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> PoolJsonCursor<'a> {
    fn parse(input: &'a str) -> Result<PoolJson, String> {
        let mut cur = Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        cur.skip_ws();
        let val = cur.parse_value()?;
        cur.skip_ws();
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<PoolJson, String> {
        if self.depth > 32 {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected end of JSON input".to_string())?;
        match b {
            b'"' => self.parse_string().map(PoolJson::Str),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => self.expect_literal(b"true", PoolJson::Bool(true)),
            b'f' => self.expect_literal(b"false", PoolJson::Bool(false)),
            b'n' => self.expect_literal(b"null", PoolJson::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected JSON token '{}' at byte {}",
                other as char, self.pos
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], out: PoolJson) -> Result<PoolJson, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(out)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape sequence in JSON string".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("truncated \\uXXXX escape in JSON string".to_string());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid \\u escape '{hex}'"))?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = s.chars().next().ok_or_else(|| "unexpected EOF".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<PoolJson, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' => self.pos += 1,
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        let exact_u64 = if s.bytes().all(|b| b.is_ascii_digit()) && !s.is_empty() {
            s.parse::<u64>().ok()
        } else {
            None
        };
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number '{s}'"))?;
        if !n.is_finite() {
            return Err(format!("non-finite JSON number '{s}'"));
        }
        Ok(PoolJson::Num(n, exact_u64))
    }

    fn parse_array(&mut self) -> Result<PoolJson, String> {
        self.pos += 1;
        self.depth += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(PoolJson::Arr(items));
        }
        loop {
            let v = self.parse_value()?;
            items.push(v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(PoolJson::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' in JSON array at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<PoolJson, String> {
        self.pos += 1;
        self.depth += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(PoolJson::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after JSON object key at byte {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(PoolJson::Obj(entries));
                }
                _ => return Err(format!("expected ',' or '}}' in JSON object at byte {}", self.pos)),
            }
        }
    }
}

// =============================================================================
// 1. 16-Lane Dual-Accumulator Safe-Rust SIMD SHA-256d Kernel
// =============================================================================

/// Single 8-lane (256-bit YMM) accumulator pass isolated with `#[inline(never)]` so LLVM
/// keeps all 8 SHA-256 working variables (`a..h`) resident in `ymm0..ymm7` with zero spills
/// on x86_64 AVX2 (16 YMM registers), while keeping the inner loop hot in the Haswell+ DSB.
#[inline(never)]
fn precomp3_h7_8lane_acc(precomp: &Chunk1Precomp3, nonces: [u32; 8]) -> [u32; 8] {
    precomp.precomp3_h7_lanes::<8>(nonces)
}

/// Pure safe-Rust 16-lane dual-accumulator (`[u32; 16]`) double-SHA-256 kernel computing
/// exact final word `H7` across 16 consecutive nonces per outer iteration using Chunk 0
/// midstate + 3-round Chunk 1 invariant precomputation + Round-61 `H7` early-abort.
///
/// Executes two register-pressure-optimal 8-lane `[u32; 8]` AVX2 YMM accumulators
/// (`lanes 0..8` and `lanes 8..16`) per 16-nonce batch, avoiding the 16-YMM spill cliff of
/// monolithic `[u32; 16]` live state while strictly maintaining `#![forbid(unsafe_code)]`.
#[inline]
pub fn precomp3_h7_16lanes(precomp: &Chunk1Precomp3, nonces: [u32; 16]) -> [u32; 16] {
    let lo = precomp3_h7_8lane_acc(
        precomp,
        [
            nonces[0], nonces[1], nonces[2], nonces[3], nonces[4], nonces[5], nonces[6], nonces[7],
        ],
    );
    let hi = precomp3_h7_8lane_acc(
        precomp,
        [
            nonces[8], nonces[9], nonces[10], nonces[11], nonces[12], nonces[13], nonces[14],
            nonces[15],
        ],
    );
    [
        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3], hi[4],
        hi[5], hi[6], hi[7],
    ]
}

/// Converts a 32-byte internal (little-endian) Bitcoin hash into big-endian display byte order.
#[inline]
pub fn hash_internal_to_be(hash_internal: &[u8; 32]) -> [u8; 32] {
    let mut be = [0u8; 32];
    for i in 0..32 {
        be[i] = hash_internal[31 - i];
    }
    be
}

/// Exact 256-bit comparison: returns `true` iff `hash_internal` (in display big-endian order)
/// is `<= target_be`.
#[inline]
pub fn hash_internal_meets_target_be(hash_internal: &[u8; 32], target_be: &[u8; 32]) -> bool {
    for i in 0..32 {
        let h = hash_internal[31 - i];
        let t = target_be[i];
        if h < t {
            return true;
        }
        if h > t {
            return false;
        }
    }
    true
}

#[inline]
fn hash_internal_display_lt(a_internal: &[u8; 32], b_internal: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if a_internal[i] < b_internal[i] {
            return true;
        }
        if a_internal[i] > b_internal[i] {
            return false;
        }
    }
    false
}

/// A verified share or block candidate discovered by [`mine_16lane_bip320_chunk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareCandidate {
    pub nonce: u32,
    pub version: u32,
    pub hash_internal: [u8; 32],
    pub hash_display_hex: String,
    pub leading_zero_bits: u32,
    pub meets_share_target: bool,
    pub meets_block_target: bool,
}

/// Output summary from one 16-lane mining chunk execution.
#[derive(Clone, Debug)]
pub struct Chunk16MineResult {
    pub hashes_done: u64,
    pub aborted_stale: bool,
    pub candidates: Vec<ShareCandidate>,
    pub best_nonce: u32,
    pub best_hash_internal: [u8; 32],
    pub best_leading_zero_bits: u32,
    pub checksum: u32,
}

/// Mines up to `max_hashes` consecutive nonces starting at `start_nonce` using the 16-lane
/// pure safe-Rust SIMD `SHA-256d` kernel (`[u32; 16]`, Chunk 0 midstate + 3-round Chunk 1
/// precomputation + Round-61 `H7` early-abort).
///
/// - Verifies candidates against an arbitrary 256-bit big-endian `share_target_be` AND
///   optional `block_target_be` (falling back to `header_template.bits` compact target if `None`).
/// - Polls `stale_flag` every 4,096 hashes (256 batches of 16 lanes) so workers abandon
///   stale jobs immediately upon pool `clean_jobs` or chain-tip updates.
pub fn mine_16lane_bip320_chunk(
    header_template: &BlockHeader,
    start_nonce: u32,
    max_hashes: u64,
    share_target_be: &[u8; 32],
    block_target_be: Option<&[u8; 32]>,
    stale_flag: &AtomicBool,
) -> Chunk16MineResult {
    let max_hashes = max_hashes.min(1u64 << 32);
    if max_hashes == 0 || stale_flag.load(Ordering::Relaxed) {
        return Chunk16MineResult {
            hashes_done: 0,
            aborted_stale: stale_flag.load(Ordering::Relaxed),
            candidates: Vec::new(),
            best_nonce: start_nonce,
            best_hash_internal: [0xffu8; 32],
            best_leading_zero_bits: 0,
            checksum: 0,
        };
    }

    let precomp = Chunk1Precomp3::from_header(header_template);
    let share_top32 = u32::from_be_bytes([
        share_target_be[0],
        share_target_be[1],
        share_target_be[2],
        share_target_be[3],
    ]);
    let resolved_block_target = block_target_be
        .copied()
        .or_else(|| compact_bits_to_target(header_template.bits));
    let block_top32 = resolved_block_target.map_or(0u32, |t| {
        u32::from_be_bytes([t[0], t[1], t[2], t[3]])
    });

    let mut hashes_done = 0u64;
    let mut aborted_stale = false;
    let mut candidates = Vec::new();
    let mut best_top32 = u32::MAX;
    let mut has_best = false;
    let mut best_nonce = start_nonce;
    let mut best_hash_internal = [0xffu8; 32];
    let mut best_leading_zero_bits = 0u32;
    let mut checksum = 0u32;

    const STALE_CHECK_MASK: u64 = if cfg!(debug_assertions) { 255 } else { 4095 };
    while hashes_done < max_hashes {
        // Check stale-work abort flag every 4,096 hashes in release (256 in debug)
        if (hashes_done & STALE_CHECK_MASK) == 0
            && hashes_done > 0
            && stale_flag.load(Ordering::Relaxed)
        {
            aborted_stale = true;
            break;
        }

        let rem = (max_hashes - hashes_done).min(16) as usize;
        let base = start_nonce.wrapping_add(hashes_done as u32);
        let nonces = [
            base,
            base.wrapping_add(1),
            base.wrapping_add(2),
            base.wrapping_add(3),
            base.wrapping_add(4),
            base.wrapping_add(5),
            base.wrapping_add(6),
            base.wrapping_add(7),
            base.wrapping_add(8),
            base.wrapping_add(9),
            base.wrapping_add(10),
            base.wrapping_add(11),
            base.wrapping_add(12),
            base.wrapping_add(13),
            base.wrapping_add(14),
            base.wrapping_add(15),
        ];

        let h7s = precomp3_h7_16lanes(&precomp, nonces);
        for lane in 0..rem {
            let h7 = h7s[lane];
            checksum ^= h7;
            let top32 = h7.swap_bytes();
            if !has_best || top32 <= best_top32 || top32 <= share_top32 || top32 <= block_top32 {
                let nonce = nonces[lane];
                let full_hash = precomp.midstate_full_sha256d(nonce);
                let lz = BlockHeader::leading_zero_bits_display(&full_hash);

                if !has_best || hash_internal_display_lt(&full_hash, &best_hash_internal) {
                    has_best = true;
                    best_top32 = top32;
                    best_nonce = nonce;
                    best_hash_internal = full_hash;
                    best_leading_zero_bits = lz;
                }

                let meets_share = hash_internal_meets_target_be(&full_hash, share_target_be);
                let meets_block = resolved_block_target
                    .map_or(false, |bt| hash_internal_meets_target_be(&full_hash, &bt));
                if meets_share || meets_block {
                    candidates.push(ShareCandidate {
                        nonce,
                        version: header_template.version,
                        hash_internal: full_hash,
                        hash_display_hex: hash_internal_to_display_hex(&full_hash),
                        leading_zero_bits: lz,
                        meets_share_target: meets_share,
                        meets_block_target: meets_block,
                    });
                }
            }
        }

        hashes_done += rem as u64;
    }

    black_box(checksum);
    Chunk16MineResult {
        hashes_done,
        aborted_stale,
        candidates,
        best_nonce,
        best_hash_internal,
        best_leading_zero_bits,
        checksum,
    }
}

/// Strictly verifies all 16 lanes of [`precomp3_h7_16lanes`] and [`mine_16lane_bip320_chunk`]
/// bit-for-bit against canonical scalar `sha256d` on real 80-byte Bitcoin Mainnet headers,
/// including Genesis Block #0 (`nonce = 2,083,236,893`) placed across every lane `0..16`.
pub fn verify_16lane_bit_exact() -> Result<(), String> {
    // 1. Verify Genesis Block #0 across every single lane 0..16
    let genesis = BlockHeader::genesis_block();
    let genesis_pre = Chunk1Precomp3::from_header(&genesis);
    let genesis_ref_hash = sha256d(&genesis.serialize_80());
    if hash_internal_to_display_hex(&genesis_ref_hash) != GENESIS_BLOCK_HASH_HEX {
        return Err("canonical scalar sha256d failed Genesis Block #0 check".to_string());
    }
    let genesis_ref_h7 = u32::from_be_bytes([
        genesis_ref_hash[28],
        genesis_ref_hash[29],
        genesis_ref_hash[30],
        genesis_ref_hash[31],
    ]);

    for lane_pos in 0..16usize {
        let mut batch = [0u32; 16];
        let base = genesis.nonce.wrapping_sub(lane_pos as u32);
        for i in 0..16 {
            batch[i] = base.wrapping_add(i as u32);
        }
        let h7s = precomp3_h7_16lanes(&genesis_pre, batch);
        if h7s[lane_pos] != genesis_ref_h7 {
            return Err(format!(
                "16-lane kernel mismatch on Genesis Block #0 at lane {lane_pos}: got 0x{:08x}, expected 0x{:08x}",
                h7s[lane_pos], genesis_ref_h7
            ));
        }
        // Check all 16 lanes of the batch against canonical scalar sha256d
        for i in 0..16 {
            let mut h = genesis;
            h.nonce = batch[i];
            let d = sha256d(&h.serialize_80());
            let ref_h7 = u32::from_be_bytes([d[28], d[29], d[30], d[31]]);
            if h7s[i] != ref_h7 {
                return Err(format!(
                    "16-lane kernel mismatch at lane {i} nonce={}: got 0x{:08x}, expected 0x{:08x}",
                    batch[i], h7s[i], ref_h7
                ));
            }
        }
    }

    // 2. Verify all 4 canonical Bitcoin Mainnet historical blocks (#0, #170, #210k, #840k)
    for (idx, vec) in MAINNET_HISTORICAL_BLOCKS.iter().enumerate() {
        let hdr = parse_header_from_hex(vec.header_hex)?;
        let pre = Chunk1Precomp3::from_header(&hdr);
        let target_be = compact_bits_to_target(hdr.bits)
            .ok_or_else(|| format!("invalid compact bits on historical block #{}", vec.height))?;
        let stale = AtomicBool::new(false);
        let start = hdr.nonce.wrapping_sub(((idx * 3 + 5) % 16) as u32);
        let res = mine_16lane_bip320_chunk(&hdr, start, 32, &target_be, Some(&target_be), &stale);
        if res.hashes_done != 32 || res.aborted_stale {
            return Err(format!(
                "unexpected hashes_done={} aborted={} on block #{}",
                res.hashes_done, res.aborted_stale, vec.height
            ));
        }
        let found = res.candidates.iter().any(|c| {
            c.nonce == hdr.nonce
                && c.hash_display_hex == vec.expected_hash
                && c.meets_share_target
                && c.meets_block_target
        });
        if !found {
            return Err(format!(
                "mine_16lane_bip320_chunk failed to discover canonical Mainnet Block #{} (nonce={})",
                vec.height, hdr.nonce
            ));
        }
        // Confirm precomp matches scalar
        let h7_direct = pre.precomp3_h7_scalar(hdr.nonce);
        let h7_16 = precomp3_h7_16lanes(&pre, [hdr.nonce; 16]);
        if h7_16.iter().any(|&x| x != h7_direct) {
            return Err(format!(
                "16-lane H7 diverged from scalar precomp on Mainnet Block #{}",
                vec.height
            ));
        }
    }

    // 3. Verify 64 deterministic pseudo-random nonces across 4 batches of 16 lanes
    let hdr_840k = parse_header_from_hex(MAINNET_HISTORICAL_BLOCKS[3].header_hex)?;
    let pre_840k = Chunk1Precomp3::from_header(&hdr_840k);
    let mut state = 0x5eed_cafe_1234_5678u64;
    for batch_idx in 0..4usize {
        let mut nonces = [0u32; 16];
        for lane in 0..16 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            nonces[lane] = (state >> 32) as u32;
        }
        let h7s = precomp3_h7_16lanes(&pre_840k, nonces);
        for lane in 0..16 {
            let mut h = hdr_840k;
            h.nonce = nonces[lane];
            let d = sha256d(&h.serialize_80());
            let ref_h7 = u32::from_be_bytes([d[28], d[29], d[30], d[31]]);
            if h7s[lane] != ref_h7 {
                return Err(format!(
                    "16-lane random mismatch batch={batch_idx} lane={lane}: got 0x{:08x}, expected 0x{:08x}",
                    h7s[lane], ref_h7
                ));
            }
        }
    }

    // 4. Verify stale-work abort honors pre-set flag immediately
    let stale_pre = AtomicBool::new(true);
    let max_target = [0xffu8; 32];
    let aborted = mine_16lane_bip320_chunk(&genesis, 0, 16_384, &max_target, None, &stale_pre);
    if !aborted.aborted_stale || aborted.hashes_done != 0 {
        return Err("stale_flag pre-set did not immediately abort chunk".to_string());
    }

    Ok(())
}

// =============================================================================
// 2. Real Linux Hardware Power Sensor Prober (Zero Conflation w/ TDP Models)
// =============================================================================

/// Real Linux hardware power & OS process-accounting audit.
///
/// Strictly separates genuine hardware sensor readings (`measured_joules: Option<f64>`,
/// `measured_watts: Option<f64>`, which are `None` whenever no readable hardware counter
/// exists, such as on KVM virtual machines) from explicitly labeled unverified TDP estimates.
#[derive(Clone, Debug)]
pub struct HardwarePowerAudit {
    pub rapl_available: bool,
    pub hwmon_power_available: bool,
    pub power_supply_available: bool,
    pub hardware_power_sensor_available: bool,
    pub sensor_details: String,
    pub wall_seconds: f64,
    pub user_cpu_seconds: f64,
    pub sys_cpu_seconds: f64,
    pub total_cpu_seconds: f64,
    pub cpu_utilization_pct: f64,
    pub hashes_per_cpu_second: f64,
    pub peak_rss_kib: u64,
    pub measured_joules: Option<f64>,
    pub measured_watts: Option<f64>,
    pub unverified_tdp_model_watts: f64,
    pub unverified_tdp_model_nj_per_hash: f64,
    pub unverified_tdp_model_note: String,
}

impl HardwarePowerAudit {
    /// Serializes this hardware power audit to valid JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\n\
             \x20 \"rapl_available\": {},\n\
             \x20 \"hwmon_power_available\": {},\n\
             \x20 \"power_supply_available\": {},\n\
             \x20 \"hardware_power_sensor_available\": {},\n\
             \x20 \"sensor_details\": \"{}\",\n\
             \x20 \"wall_seconds\": {},\n\
             \x20 \"user_cpu_seconds\": {},\n\
             \x20 \"sys_cpu_seconds\": {},\n\
             \x20 \"total_cpu_seconds\": {},\n\
             \x20 \"cpu_utilization_pct\": {},\n\
             \x20 \"hashes_per_cpu_second\": {},\n\
             \x20 \"peak_rss_kib\": {},\n\
             \x20 \"measured_joules\": {},\n\
             \x20 \"measured_watts\": {},\n\
             \x20 \"unverified_tdp_model_watts\": {},\n\
             \x20 \"unverified_tdp_model_nj_per_hash\": {},\n\
             \x20 \"unverified_tdp_model_note\": \"{}\"\n\
             }}",
            self.rapl_available,
            self.hwmon_power_available,
            self.power_supply_available,
            self.hardware_power_sensor_available,
            json_escape(&self.sensor_details),
            fmt_json_f64(self.wall_seconds, 6),
            fmt_json_f64(self.user_cpu_seconds, 6),
            fmt_json_f64(self.sys_cpu_seconds, 6),
            fmt_json_f64(self.total_cpu_seconds, 6),
            fmt_json_f64(self.cpu_utilization_pct, 2),
            fmt_json_f64(self.hashes_per_cpu_second, 2),
            self.peak_rss_kib,
            fmt_json_opt_f64(self.measured_joules, 6),
            fmt_json_opt_f64(self.measured_watts, 4),
            fmt_json_f64(self.unverified_tdp_model_watts, 3),
            fmt_json_f64(self.unverified_tdp_model_nj_per_hash, 3),
            json_escape(&self.unverified_tdp_model_note),
        )
    }
}

#[derive(Clone, Debug)]
struct RaplReading {
    path: String,
    energy_uj: u64,
    max_energy_range_uj: Option<u64>,
}

#[derive(Clone, Debug)]
struct SensorSnapshot {
    rapl_readings: Vec<RaplReading>,
    rapl_note: String,
    hwmon_microwatts: Option<u64>,
    hwmon_note: String,
    power_supply_microwatts: Option<u64>,
    power_supply_note: String,
    proc_cpu_ticks: Option<(u64, u64)>,
}

fn probe_rapl_packages() -> (Vec<RaplReading>, String) {
    let base = Path::new("/sys/class/powercap");
    if !base.exists() {
        return (Vec::new(), "rapl=absent(/sys/class/powercap missing)".to_string());
    }

    let mut readings = Vec::new();
    let mut denied = 0usize;
    let mut found_domains = 0usize;

    let mut candidate_dirs = Vec::new();
    if let Ok(entries) = fs::read_dir(base) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            // Only top-level package domains (e.g. `intel-rapl:0`), never sub-domains (`intel-rapl:0:0`)
            if name.starts_with("intel-rapl:") && name.matches(':').count() == 1 {
                candidate_dirs.push(entry.path());
            } else if name == "intel-rapl" {
                if let Ok(sub) = fs::read_dir(entry.path()) {
                    for s_ent in sub.flatten() {
                        let s_name = s_ent.file_name().to_string_lossy().into_owned();
                        if s_name.starts_with("intel-rapl:") && s_name.matches(':').count() == 1 {
                            candidate_dirs.push(s_ent.path());
                        }
                    }
                }
            }
        }
    }

    let mut seen = HashSet::new();
    for dir in candidate_dirs {
        let energy_path = dir.join("energy_uj");
        if !energy_path.exists() {
            continue;
        }
        let canon = fs::canonicalize(&energy_path).unwrap_or_else(|_| energy_path.clone());
        let key = canon.to_string_lossy().into_owned();
        if !seen.insert(key.clone()) {
            continue;
        }
        found_domains += 1;
        match fs::read_to_string(&energy_path) {
            Ok(txt) => {
                if let Ok(uj) = txt.trim().parse::<u64>() {
                    let max_uj = fs::read_to_string(dir.join("max_energy_range_uj"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    readings.push(RaplReading {
                        path: key,
                        energy_uj: uj,
                        max_energy_range_uj: max_uj,
                    });
                }
            }
            Err(e) if e.kind() == ErrorKind::PermissionDenied => denied += 1,
            Err(_) => {}
        }
    }

    let note = if !readings.is_empty() {
        format!("rapl=readable({} package domain(s))", readings.len())
    } else if denied > 0 {
        format!("rapl=permission_denied({denied}/{found_domains} domains unreadable)")
    } else {
        "rapl=no_package_domains".to_string()
    };
    (readings, note)
}

fn parse_nonzero_microwatts(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok().filter(|&uw| uw > 0)
}

fn is_battery_discharging(status_content: &str) -> bool {
    status_content.contains("Discharging")
}

fn probe_hwmon_power() -> (Option<u64>, String) {
    let base = Path::new("/sys/class/hwmon");
    if !base.exists() {
        return (None, "hwmon=absent(/sys/class/hwmon missing)".to_string());
    }
    let mut total_uw = 0u64;
    let mut count = 0usize;
    let mut zero_count = 0usize;
    let mut denied = 0usize;

    if let Ok(dirs) = fs::read_dir(base) {
        for dir_ent in dirs.flatten() {
            if let Ok(files) = fs::read_dir(dir_ent.path()) {
                for f_ent in files.flatten() {
                    let fname = f_ent.file_name().to_string_lossy().into_owned();
                    if fname.starts_with("power") && fname.ends_with("_input") {
                        match fs::read_to_string(f_ent.path()) {
                            Ok(txt) => {
                                if let Some(uw) = parse_nonzero_microwatts(&txt) {
                                    total_uw = total_uw.saturating_add(uw);
                                    count += 1;
                                } else if txt.trim().parse::<u64>().is_ok() {
                                    zero_count += 1;
                                }
                            }
                            Err(e) if e.kind() == ErrorKind::PermissionDenied => denied += 1,
                            Err(_) => {}
                        }
                    }
                }
            }
        }
    }

    if count > 0 {
        (Some(total_uw), format!("hwmon=readable({count} nonzero power*_input sensor(s))"))
    } else if zero_count > 0 {
        (None, format!("hwmon=ignored_zero_uw({zero_count} idle/0uW sensor(s))"))
    } else if denied > 0 {
        (None, format!("hwmon=permission_denied({denied} sensor(s))"))
    } else {
        (None, "hwmon=no_power_input_sensors".to_string())
    }
}

fn probe_power_supply() -> (Option<u64>, String) {
    let base = Path::new("/sys/class/power_supply");
    if !base.exists() {
        return (None, "power_supply=absent".to_string());
    }
    let mut total_uw = 0u64;
    let mut count = 0usize;
    let mut skipped_not_discharging = 0usize;
    if let Ok(dirs) = fs::read_dir(base) {
        for dir_ent in dirs.flatten() {
            let dir_path = dir_ent.path();
            let pnow = dir_path.join("power_now");
            if pnow.exists() {
                let discharging = fs::read_to_string(dir_path.join("status"))
                    .map(|s| is_battery_discharging(&s))
                    .unwrap_or(false);
                if !discharging {
                    skipped_not_discharging += 1;
                    continue;
                }
                if let Ok(txt) = fs::read_to_string(&pnow) {
                    if let Some(uw) = parse_nonzero_microwatts(&txt) {
                        total_uw = total_uw.saturating_add(uw);
                        count += 1;
                    }
                }
            }
        }
    }
    if count > 0 {
        (Some(total_uw), format!("power_supply=readable({count} discharging power_now sensor(s))"))
    } else if skipped_not_discharging > 0 {
        (
            None,
            format!("power_supply=ignored_not_discharging({skipped_not_discharging} AC/idle sensor(s))"),
        )
    } else {
        (None, "power_supply=no_power_now_sensors".to_string())
    }
}

/// Parses Linux `/proc/self/stat` user and system CPU clock ticks (`USER_HZ = 100`).
pub fn parse_proc_self_stat_ticks(stat_content: &str) -> Option<(u64, u64)> {
    let rparen = stat_content.rfind(')')?;
    let after = stat_content.get(rparen + 1..)?.trim();
    let fields: Vec<&str> = after.split_whitespace().collect();
    // After ')': field 0 is state (col 3), field 11 is utime (col 14), field 12 is stime (col 15).
    let utime = fields.get(11)?.parse::<u64>().ok()?;
    let stime = fields.get(12)?.parse::<u64>().ok()?;
    Some((utime, stime))
}

/// Parses peak RSS (`VmHWM`, fallback `VmRSS`) in KiB from Linux `/proc/self/status`.
pub fn parse_proc_status_peak_rss_kib(status_content: &str) -> u64 {
    let mut vm_rss = 0u64;
    for line in status_content.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(val) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                return val;
            }
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(val) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                vm_rss = val;
            }
        }
    }
    vm_rss
}

fn read_proc_self_ticks() -> Option<(u64, u64)> {
    fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| parse_proc_self_stat_ticks(&s))
}

fn read_proc_self_peak_rss_kib() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .map(|s| parse_proc_status_peak_rss_kib(&s))
        .unwrap_or(0)
}

fn take_sensor_snapshot() -> SensorSnapshot {
    let (rapl_readings, rapl_note) = probe_rapl_packages();
    let (hwmon_microwatts, hwmon_note) = probe_hwmon_power();
    let (power_supply_microwatts, power_supply_note) = probe_power_supply();
    let proc_cpu_ticks = read_proc_self_ticks();
    SensorSnapshot {
        rapl_readings,
        rapl_note,
        hwmon_microwatts,
        hwmon_note,
        power_supply_microwatts,
        power_supply_note,
        proc_cpu_ticks,
    }
}

/// Start/end guard for measuring real hardware power sensors (if present) and real OS CPU/RSS
/// resource consumption over any workload.
#[derive(Clone, Debug)]
pub struct HardwarePowerProbe {
    start_instant: Instant,
    start_snap: SensorSnapshot,
}

impl HardwarePowerProbe {
    /// Captures starting hardware power sensor counters, `/proc/self/stat` ticks, and wall clock.
    pub fn start() -> Self {
        Self {
            start_instant: Instant::now(),
            start_snap: take_sensor_snapshot(),
        }
    }

    /// Captures ending counters and computes an honest [`HardwarePowerAudit`].
    pub fn finish(self, total_hashes: u64) -> HardwarePowerAudit {
        let wall_seconds = self.start_instant.elapsed().as_secs_f64().max(1e-9);
        let end_snap = take_sensor_snapshot();
        let peak_rss_kib = read_proc_self_peak_rss_kib();

        let (user_cpu_seconds, sys_cpu_seconds) = match (
            self.start_snap.proc_cpu_ticks,
            end_snap.proc_cpu_ticks,
        ) {
            (Some((su, ss)), Some((eu, es))) => (
                eu.saturating_sub(su) as f64 / 100.0,
                es.saturating_sub(ss) as f64 / 100.0,
            ),
            _ => (0.0, 0.0),
        };
        let total_cpu_seconds = user_cpu_seconds + sys_cpu_seconds;
        let cpu_utilization_pct = (total_cpu_seconds / wall_seconds) * 100.0;
        let hashes_per_cpu_second = if total_cpu_seconds > 0.0 {
            total_hashes as f64 / total_cpu_seconds
        } else {
            total_hashes as f64 / wall_seconds
        };

        let rapl_available =
            !self.start_snap.rapl_readings.is_empty() && !end_snap.rapl_readings.is_empty();
        let hwmon_power_available =
            self.start_snap.hwmon_microwatts.is_some() && end_snap.hwmon_microwatts.is_some();
        let power_supply_available = self.start_snap.power_supply_microwatts.is_some()
            && end_snap.power_supply_microwatts.is_some();
        let hardware_power_sensor_available =
            rapl_available || hwmon_power_available || power_supply_available;

        // Measured hardware joules/watts: populated ONLY from real hardware counters!
        let (measured_joules, measured_watts) = if rapl_available {
            let mut total_delta_uj = 0u64;
            for s in &self.start_snap.rapl_readings {
                if let Some(e) = end_snap.rapl_readings.iter().find(|r| r.path == s.path) {
                    let delta = if e.energy_uj >= s.energy_uj {
                        e.energy_uj - s.energy_uj
                    } else if let Some(max_uj) = s.max_energy_range_uj.or(e.max_energy_range_uj) {
                        max_uj.saturating_sub(s.energy_uj).saturating_add(e.energy_uj)
                    } else {
                        0
                    };
                    total_delta_uj = total_delta_uj.saturating_add(delta);
                }
            }
            if total_delta_uj > 0 {
                let j = total_delta_uj as f64 * 1e-6;
                let w = j / wall_seconds;
                if w.is_finite() && w > 0.0 {
                    (Some(j), Some(w))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else if let (Some(sw), Some(ew)) = (
            self.start_snap.hwmon_microwatts,
            end_snap.hwmon_microwatts,
        ) {
            let watts = ((sw as f64) + (ew as f64)) * 0.5e-6;
            if watts.is_finite() && watts > 0.0 {
                (Some(watts * wall_seconds), Some(watts))
            } else {
                (None, None)
            }
        } else if let (Some(sw), Some(ew)) = (
            self.start_snap.power_supply_microwatts,
            end_snap.power_supply_microwatts,
        ) {
            let watts = ((sw as f64) + (ew as f64)) * 0.5e-6;
            if watts.is_finite() && watts > 0.0 {
                (Some(watts * wall_seconds), Some(watts))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        // Explicitly labeled UNVERIFIED nominal TDP model (15 W per active vCPU)
        let active_vcpus_est = if total_cpu_seconds > 0.0 {
            (total_cpu_seconds / wall_seconds).max(0.1)
        } else {
            1.0
        };
        const NOMINAL_WATTS_PER_VCPU: f64 = 15.0;
        let unverified_tdp_model_watts = active_vcpus_est * NOMINAL_WATTS_PER_VCPU;
        let unverified_tdp_model_joules = unverified_tdp_model_watts * wall_seconds;
        let unverified_tdp_model_nj_per_hash = if total_hashes > 0 {
            (unverified_tdp_model_joules * 1e9) / (total_hashes as f64)
        } else {
            0.0
        };
        let unverified_tdp_model_note = format!(
            "UNVERIFIED MODEL ESTIMATE ONLY ({NOMINAL_WATTS_PER_VCPU:.1} W/active-vCPU * {:.2} active vCPUs; NOT a hardware power sensor reading — measured_joules/measured_watts remain null when RAPL/hwmon/power_supply are unavailable)",
            active_vcpus_est
        );

        let sensor_details = format!(
            "{}; {}; {}",
            end_snap.rapl_note, end_snap.hwmon_note, end_snap.power_supply_note
        );

        HardwarePowerAudit {
            rapl_available,
            hwmon_power_available,
            power_supply_available,
            hardware_power_sensor_available,
            sensor_details,
            wall_seconds,
            user_cpu_seconds,
            sys_cpu_seconds,
            total_cpu_seconds,
            cpu_utilization_pct,
            hashes_per_cpu_second,
            peak_rss_kib,
            measured_joules,
            measured_watts,
            unverified_tdp_model_watts,
            unverified_tdp_model_nj_per_hash,
            unverified_tdp_model_note,
        }
    }
}

/// Performs an instantaneous Linux hardware power sensor & OS telemetry probe.
pub fn probe_hardware_power_sensors() -> HardwarePowerAudit {
    HardwarePowerProbe::start().finish(0)
}

// =============================================================================
// 3. Real Local OpenSSL AVX2 Assembly Baseline Measurement
// =============================================================================

/// Local host single-buffer OpenSSL x86_64 AVX2 assembly `SHA-256` baseline measurement.
#[derive(Clone, Debug)]
pub struct LocalOpenSslBaseline {
    pub openssl_version: String,
    pub bytes_per_sec_64b: f64,
    pub bytes_per_sec_8192b: f64,
    pub sha256_64b_calls_per_sec: f64,
    pub equiv_midstate_sha256d_mhps_from_64b: f64,
    pub equiv_midstate_sha256d_mhps_asymptotic: f64,
    pub raw_speed_line: String,
    pub methodology_note: String,
}

impl LocalOpenSslBaseline {
    /// Serializes this OpenSSL baseline measurement to valid JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\n\
             \x20 \"openssl_version\": \"{}\",\n\
             \x20 \"bytes_per_sec_64b\": {},\n\
             \x20 \"bytes_per_sec_8192b\": {},\n\
             \x20 \"sha256_64b_calls_per_sec\": {},\n\
             \x20 \"equiv_midstate_sha256d_mhps_from_64b\": {},\n\
             \x20 \"equiv_midstate_sha256d_mhps_asymptotic\": {},\n\
             \x20 \"raw_speed_line\": \"{}\",\n\
             \x20 \"methodology_note\": \"{}\"\n\
             }}",
            json_escape(&self.openssl_version),
            fmt_json_f64(self.bytes_per_sec_64b, 2),
            fmt_json_f64(self.bytes_per_sec_8192b, 2),
            fmt_json_f64(self.sha256_64b_calls_per_sec, 2),
            fmt_json_f64(self.equiv_midstate_sha256d_mhps_from_64b, 4),
            fmt_json_f64(self.equiv_midstate_sha256d_mhps_asymptotic, 4),
            json_escape(&self.raw_speed_line),
            json_escape(&self.methodology_note),
        )
    }
}

fn parse_openssl_rate_token(tok: &str) -> Option<f64> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    let (num_str, mult) = if let Some(s) = t.strip_suffix('k') {
        (s, 1_000.0)
    } else if let Some(s) = t.strip_suffix('K') {
        (s, 1_000.0)
    } else if let Some(s) = t.strip_suffix('M') {
        (s, 1_000_000.0)
    } else if let Some(s) = t.strip_suffix('G') {
        (s, 1_000_000_000.0)
    } else {
        (t, 1.0)
    };
    let val = num_str.parse::<f64>().ok()?;
    if val.is_finite() && val > 0.0 {
        Some(val * mult)
    } else {
        None
    }
}

/// Parses stdout/stderr text captured from `openssl speed -elapsed -seconds 1 sha256`.
pub fn parse_openssl_speed_sha256_output(output: &str) -> Option<LocalOpenSslBaseline> {
    let mut openssl_version = "unknown".to_string();
    let mut col_sizes: Vec<usize> = Vec::new();
    let mut raw_speed_line = String::new();
    let mut col_values: Vec<Option<f64>> = Vec::new();

    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("version:") {
            openssl_version = rest.trim().to_string();
        } else if trimmed.starts_with("OpenSSL ") && openssl_version == "unknown" {
            openssl_version = trimmed.to_string();
        } else if trimmed.starts_with("type ") {
            // Example: "type  16 bytes  64 bytes  256 bytes  1024 bytes  8192 bytes  16384 bytes"
            col_sizes.clear();
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let mut i = 1usize;
            while i < tokens.len() {
                if let Ok(sz) = tokens[i].parse::<usize>() {
                    if tokens
                        .get(i + 1)
                        .is_some_and(|&u| u.eq_ignore_ascii_case("bytes") || u.eq_ignore_ascii_case("byte"))
                    {
                        col_sizes.push(sz);
                        i += 2;
                        continue;
                    }
                }
                i += 1;
            }
        } else if trimmed.starts_with("sha256 ") {
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if tokens.len() >= 2 && tokens[0] == "sha256" {
                let vals: Vec<Option<f64>> = tokens[1..]
                    .iter()
                    .map(|&tok| parse_openssl_rate_token(tok))
                    .collect();
                if vals.iter().any(Option::is_some) {
                    raw_speed_line = trimmed.to_string();
                    col_values = vals;
                }
            }
        }
    }

    // Require strict 1-to-1 alignment between header byte-size columns and rate columns!
    if col_sizes.is_empty() || col_values.len() != col_sizes.len() {
        return None;
    }

    let idx_64 = col_sizes.iter().position(|&s| s == 64)?;
    let bytes_per_sec_64b = col_values[idx_64]?;

    let idx_8192 = col_sizes
        .iter()
        .position(|&s| s == 8192)
        .filter(|&i| col_values[i].is_some())
        .or_else(|| {
            col_sizes
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, _)| col_values[i].map(|_| i))
        })?;
    let bytes_per_sec_8192b = col_values[idx_8192]?;
    let asymp_block_sz = col_sizes[idx_8192].max(64);

    // On a 64-byte input, SHA-256 performs exactly 2 compressions (1 data block + 1 padding block
    // because 64 >= 56), matching Bitcoin midstate SHA-256d's exact 2-compression count per hash.
    let sha256_64b_calls_per_sec = bytes_per_sec_64b / 64.0;
    let equiv_midstate_sha256d_mhps_from_64b = sha256_64b_calls_per_sec / 1e6;

    // Asymptotic single-buffer AVX2 compression ceiling amortizing EVP call overhead:
    // an N-byte block requires (N/64 + 1) compressions; dividing total compressions/s by 2
    // gives the exact 2-compression midstate SHA-256d single-thread ceiling.
    let compressions_per_asymp_call = (asymp_block_sz / 64 + 1) as f64;
    let asymp_compressions_per_sec =
        (bytes_per_sec_8192b / (asymp_block_sz as f64)) * compressions_per_asymp_call;
    let equiv_midstate_sha256d_mhps_asymptotic = (asymp_compressions_per_sec / 2.0) / 1e6;

    let methodology_note = format!(
        "Measured single-thread OpenSSL {openssl_version} x86_64 assembly (`openssl speed -elapsed -seconds 1 sha256`). Each 64B SHA-256 call runs 2 compressions (data + padding), matching 1 midstate SHA-256d ({equiv_midstate_sha256d_mhps_from_64b:.3} MH/s incl. EVP overhead; {equiv_midstate_sha256d_mhps_asymptotic:.3} MH/s asymptotic {asymp_block_sz}B ceiling)."
    );

    Some(LocalOpenSslBaseline {
        openssl_version,
        bytes_per_sec_64b,
        bytes_per_sec_8192b,
        sha256_64b_calls_per_sec,
        equiv_midstate_sha256d_mhps_from_64b,
        equiv_midstate_sha256d_mhps_asymptotic,
        raw_speed_line,
        methodology_note,
    })
}

/// Runs `openssl speed -elapsed -seconds 1 sha256` on the local host with a strict timeout
/// (`15` seconds default) and parses real single-buffer AVX2 assembly `SHA-256` throughput.
///
/// Returns `None` cleanly if `openssl` is absent, fails, times out, or produces unparseable output.
pub fn measure_local_openssl_sha256_baseline() -> Option<LocalOpenSslBaseline> {
    measure_local_openssl_sha256_baseline_with_timeout(15)
}

/// Same as [`measure_local_openssl_sha256_baseline`] with an explicit wall-clock timeout.
pub fn measure_local_openssl_sha256_baseline_with_timeout(
    timeout_secs: u64,
) -> Option<LocalOpenSslBaseline> {
    let mut cmd = Command::new("openssl");
    cmd.args(["speed", "-elapsed", "-seconds", "1", "sha256"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().ok()?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    const MAX_CAPTURE_BYTES: u64 = 256 * 1024;
    let out_handle = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(p) = stdout_pipe {
            let _ = p.take(MAX_CAPTURE_BYTES).read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(p) = stderr_pipe {
            let _ = p.take(MAX_CAPTURE_BYTES).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.clamp(10, 30));
    let exited_ok = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
                thread::sleep(Duration::from_millis(40));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };

    let out_bytes = out_handle.join().unwrap_or_default();
    let err_bytes = err_handle.join().unwrap_or_default();
    if !exited_ok {
        return None;
    }

    let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
    combined.push('\n');
    combined.push_str(&String::from_utf8_lossy(&err_bytes));
    parse_openssl_speed_sha256_output(&combined)
}

// =============================================================================
// 4. Live Mainnet Raw Mempool Transaction Assembly & Full BIP-141 Block Builder
// =============================================================================

/// A verified raw Bitcoin transaction fetched from the live mainnet mempool (or parsed locally).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveMempoolTx {
    pub txid_hex: String,
    pub wtxid_hex: String,
    pub raw_tx: Vec<u8>,
    pub fee_sats: u64,
    pub weight_wu: u64,
    pub is_segwit: bool,
}

/// Complete consensus-exact assembled BIP-34 + BIP-141 SegWit Bitcoin block.
#[derive(Clone, Debug)]
pub struct AssembledFullBlock {
    pub height: u32,
    pub header: BlockHeader,
    pub coinbase_txid_hex: String,
    pub coinbase_raw_segwit: Vec<u8>,
    pub coinbase_raw_stripped: Vec<u8>,
    pub witness_merkle_root_hex: String,
    pub witness_commitment_script_hex: String,
    pub merkle_root_display_hex: String,
    pub subsidy_sats: u64,
    pub total_fees_sats: u64,
    pub total_payout_sats: u64,
    pub tx_count: usize,
    pub segwit_tx_count: usize,
    pub total_weight_wu: u64,
    pub total_size_bytes: usize,
    pub full_block_hex: String,
}

impl AssembledFullBlock {
    /// Serializes this assembled block summary to valid JSON (excluding multi-KB full hex dump
    /// by keeping hex length + prefix, or including full hex via `full_block_hex_len`).
    pub fn to_json(&self) -> String {
        format!(
            "{{\n\
             \x20 \"height\": {},\n\
             \x20 \"header_hex\": \"{}\",\n\
             \x20 \"coinbase_txid_hex\": \"{}\",\n\
             \x20 \"merkle_root_display_hex\": \"{}\",\n\
             \x20 \"witness_merkle_root_hex\": \"{}\",\n\
             \x20 \"witness_commitment_script_hex\": \"{}\",\n\
             \x20 \"subsidy_sats\": {},\n\
             \x20 \"total_fees_sats\": {},\n\
             \x20 \"total_payout_sats\": {},\n\
             \x20 \"tx_count\": {},\n\
             \x20 \"segwit_tx_count\": {},\n\
             \x20 \"total_weight_wu\": {},\n\
             \x20 \"total_size_bytes\": {},\n\
             \x20 \"full_block_hex_chars\": {}\n\
             }}",
            self.height,
            json_escape(&self.header.serialize_80_hex()),
            json_escape(&self.coinbase_txid_hex),
            json_escape(&self.merkle_root_display_hex),
            json_escape(&self.witness_merkle_root_hex),
            json_escape(&self.witness_commitment_script_hex),
            self.subsidy_sats,
            self.total_fees_sats,
            self.total_payout_sats,
            self.tx_count,
            self.segwit_tx_count,
            self.total_weight_wu,
            self.total_size_bytes,
            self.full_block_hex.len(),
        )
    }
}

fn read_compact_size(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let first = *data
        .get(*pos)
        .ok_or_else(|| format!("unexpected EOF reading CompactSize at offset {}", *pos))?;
    *pos += 1;
    match first {
        0x00..=0xfc => Ok(first as u64),
        0xfd => {
            if *pos + 2 > data.len() {
                return Err("truncated 2-byte CompactSize".to_string());
            }
            let v = u16::from_le_bytes([data[*pos], data[*pos + 1]]) as u64;
            *pos += 2;
            if v < 0xfd {
                return Err(format!("non-canonical 2-byte CompactSize value {v}"));
            }
            Ok(v)
        }
        0xfe => {
            if *pos + 4 > data.len() {
                return Err("truncated 4-byte CompactSize".to_string());
            }
            let v = u32::from_le_bytes([
                data[*pos],
                data[*pos + 1],
                data[*pos + 2],
                data[*pos + 3],
            ]) as u64;
            *pos += 4;
            if v < 0x1_0000 {
                return Err(format!("non-canonical 4-byte CompactSize value {v}"));
            }
            Ok(v)
        }
        0xff => {
            if *pos + 8 > data.len() {
                return Err("truncated 8-byte CompactSize".to_string());
            }
            let v = u64::from_le_bytes([
                data[*pos],
                data[*pos + 1],
                data[*pos + 2],
                data[*pos + 3],
                data[*pos + 4],
                data[*pos + 5],
                data[*pos + 6],
                data[*pos + 7],
            ]);
            *pos += 8;
            if v < 0x1_0000_0000 {
                return Err(format!("non-canonical 8-byte CompactSize value {v}"));
            }
            Ok(v)
        }
    }
}

fn advance_checked(data: &[u8], pos: &mut usize, n: usize, label: &str) -> Result<(), String> {
    let end = pos
        .checked_add(n)
        .ok_or_else(|| format!("offset overflow reading {label}"))?;
    if end > data.len() {
        return Err(format!(
            "truncated Bitcoin tx reading {label}: need {n} bytes at offset {}, len {}",
            *pos,
            data.len()
        ));
    }
    *pos = end;
    Ok(())
}

struct ParsedTxDetails {
    txid: [u8; 32],
    wtxid: [u8; 32],
    is_segwit: bool,
    weight_wu: u64,
    has_null_prevout: bool,
    consumed_len: usize,
}

fn parse_raw_tx_prefix(raw_tx: &[u8]) -> Result<ParsedTxDetails, String> {
    if raw_tx.len() < 10 {
        return Err(format!(
            "Bitcoin transaction too short ({} bytes, minimum 10)",
            raw_tx.len()
        ));
    }
    if raw_tx.len() > 4_000_000 {
        return Err(format!(
            "Bitcoin transaction size {} exceeds 4 MB consensus cap",
            raw_tx.len()
        ));
    }

    // 4-byte nVersion
    let mut pos = 4usize;

    // Detect BIP-144 SegWit marker (0x00) + flag (0x01)
    let is_segwit = if raw_tx[pos] == 0x00 {
        let flag = *raw_tx
            .get(pos + 1)
            .ok_or_else(|| "truncated SegWit flag byte".to_string())?;
        if flag != 0x01 {
            return Err(format!(
                "invalid BIP-144 SegWit flag byte 0x{flag:02x} (expected 0x01)"
            ));
        }
        pos += 2;
        true
    } else {
        false
    };

    let body_start = pos;

    // Parse inputs (vin)
    let vin_count = read_compact_size(raw_tx, &mut pos)?;
    if vin_count == 0 || vin_count > 100_000 {
        return Err(format!("invalid transaction vin_count {vin_count}"));
    }
    let mut has_null_prevout = false;
    for _ in 0..vin_count {
        let prev_start = pos;
        advance_checked(raw_tx, &mut pos, 36, "prevout(txid+vout)")?;
        if raw_tx[prev_start..prev_start + 32] == [0u8; 32]
            && raw_tx[prev_start + 32..prev_start + 36] == [0xff, 0xff, 0xff, 0xff]
        {
            has_null_prevout = true;
        }
        let script_len = read_compact_size(raw_tx, &mut pos)?;
        let script_len_usize = usize::try_from(script_len)
            .map_err(|_| "scriptSig length overflow".to_string())?;
        advance_checked(raw_tx, &mut pos, script_len_usize, "scriptSig")?;
        advance_checked(raw_tx, &mut pos, 4, "nSequence")?;
    }

    // Parse outputs (vout)
    let vout_count = read_compact_size(raw_tx, &mut pos)?;
    if vout_count == 0 || vout_count > 100_000 {
        return Err(format!("invalid transaction vout_count {vout_count}"));
    }
    for _ in 0..vout_count {
        advance_checked(raw_tx, &mut pos, 8, "output value")?;
        let spk_len = read_compact_size(raw_tx, &mut pos)?;
        let spk_len_usize = usize::try_from(spk_len)
            .map_err(|_| "scriptPubKey length overflow".to_string())?;
        advance_checked(raw_tx, &mut pos, spk_len_usize, "scriptPubKey")?;
    }

    let body_end = pos;

    // Parse witness stacks when SegWit marker+flag are present (BIP-144 forbids superfluous empty witnesses!)
    if is_segwit {
        let mut has_witness = false;
        for _ in 0..vin_count {
            let stack_items = read_compact_size(raw_tx, &mut pos)?;
            if stack_items > 100_000 {
                return Err(format!("witness stack item count {stack_items} exceeds cap"));
            }
            if stack_items > 0 {
                has_witness = true;
            }
            for _ in 0..stack_items {
                let item_len = read_compact_size(raw_tx, &mut pos)?;
                let item_len_usize = usize::try_from(item_len)
                    .map_err(|_| "witness item length overflow".to_string())?;
                advance_checked(raw_tx, &mut pos, item_len_usize, "witness item")?;
            }
        }
        if !has_witness {
            return Err("invalid BIP-144 SegWit tx: superfluous empty witness record".to_string());
        }
    }

    let locktime_start = pos;
    advance_checked(raw_tx, &mut pos, 4, "nLockTime")?;

    let tx_slice = &raw_tx[..pos];
    let total_size = tx_slice.len() as u64;
    if !is_segwit {
        let txid = sha256d(tx_slice);
        let weight_wu = total_size.saturating_mul(4);
        Ok(ParsedTxDetails {
            txid,
            wtxid: txid,
            is_segwit: false,
            weight_wu,
            has_null_prevout,
            consumed_len: pos,
        })
    } else {
        let base_len = 4 + (body_end - body_start) + 4;
        let mut stripped = Vec::with_capacity(base_len);
        stripped.extend_from_slice(&tx_slice[0..4]);
        stripped.extend_from_slice(&tx_slice[body_start..body_end]);
        stripped.extend_from_slice(&tx_slice[locktime_start..locktime_start + 4]);

        let txid = sha256d(&stripped);
        let wtxid = sha256d(tx_slice);
        let base_size = stripped.len() as u64;
        let weight_wu = base_size.saturating_mul(3).saturating_add(total_size);
        Ok(ParsedTxDetails {
            txid,
            wtxid,
            is_segwit: true,
            weight_wu,
            has_null_prevout,
            consumed_len: pos,
        })
    }
}

/// Pure-Rust consensus-exact Bitcoin wire transaction parser supporting both legacy and
/// BIP-141 / BIP-144 SegWit (`marker = 0x00, flag = 0x01`) transactions.
///
/// Returns `(txid_internal, wtxid_internal, is_segwit, weight_wu)`:
/// - `txid_internal = SHA256d(stripped_tx)` (internal little-endian byte order)
/// - `wtxid_internal = SHA256d(full_tx)` for SegWit, or `txid_internal` for legacy
/// - `weight_wu = base_size * 3 + total_size` (exact BIP-141 weight units)
pub fn parse_raw_tx_txid_and_wtxid(
    raw_tx: &[u8],
) -> Result<([u8; 32], [u8; 32], bool, u64), String> {
    let parsed = parse_raw_tx_prefix(raw_tx)?;
    if parsed.consumed_len != raw_tx.len() {
        return Err(format!(
            "trailing unparsed bytes in Bitcoin tx: parsed {} of {} bytes",
            parsed.consumed_len,
            raw_tx.len()
        ));
    }
    Ok((parsed.txid, parsed.wtxid, parsed.is_segwit, parsed.weight_wu))
}

fn validate_http_url(url: &str) -> Result<(), String> {
    let u = url.trim();
    let after_scheme = u
        .strip_prefix("http://")
        .or_else(|| u.strip_prefix("https://"))
        .ok_or_else(|| "URL must begin with http:// or https://".to_string())?;
    if u.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err("URL contains forbidden control characters".to_string());
    }
    let authority = after_scheme
        .split(&['/', '?', '#'][..])
        .next()
        .unwrap_or("");
    if authority.is_empty() {
        return Err("URL authority (host) cannot be empty".to_string());
    }
    if authority.contains('@') {
        return Err("URL authority must not contain embedded '@' userinfo".to_string());
    }
    Ok(())
}

fn curl_get_bounded(url: &str, timeout_secs: u64, max_bytes: usize) -> Result<String, String> {
    validate_http_url(url)?;
    let timeout = timeout_secs.clamp(2, 20);
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "-f",
        "--max-time",
        &timeout.to_string(),
        "--",
        url.trim(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn curl GET: {e}"))?;

    let mut buf = Vec::with_capacity(max_bytes.min(16_384));
    let mut truncated = false;
    if let Some(mut stdout) = child.stdout.take() {
        let mut chunk = [0u8; 4096];
        while buf.len() < max_bytes {
            let want = (max_bytes - buf.len()).min(chunk.len());
            match stdout.read(&mut chunk[..want]) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("error reading curl stdout: {e}"));
                }
            }
        }
        if buf.len() >= max_bytes {
            truncated = true;
        }
    }

    if truncated {
        let _ = child.kill();
        let _ = child.wait();
    } else {
        let status = child
            .wait()
            .map_err(|e| format!("curl wait failed: {e}"))?;
        if !status.success() {
            return Err(format!("curl GET {url} failed with status {status}"));
        }
    }

    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn parse_mempool_txid_hex_prefix(raw: &str, max_txids: usize) -> Vec<String> {
    let trimmed = raw.trim_start();
    if !trimmed.starts_with('[') {
        return Vec::new();
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(max_txids);
    let mut i = 1usize;
    while i < bytes.len() && out.len() < max_txids {
        if bytes[i] == b'"' {
            let start = i + 1;
            if start + 64 < bytes.len() && bytes[start + 64] == b'"' {
                if let Ok(hex) = std::str::from_utf8(&bytes[start..start + 64]) {
                    if decode_display_hex_to_internal(hex).is_ok() {
                        out.push(hex.to_ascii_lowercase());
                    }
                }
                i = start + 65;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Fetches up to `max_txs` real live Bitcoin Mainnet mempool transactions (raw serialized bytes
/// + real fees) from `https://blockstream.info/api` (with automatic fallback to
/// `https://mempool.space/api`).
///
/// For each transaction:
/// - Fetches `/api/tx/<txid>/hex` (strictly capped at `256 KiB` raw bytes) and `/api/tx/<txid>`
///   (to extract exact `fee` satoshis).
/// - Parses the raw bytes with [`parse_raw_tx_txid_and_wtxid`].
/// - Verifies `parsed_txid == api_txid` bit-for-bit.
/// - Enforces total BIP-141 block weight `<= 4,000,000 WU` (reserving headroom for header & coinbase).
pub fn fetch_live_mainnet_mempool_txs(max_txs: usize) -> Result<Vec<LiveMempoolTx>, String> {
    const MAX_RAW_TX_BYTES: usize = 256 * 1024;
    const HEADER_AND_COINBASE_RESERVE_WU: u64 = 4_000;

    let want = max_txs.clamp(1, 32);
    let providers = [
        ("blockstream.info", "https://blockstream.info/api"),
        ("mempool.space", "https://mempool.space/api"),
    ];

    let mut last_err = "no Esplora mempool provider succeeded".to_string();
    for (name, base) in providers {
        let txids_url = format!("{base}/mempool/txids");
        let txids_raw = match curl_get_bounded(&txids_url, 8, 16_384) {
            Ok(s) => s,
            Err(e) => {
                last_err = format!("{name} /mempool/txids failed: {e}");
                continue;
            }
        };

        let candidates = parse_mempool_txid_hex_prefix(&txids_raw, (want * 3).min(48));
        if candidates.is_empty() {
            last_err = format!("{name} returned zero valid mempool txids");
            continue;
        }

        let mut txs = Vec::with_capacity(want);
        let mut used_weight_wu = HEADER_AND_COINBASE_RESERVE_WU;

        for api_txid in candidates {
            if txs.len() >= want {
                break;
            }
            let hex_url = format!("{base}/tx/{api_txid}/hex");
            let raw_hex = match curl_get_bounded(&hex_url, 8, MAX_RAW_TX_BYTES * 2 + 16) {
                Ok(h) => h,
                Err(_) => continue,
            };
            let raw_tx = match decode_hex_bytes(&raw_hex) {
                Ok(b) if !b.is_empty() && b.len() <= MAX_RAW_TX_BYTES => b,
                _ => continue,
            };
            let (txid_le, wtxid_le, is_segwit, weight_wu) =
                match parse_raw_tx_txid_and_wtxid(&raw_tx) {
                    Ok(parsed) => parsed,
                    Err(_) => continue,
                };
            let parsed_txid_hex = hash_internal_to_display_hex(&txid_le);
            if parsed_txid_hex != api_txid {
                continue;
            }
            if used_weight_wu.saturating_add(weight_wu) > MAX_BLOCK_WEIGHT_WU {
                continue;
            }

            let meta_url = format!("{base}/tx/{api_txid}");
            let fee_sats = match curl_get_bounded(&meta_url, 8, 256 * 1024) {
                Ok(meta_json) => match PoolJsonCursor::parse(&meta_json) {
                    Ok(v) => v.get("fee").and_then(PoolJson::as_u64).unwrap_or(0),
                    Err(_) => 0,
                },
                Err(_) => 0,
            };

            used_weight_wu = used_weight_wu.saturating_add(weight_wu);
            txs.push(LiveMempoolTx {
                txid_hex: parsed_txid_hex,
                wtxid_hex: hash_internal_to_display_hex(&wtxid_le),
                raw_tx,
                fee_sats,
                weight_wu,
                is_segwit,
            });
        }

        if !txs.is_empty() {
            return Ok(txs);
        }
        last_err = format!("{name} yielded 0 verified raw mempool transactions");
    }

    Err(last_err)
}

/// Builds a consensus-exact BIP-34 + BIP-141 SegWit coinbase transaction (returning both the
/// stripped legacy-format bytes for `txid` computation and the full BIP-144 SegWit-serialized
/// bytes containing the 32-byte zero witness reserved value for block serialization).
fn build_segwit_coinbase_pair(
    height: u32,
    extra_nonce: &[u8],
    total_payout_sats: u64,
    payout_script: &[u8],
    witness_commitment_script: &[u8],
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if payout_script.is_empty() {
        return Err("coinbase payout_script cannot be empty".to_string());
    }
    if witness_commitment_script.len() != 38
        || witness_commitment_script[0..6] != [0x6a, 0x24, 0xaa, 0x21, 0xa9, 0xed]
    {
        return Err("invalid BIP-141 witness commitment script".to_string());
    }

    let mut script_sig = encode_bip34_height_script(height);
    let max_extra = 100usize.saturating_sub(script_sig.len());
    let take_extra = extra_nonce.len().min(max_extra);
    script_sig.extend_from_slice(&extra_nonce[..take_extra]);

    let tag = b"/swarm-sort-v4/";
    let rem = 100usize.saturating_sub(script_sig.len());
    script_sig.extend_from_slice(&tag[..tag.len().min(rem)]);
    if script_sig.len() > 100 {
        script_sig.truncate(100);
    }
    while script_sig.len() < 2 {
        script_sig.push(0x00);
    }

    // Common body: vin_count || null prevout || scriptSig || sequence || vout_count || vout[0] || vout[1]
    let mut body = Vec::with_capacity(
        64 + script_sig.len() + payout_script.len() + witness_commitment_script.len(),
    );
    body.push(0x01); // vin count = 1
    body.extend_from_slice(&[0u8; 32]); // null prevout hash
    body.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // null prevout vout
    body.extend_from_slice(&encode_compact_size(script_sig.len() as u64));
    body.extend_from_slice(&script_sig);
    body.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // nSequence

    body.push(0x02); // vout count = 2 (payout + BIP-141 witness commitment)
    // vout[0]: block subsidy + collected mempool fees -> payout_script
    body.extend_from_slice(&total_payout_sats.to_le_bytes());
    body.extend_from_slice(&encode_compact_size(payout_script.len() as u64));
    body.extend_from_slice(payout_script);
    // vout[1]: 0 sats -> OP_RETURN 0x24 0xaa21a9ed <32-byte witness commitment>
    body.extend_from_slice(&0u64.to_le_bytes());
    body.extend_from_slice(&encode_compact_size(witness_commitment_script.len() as u64));
    body.extend_from_slice(witness_commitment_script);

    // 1. Stripped (non-witness) serialization for coinbase txid
    let mut stripped = Vec::with_capacity(8 + body.len());
    stripped.extend_from_slice(&2u32.to_le_bytes()); // nVersion = 2
    stripped.extend_from_slice(&body);
    stripped.extend_from_slice(&0u32.to_le_bytes()); // nLockTime = 0

    // 2. Full BIP-144 SegWit serialization with 32-byte zero witness reserved value
    let mut segwit = Vec::with_capacity(8 + 2 + body.len() + 34);
    segwit.extend_from_slice(&2u32.to_le_bytes()); // nVersion = 2
    segwit.push(0x00); // BIP-144 marker
    segwit.push(0x01); // BIP-144 flag
    segwit.extend_from_slice(&body);
    segwit.push(0x01); // 1 witness stack item for coinbase input 0
    segwit.push(0x20); // 32 bytes
    segwit.extend_from_slice(&[0u8; 32]); // witness reserved value (all zeros)
    segwit.extend_from_slice(&0u32.to_le_bytes()); // nLockTime = 0

    Ok((stripped, segwit))
}

/// Assembles a complete consensus-exact BIP-34 + BIP-141 SegWit Bitcoin Mainnet block from
/// raw mempool transactions:
/// - Re-verifies every transaction via [`parse_raw_tx_txid_and_wtxid`].
/// - Computes the exact BIP-141 witness Merkle root (with coinbase `wtxid = [0u8; 32]`) and
///   witness commitment `OP_RETURN 0x24 0xaa21a9ed <SHA256d(wtxid_merkle_root || 0x00*32)>`.
/// - Builds a BIP-34 + BIP-141 SegWit coinbase paying `block_subsidy_sats(height) + sum(fee_sats)`.
/// - Enforces consensus block weight `<= 4,000,000 WU`.
/// - Computes the exact txid Merkle root, builds the 80-byte [`BlockHeader`], and serializes
///   the complete multi-tx raw SegWit block hex ready for `submitblock`.
pub fn assemble_full_segwit_mainnet_block(
    height: u32,
    prev_hash_display: &str,
    bits: u32,
    ntime: u32,
    payout_script: &[u8],
    txs: &[LiveMempoolTx],
    extra_nonce: &[u8],
) -> Result<AssembledFullBlock, String> {
    let prev_hash_le = decode_display_hex_to_internal(prev_hash_display)?;
    let subsidy_sats = block_subsidy_sats(height);

    let mut txids_internal = Vec::with_capacity(1 + txs.len());
    let mut wtxids_internal = Vec::with_capacity(1 + txs.len());
    let mut raw_tx_vecs = Vec::with_capacity(txs.len());

    // Index 0 placeholder for coinbase txid; BIP-141 fixes coinbase wtxid to 32 zero bytes!
    txids_internal.push([0u8; 32]);
    wtxids_internal.push([0u8; 32]);

    let mut total_fees_sats = 0u64;
    let mut txs_weight_wu = 0u64;
    let mut segwit_tx_count = 0usize;
    let mut seen_txids: HashSet<[u8; 32]> = HashSet::with_capacity(txs.len());

    for tx in txs {
        let parsed = parse_raw_tx_prefix(&tx.raw_tx)?;
        if parsed.consumed_len != tx.raw_tx.len() {
            return Err(format!(
                "trailing unparsed bytes in mempool tx {}: parsed {} of {} bytes",
                tx.txid_hex,
                parsed.consumed_len,
                tx.raw_tx.len()
            ));
        }
        if parsed.has_null_prevout {
            return Err(format!(
                "non-coinbase mempool tx {} contains null prevout (coinbase input)",
                tx.txid_hex
            ));
        }
        let expected_txid = decode_display_hex_to_internal(&tx.txid_hex)?;
        if parsed.txid != expected_txid {
            return Err(format!(
                "mempool tx txid mismatch: declared {} vs parsed {}",
                tx.txid_hex,
                hash_internal_to_display_hex(&parsed.txid)
            ));
        }
        if !seen_txids.insert(parsed.txid) {
            return Err(format!(
                "duplicate transaction txid {} in block assembly",
                hash_internal_to_display_hex(&parsed.txid)
            ));
        }
        total_fees_sats = total_fees_sats
            .checked_add(tx.fee_sats)
            .ok_or_else(|| "mempool tx fees overflow u64".to_string())?;
        if total_fees_sats > MAX_MONEY_SATS {
            return Err(format!(
                "total mempool fees {total_fees_sats} sats exceed MAX_MONEY ({MAX_MONEY_SATS} sats)"
            ));
        }
        txs_weight_wu = txs_weight_wu
            .checked_add(parsed.weight_wu)
            .ok_or_else(|| "block transaction weight overflow u64".to_string())?;
        if parsed.is_segwit {
            segwit_tx_count += 1;
        }
        txids_internal.push(parsed.txid);
        wtxids_internal.push(parsed.wtxid);
        raw_tx_vecs.push(tx.raw_tx.clone());
    }

    // BIP-141 witness commitment = SHA256d(wtxid_merkle_root || 0x00*32)
    let wtxid_merkle_root = compute_merkle_root(&wtxids_internal);
    let mut commit_preimage = [0u8; 64];
    commit_preimage[0..32].copy_from_slice(&wtxid_merkle_root);
    // bytes 32..64 are witness_reserved_value = [0u8; 32]
    let commit_hash = sha256d(&commit_preimage);

    let mut witness_commitment_script = Vec::with_capacity(38);
    witness_commitment_script.extend_from_slice(&[0x6a, 0x24, 0xaa, 0x21, 0xa9, 0xed]);
    witness_commitment_script.extend_from_slice(&commit_hash);

    let total_payout_sats = subsidy_sats
        .checked_add(total_fees_sats)
        .ok_or_else(|| "coinbase total payout overflows u64".to_string())?;
    if total_payout_sats > MAX_MONEY_SATS {
        return Err(format!(
            "coinbase total payout {total_payout_sats} sats exceeds MAX_MONEY ({MAX_MONEY_SATS} sats)"
        ));
    }
    let (coinbase_raw_stripped, coinbase_raw_segwit) = build_segwit_coinbase_pair(
        height,
        extra_nonce,
        total_payout_sats,
        payout_script,
        &witness_commitment_script,
    )?;

    let (cb_txid, _cb_wtxid, cb_is_segwit, cb_weight_wu) =
        parse_raw_tx_txid_and_wtxid(&coinbase_raw_segwit)?;
    if !cb_is_segwit || cb_txid != sha256d(&coinbase_raw_stripped) {
        return Err("internal error: SegWit coinbase failed txid verification".to_string());
    }
    if seen_txids.contains(&cb_txid) {
        return Err("duplicate txid collision between coinbase and mempool transaction".to_string());
    }
    txids_internal[0] = cb_txid;

    let tx_count = txids_internal.len();
    let tx_count_varint_len = encode_compact_size(tx_count as u64).len() as u64;
    let total_weight_wu = (80u64 + tx_count_varint_len)
        .saturating_mul(4)
        .saturating_add(cb_weight_wu)
        .saturating_add(txs_weight_wu);
    if total_weight_wu > MAX_BLOCK_WEIGHT_WU {
        return Err(format!(
            "assembled block weight {total_weight_wu} WU exceeds BIP-141 consensus limit {MAX_BLOCK_WEIGHT_WU} WU"
        ));
    }

    let merkle_root = compute_merkle_root(&txids_internal);
    let header = BlockHeader {
        version: 0x2000_0000,
        prev_block_hash: prev_hash_le,
        merkle_root,
        timestamp: ntime,
        bits,
        nonce: 0,
    };

    let full_block_hex = serialize_full_block_hex(&header, &coinbase_raw_segwit, &raw_tx_vecs);
    let total_size_bytes = full_block_hex.len() / 2;

    Ok(AssembledFullBlock {
        height,
        header,
        coinbase_txid_hex: hash_internal_to_display_hex(&cb_txid),
        coinbase_raw_segwit,
        coinbase_raw_stripped,
        witness_merkle_root_hex: hash_internal_to_display_hex(&wtxid_merkle_root),
        witness_commitment_script_hex: bytes_to_hex(&witness_commitment_script),
        merkle_root_display_hex: hash_internal_to_display_hex(&merkle_root),
        subsidy_sats,
        total_fees_sats,
        total_payout_sats,
        tx_count,
        segwit_tx_count,
        total_weight_wu,
        total_size_bytes,
        full_block_hex,
    })
}

// =============================================================================
// 5. Exact 256-Bit Share Difficulty Math & Operational Live Stratum v1 Miner
// =============================================================================

/// Computes the exact 256-bit big-endian (display-order) Stratum v1 share target
/// `floor(diff1_target / difficulty)`, where `diff1_target = 0x00000000ffff0000...`
/// (`0xffff * 2^208`), using exact IEEE-754 mantissa/exponent decomposition and 256-bit
/// binary long division.
pub fn share_target_from_difficulty(difficulty: f64) -> [u8; 32] {
    if difficulty.is_nan() || difficulty <= 0.0 {
        return [0xffu8; 32];
    }
    if difficulty.is_infinite() {
        return [0u8; 32];
    }

    // Exact IEEE-754 binary decomposition: difficulty = m * 2^e
    let bits = difficulty.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    let (m, e): (u64, i32) = if exp_bits == 0 {
        if frac_bits == 0 {
            return [0xffu8; 32];
        }
        (frac_bits, -1022 - 52)
    } else {
        ((1u64 << 52) | frac_bits, (exp_bits - 1023) - 52)
    };

    // Target = floor((0xffff * 2^(208 - e)) / m)
    let shift = 208 - e;
    if shift >= 256 + 53 {
        return [0xffu8; 32];
    }
    let top_bit = shift + 15;
    if top_bit < 0 {
        return [0u8; 32];
    }

    let divisor = m as u128;
    let mut rem: u128 = 0;
    let mut target = [0u8; 32];

    for b in (0..=top_bit).rev() {
        let dividend_bit = if b >= shift && b <= shift + 15 { 1u128 } else { 0u128 };
        rem = (rem << 1) | dividend_bit;
        if rem >= divisor {
            rem -= divisor;
            if b >= 256 {
                return [0xffu8; 32];
            }
            let bu = b as usize;
            target[31 - (bu / 8)] |= 1u8 << (bu % 8);
        }
    }

    target
}

/// Computes the exact Stratum v1 share difficulty (`diff1_target / hash_be`) achieved by a
/// 256-bit big-endian (display-order) `SHA-256d` digest `hash_be`.
pub fn difficulty_from_hash_be(hash_be: &[u8; 32]) -> f64 {
    let mut val = 0.0_f64;
    for &b in hash_be {
        val = val * 256.0 + (b as f64);
    }
    if val <= 0.0 {
        return f64::INFINITY;
    }
    DIFF1_TARGET_F64 / val
}

/// Configuration for [`run_live_stratum_mining_session`].
#[derive(Clone, Debug)]
pub struct LiveStratumPoolConfig {
    pub host_port: String,
    pub worker: String,
    pub password: String,
    pub duration_secs: f64,
    pub max_hashes: Option<u64>,
    pub num_threads: usize,
    pub suggest_difficulty: Option<f64>,
    pub connect_timeout_secs: u64,
    pub measure_openssl_baseline: bool,
    pub seed: u64,
}

impl Default for LiveStratumPoolConfig {
    fn default() -> Self {
        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1);
        Self {
            host_port: "public-pool.io:21496".to_string(),
            worker: "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4.swarm4".to_string(),
            password: "x".to_string(),
            duration_secs: 15.0,
            max_hashes: None,
            num_threads,
            suggest_difficulty: None,
            connect_timeout_secs: 10,
            measure_openssl_baseline: false,
            seed: 42,
        }
    }
}

/// Complete empirical report for an operational Stratum v1 TCP mining session.
#[derive(Clone, Debug)]
pub struct LiveStratumSessionReport {
    pub pool_endpoint: String,
    pub connected: bool,
    pub authorized: bool,
    pub version_rolling_active: bool,
    pub version_rolling_mask: u32,
    pub negotiated_difficulty: f64,
    pub jobs_received: u64,
    pub stale_work_swaps: u64,
    pub clean_jobs_received: u64,
    pub duration_secs: f64,
    pub total_hashes: u64,
    pub sustained_hashrate_hps: f64,
    pub engine_used: String,
    pub best_share_difficulty: f64,
    pub best_leading_zeros: u32,
    pub best_hash_hex: String,
    pub shares_submitted: u64,
    pub shares_accepted: u64,
    pub shares_rejected: u64,
    pub rejection_reasons: Vec<String>,
    pub valid_mainnet_blocks: u64,
    pub actual_btc_earnings_btc: f64,
    pub power_audit: HardwarePowerAudit,
    pub openssl_baseline: Option<LocalOpenSslBaseline>,
    pub is_live_mainnet_pool: bool,
    pub honest_verdict: String,
}

impl LiveStratumSessionReport {
    /// Serializes this Stratum v1 mining session report to valid RFC-8259 JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"pool_endpoint\": \"{}\",\n",
            json_escape(&self.pool_endpoint)
        ));
        out.push_str(&format!("  \"connected\": {},\n", self.connected));
        out.push_str(&format!("  \"authorized\": {},\n", self.authorized));
        out.push_str(&format!(
            "  \"version_rolling_active\": {},\n",
            self.version_rolling_active
        ));
        out.push_str(&format!(
            "  \"version_rolling_mask\": \"0x{:08x}\",\n",
            self.version_rolling_mask
        ));
        out.push_str(&format!(
            "  \"negotiated_difficulty\": {},\n",
            fmt_json_f64(self.negotiated_difficulty, 8)
        ));
        out.push_str(&format!("  \"jobs_received\": {},\n", self.jobs_received));
        out.push_str(&format!(
            "  \"stale_work_swaps\": {},\n",
            self.stale_work_swaps
        ));
        out.push_str(&format!(
            "  \"clean_jobs_received\": {},\n",
            self.clean_jobs_received
        ));
        out.push_str(&format!(
            "  \"duration_secs\": {},\n",
            fmt_json_f64(self.duration_secs, 4)
        ));
        out.push_str(&format!("  \"total_hashes\": {},\n", self.total_hashes));
        out.push_str(&format!(
            "  \"sustained_hashrate_hps\": {},\n",
            fmt_json_f64(self.sustained_hashrate_hps, 2)
        ));
        out.push_str(&format!(
            "  \"engine_used\": \"{}\",\n",
            json_escape(&self.engine_used)
        ));
        out.push_str(&format!(
            "  \"best_share_difficulty\": {},\n",
            fmt_json_f64(self.best_share_difficulty, 8)
        ));
        out.push_str(&format!(
            "  \"best_leading_zeros\": {},\n",
            self.best_leading_zeros
        ));
        out.push_str(&format!(
            "  \"best_hash_hex\": \"{}\",\n",
            json_escape(&self.best_hash_hex)
        ));
        out.push_str(&format!(
            "  \"shares_submitted\": {},\n",
            self.shares_submitted
        ));
        out.push_str(&format!(
            "  \"shares_accepted\": {},\n",
            self.shares_accepted
        ));
        out.push_str(&format!(
            "  \"shares_rejected\": {},\n",
            self.shares_rejected
        ));
        out.push_str("  \"rejection_reasons\": [");
        for (i, r) in self.rejection_reasons.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("\"{}\"", json_escape(r)));
        }
        out.push_str("],\n");
        out.push_str(&format!(
            "  \"valid_mainnet_blocks\": {},\n",
            self.valid_mainnet_blocks
        ));
        out.push_str(&format!(
            "  \"actual_btc_earnings_btc\": {},\n",
            fmt_json_f64(self.actual_btc_earnings_btc, 8)
        ));
        out.push_str("  \"power_audit\": ");
        out.push_str(&self.power_audit.to_json().replace('\n', "\n  "));
        out.push_str(",\n");
        match &self.openssl_baseline {
            Some(b) => {
                out.push_str("  \"openssl_baseline\": ");
                out.push_str(&b.to_json().replace('\n', "\n  "));
                out.push_str(",\n");
            }
            None => out.push_str("  \"openssl_baseline\": null,\n"),
        }
        out.push_str(&format!(
            "  \"is_live_mainnet_pool\": {},\n",
            self.is_live_mainnet_pool
        ));
        out.push_str(&format!(
            "  \"honest_verdict\": \"{}\"\n",
            json_escape(&self.honest_verdict)
        ));
        out.push_str("}\n");
        out
    }
}

/// Returns `true` if `ip` is a loopback, private, link-local, unspecified, CGNAT (`100.64.0.0/10`),
/// broadcast/multicast, IPv6 ULA (`fc00::/7`), or IPv4-mapped private/local address.
pub fn is_local_or_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xc0) == 64) // CGNAT 100.64.0.0/10
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_local_or_private_ip(IpAddr::V4(v4));
            }
            let segs = v6.segments();
            let is_ula = (segs[0] & 0xfe00) == 0xfc00; // fc00::/7
            let is_link_local = (segs[0] & 0xffc0) == 0xfe80; // fe80::/10
            let is_ipv4_compat = segs[0..6] == [0; 6] && (segs[6] != 0 || segs[7] > 1);
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_ula
                || is_link_local
                || is_ipv4_compat
        }
    }
}

pub fn is_local_or_private_endpoint(endpoint: &str) -> bool {
    let clean = endpoint
        .trim()
        .trim_start_matches("stratum+tcp://")
        .trim_start_matches("tcp://");
    let host = if clean.starts_with('[') {
        clean
            .split(']')
            .next()
            .unwrap_or(clean)
            .trim_start_matches('[')
    } else if clean.matches(':').count() == 1 {
        clean.rsplit_once(':').map_or(clean, |(h, _)| h)
    } else {
        clean
    };
    let host_no_zone = host.split('%').next().unwrap_or(host);
    if let Ok(ip) = host_no_zone.parse::<IpAddr>() {
        return is_local_or_private_ip(ip);
    }
    let h = host_no_zone.to_ascii_lowercase();
    let h_trimmed = h.trim_end_matches('.');
    h_trimmed.is_empty()
        || h_trimmed == "localhost"
        || h_trimmed.ends_with(".localhost")
        || h_trimmed.ends_with(".local")
        || h_trimmed.ends_with(".internal")
}

/// Reads a single `\n`-delimited line from a `BufReader<TcpStream>` without losing partial bytes
/// when a short read timeout fires (`WouldBlock` / `TimedOut`), enforcing an optional hard
/// wall-clock `deadline` on every read to defeat slow-loris peers.
enum LineReadStatus {
    Line(String),
    TimedOut,
    Eof,
}

fn poll_bounded_line(
    reader: &mut BufReader<TcpStream>,
    pending_buf: &mut Vec<u8>,
    max_bytes: usize,
    deadline: Option<Instant>,
) -> Result<LineReadStatus, String> {
    loop {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return Ok(LineReadStatus::TimedOut);
            }
        }
        let (consumed, finished) = match reader.fill_buf() {
            Ok([]) => {
                if !pending_buf.is_empty() {
                    let s = String::from_utf8(std::mem::take(pending_buf))
                        .map_err(|e| format!("invalid UTF-8 from Stratum peer: {e}"))?;
                    return Ok(LineReadStatus::Line(s));
                }
                return Ok(LineReadStatus::Eof);
            }
            Ok(avail) => {
                if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
                    if pending_buf.len() + nl_pos > max_bytes {
                        return Err(format!("Stratum JSON line exceeded {max_bytes} bytes"));
                    }
                    pending_buf.extend_from_slice(&avail[..nl_pos]);
                    (nl_pos + 1, true)
                } else {
                    if pending_buf.len() + avail.len() > max_bytes {
                        return Err(format!("Stratum JSON line exceeded {max_bytes} bytes"));
                    }
                    pending_buf.extend_from_slice(avail);
                    (avail.len(), false)
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return Ok(LineReadStatus::TimedOut);
                    }
                    continue;
                }
                return Ok(LineReadStatus::TimedOut);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("Stratum TCP read error: {e}")),
        };
        reader.consume(consumed);
        if finished {
            let line = String::from_utf8(std::mem::take(pending_buf))
                .map_err(|e| format!("invalid UTF-8 from Stratum peer: {e}"))?;
            return Ok(LineReadStatus::Line(line));
        }
    }
}

/// Parses a Stratum BIP-310 / BIP-320 version-rolling hex mask (accepting optional `0x`/`0X`
/// prefix) and intersects it strictly with `BIP320_VERSION_MASK`. Returns `None` on invalid hex.
fn parse_version_rolling_mask(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() || hex.len() > 8 {
        return None;
    }
    u32::from_str_radix(hex, 16)
        .ok()
        .map(|m| m & BIP320_VERSION_MASK)
}

/// Parses a Stratum `mining.configure` (`id == 1`) response into `(version_rolling_active, mask)`.
/// On error, false, missing mask, or unparseable hex, safely disables rolling (`(false, 0)`) —
/// NEVER silently widens to `BIP320_VERSION_MASK`.
fn parse_configure_version_rolling(msg: &PoolJson) -> Option<(bool, u32)> {
    let err_null = msg.get("error").map(PoolJson::is_null).unwrap_or(true);
    if !err_null {
        return Some((false, 0));
    }
    let res = msg.get("result")?;
    let enabled = res
        .get("version-rolling")
        .and_then(PoolJson::as_bool)
        .unwrap_or(false);
    if !enabled {
        return Some((false, 0));
    }
    let mask = res
        .get("version-rolling.mask")
        .and_then(PoolJson::as_str)
        .and_then(parse_version_rolling_mask)
        .unwrap_or(0);
    Some((mask != 0, mask))
}

/// Encodes `(tid, slice_counter)` cleanly into an exact `en2_sz`-byte (`1..=32`) `extranonce2`
/// vector with zero cross-thread collisions for up to 32 worker threads:
/// - `en2_sz == 1`: partitions `[0..256)` into disjoint per-thread sub-ranges.
/// - `en2_sz >= 2`: places `(tid & 0xff)` in byte 0 and little-endian `slice_counter` in bytes `1..`.
fn encode_extranonce2_bytes(
    en2_sz: usize,
    tid: usize,
    num_threads: usize,
    slice_counter: u64,
) -> Vec<u8> {
    let sz = en2_sz.clamp(1, 32);
    if sz == 1 {
        let threads = num_threads.clamp(1, 32);
        let stride = (256 / threads).max(1);
        let base = (tid % threads) * stride;
        let offset = (slice_counter as usize) % stride;
        return vec![(base + offset) as u8];
    }
    let mut out = vec![0u8; sz];
    out[0] = (tid & 0xff) as u8;
    let ctr = slice_counter.to_le_bytes();
    let copy_len = (sz - 1).min(ctr.len());
    out[1..1 + copy_len].copy_from_slice(&ctr[..copy_len]);
    out
}

fn parse_notify_job(
    params: &[PoolJson],
    extra_nonce1: &[u8],
    extranonce2_size: usize,
    version_mask: u32,
) -> Result<(StratumJob, bool), String> {
    if !(1..=32).contains(&extranonce2_size) {
        return Err(format!(
            "invalid negotiated extranonce2_size {extranonce2_size} (must be in 1..=32)"
        ));
    }
    if params.len() < 8 {
        return Err(format!(
            "mining.notify expected >= 8 params, got {}",
            params.len()
        ));
    }
    let job_id = params[0]
        .as_str()
        .ok_or_else(|| "mining.notify params[0] (job_id) must be string".to_string())?
        .to_string();
    let prevhash_hex = params[1]
        .as_str()
        .ok_or_else(|| "mining.notify params[1] (prevhash) must be string".to_string())?;
    let prev_hash_le = stratum_hex_to_prev_hash_le(prevhash_hex)?;
    let coinb1 = decode_hex_bytes(
        params[2]
            .as_str()
            .ok_or_else(|| "mining.notify params[2] (coinb1) must be string".to_string())?,
    )?;
    let coinb2 = decode_hex_bytes(
        params[3]
            .as_str()
            .ok_or_else(|| "mining.notify params[3] (coinb2) must be string".to_string())?,
    )?;

    let branch_arr = params[4]
        .as_arr()
        .ok_or_else(|| "mining.notify params[4] (merkle_branch) must be array".to_string())?;
    let mut merkle_branches = Vec::with_capacity(branch_arr.len());
    for item in branch_arr {
        let hex = item
            .as_str()
            .ok_or_else(|| "merkle_branch item must be hex string".to_string())?;
        let raw = decode_hex_bytes(hex)?;
        if raw.len() != 32 {
            return Err(format!("merkle_branch item must be 32 bytes, got {}", raw.len()));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&raw);
        merkle_branches.push(arr);
    }

    let version = u32::from_str_radix(
        params[5]
            .as_str()
            .ok_or_else(|| "mining.notify params[5] (version) must be hex string".to_string())?
            .trim(),
        16,
    )
    .map_err(|e| format!("invalid mining.notify version: {e}"))?;

    let bits = u32::from_str_radix(
        params[6]
            .as_str()
            .ok_or_else(|| "mining.notify params[6] (nbits) must be hex string".to_string())?
            .trim(),
        16,
    )
    .map_err(|e| format!("invalid mining.notify nbits: {e}"))?;

    let ntime = u32::from_str_radix(
        params[7]
            .as_str()
            .ok_or_else(|| "mining.notify params[7] (ntime) must be hex string".to_string())?
            .trim(),
        16,
    )
    .map_err(|e| format!("invalid mining.notify ntime: {e}"))?;

    let clean_jobs = params.get(8).and_then(PoolJson::as_bool).unwrap_or(false);

    let job = StratumJob {
        job_id,
        prev_hash_le,
        coinb1,
        coinb2,
        merkle_branches,
        version,
        bits,
        ntime,
        extra_nonce1: extra_nonce1.to_vec(),
        extranonce2_size,
        version_mask,
    };
    Ok((job, clean_jobs))
}

#[derive(Clone, Debug)]
struct ActiveStratumJob {
    job: StratumJob,
    pool_difficulty: f64,
    share_target_be: [u8; 32],
    block_target_be: Option<[u8; 32]>,
    version_rolling_active: bool,
    version_mask: u32,
    epoch: u64,
    clean_epoch: u64,
}

struct SharedPoolSession {
    active: Mutex<ActiveStratumJob>,
    worker_abort_flags: Vec<Arc<AtomicBool>>,
    stop_hashing: AtomicBool,
    stop_reader: AtomicBool,
    reader_exited: Arc<AtomicBool>,
    total_hashes: AtomicU64,
    jobs_received: AtomicU64,
    clean_jobs_received: AtomicU64,
    stale_work_swaps: AtomicU64,
    shares_submitted: AtomicU64,
    shares_accepted: AtomicU64,
    shares_rejected: AtomicU64,
    valid_mainnet_blocks: AtomicU64,
    next_submit_id: AtomicU64,
    /// Maps in-flight `mining.submit` JSON-RPC IDs to whether the submitted candidate
    /// qualifies as a genuine live mainnet block candidate (`meets_block_target &&
    /// is_live_mainnet_pool && compact_bits_to_difficulty(job.bits) >= 1e12`).
    pending_submits: Mutex<HashMap<u64, bool>>,
    rejection_reasons: Mutex<Vec<String>>,
    writer: Mutex<TcpStream>,
}

struct ReaderExitGuard(Arc<AtomicBool>);
impl Drop for ReaderExitGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn format_stratum_submit_with_id(
    submit_id: u64,
    job: &StratumJob,
    worker: &str,
    extra_nonce2: &[u8],
    ntime: u32,
    nonce: u32,
    version_bits: Option<u32>,
) -> String {
    let en2_hex = bytes_to_hex(extra_nonce2);
    match version_bits {
        Some(vbits) => format!(
            "{{\"id\":{submit_id},\"method\":\"mining.submit\",\"params\":[\"{}\",\"{}\",\"{}\",\"{:08x}\",\"{:08x}\",\"{:08x}\"]}}\n",
            json_escape(worker),
            json_escape(&job.job_id),
            en2_hex,
            ntime,
            nonce,
            vbits
        ),
        None => format!(
            "{{\"id\":{submit_id},\"method\":\"mining.submit\",\"params\":[\"{}\",\"{}\",\"{}\",\"{:08x}\",\"{:08x}\"]}}\n",
            json_escape(worker),
            json_escape(&job.job_id),
            en2_hex,
            ntime,
            nonce
        ),
    }
}

struct WorkerSummary {
    best_hash_internal: [u8; 32],
    best_leading_zeros: u32,
    has_best: bool,
}

/// Connects to a real Stratum v1 TCP mining pool, negotiates `mining.configure` (BIP-320),
/// `mining.subscribe` (`swarm-sort/4.0.0`), optional `mining.suggest_difficulty`, and
/// `mining.authorize`, spawns a dedicated concurrent TCP reader thread for real-time
/// `mining.set_difficulty` / `mining.notify` (`clean_jobs`) stale-work updates and share
/// acceptance tracking, and mines with `num_threads` 16-lane safe-Rust SIMD workers for
/// `duration_secs` (or until `max_hashes` is reached).
pub fn run_live_stratum_mining_session(
    cfg: &LiveStratumPoolConfig,
) -> Result<LiveStratumSessionReport, String> {
    // A2-BLOCKER-4: Validate finite positive duration & safe endpoint BEFORE any DNS/TCP/threads!
    if !cfg.duration_secs.is_finite() || cfg.duration_secs <= 0.0 {
        return Err("duration_secs must be finite and > 0".to_string());
    }

    let endpoint = cfg
        .host_port
        .trim()
        .trim_start_matches("stratum+tcp://")
        .trim_start_matches("tcp://")
        .to_string();
    if endpoint.is_empty() {
        return Err("Stratum pool host:port cannot be empty".to_string());
    }
    if endpoint.contains('@') {
        return Err("Stratum pool host:port must not contain '@' userinfo".to_string());
    }
    if endpoint.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err("Stratum pool host:port contains forbidden control characters".to_string());
    }

    let timeout = Duration::from_secs(cfg.connect_timeout_secs.clamp(2, 60));
    let mut addrs = endpoint
        .to_socket_addrs()
        .map_err(|e| format!("failed resolving Stratum pool '{endpoint}': {e}"))?;
    let addr = addrs
        .next()
        .ok_or_else(|| format!("Stratum pool '{endpoint}' resolved to zero addresses"))?;

    // A2-MAJOR-3: Classify BOTH endpoint string AND actual resolved socket IP!
    let is_live_mainnet_pool =
        !is_local_or_private_endpoint(&endpoint) && !is_local_or_private_ip(addr.ip());

    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Stratum TCP connect to {endpoint} failed: {e}"))?;
    // A2-MAJOR-4: Use short 100ms read timeout slices so slow-loris peers cannot stall past deadline
    stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .map_err(|e| format!("failed setting Stratum read timeout: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("failed setting Stratum write timeout: {e}"))?;
    let _ = stream.set_nodelay(true);

    let mut write_stream = stream
        .try_clone()
        .map_err(|e| format!("failed cloning Stratum TcpStream: {e}"))?;
    let mut reader = BufReader::new(stream);

    // Full Stratum v1 negotiation in exact order:
    // 1. mining.configure (BIP-320 version-rolling; min-bit-count=2 for broad pool interoperability)
    // 2. mining.subscribe (honest user-agent "swarm-sort/4.0.0")
    // 3. optional mining.suggest_difficulty
    // 4. mining.authorize
    let cfg_msg = format!(
        "{{\"id\":1,\"method\":\"mining.configure\",\"params\":[[\"version-rolling\"],{{\"version-rolling.mask\":\"{:08x}\",\"version-rolling.min-bit-count\":2}}]}}\n",
        BIP320_VERSION_MASK
    );
    let sub_msg = format!(
        "{{\"id\":2,\"method\":\"mining.subscribe\",\"params\":[\"{}\"]}}\n",
        STRATUM_USER_AGENT
    );
    let suggest_msg = cfg.suggest_difficulty.and_then(|d| {
        if d.is_finite() && d > 0.0 {
            Some(format!(
                "{{\"id\":3,\"method\":\"mining.suggest_difficulty\",\"params\":[{d}]}}\n"
            ))
        } else {
            None
        }
    });
    let auth_msg = format!(
        "{{\"id\":4,\"method\":\"mining.authorize\",\"params\":[\"{}\",\"{}\"]}}\n",
        json_escape(&cfg.worker),
        json_escape(&cfg.password)
    );

    write_stream
        .write_all(cfg_msg.as_bytes())
        .and_then(|_| write_stream.write_all(sub_msg.as_bytes()))
        .and_then(|_| {
            if let Some(ref s) = suggest_msg {
                write_stream.write_all(s.as_bytes())
            } else {
                Ok(())
            }
        })
        .and_then(|_| write_stream.write_all(auth_msg.as_bytes()))
        .and_then(|_| write_stream.flush())
        .map_err(|e| format!("failed sending Stratum v1 negotiation: {e}"))?;

    let mut extra_nonce1: Option<Vec<u8>> = None;
    let mut extranonce2_size: Option<usize> = None;
    let mut version_rolling_active = false;
    let mut version_rolling_mask: u32 = 0;
    let mut authorized = false;
    let mut pool_difficulty: f64 = 1.0;
    let mut initial_notify_params: Option<Vec<PoolJson>> = None;
    let mut initial_jobs_received: u64 = 0;
    let mut initial_clean_jobs: u64 = 0;
    let mut pending_buf: Vec<u8> = Vec::with_capacity(512);

    let handshake_deadline = Instant::now() + timeout;
    for _ in 0..128 {
        if Instant::now() >= handshake_deadline {
            break;
        }
        let line = match poll_bounded_line(
            &mut reader,
            &mut pending_buf,
            131_072,
            Some(handshake_deadline),
        )? {
            LineReadStatus::Line(l) => l,
            LineReadStatus::TimedOut => break,
            LineReadStatus::Eof => {
                return Err("Stratum pool closed connection during handshake".to_string());
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg = PoolJsonCursor::parse(trimmed)
            .map_err(|e| format!("malformed Stratum JSON during handshake: {e}"))?;

        // A2-BLOCKER-1: Dispatch server methods FIRST (servers may send non-null integer `id`
        // on `mining.notify` / `mining.set_difficulty`), then JSON-RPC responses in `else if`!
        if let Some(method) = msg.get("method").and_then(PoolJson::as_str) {
            match method {
                "mining.set_difficulty" => {
                    if let Some(d) = msg
                        .get("params")
                        .and_then(PoolJson::as_arr)
                        .and_then(|p| p.first())
                        .and_then(PoolJson::as_f64)
                    {
                        if d.is_finite() && d > 0.0 {
                            pool_difficulty = d;
                        }
                    }
                }
                "mining.set_version_mask" => {
                    let masked = msg
                        .get("params")
                        .and_then(PoolJson::as_arr)
                        .and_then(|p| p.first())
                        .and_then(PoolJson::as_str)
                        .and_then(parse_version_rolling_mask)
                        .unwrap_or(0);
                    version_rolling_mask = masked;
                    version_rolling_active = masked != 0;
                }
                "mining.notify" => {
                    if let Some(arr) = msg.get("params").and_then(PoolJson::as_arr) {
                        initial_jobs_received += 1;
                        if arr.get(8).and_then(PoolJson::as_bool).unwrap_or(false) {
                            initial_clean_jobs += 1;
                        }
                        initial_notify_params = Some(arr.to_vec());
                    }
                }
                _ => {}
            }
        } else if let Some(id_val) = msg.get("id").and_then(PoolJson::as_u64) {
            match id_val {
                1 => {
                    // mining.configure (optional — safe fallback to mask=0 on invalid/missing hex)
                    if let Some((vr_active, vr_mask)) = parse_configure_version_rolling(&msg) {
                        version_rolling_active = vr_active;
                        version_rolling_mask = vr_mask;
                    }
                }
                2 => {
                    // mining.subscribe — require exact negotiated extranonce2_size in 1..=32
                    if let Some(err) = msg.get("error") {
                        if !err.is_null() {
                            return Err(format!(
                                "Stratum mining.subscribe rejected: {}",
                                err.to_compact_error_string()
                            ));
                        }
                    }
                    let res = msg
                        .get("result")
                        .and_then(PoolJson::as_arr)
                        .ok_or_else(|| {
                            "Stratum mining.subscribe missing array result".to_string()
                        })?;
                    if res.len() < 3 {
                        return Err(format!(
                            "Stratum mining.subscribe expected 3 items, got {}",
                            res.len()
                        ));
                    }
                    let en1_hex = res[1].as_str().ok_or_else(|| {
                        "mining.subscribe result[1] (extranonce1) must be hex string".to_string()
                    })?;
                    extra_nonce1 = Some(decode_hex_bytes(en1_hex)?);
                    let sz = res[2].as_u64().ok_or_else(|| {
                        "mining.subscribe result[2] (extranonce2_size) must be an integer"
                            .to_string()
                    })?;
                    if !(1..=32).contains(&sz) {
                        return Err(format!(
                            "mining.subscribe extranonce2_size {sz} out of supported range 1..=32"
                        ));
                    }
                    extranonce2_size = Some(sz as usize);
                }
                3 => {
                    // mining.suggest_difficulty (optional acknowledgement; ignore rejection)
                }
                4 => {
                    // mining.authorize
                    if let Some(err) = msg.get("error") {
                        if !err.is_null() {
                            return Err(format!(
                                "Stratum mining.authorize rejected: {}",
                                err.to_compact_error_string()
                            ));
                        }
                    }
                    let ok = msg
                        .get("result")
                        .and_then(PoolJson::as_bool)
                        .unwrap_or(false);
                    if !ok {
                        return Err(format!(
                            "Stratum worker '{}' authorization returned false",
                            cfg.worker
                        ));
                    }
                    authorized = true;
                }
                _ => {}
            }
        }

        if extra_nonce1.is_some()
            && extranonce2_size.is_some()
            && authorized
            && initial_notify_params.is_some()
        {
            break;
        }
    }

    let en1 = extra_nonce1
        .ok_or_else(|| "Stratum pool did not return extranonce1 in mining.subscribe".to_string())?;
    let en2_sz = extranonce2_size.ok_or_else(|| {
        "Stratum pool did not return valid extranonce2_size in mining.subscribe".to_string()
    })?;
    if !authorized {
        return Err("Stratum pool did not authorize worker".to_string());
    }
    let notify_params = initial_notify_params
        .ok_or_else(|| "Stratum pool did not send initial mining.notify job".to_string())?;
    let (first_job, _first_clean) =
        parse_notify_job(&notify_params, &en1, en2_sz, version_rolling_mask)?;

    let first_block_target = target_top_u32_and_bytes(first_job.bits).map(|(_, t)| t);
    let initial_share_target = share_target_from_difficulty(pool_difficulty);

    let num_threads = cfg.num_threads.clamp(1, 32);
    let worker_abort_flags: Vec<Arc<AtomicBool>> = (0..num_threads)
        .map(|_| Arc::new(AtomicBool::new(false)))
        .collect();
    let reader_exited = Arc::new(AtomicBool::new(false));

    let shared = Arc::new(SharedPoolSession {
        active: Mutex::new(ActiveStratumJob {
            job: first_job.clone(),
            pool_difficulty,
            share_target_be: initial_share_target,
            block_target_be: first_block_target,
            version_rolling_active,
            version_mask: version_rolling_mask,
            epoch: 1,
            clean_epoch: 1,
        }),
        worker_abort_flags,
        stop_hashing: AtomicBool::new(false),
        stop_reader: AtomicBool::new(false),
        reader_exited: Arc::clone(&reader_exited),
        total_hashes: AtomicU64::new(0),
        jobs_received: AtomicU64::new(initial_jobs_received.max(1)),
        clean_jobs_received: AtomicU64::new(initial_clean_jobs),
        stale_work_swaps: AtomicU64::new(0),
        shares_submitted: AtomicU64::new(0),
        shares_accepted: AtomicU64::new(0),
        shares_rejected: AtomicU64::new(0),
        valid_mainnet_blocks: AtomicU64::new(0),
        next_submit_id: AtomicU64::new(100),
        pending_submits: Mutex::new(HashMap::new()),
        rejection_reasons: Mutex::new(Vec::new()),
        writer: Mutex::new(write_stream),
    });

    // Spawn dedicated background TCP reader thread holding BufReader<TcpStream> (preserving any
    // bytes already buffered during handshake!)
    let reader_shared = Arc::clone(&shared);
    let reader_en1 = en1.clone();
    let reader_en2_sz = en2_sz;
    let reader_handle = thread::spawn(move || {
        let _exit_guard = ReaderExitGuard(Arc::clone(&reader_shared.reader_exited));
        let mut reader = reader;
        let mut pending = pending_buf;
        while !reader_shared.stop_reader.load(Ordering::Acquire) {
            match poll_bounded_line(&mut reader, &mut pending, 131_072, None) {
                Ok(LineReadStatus::Line(line)) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(msg) = PoolJsonCursor::parse(trimmed) else {
                        continue;
                    };

                    // A2-BLOCKER-1: Dispatch Stratum server methods FIRST!
                    if let Some(method) = msg.get("method").and_then(PoolJson::as_str) {
                        match method {
                            "mining.set_difficulty" => {
                                if let Some(d) = msg
                                    .get("params")
                                    .and_then(PoolJson::as_arr)
                                    .and_then(|p| p.first())
                                    .and_then(PoolJson::as_f64)
                                {
                                    if d.is_finite() && d > 0.0 {
                                        let target = share_target_from_difficulty(d);
                                        if let Ok(mut act) = reader_shared.active.lock() {
                                            act.pool_difficulty = d;
                                            act.share_target_be = target;
                                        }
                                    }
                                }
                            }
                            "mining.set_version_mask" => {
                                let masked = msg
                                    .get("params")
                                    .and_then(PoolJson::as_arr)
                                    .and_then(|p| p.first())
                                    .and_then(PoolJson::as_str)
                                    .and_then(parse_version_rolling_mask)
                                    .unwrap_or(0);
                                let new_active = masked != 0;
                                if let Ok(mut act) = reader_shared.active.lock() {
                                    let changed = act.version_mask != masked
                                        || act.version_rolling_active != new_active;
                                    act.version_mask = masked;
                                    act.version_rolling_active = new_active;
                                    act.job.version_mask = masked;
                                    // A2-MAJOR-1: Changing/narrowing allowed version mask advances
                                    // clean_epoch & aborts workers atomically while holding active.lock()!
                                    if changed {
                                        act.clean_epoch = act.clean_epoch.wrapping_add(1);
                                        for flag in &reader_shared.worker_abort_flags {
                                            flag.store(true, Ordering::Release);
                                        }
                                    }
                                }
                            }
                            "mining.notify" => {
                                if let Some(arr) = msg.get("params").and_then(PoolJson::as_arr) {
                                    let current_mask = reader_shared
                                        .active
                                        .lock()
                                        .map(|a| a.version_mask)
                                        .unwrap_or(0);
                                    if let Ok((mut new_job, clean_jobs)) = parse_notify_job(
                                        arr,
                                        &reader_en1,
                                        reader_en2_sz,
                                        current_mask,
                                    ) {
                                        reader_shared.jobs_received.fetch_add(1, Ordering::Relaxed);
                                        if clean_jobs {
                                            reader_shared
                                                .clean_jobs_received
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        let mut act = reader_shared
                                            .active
                                            .lock()
                                            .expect("active stratum job lock poisoned");
                                        let new_blk_target =
                                            target_top_u32_and_bytes(new_job.bits)
                                                .map(|(_, t)| t);
                                        new_job.version_mask = act.version_mask;
                                        act.job = new_job;
                                        act.block_target_be = new_blk_target;
                                        act.epoch = act.epoch.wrapping_add(1);
                                        // A2-MAJOR-1: Only clean_jobs==true invalidates prior jobs!
                                        // Hold active.lock() while signaling abort flags to eliminate TOCTOU.
                                        if clean_jobs {
                                            act.clean_epoch = act.clean_epoch.wrapping_add(1);
                                            for flag in &reader_shared.worker_abort_flags {
                                                flag.store(true, Ordering::Release);
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else if let Some(id_val) = msg.get("id").and_then(PoolJson::as_u64) {
                        if id_val == 1 {
                            // A2-MAJOR-2: Handle late mining.configure response under active.lock()
                            if let Some((vr_active, vr_mask)) =
                                parse_configure_version_rolling(&msg)
                            {
                                if let Ok(mut act) = reader_shared.active.lock() {
                                    let prev_mask = act.version_mask;
                                    let prev_active = act.version_rolling_active;
                                    act.version_mask = vr_mask;
                                    act.version_rolling_active = vr_active;
                                    act.job.version_mask = vr_mask;
                                    if (prev_active && !vr_active)
                                        || (prev_mask != 0 && prev_mask != vr_mask)
                                    {
                                        act.clean_epoch = act.clean_epoch.wrapping_add(1);
                                        for flag in &reader_shared.worker_abort_flags {
                                            flag.store(true, Ordering::Release);
                                        }
                                    }
                                }
                            }
                        } else {
                            let submitted_meta = reader_shared
                                .pending_submits
                                .lock()
                                .ok()
                                .and_then(|mut m| m.remove(&id_val));
                            if let Some(qualifies_as_mainnet_block) = submitted_meta {
                                let err_val = msg.get("error");
                                let err_null = err_val.map(PoolJson::is_null).unwrap_or(true);
                                let ok = msg
                                    .get("result")
                                    .and_then(PoolJson::as_bool)
                                    .unwrap_or(false);
                                if ok && err_null {
                                    reader_shared.shares_accepted.fetch_add(1, Ordering::Relaxed);
                                    // A2-MAJOR-3: Count valid_mainnet_block ONLY AFTER pool confirms!
                                    if qualifies_as_mainnet_block {
                                        reader_shared
                                            .valid_mainnet_blocks
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    reader_shared.shares_rejected.fetch_add(1, Ordering::Relaxed);
                                    let reason =
                                        if let Some(ev) = err_val.filter(|e| !e.is_null()) {
                                            ev.to_compact_error_string()
                                        } else {
                                            "pool returned result=false".to_string()
                                        };
                                    if let Ok(mut reasons) = reader_shared.rejection_reasons.lock()
                                    {
                                        if reasons.len() < 32 {
                                            reasons.push(reason);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(LineReadStatus::TimedOut) => {
                    // Loop re-checks stop_reader
                }
                Ok(LineReadStatus::Eof) | Err(_) => {
                    // Peer disconnected; abort hashing cleanly (SeqCst before abort flags!)
                    reader_shared.stop_hashing.store(true, Ordering::SeqCst);
                    for flag in &reader_shared.worker_abort_flags {
                        flag.store(true, Ordering::SeqCst);
                    }
                    break;
                }
            }
        }
    });

    // Launch real hardware power / CPU / RSS probe around the hashing session
    let power_probe = HardwarePowerProbe::start();
    let session_start = Instant::now();
    let max_duration = Duration::from_secs_f64(cfg.duration_secs.clamp(0.05, 3600.0));
    let deadline = session_start + max_duration;
    let max_hashes_opt = cfg.max_hashes;

    let mut worker_handles = Vec::with_capacity(num_threads);
    for tid in 0..num_threads {
        let w_shared = Arc::clone(&shared);
        let my_flag = Arc::clone(&shared.worker_abort_flags[tid]);
        let worker_name = cfg.worker.clone();
        let seed = cfg.seed;

        worker_handles.push(thread::spawn(move || -> WorkerSummary {
            let mut best_hash_internal = [0xffu8; 32];
            let mut best_leading_zeros = 0u32;
            let mut has_best = false;
            let mut slice_counter = 0u64;
            let mut last_clean_epoch = 0u64;

            const CHUNK_HASHES: u64 = if cfg!(debug_assertions) { 4_096 } else { 16_384 };

            loop {
                if w_shared.stop_hashing.load(Ordering::Acquire) || Instant::now() >= deadline {
                    break;
                }
                if let Some(limit) = max_hashes_opt {
                    if w_shared.total_hashes.load(Ordering::Relaxed) >= limit {
                        break;
                    }
                }

                // A2-MAJOR-1: Snapshot ActiveStratumJob (including epoch & clean_epoch) and clear
                // this worker's abort flag atomically INSIDE active.lock() — zero TOCTOU race!
                let snap = {
                    let guard = w_shared.active.lock().expect("active stratum job lock");
                    my_flag.store(false, Ordering::SeqCst);
                    if w_shared.stop_hashing.load(Ordering::SeqCst) {
                        break;
                    }
                    guard.clone()
                };
                if last_clean_epoch != 0 && snap.clean_epoch != last_clean_epoch {
                    w_shared.stale_work_swaps.fetch_add(1, Ordering::Relaxed);
                }
                last_clean_epoch = snap.clean_epoch;

                // A2-BLOCKER-3: Exact negotiated extranonce2_size (1..=32 bytes), zero clamping
                let en2_bytes = encode_extranonce2_bytes(
                    snap.job.extranonce2_size,
                    tid,
                    num_threads,
                    slice_counter,
                );

                let vroll: u16 = if snap.version_rolling_active && snap.version_mask != 0 {
                    ((tid as u16).wrapping_mul(0x0137)).wrapping_add(slice_counter as u16)
                } else {
                    0
                };

                let hdr = snap.job.build_header_with_en2_bytes(&en2_bytes, 0, vroll, 0);
                let start_nonce = (seed as u32)
                    .wrapping_add((tid as u32).wrapping_mul(0x1000_0000))
                    .wrapping_add((slice_counter as u32).wrapping_mul(0x0001_0000));

                let hashes_to_run = match max_hashes_opt {
                    Some(limit) => {
                        let done = w_shared.total_hashes.load(Ordering::Relaxed);
                        if done >= limit {
                            break;
                        }
                        CHUNK_HASHES.min(limit - done)
                    }
                    None => CHUNK_HASHES,
                };

                let res = mine_16lane_bip320_chunk(
                    &hdr,
                    start_nonce,
                    hashes_to_run,
                    &snap.share_target_be,
                    snap.block_target_be.as_ref(),
                    &my_flag,
                );
                w_shared
                    .total_hashes
                    .fetch_add(res.hashes_done, Ordering::Relaxed);

                if res.hashes_done > 0
                    && (!has_best
                        || hash_internal_display_lt(&res.best_hash_internal, &best_hash_internal))
                {
                    has_best = true;
                    best_hash_internal = res.best_hash_internal;
                    best_leading_zeros = res.best_leading_zero_bits;
                }

                // Submit valid shares immediately ONLY if clean_epoch has NOT advanced!
                // Routine clean_jobs==false mempool refreshes only advance `epoch`, preserving
                // valid shares from this chunk!
                for cand in &res.candidates {
                    let clean_epoch_ok = w_shared
                        .active
                        .lock()
                        .map(|act| act.clean_epoch == snap.clean_epoch)
                        .unwrap_or(false);
                    if !clean_epoch_ok {
                        break;
                    }
                    if cand.meets_share_target || cand.meets_block_target {
                        let submit_id = w_shared.next_submit_id.fetch_add(1, Ordering::Relaxed);
                        let version_bits = if snap.version_rolling_active && snap.version_mask != 0
                        {
                            Some(cand.version & snap.version_mask)
                        } else {
                            None
                        };
                        let payload = format_stratum_submit_with_id(
                            submit_id,
                            &snap.job,
                            &worker_name,
                            &en2_bytes,
                            hdr.timestamp,
                            cand.nonce,
                            version_bits,
                        );
                        let qualifies_as_mainnet_block = cand.meets_block_target
                            && is_live_mainnet_pool
                            && compact_bits_to_difficulty(snap.job.bits) >= 1e12;
                        if let Ok(mut pending_map) = w_shared.pending_submits.lock() {
                            pending_map.insert(submit_id, qualifies_as_mainnet_block);
                        }
                        // Re-check clean_epoch right before socket write
                        let still_clean = w_shared
                            .active
                            .lock()
                            .map(|act| act.clean_epoch == snap.clean_epoch)
                            .unwrap_or(false);
                        if !still_clean {
                            if let Ok(mut pending_map) = w_shared.pending_submits.lock() {
                                pending_map.remove(&submit_id);
                            }
                            break;
                        }
                        let write_ok = w_shared
                            .writer
                            .lock()
                            .map(|mut ws| {
                                ws.write_all(payload.as_bytes()).and_then(|_| ws.flush())
                            })
                            .unwrap_or_else(|_| Err(std::io::Error::other("writer mutex poisoned")));
                        if write_ok.is_ok() {
                            w_shared.shares_submitted.fetch_add(1, Ordering::Relaxed);
                        } else if let Ok(mut pending_map) = w_shared.pending_submits.lock() {
                            pending_map.remove(&submit_id);
                        }
                    }
                }

                slice_counter = slice_counter.wrapping_add(1);
            }

            WorkerSummary {
                best_hash_internal,
                best_leading_zeros,
                has_best,
            }
        }));
    }

    // Wait for hashing workers to finish cleanly once deadline/max_hashes arrives
    while Instant::now() < deadline && !shared.stop_hashing.load(Ordering::Acquire) {
        if let Some(limit) = max_hashes_opt {
            if shared.total_hashes.load(Ordering::Relaxed) >= limit {
                break;
            }
        }
        thread::sleep(Duration::from_millis(20));
    }

    shared.stop_hashing.store(true, Ordering::SeqCst);
    for flag in &shared.worker_abort_flags {
        flag.store(true, Ordering::SeqCst);
    }

    let mut best_hash_internal = [0xffu8; 32];
    let mut best_leading_zeros = 0u32;
    let mut any_best = false;
    for h in worker_handles {
        if let Ok(ws) = h.join() {
            if ws.has_best
                && (!any_best
                    || hash_internal_display_lt(&ws.best_hash_internal, &best_hash_internal))
            {
                any_best = true;
                best_hash_internal = ws.best_hash_internal;
                best_leading_zeros = ws.best_leading_zeros;
            }
        }
    }

    let duration_secs = session_start.elapsed().as_secs_f64().max(1e-6);
    let total_hashes = shared.total_hashes.load(Ordering::Relaxed);
    let power_audit = power_probe.finish(total_hashes);

    // Wait briefly (<= 1.5s) for in-flight mining.submit responses, exiting immediately on peer EOF!
    let drain_deadline = Instant::now() + Duration::from_millis(1500);
    while Instant::now() < drain_deadline {
        if shared.reader_exited.load(Ordering::Acquire) {
            break;
        }
        let pending_empty = shared
            .pending_submits
            .lock()
            .map(|m| m.is_empty())
            .unwrap_or(true);
        if pending_empty {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // Shut down background TCP reader cleanly
    shared.stop_reader.store(true, Ordering::Release);
    if let Ok(ws) = shared.writer.lock() {
        let _ = ws.shutdown(Shutdown::Both);
    }
    let _ = reader_handle.join();

    let final_snap = shared
        .active
        .lock()
        .expect("active stratum job lock")
        .clone();
    let sustained_hashrate_hps = total_hashes as f64 / duration_secs;
    let best_hash_be = hash_internal_to_be(&best_hash_internal);
    let best_share_difficulty = if any_best {
        difficulty_from_hash_be(&best_hash_be)
    } else {
        0.0
    };
    let best_hash_hex = if any_best {
        hash_internal_to_display_hex(&best_hash_internal)
    } else {
        "none".to_string()
    };

    let jobs_received = shared.jobs_received.load(Ordering::Relaxed);
    let stale_work_swaps = shared.stale_work_swaps.load(Ordering::Relaxed);
    let clean_jobs_received = shared.clean_jobs_received.load(Ordering::Relaxed);
    let shares_submitted = shared.shares_submitted.load(Ordering::Relaxed);
    let shares_accepted = shared.shares_accepted.load(Ordering::Relaxed);
    let shares_rejected = shared.shares_rejected.load(Ordering::Relaxed);
    let rejection_reasons = shared
        .rejection_reasons
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();

    // A2-MAJOR-3: valid_mainnet_blocks already requires pool confirmation + live mainnet pool +
    // nBits difficulty >= 1e12; NEVER fabricate BTC earnings from unconfirmed block hits!
    let valid_mainnet_blocks = if is_live_mainnet_pool {
        shared.valid_mainnet_blocks.load(Ordering::Relaxed)
    } else {
        0
    };
    let actual_btc_earnings_btc = 0.0_f64;

    let openssl_baseline = if cfg.measure_openssl_baseline {
        measure_local_openssl_sha256_baseline()
    } else {
        None
    };

    let net_diff = compact_bits_to_difficulty(final_snap.job.bits);
    let engine_used = format!(
        "SimdLane16Precomp3EarlyAbort ({num_threads}T, safe-Rust [u32;16], BIP-320={})",
        final_snap.version_rolling_active
    );
    let honest_verdict = format!(
        "{} Stratum v1 session on {endpoint}: {} hashes in {:.2}s ({}) | pool_diff={:.6}, nBits_diff={:.2}, shares accepted/submitted={}/{}, stale_swaps={}, valid_mainnet_blocks={}, actual_btc_earnings={:.8} BTC (confirmed on-chain BTC payout requires block confirmation and solo/pool payout settlement), hardware_power_sensor={}.",
        if is_live_mainnet_pool {
            "LIVE MAINNET POOL"
        } else {
            "LOCAL/TEST LOOPBACK POOL (NOT LIVE MAINNET)"
        },
        total_hashes,
        duration_secs,
        format_hashrate_units(sustained_hashrate_hps),
        final_snap.pool_difficulty,
        net_diff,
        shares_accepted,
        shares_submitted,
        stale_work_swaps,
        valid_mainnet_blocks,
        actual_btc_earnings_btc,
        power_audit.hardware_power_sensor_available
    );

    Ok(LiveStratumSessionReport {
        pool_endpoint: endpoint,
        connected: true,
        authorized: true,
        version_rolling_active: final_snap.version_rolling_active,
        version_rolling_mask: final_snap.version_mask,
        negotiated_difficulty: final_snap.pool_difficulty,
        jobs_received,
        stale_work_swaps,
        clean_jobs_received,
        duration_secs,
        total_hashes,
        sustained_hashrate_hps,
        engine_used,
        best_share_difficulty,
        best_leading_zeros,
        best_hash_hex,
        shares_submitted,
        shares_accepted,
        shares_rejected,
        rejection_reasons,
        valid_mainnet_blocks,
        actual_btc_earnings_btc,
        power_audit,
        openssl_baseline,
        is_live_mainnet_pool,
        honest_verdict,
    })
}

// =============================================================================
// 6. Bitcoin Core JSON-RPC Stale-Work Watcher & Full End-to-End Loopback Suite
// =============================================================================

/// Result returned by [`check_bitcoind_tip_stale`] after querying `getblockchaininfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitcoindTipStaleStatus {
    pub is_stale: bool,
    pub chain: String,
    pub tip_height: u32,
    pub tip_hash_display: String,
    pub expected_prev_hash_display: String,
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

fn bitcoind_json_rpc_call(
    rpc_url: &str,
    rpc_user: &str,
    rpc_pass: &str,
    json_payload: &str,
    timeout_secs: u64,
) -> Result<(u16, String), String> {
    validate_http_url(rpc_url)?;
    if rpc_user.contains('\0') || rpc_pass.contains('\0') {
        return Err("RPC credentials contain forbidden NUL byte".to_string());
    }
    let timeout = timeout_secs.clamp(2, 30);
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sS",
        "--max-time",
        &timeout.to_string(),
        "-X",
        "POST",
        "-w",
        "\n%{http_code}",
        "--config",
        "-",
        "--",
        rpc_url.trim(),
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn curl for bitcoind RPC: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let user_pass = format!("{rpc_user}:{rpc_pass}");
        let cfg = format!(
            "user = \"{}\"\nheader = \"Content-Type: text/plain\"\ndata-raw = \"{}\"\n",
            curl_config_escape(&user_pass),
            curl_config_escape(json_payload)
        );
        stdin
            .write_all(cfg.as_bytes())
            .map_err(|e| format!("failed writing curl RPC stdin config: {e}"))?;
    }

    const MAX_RPC_BYTES: u64 = 512 * 1024;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_h = thread::spawn(move || -> Vec<u8> {
        let mut b = Vec::new();
        if let Some(p) = stdout_pipe {
            let _ = p.take(MAX_RPC_BYTES).read_to_end(&mut b);
        }
        b
    });
    let err_h = thread::spawn(move || -> Vec<u8> {
        let mut b = Vec::new();
        if let Some(p) = stderr_pipe {
            let _ = p.take(16 * 1024).read_to_end(&mut b);
        }
        b
    });

    let exit = child
        .wait()
        .map_err(|e| format!("curl wait failed for bitcoind RPC: {e}"))?;
    let out_bytes = out_h.join().unwrap_or_default();
    let err_bytes = err_h.join().unwrap_or_default();
    if !exit.success() {
        let err_str = String::from_utf8_lossy(&err_bytes).trim().to_string();
        return Err(if err_str.is_empty() {
            format!("curl exited with status {exit}")
        } else {
            format!("bitcoind RPC transport error: {err_str}")
        });
    }

    let stdout = String::from_utf8_lossy(&out_bytes).into_owned();
    let (body, code_str) = stdout.rsplit_once('\n').unwrap_or(("", stdout.trim()));
    let status = code_str.trim().parse::<u16>().unwrap_or(0);
    Ok((status, body.to_string()))
}

/// Queries a live Bitcoin Core node's `getblockchaininfo` JSON-RPC endpoint (passing HTTP Basic
/// Auth credentials strictly via `curl --config -` stdin) and reports whether the current mining
/// template's `current_prev_hash_display` has become stale relative to `bestblockhash`.
pub fn check_bitcoind_tip_stale(
    rpc_url: &str,
    rpc_user: &str,
    rpc_pass: &str,
    current_prev_hash_display: &str,
    timeout_secs: u64,
) -> Result<BitcoindTipStaleStatus, String> {
    let req = r#"{"jsonrpc":"1.0","id":"swarm-sort-v4","method":"getblockchaininfo","params":[]}"#;
    let (status, body) = bitcoind_json_rpc_call(rpc_url, rpc_user, rpc_pass, req, timeout_secs)?;
    if status != 200 {
        return Err(format!("bitcoind getblockchaininfo returned HTTP {status}"));
    }

    let root = PoolJsonCursor::parse(&body)
        .map_err(|e| format!("failed parsing getblockchaininfo JSON: {e}"))?;
    if let Some(err) = root.get("error") {
        if !err.is_null() {
            return Err(format!(
                "bitcoind getblockchaininfo RPC error: {}",
                err.to_compact_error_string()
            ));
        }
    }
    let result = root.get("result").unwrap_or(&root);
    let tip_hash_display = result
        .get("bestblockhash")
        .and_then(PoolJson::as_str)
        .ok_or_else(|| "getblockchaininfo missing 'bestblockhash'".to_string())?
        .trim()
        .to_ascii_lowercase();
    // Validate 64-char hex hash
    let _ = decode_display_hex_to_internal(&tip_hash_display)?;

    let tip_height = result
        .get("blocks")
        .and_then(PoolJson::as_u32)
        .ok_or_else(|| "getblockchaininfo missing numeric 'blocks'".to_string())?;
    let chain = result
        .get("chain")
        .and_then(PoolJson::as_str)
        .unwrap_or("unknown")
        .to_string();

    let expected = current_prev_hash_display.trim().to_ascii_lowercase();
    let is_stale = tip_hash_display != expected;

    Ok(BitcoindTipStaleStatus {
        is_stale,
        chain,
        tip_height,
        tip_hash_display,
        expected_prev_hash_display: expected,
    })
}

/// Complete verification report returned by [`verify_stratum_and_rpc_end_to_end_loopback`].
///
/// Explicitly tagged `is_live_mainnet_pool: false` so local protocol loopback checks are
/// never conflated with live Bitcoin Mainnet mining.
#[derive(Clone, Debug)]
pub struct ProtocolLoopbackReport {
    pub is_live_mainnet_pool: bool,
    pub stratum_session: LiveStratumSessionReport,
    pub stratum_server_verified_shares: u64,
    pub stratum_stale_swap_verified: bool,
    pub rpc_auth_verified: bool,
    pub rpc_fresh_tip_not_stale: bool,
    pub rpc_advanced_tip_detected_stale: bool,
    pub rpc_gbt_height: u32,
    pub rpc_submitblock_status: String,
    pub all_protocol_checks_passed: bool,
    pub disclaimer: String,
}

impl ProtocolLoopbackReport {
    /// Serializes this loopback protocol verification report to valid JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\n\
             \x20 \"is_live_mainnet_pool\": {},\n\
             \x20 \"stratum_server_verified_shares\": {},\n\
             \x20 \"stratum_stale_swap_verified\": {},\n\
             \x20 \"rpc_auth_verified\": {},\n\
             \x20 \"rpc_fresh_tip_not_stale\": {},\n\
             \x20 \"rpc_advanced_tip_detected_stale\": {},\n\
             \x20 \"rpc_gbt_height\": {},\n\
             \x20 \"rpc_submitblock_status\": \"{}\",\n\
             \x20 \"all_protocol_checks_passed\": {},\n\
             \x20 \"disclaimer\": \"{}\",\n\
             \x20 \"stratum_session\": {}\n\
             }}\n",
            self.is_live_mainnet_pool,
            self.stratum_server_verified_shares,
            self.stratum_stale_swap_verified,
            self.rpc_auth_verified,
            self.rpc_fresh_tip_not_stale,
            self.rpc_advanced_tip_detected_stale,
            self.rpc_gbt_height,
            json_escape(&self.rpc_submitblock_status),
            self.all_protocol_checks_passed,
            json_escape(&self.disclaimer),
            self.stratum_session
                .to_json()
                .trim_end()
                .replace('\n', "\n  "),
        )
    }
}

fn accept_with_timeout(
    listener: &TcpListener,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<TcpStream, String> {
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed setting listener nonblocking: {e}"))?;
    let deadline = Instant::now() + timeout;
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err("loopback mock listener cancelled".to_string());
        }
        match listener.accept() {
            Ok((sock, _)) => {
                let _ = sock.set_nonblocking(false);
                return Ok(sock);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err("loopback mock listener accept timed out".to_string());
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("loopback mock accept failed: {e}")),
        }
    }
}

fn read_http_request_full(
    sock: &mut TcpStream,
    max_bytes: usize,
) -> Result<(String, String), String> {
    let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() >= max_bytes {
            return Err("RPC mock HTTP headers exceeded safety cap".to_string());
        }
        let n = sock
            .read(&mut chunk)
            .map_err(|e| format!("RPC mock header read failed: {e}"))?;
        if n == 0 {
            return Err("RPC mock unexpected EOF reading HTTP headers".to_string());
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let headers_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let body_start = header_end + 4;
    let mut content_len: usize = 0;
    for line in headers_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid Content-Length header '{v}'"))?;
            }
        }
    }
    if body_start.saturating_add(content_len) > max_bytes {
        return Err("RPC mock HTTP body exceeded safety cap".to_string());
    }
    while buf.len() < body_start + content_len {
        let n = sock
            .read(&mut chunk)
            .map_err(|e| format!("RPC mock body read failed: {e}"))?;
        if n == 0 {
            return Err("RPC mock unexpected EOF reading HTTP body".to_string());
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body_str =
        String::from_utf8_lossy(&buf[body_start..body_start + content_len]).into_owned();
    Ok((headers_str, body_str))
}

/// Builds a compact valid legacy non-coinbase transaction for loopback RPC block validation.
fn build_loopback_valid_legacy_tx() -> Vec<u8> {
    let mut tx = Vec::with_capacity(85);
    tx.extend_from_slice(&2u32.to_le_bytes()); // nVersion = 2
    tx.push(0x01); // vin_count = 1
    tx.extend_from_slice(&[0x3au8; 32]); // non-null prevout txid
    tx.extend_from_slice(&0u32.to_le_bytes()); // prevout vout = 0
    tx.push(0x02); // scriptSig len = 2
    tx.extend_from_slice(&[0x51, 0x52]); // OP_1 OP_2
    tx.extend_from_slice(&0xffff_fffeu32.to_le_bytes()); // nSequence
    tx.push(0x01); // vout_count = 1
    tx.extend_from_slice(&50_000u64.to_le_bytes()); // 50,000 sats
    tx.push(22); // P2WPKH scriptPubKey
    tx.push(0x00);
    tx.push(0x14);
    tx.extend_from_slice(&[0x7bu8; 20]);
    tx.extend_from_slice(&0u32.to_le_bytes()); // nLockTime
    tx
}

/// Spins up BOTH a real local TCP Stratum v1 mock pool (`127.0.0.1:0`) and a real local TCP
/// HTTP Bitcoin Core JSON-RPC mock server (`127.0.0.1:0`), verifying end-to-end:
/// 1. Stratum v1: `mining.configure` (BIP-320), `mining.subscribe`, `mining.authorize`,
///    low-difficulty share target (`0.0001`), mid-session `clean_jobs=true` stale-work swap
///    (actively rejecting stale `srv_job_1` shares after `clean_jobs=true`), server-side full
///    64-round `SHA-256d` share verification against `share_target`, and real share acceptance.
/// 2. Bitcoin Core JSON-RPC: HTTP Basic Auth verification, `getblockchaininfo` fresh + stale
///    tip detection (`check_bitcoind_tip_stale`), BIP-22 `getblocktemplate` SegWit parsing,
///    and full SegWit block `submitblock` header + coinbase + Merkle root validation.
pub fn verify_stratum_and_rpc_end_to_end_loopback() -> Result<ProtocolLoopbackReport, String> {
    // -------------------------------------------------------------------------
    // Part A: Real Local TCP Stratum v1 Mock Pool Server (127.0.0.1:0)
    // -------------------------------------------------------------------------
    let stratum_listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed binding loopback Stratum listener: {e}"))?;
    let stratum_addr = stratum_listener
        .local_addr()
        .map_err(|e| format!("failed reading Stratum local_addr: {e}"))?;

    let share_diff: f64 = 0.0001; // ~429,497 expected hashes per share
    let share_target_be = share_target_from_difficulty(share_diff);
    // Keep mainnet-level nBits so share_target != block_target (tests Stratum arbitrary share target!)
    let mainnet_bits: u32 = 0x1703_4219;

    let mut job_1 = StratumJob::from_template(840_001, mainnet_bits, 4001);
    job_1.extra_nonce1 = vec![0xde, 0xad, 0xbe, 0xef];
    job_1.version_mask = BIP320_VERSION_MASK;

    let mut job_2 = StratumJob::from_template(840_002, mainnet_bits, 4002);
    job_2.extra_nonce1 = vec![0xde, 0xad, 0xbe, 0xef];
    job_2.version_mask = BIP320_VERSION_MASK;

    let srv_job_1 = job_1.clone();
    let srv_job_2 = job_2.clone();
    let stratum_cancel = Arc::new(AtomicBool::new(false));
    let stratum_cancel_srv = Arc::clone(&stratum_cancel);

    let stratum_server_handle = thread::spawn(move || -> Result<(u64, bool), String> {
        let mut sock = accept_with_timeout(
            &stratum_listener,
            Duration::from_secs(8),
            &stratum_cancel_srv,
        )?;
        let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(5)));
        let _ = sock.set_nodelay(true);

        let r_sock = sock
            .try_clone()
            .map_err(|e| format!("Stratum mock try_clone failed: {e}"))?;
        let mut reader = BufReader::new(r_sock);
        let mut pending = Vec::with_capacity(512);

        let mut verified_shares = 0u64;
        let mut sent_clean_swap = false;
        let mut auth_sent_at: Option<Instant> = None;
        let server_deadline = Instant::now() + Duration::from_secs(12);

        while Instant::now() < server_deadline && !stratum_cancel_srv.load(Ordering::Acquire) {
            // Send mid-session clean_jobs=true stale-work update immediately once 1 share is
            // verified (or after fallback delay so stale-work abort is always exercised).
            if !sent_clean_swap {
                let fallback_ms = if cfg!(debug_assertions) { 1800 } else { 250 };
                let elapsed_since_auth = auth_sent_at
                    .map(|t| t.elapsed() >= Duration::from_millis(fallback_ms))
                    .unwrap_or(false);
                if auth_sent_at.is_some() && (verified_shares >= 1 || elapsed_since_auth) {
                    let notify2 = format!("{}\n", srv_job_2.format_mining_notify(true));
                    if sock.write_all(notify2.as_bytes()).is_ok() {
                        let _ = sock.flush();
                        sent_clean_swap = true;
                    }
                }
            }

            match poll_bounded_line(&mut reader, &mut pending, 65_536, None) {
                Ok(LineReadStatus::Line(line)) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let msg = PoolJsonCursor::parse(trimmed)?;
                    let id = msg.get("id").and_then(PoolJson::as_u64).unwrap_or(0);
                    let method = msg.get("method").and_then(PoolJson::as_str).unwrap_or("");
                    match method {
                        "mining.configure" => {
                            let resp = format!(
                                "{{\"id\":{id},\"result\":{{\"version-rolling\":true,\"version-rolling.mask\":\"1fffe000\"}},\"error\":null}}\n"
                            );
                            sock.write_all(resp.as_bytes())
                                .map_err(|e| format!("write configure reply failed: {e}"))?;
                            let _ = sock.flush();
                        }
                        "mining.subscribe" => {
                            let resp = format!(
                                "{{\"id\":{id},\"result\":[[[\"mining.set_difficulty\",\"s1\"],[\"mining.notify\",\"s2\"]],\"deadbeef\",8],\"error\":null}}\n"
                            );
                            sock.write_all(resp.as_bytes())
                                .map_err(|e| format!("write subscribe reply failed: {e}"))?;
                            let _ = sock.flush();
                        }
                        "mining.suggest_difficulty" => {
                            let resp = format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n");
                            sock.write_all(resp.as_bytes())
                                .map_err(|e| format!("write suggest reply failed: {e}"))?;
                            let _ = sock.flush();
                        }
                        "mining.authorize" => {
                            let mut batch = format!(
                                "{{\"id\":{id},\"result\":true,\"error\":null}}\n\
                                 {{\"id\":null,\"method\":\"mining.set_difficulty\",\"params\":[{share_diff}]}}\n"
                            );
                            batch.push_str(&srv_job_1.format_mining_notify(true));
                            batch.push('\n');
                            sock.write_all(batch.as_bytes())
                                .map_err(|e| format!("write authorize+notify failed: {e}"))?;
                            let _ = sock.flush();
                            auth_sent_at = Some(Instant::now());
                        }
                        "mining.submit" => {
                            let params = msg
                                .get("params")
                                .and_then(PoolJson::as_arr)
                                .ok_or_else(|| "mining.submit missing params".to_string())?;
                            if params.len() < 5 {
                                let resp = format!(
                                    "{{\"id\":{id},\"result\":false,\"error\":[20,\"too few params\",null]}}\n"
                                );
                                let _ = sock.write_all(resp.as_bytes());
                                let _ = sock.flush();
                                continue;
                            }
                            let sub_job_id = params[1].as_str().unwrap_or("");
                            // A2-MAJOR-4: Genuinely REJECT any srv_job_1 share submitted after
                            // clean_jobs = true (srv_job_2) so stale-work handling is truly tested!
                            if sent_clean_swap && sub_job_id == srv_job_1.job_id {
                                let resp = format!(
                                    "{{\"id\":{id},\"result\":false,\"error\":[21,\"stale job after clean_jobs=true\",null]}}\n"
                                );
                                let _ = sock.write_all(resp.as_bytes());
                                let _ = sock.flush();
                                continue;
                            }
                            let target_job = if sub_job_id == srv_job_1.job_id {
                                Some(&srv_job_1)
                            } else if sub_job_id == srv_job_2.job_id {
                                Some(&srv_job_2)
                            } else {
                                None
                            };
                            let Some(job) = target_job else {
                                let resp = format!(
                                    "{{\"id\":{id},\"result\":false,\"error\":[21,\"job not found\",null]}}\n"
                                );
                                let _ = sock.write_all(resp.as_bytes());
                                let _ = sock.flush();
                                continue;
                            };

                            let en2_bytes = decode_hex_bytes(params[2].as_str().unwrap_or(""))?;
                            if en2_bytes.len() != job.extranonce2_size {
                                let resp = format!(
                                    "{{\"id\":{id},\"result\":false,\"error\":[20,\"bad extranonce2 len\",null]}}\n"
                                );
                                let _ = sock.write_all(resp.as_bytes());
                                let _ = sock.flush();
                                continue;
                            }
                            let ntime = u32::from_str_radix(params[3].as_str().unwrap_or(""), 16)
                                .map_err(|e| format!("invalid submit ntime: {e}"))?;
                            let nonce = u32::from_str_radix(params[4].as_str().unwrap_or(""), 16)
                                .map_err(|e| format!("invalid submit nonce: {e}"))?;
                            let vroll = if let Some(vb_str) =
                                params.get(5).and_then(PoolJson::as_str)
                            {
                                let vb = u32::from_str_radix(vb_str.trim(), 16)
                                    .map_err(|e| format!("invalid submit version_bits: {e}"))?;
                                ((vb & BIP320_VERSION_MASK) >> BIP320_VERSION_MASK.trailing_zeros())
                                    as u16
                            } else {
                                0
                            };

                            // Independently rebuild coinbase, Merkle root, and 80B header, then
                            // verify real full 64-round SHA-256d hash <= share_target_be!
                            let cb = job.build_coinbase_tx_bytes(&en2_bytes);
                            let merkle = compute_merkle_root_from_branches(
                                sha256d(&cb),
                                &job.merkle_branches,
                            );
                            let hdr = BlockHeader {
                                version: apply_bip320_version_roll(
                                    job.version,
                                    BIP320_VERSION_MASK,
                                    vroll,
                                ),
                                prev_block_hash: job.prev_hash_le,
                                merkle_root: merkle,
                                timestamp: ntime,
                                bits: job.bits,
                                nonce,
                            };
                            let h_internal = hdr.pow_hash();
                            if hash_internal_meets_target_be(&h_internal, &share_target_be) {
                                verified_shares += 1;
                                let resp =
                                    format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n");
                                let _ = sock.write_all(resp.as_bytes());
                                let _ = sock.flush();
                            } else {
                                let resp = format!(
                                    "{{\"id\":{id},\"result\":false,\"error\":[23,\"low difficulty share\",null]}}\n"
                                );
                                let _ = sock.write_all(resp.as_bytes());
                                let _ = sock.flush();
                            }
                        }
                        _ => {}
                    }
                }
                Ok(LineReadStatus::TimedOut) => {}
                Ok(LineReadStatus::Eof) | Err(_) => break,
            }
        }
        Ok((verified_shares, sent_clean_swap))
    });

    // Deterministic seed places a genuine full 64-round SHA-256d diff>=0.0001 share (nonce=24169)
    // inside slice 0 so both unoptimized debug tests and release tests pass fast without flaking.
    let loopback_duration = if cfg!(debug_assertions) { 3.5 } else { 0.8 };
    let stratum_cfg = LiveStratumPoolConfig {
        host_port: stratum_addr.to_string(),
        worker: "swarm4.loopback_worker".to_string(),
        password: "x".to_string(),
        duration_secs: loopback_duration,
        max_hashes: None,
        num_threads: thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(2)
            .max(1),
        suggest_difficulty: Some(share_diff),
        connect_timeout_secs: 5,
        measure_openssl_baseline: false,
        seed: 24_000,
    };

    let stratum_res = run_live_stratum_mining_session(&stratum_cfg);
    if stratum_res.is_err() {
        stratum_cancel.store(true, Ordering::Release);
        let _ = stratum_server_handle.join();
        return Err(stratum_res.unwrap_err());
    }
    let stratum_session = stratum_res?;
    let (stratum_server_verified_shares, sent_clean_swap) = stratum_server_handle
        .join()
        .map_err(|_| "loopback Stratum mock server thread panicked".to_string())??;

    // -------------------------------------------------------------------------
    // Part B: Real Local TCP HTTP Bitcoin Core JSON-RPC Mock Server (127.0.0.1:0)
    // -------------------------------------------------------------------------
    let rpc_listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed binding loopback HTTP RPC listener: {e}"))?;
    let rpc_addr = rpc_listener
        .local_addr()
        .map_err(|e| format!("failed reading RPC local_addr: {e}"))?;

    let prev_tip_hash = "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5";
    let next_tip_hash = "0000000000000000000111112222222233333333444444445555555566666666";
    let mock_tx_raw = build_loopback_valid_legacy_tx();
    let mock_tx_hex = bytes_to_hex(&mock_tx_raw);
    let mock_txid_le = sha256d(&mock_tx_raw);
    let mock_txid_display = hash_internal_to_display_hex(&mock_txid_le);

    let rpc_cancel = Arc::new(AtomicBool::new(false));
    let rpc_cancel_srv = Arc::clone(&rpc_cancel);

    let rpc_server_handle = thread::spawn(move || -> Result<bool, String> {
        let mut all_auth_ok = true;
        let expected_prev_le = decode_display_hex_to_internal(prev_tip_hash)?;
        for req_idx in 0..4usize {
            let mut sock =
                accept_with_timeout(&rpc_listener, Duration::from_secs(8), &rpc_cancel_srv)?;
            let (headers_str, req_body) = read_http_request_full(&mut sock, 2 * 1024 * 1024)?;
            let has_basic_auth = headers_str
                .lines()
                .any(|l| l.to_ascii_lowercase().starts_with("authorization: basic "));
            if !has_basic_auth {
                all_auth_ok = false;
            }
            let rpc_msg = PoolJsonCursor::parse(&req_body)
                .map_err(|e| format!("RPC mock req {req_idx} invalid JSON body: {e}"))?;
            let rpc_method = rpc_msg
                .get("method")
                .and_then(PoolJson::as_str)
                .unwrap_or("");

            let body = match req_idx {
                0 => {
                    if rpc_method != "getblockchaininfo" {
                        return Err("RPC req 0 expected getblockchaininfo".to_string());
                    }
                    format!(
                        "{{\"result\":{{\"chain\":\"regtest\",\"blocks\":840000,\"bestblockhash\":\"{prev_tip_hash}\"}},\"error\":null,\"id\":\"swarm-sort-v4\"}}"
                    )
                }
                1 => {
                    if rpc_method != "getblockchaininfo" {
                        return Err("RPC req 1 expected getblockchaininfo".to_string());
                    }
                    format!(
                        "{{\"result\":{{\"chain\":\"regtest\",\"blocks\":840001,\"bestblockhash\":\"{next_tip_hash}\"}},\"error\":null,\"id\":\"swarm-sort-v4\"}}"
                    )
                }
                2 => {
                    if rpc_method != "getblocktemplate" {
                        return Err("RPC req 2 expected getblocktemplate".to_string());
                    }
                    format!(
                        "{{\"result\":{{\"version\":536870912,\"previousblockhash\":\"{prev_tip_hash}\",\"transactions\":[{{\"txid\":\"{mock_txid_display}\",\"data\":\"{mock_tx_hex}\"}}],\"default_witness_commitment\":\"6a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf9\",\"coinbasevalue\":312500000,\"curtime\":1713572367,\"bits\":\"17034219\",\"height\":840001}},\"error\":null,\"id\":\"swarm-sort-v3\"}}"
                    )
                }
                _ => {
                    if rpc_method != "submitblock" {
                        return Err("RPC req 3 expected submitblock".to_string());
                    }
                    // A2-MAJOR-4: Independently decode submitted block header, SegWit coinbase,
                    // member transaction, and header Merkle root!
                    let blk_hex = rpc_msg
                        .get("params")
                        .and_then(PoolJson::as_arr)
                        .and_then(|p| p.first())
                        .and_then(PoolJson::as_str)
                        .ok_or_else(|| "submitblock missing block hex param".to_string())?;
                    let raw_blk = decode_hex_bytes(blk_hex)?;
                    if raw_blk.len() < 82 {
                        return Err("submitblock payload too short".to_string());
                    }
                    let hdr = parse_header_from_hex(&blk_hex[..160])?;
                    if hdr.prev_block_hash != expected_prev_le {
                        return Err("submitblock header prev_block_hash mismatch".to_string());
                    }
                    let mut off = 80usize;
                    let tx_count = read_compact_size(&raw_blk, &mut off)?;
                    if tx_count != 2 {
                        return Err(format!("submitblock expected 2 txs, got {tx_count}"));
                    }
                    let cb_parsed = parse_raw_tx_prefix(&raw_blk[off..])?;
                    if !cb_parsed.has_null_prevout || !cb_parsed.is_segwit {
                        return Err(
                            "submitblock coinbase must be valid BIP-144 SegWit coinbase"
                                .to_string(),
                        );
                    }
                    off += cb_parsed.consumed_len;
                    let tx1_parsed = parse_raw_tx_prefix(&raw_blk[off..])?;
                    if tx1_parsed.has_null_prevout || tx1_parsed.txid != mock_txid_le {
                        return Err("submitblock member tx mismatch".to_string());
                    }
                    off += tx1_parsed.consumed_len;
                    if off != raw_blk.len() {
                        return Err(format!(
                            "submitblock trailing bytes: parsed {off} of {}",
                            raw_blk.len()
                        ));
                    }
                    let expected_merkle = compute_merkle_root(&[cb_parsed.txid, tx1_parsed.txid]);
                    if hdr.merkle_root != expected_merkle {
                        return Err(
                            "submitblock header merkle_root does not match stripped coinbase+tx1 txids"
                                .to_string(),
                        );
                    }
                    "{\"result\":null,\"error\":null,\"id\":\"swarm-sort-v3\"}".to_string()
                }
            };

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes())
                .map_err(|e| format!("RPC mock write failed: {e}"))?;
            let _ = sock.flush();
        }
        Ok(all_auth_ok)
    });

    let rpc_url = format!("http://{rpc_addr}/");
    let rpc_client_res: Result<_, String> = (|| {
        let fresh_status = check_bitcoind_tip_stale(
            &rpc_url,
            "loopback_user",
            "loopback_pass",
            prev_tip_hash,
            5,
        )?;
        let stale_status = check_bitcoind_tip_stale(
            &rpc_url,
            "loopback_user",
            "loopback_pass",
            prev_tip_hash,
            5,
        )?;
        let gbt_tpl = fetch_bitcoind_getblocktemplate(
            &rpc_url,
            "loopback_user",
            "loopback_pass",
            "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
            5,
        )?;
        let hdr = gbt_tpl.build_header(0, 0, 777);
        let cb = gbt_tpl.build_coinbase_tx(0);
        let blk_hex = serialize_full_block_hex(&hdr, &cb, &gbt_tpl.raw_txs);
        let rpc_submitblock_status =
            submit_block_bitcoind_rpc(&rpc_url, "loopback_user", "loopback_pass", &blk_hex, 5)?;
        Ok((fresh_status, stale_status, gbt_tpl, rpc_submitblock_status))
    })();

    let (fresh_status, stale_status, gbt_tpl, rpc_submitblock_status) = match rpc_client_res {
        Ok(v) => v,
        Err(e) => {
            rpc_cancel.store(true, Ordering::Release);
            let _ = rpc_server_handle.join();
            return Err(e);
        }
    };

    let rpc_auth_verified = rpc_server_handle
        .join()
        .map_err(|_| "loopback RPC mock server thread panicked".to_string())??;

    let stratum_stale_swap_verified = sent_clean_swap
        && stratum_session.clean_jobs_received >= 2
        && stratum_session.stale_work_swaps >= 1;
    let rpc_fresh_tip_not_stale = !fresh_status.is_stale && fresh_status.tip_height == 840_000;
    let rpc_advanced_tip_detected_stale =
        stale_status.is_stale && stale_status.tip_height == 840_001;

    let all_protocol_checks_passed = !stratum_session.is_live_mainnet_pool
        && stratum_session.connected
        && stratum_session.authorized
        && stratum_session.version_rolling_active
        && stratum_session.shares_accepted >= 1
        && stratum_server_verified_shares >= 1
        && stratum_stale_swap_verified
        && rpc_auth_verified
        && rpc_fresh_tip_not_stale
        && rpc_advanced_tip_detected_stale
        && gbt_tpl.height == 840_001
        && rpc_submitblock_status == "accepted";

    Ok(ProtocolLoopbackReport {
        is_live_mainnet_pool: false,
        stratum_session,
        stratum_server_verified_shares,
        stratum_stale_swap_verified,
        rpc_auth_verified,
        rpc_fresh_tip_not_stale,
        rpc_advanced_tip_detected_stale,
        rpc_gbt_height: gbt_tpl.height,
        rpc_submitblock_status,
        all_protocol_checks_passed,
        disclaimer: "LOCAL LOOPBACK PROTOCOL VERIFICATION ONLY (127.0.0.1) — is_live_mainnet_pool=false. Verifies wire compatibility, BIP-320 version rolling, clean_jobs stale-work abort, SHA-256d share math, and Bitcoin Core JSON-RPC auth/template/submitblock without claiming live mainnet mining or BTC earnings.".to_string(),
    })
}

// =============================================================================
// 7. Comprehensive Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_mainnet_live::address_to_script_pubkey;

    /// Builds a realistic serialized legacy Bitcoin P2PKH transaction (1 input, 1 output).
    fn sample_legacy_tx(seed_byte: u8) -> Vec<u8> {
        let mut tx = Vec::new();
        tx.extend_from_slice(&1u32.to_le_bytes()); // nVersion = 1
        tx.push(0x01); // vin count = 1
        tx.extend_from_slice(&[seed_byte; 32]); // prevout txid
        tx.extend_from_slice(&0u32.to_le_bytes()); // prevout vout = 0
        // Dummy scriptSig (3 bytes)
        tx.push(0x03);
        tx.extend_from_slice(&[0x51, 0x52, seed_byte]);
        tx.extend_from_slice(&0xffff_fffeu32.to_le_bytes()); // nSequence
        tx.push(0x01); // vout count = 1
        tx.extend_from_slice(&50_000u64.to_le_bytes()); // 50,000 sats
        // P2PKH scriptPubKey (25 bytes)
        let spk = [
            0x76, 0xa9, 0x14, seed_byte, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
            0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01, 0x02, 0x03, 0x04, 0x88, 0xac,
        ];
        tx.push(spk.len() as u8);
        tx.extend_from_slice(&spk);
        tx.extend_from_slice(&0u32.to_le_bytes()); // nLockTime
        tx
    }

    /// Builds a realistic BIP-141/144 SegWit P2WPKH transaction (1 input w/ 2-item witness stack,
    /// 2 outputs), returning `(full_segwit_tx, expected_stripped_tx)`.
    fn sample_segwit_tx(seed_byte: u8) -> (Vec<u8>, Vec<u8>) {
        let mut body = Vec::new();
        body.push(0x01); // vin count = 1
        body.extend_from_slice(&[seed_byte; 32]); // prevout txid
        body.extend_from_slice(&1u32.to_le_bytes()); // prevout vout = 1
        body.push(0x00); // empty scriptSig for native P2WPKH
        body.extend_from_slice(&0xffff_fffdu32.to_le_bytes()); // RBF sequence
        body.push(0x02); // vout count = 2
        // vout[0]: P2WPKH
        body.extend_from_slice(&100_000u64.to_le_bytes());
        body.push(22);
        body.push(0x00);
        body.push(0x14);
        body.extend_from_slice(&[seed_byte.wrapping_add(1); 20]);
        // vout[1]: P2TR
        body.extend_from_slice(&25_000u64.to_le_bytes());
        body.push(34);
        body.push(0x51);
        body.push(0x20);
        body.extend_from_slice(&[seed_byte.wrapping_add(2); 32]);

        let mut stripped = Vec::new();
        stripped.extend_from_slice(&2u32.to_le_bytes());
        stripped.extend_from_slice(&body);
        stripped.extend_from_slice(&840_000u32.to_le_bytes());

        let mut full = Vec::new();
        full.extend_from_slice(&2u32.to_le_bytes());
        full.push(0x00); // BIP-144 marker
        full.push(0x01); // BIP-144 flag
        full.extend_from_slice(&body);
        // Witness stack for input 0: 2 items (72-byte DER signature + 33-byte compressed pubkey)
        full.push(0x02);
        full.push(72);
        full.extend_from_slice(&[0x30u8; 72]);
        full.push(33);
        full.extend_from_slice(&[0x02u8; 33]);
        full.extend_from_slice(&840_000u32.to_le_bytes());

        (full, stripped)
    }

    #[test]
    fn simd_16lane_kernel_verifies_bit_exact_including_genesis_block() {
        verify_16lane_bit_exact().expect("16-lane safe-Rust SIMD kernel must verify 100% bit-exact");
    }

    #[test]
    fn share_target_from_difficulty_and_difficulty_from_hash_are_exact() {
        // diff = 1.0 -> exact 0x00000000ffff000000... (compact 0x1d00ffff target)
        let t1 = share_target_from_difficulty(1.0);
        let expected_t1 = compact_bits_to_target(0x1d00_ffff).unwrap();
        assert_eq!(t1, expected_t1);
        assert_eq!(
            bytes_to_hex(&t1),
            "00000000ffff0000000000000000000000000000000000000000000000000000"
        );
        assert!((difficulty_from_hash_be(&t1) - 1.0).abs() < 1e-12);

        // diff = 2.0 -> exact 0x000000007fff8000...
        let t2 = share_target_from_difficulty(2.0);
        assert_eq!(
            bytes_to_hex(&t2),
            "000000007fff8000000000000000000000000000000000000000000000000000"
        );
        assert!((difficulty_from_hash_be(&t2) - 2.0).abs() < 1e-12);

        // diff = 0.001 -> ~1000x easier target (000003e7fbbe...)
        let t_easy = share_target_from_difficulty(0.001);
        assert_eq!(&t_easy[0..4], &[0x00, 0x00, 0x03, 0xe7]);
        let d_easy = difficulty_from_hash_be(&t_easy);
        assert!(
            (d_easy - 0.001).abs() < 1e-9,
            "expected ~0.001, got {d_easy}"
        );

        // diff = 100,000.0 -> 000000000000a7c5...
        let t_hard = share_target_from_difficulty(100_000.0);
        assert_eq!(&t_hard[0..8], &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa7, 0xc5]);
        let d_hard = difficulty_from_hash_be(&t_hard);
        assert!(
            (d_hard - 100_000.0).abs() / 100_000.0 < 1e-9,
            "expected ~100000.0, got {d_hard}"
        );

        // Edge cases: non-positive / NaN saturate to max target; zero hash -> infinity
        assert_eq!(share_target_from_difficulty(0.0), [0xffu8; 32]);
        assert_eq!(share_target_from_difficulty(-5.0), [0xffu8; 32]);
        assert_eq!(share_target_from_difficulty(f64::NAN), [0xffu8; 32]);
        assert!(difficulty_from_hash_be(&[0u8; 32]).is_infinite());

        // Real Genesis Block #0 hash difficulty: 0xffff0000... / 0x0019d668... ≈ 2536.426
        let genesis_be = hash_internal_to_be(&BlockHeader::genesis_block().pow_hash());
        let genesis_diff = difficulty_from_hash_be(&genesis_be);
        assert!(
            (genesis_diff - 2536.426).abs() < 0.01,
            "genesis_diff={genesis_diff}"
        );
    }

    #[test]
    fn raw_tx_parser_handles_legacy_and_bip141_segwit_and_rejects_malformed() {
        // 1. Canonical Bitcoin Genesis Block #0 coinbase transaction (exact 204-byte legacy tx)
        let genesis_cb_hex = concat!(
            "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff",
            "4d04ffff001d0104455468652054696d65732030332f4a616e2f32303039204368616e63656c6c6f72",
            "206f6e206272696e6b206f66207365636f6e64206261696c6f757420666f722062616e6b73ffffffff",
            "0100f2052a01000000434104678afdb0fe5548271967f1a67130b7105cd6a828e03909a67962e0ea1f",
            "61deb649f6bc3f4cef38c4f35504e51ec112de5c384df7ba0b8d578a4c702b6bf11d5fac00000000"
        );
        let genesis_cb = decode_hex_bytes(genesis_cb_hex).unwrap();
        let (g_txid, g_wtxid, g_segwit, g_weight) = parse_raw_tx_txid_and_wtxid(&genesis_cb)
            .expect("Genesis Block #0 coinbase must parse cleanly");
        assert!(!g_segwit);
        assert_eq!(g_txid, g_wtxid);
        assert_eq!(
            hash_internal_to_display_hex(&g_txid),
            "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b"
        );
        assert_eq!(g_weight, (genesis_cb.len() as u64) * 4);

        // 2. Realistic Legacy P2PKH tx
        let leg = sample_legacy_tx(0x42);
        let (l_txid, l_wtxid, l_segwit, l_weight) = parse_raw_tx_txid_and_wtxid(&leg).unwrap();
        assert!(!l_segwit);
        assert_eq!(l_txid, sha256d(&leg));
        assert_eq!(l_wtxid, l_txid);
        assert_eq!(l_weight, (leg.len() as u64) * 4);

        // 3. Realistic BIP-141/144 SegWit P2WPKH tx (witness stripped for txid, preserved for wtxid)
        let (sw_full, sw_stripped) = sample_segwit_tx(0x77);
        let (s_txid, s_wtxid, s_segwit, s_weight) = parse_raw_tx_txid_and_wtxid(&sw_full).unwrap();
        assert!(s_segwit);
        assert_eq!(s_txid, sha256d(&sw_stripped));
        assert_eq!(s_wtxid, sha256d(&sw_full));
        assert_ne!(s_txid, s_wtxid);
        assert_eq!(
            s_weight,
            (sw_stripped.len() as u64) * 3 + (sw_full.len() as u64)
        );
        assert!(s_weight < (sw_full.len() as u64) * 4);

        // 4. Malformed transaction rejections
        assert!(parse_raw_tx_txid_and_wtxid(&[]).is_err());
        assert!(parse_raw_tx_txid_and_wtxid(&sw_full[..sw_full.len() - 1]).is_err());
        let mut bad_flag = sw_full.clone();
        bad_flag[5] = 0x02;
        assert!(parse_raw_tx_txid_and_wtxid(&bad_flag).is_err());
        let mut trailing = leg.clone();
        trailing.push(0x00);
        assert!(parse_raw_tx_txid_and_wtxid(&trailing).is_err());
    }

    #[test]
    fn assemble_full_segwit_mainnet_block_matches_bip34_and_bip141_consensus() {
        let legacy_raw = sample_legacy_tx(0x11);
        let (l_txid, l_wtxid, l_sw, l_wu) = parse_raw_tx_txid_and_wtxid(&legacy_raw).unwrap();
        let tx0 = LiveMempoolTx {
            txid_hex: hash_internal_to_display_hex(&l_txid),
            wtxid_hex: hash_internal_to_display_hex(&l_wtxid),
            raw_tx: legacy_raw,
            fee_sats: 1_500,
            weight_wu: l_wu,
            is_segwit: l_sw,
        };

        let (sw1_raw, _) = sample_segwit_tx(0x22);
        let (s1_txid, s1_wtxid, s1_sw, s1_wu) = parse_raw_tx_txid_and_wtxid(&sw1_raw).unwrap();
        let tx1 = LiveMempoolTx {
            txid_hex: hash_internal_to_display_hex(&s1_txid),
            wtxid_hex: hash_internal_to_display_hex(&s1_wtxid),
            raw_tx: sw1_raw,
            fee_sats: 2_750,
            weight_wu: s1_wu,
            is_segwit: s1_sw,
        };

        let (sw2_raw, _) = sample_segwit_tx(0x33);
        let (s2_txid, s2_wtxid, s2_sw, s2_wu) = parse_raw_tx_txid_and_wtxid(&sw2_raw).unwrap();
        let tx2 = LiveMempoolTx {
            txid_hex: hash_internal_to_display_hex(&s2_txid),
            wtxid_hex: hash_internal_to_display_hex(&s2_wtxid),
            raw_tx: sw2_raw,
            fee_sats: 4_200,
            weight_wu: s2_wu,
            is_segwit: s2_sw,
        };

        let wallet = address_to_script_pubkey("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")
            .expect("valid P2WPKH wallet");
        let prev_hash = MAINNET_HISTORICAL_BLOCKS[3].expected_hash;
        let block = assemble_full_segwit_mainnet_block(
            840_001,
            prev_hash,
            0x1703_4219,
            1_713_572_367,
            &wallet.script_pubkey,
            &[tx0.clone(), tx1.clone(), tx2.clone()],
            b"SWARM4EN",
        )
        .expect("SegWit block assembly must succeed");

        // 1. Exact subsidy + fee accounting
        assert_eq!(block.subsidy_sats, 312_500_000);
        assert_eq!(block.total_fees_sats, 8_450);
        assert_eq!(block.total_payout_sats, 312_508_450);
        assert_eq!(block.tx_count, 4);
        assert_eq!(block.segwit_tx_count, 2);
        assert!(block.total_weight_wu <= MAX_BLOCK_WEIGHT_WU);

        // 2. Coinbase parses cleanly as SegWit and stripped txid matches
        let (parsed_cb_txid, _, cb_is_sw, _) =
            parse_raw_tx_txid_and_wtxid(&block.coinbase_raw_segwit)
                .expect("coinbase_raw_segwit must parse cleanly");
        assert!(cb_is_sw);
        assert_eq!(parsed_cb_txid, sha256d(&block.coinbase_raw_stripped));
        assert_eq!(
            hash_internal_to_display_hex(&parsed_cb_txid),
            block.coinbase_txid_hex
        );

        // 3. Independent BIP-141 witness commitment check (coinbase wtxid = 0x00*32)
        let expected_wroot = compute_merkle_root(&[[0u8; 32], l_wtxid, s1_wtxid, s2_wtxid]);
        let mut preimg = [0u8; 64];
        preimg[0..32].copy_from_slice(&expected_wroot);
        let expected_commit = sha256d(&preimg);
        let expected_wc_hex = format!("6a24aa21a9ed{}", bytes_to_hex(&expected_commit));
        assert_eq!(block.witness_commitment_script_hex, expected_wc_hex);

        // Verify commitment script bytes are embedded in coinbase
        let wc_bytes = decode_hex_bytes(&expected_wc_hex).unwrap();
        assert!(block
            .coinbase_raw_segwit
            .windows(wc_bytes.len())
            .any(|w| w == wc_bytes.as_slice()));

        // 4. Independent txid Merkle root check against 80-byte block header
        let expected_merkle = compute_merkle_root(&[parsed_cb_txid, l_txid, s1_txid, s2_txid]);
        assert_eq!(block.header.merkle_root, expected_merkle);
        assert_eq!(
            block.merkle_root_display_hex,
            hash_internal_to_display_hex(&expected_merkle)
        );

        // 5. Complete raw block deserializes byte-for-byte with zero trailing bytes
        let full_raw = decode_hex_bytes(&block.full_block_hex).unwrap();
        assert_eq!(full_raw.len(), block.total_size_bytes);
        assert_eq!(&full_raw[0..80], &block.header.serialize_80());
        assert_eq!(full_raw[80], 4); // CompactSize(4 txs)
        let mut off = 81usize;
        assert_eq!(
            &full_raw[off..off + block.coinbase_raw_segwit.len()],
            block.coinbase_raw_segwit.as_slice()
        );
        off += block.coinbase_raw_segwit.len();
        for tx in [&tx0, &tx1, &tx2] {
            assert_eq!(
                &full_raw[off..off + tx.raw_tx.len()],
                tx.raw_tx.as_slice()
            );
            off += tx.raw_tx.len();
        }
        assert_eq!(off, full_raw.len());

        // JSON report is strictly valid
        assert!(PoolJsonCursor::parse(&block.to_json()).is_ok());
    }

    #[test]
    fn hardware_power_audit_and_openssl_parser_work_honestly() {
        // Burn a tiny bit of CPU via 16-lane hashing so /proc/self/stat CPU ticks increment
        let genesis = BlockHeader::genesis_block();
        let target = [0u8; 32];
        let stale = AtomicBool::new(false);

        let probe = HardwarePowerProbe::start();
        let mut total_h = 0u64;
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(40) {
            let r = mine_16lane_bip320_chunk(&genesis, total_h as u32, 4_096, &target, None, &stale);
            total_h += r.hashes_done;
        }
        let audit = probe.finish(total_h);

        assert!(audit.wall_seconds >= 0.03);
        assert!(audit.total_cpu_seconds >= 0.0);
        assert!(audit.hashes_per_cpu_second.is_finite() && audit.hashes_per_cpu_second > 0.0);
        assert!(audit.peak_rss_kib > 0, "expected positive VmHWM/VmRSS from /proc/self/status");
        if !audit.hardware_power_sensor_available {
            assert!(
                audit.measured_joules.is_none() && audit.measured_watts.is_none(),
                "measured_joules/measured_watts MUST be None when no hardware sensor is present"
            );
        }
        assert!(audit.unverified_tdp_model_note.contains("UNVERIFIED MODEL ESTIMATE"));
        assert!(PoolJsonCursor::parse(&audit.to_json()).is_ok());

        // Test OpenSSL speed output parser on real OpenSSL 3.0.13 format
        let sample_openssl = "\
version: 3.0.13
CPUINFO: OPENSSL_ia32cap=0xfffa32235f8bffff:0x4000027eb
The 'numbers' are in 1000s of bytes per second processed.
type             16 bytes     64 bytes    256 bytes   1024 bytes   8192 bytes  16384 bytes
sha256           36238.64k    98737.28k   211315.71k   282834.94k   335577.09k   333103.10k
";
        let parsed = parse_openssl_speed_sha256_output(sample_openssl)
            .expect("OpenSSL 3.0.13 output must parse cleanly");
        assert_eq!(parsed.openssl_version, "3.0.13");
        assert!((parsed.bytes_per_sec_64b - 98_737_280.0).abs() < 1.0);
        assert!((parsed.equiv_midstate_sha256d_mhps_from_64b - 1.542_77).abs() < 1e-3);
        assert!(parsed.equiv_midstate_sha256d_mhps_asymptotic > 2.5);
        assert!(PoolJsonCursor::parse(&parsed.to_json()).is_ok());
    }

    #[test]
    fn stratum_and_rpc_end_to_end_loopback_passes_all_protocol_checks() {
        let report = verify_stratum_and_rpc_end_to_end_loopback()
            .expect("Stratum v1 + Bitcoin Core JSON-RPC loopback verification must succeed");

        assert!(
            !report.is_live_mainnet_pool,
            "loopback protocol test MUST be tagged is_live_mainnet_pool = false"
        );
        assert!(!report.stratum_session.is_live_mainnet_pool);
        assert!(report.stratum_session.connected);
        assert!(report.stratum_session.authorized);
        assert!(report.stratum_session.version_rolling_active);
        assert_eq!(report.stratum_session.version_rolling_mask, BIP320_VERSION_MASK);
        assert!(
            report.stratum_session.shares_accepted >= 1,
            "expected >= 1 accepted Stratum share, got {}",
            report.stratum_session.shares_accepted
        );
        assert!(
            report.stratum_server_verified_shares >= 1,
            "expected mock pool to cryptographically verify >= 1 share"
        );
        assert!(
            report.stratum_stale_swap_verified,
            "expected clean_jobs=true mid-session stale-work swap to trigger (clean_jobs={}, swaps={})",
            report.stratum_session.clean_jobs_received,
            report.stratum_session.stale_work_swaps
        );
        assert_eq!(report.stratum_session.valid_mainnet_blocks, 0);
        assert_eq!(report.stratum_session.actual_btc_earnings_btc, 0.0);

        assert!(report.rpc_auth_verified);
        assert!(report.rpc_fresh_tip_not_stale);
        assert!(report.rpc_advanced_tip_detected_stale);
        assert_eq!(report.rpc_gbt_height, 840_001);
        assert_eq!(report.rpc_submitblock_status, "accepted");
        assert!(report.all_protocol_checks_passed);

        // Verify JSON serialization parses strictly cleanly
        let json = report.to_json();
        let parsed = PoolJsonCursor::parse(&json).expect("ProtocolLoopbackReport JSON must be valid");
        assert_eq!(
            parsed.get("is_live_mainnet_pool").and_then(PoolJson::as_bool),
            Some(false)
        );
        assert_eq!(
            parsed
                .get("all_protocol_checks_passed")
                .and_then(PoolJson::as_bool),
            Some(true)
        );
    }

    #[test]
    fn a2_blocker1_stratum_dispatcher_handles_methods_with_non_null_integer_ids() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();

        let share_diff_initial = 0.0005_f64;
        let share_diff_updated = 0.00025_f64;
        let mut job_1 = StratumJob::from_template(840_010, 0x1703_4219, 5101);
        job_1.extra_nonce1 = vec![0xaa, 0xbb, 0xcc, 0xdd];
        let mut job_2 = StratumJob::from_template(840_011, 0x1703_4219, 5102);
        job_2.extra_nonce1 = vec![0xaa, 0xbb, 0xcc, 0xdd];

        let srv_handle = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
            let r_sock = sock.try_clone().unwrap();
            let mut reader = BufReader::new(r_sock);
            let mut pending = Vec::new();
            let mut sent_update = false;
            let deadline = Instant::now() + Duration::from_secs(6);

            while Instant::now() < deadline {
                match poll_bounded_line(&mut reader, &mut pending, 65_536, None) {
                    Ok(LineReadStatus::Line(line)) => {
                        let Ok(msg) = PoolJsonCursor::parse(line.trim()) else {
                            continue;
                        };
                        let id = msg.get("id").and_then(PoolJson::as_u64).unwrap_or(0);
                        let method = msg.get("method").and_then(PoolJson::as_str).unwrap_or("");
                        match method {
                            "mining.configure" => {
                                let _ = sock.write_all(
                                    format!(
                                        "{{\"id\":{id},\"result\":{{\"version-rolling\":true,\"version-rolling.mask\":\"1fffe000\"}},\"error\":null}}\n"
                                    )
                                    .as_bytes(),
                                );
                            }
                            "mining.subscribe" => {
                                // Send server notification WITH id:2 (colliding with subscribe!) BEFORE subscribe response!
                                let _ = sock.write_all(
                                    format!(
                                        "{{\"id\":2,\"method\":\"mining.set_difficulty\",\"params\":[{share_diff_initial}]}}\n\
                                         {{\"id\":{id},\"result\":[[[\"mining.notify\",\"s1\"]],\"aabbccdd\",8],\"error\":null}}\n"
                                    )
                                    .as_bytes(),
                                );
                            }
                            "mining.authorize" => {
                                // Send mining.notify WITH non-null integer id:0!
                                let notify1 = job_1
                                    .format_mining_notify(true)
                                    .replacen("\"id\":null", "\"id\":0", 1);
                                let _ = sock.write_all(
                                    format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n{notify1}\n")
                                        .as_bytes(),
                                );
                                let _ = sock.flush();
                                // Also exercise background reader_handle with non-null integer IDs!
                                thread::sleep(Duration::from_millis(60));
                                if !sent_update {
                                    let notify2 = job_2
                                        .format_mining_notify(true)
                                        .replacen("\"id\":null", "\"id\":101", 1);
                                    let _ = sock.write_all(
                                        format!(
                                            "{{\"id\":100,\"method\":\"mining.set_difficulty\",\"params\":[{share_diff_updated}]}}\n{notify2}\n"
                                        )
                                        .as_bytes(),
                                    );
                                    let _ = sock.flush();
                                    sent_update = true;
                                }
                            }
                            "mining.submit" => {
                                let _ = sock.write_all(
                                    format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n")
                                        .as_bytes(),
                                );
                                let _ = sock.flush();
                            }
                            _ => {}
                        }
                    }
                    Ok(LineReadStatus::TimedOut) => {}
                    Ok(LineReadStatus::Eof) | Err(_) => break,
                }
            }
        });

        let cfg = LiveStratumPoolConfig {
            host_port: addr.to_string(),
            worker: "a2.blocker1".to_string(),
            password: "x".to_string(),
            duration_secs: 0.35,
            max_hashes: None,
            num_threads: 1,
            suggest_difficulty: None,
            connect_timeout_secs: 4,
            measure_openssl_baseline: false,
            seed: 7,
        };
        let rep = run_live_stratum_mining_session(&cfg)
            .expect("Stratum notifications with integer id:0 / id:2 must be dispatched cleanly");
        let _ = srv_handle.join();

        assert!(rep.connected && rep.authorized);
        assert!(
            rep.jobs_received >= 2,
            "both id:0 and id:101 mining.notify messages must be processed, got {}",
            rep.jobs_received
        );
        assert!(
            (rep.negotiated_difficulty - share_diff_updated).abs() < 1e-9,
            "id:100 mining.set_difficulty must update difficulty to {share_diff_updated}, got {}",
            rep.negotiated_difficulty
        );
    }

    #[test]
    fn a2_blocker2_bip144_superfluous_empty_witness_is_rejected() {
        // Re-encode a legacy 1-input tx with BIP-144 marker=0x00, flag=0x01 and an empty witness (0x00)
        let leg = sample_legacy_tx(0x55);
        let mut fake_segwit = Vec::with_capacity(leg.len() + 3);
        fake_segwit.extend_from_slice(&leg[0..4]); // nVersion
        fake_segwit.push(0x00); // BIP-144 marker
        fake_segwit.push(0x01); // BIP-144 flag
        fake_segwit.extend_from_slice(&leg[4..leg.len() - 4]); // vin + vout
        fake_segwit.push(0x00); // empty witness stack for input 0
        fake_segwit.extend_from_slice(&leg[leg.len() - 4..]); // nLockTime

        let err = parse_raw_tx_txid_and_wtxid(&fake_segwit)
            .expect_err("BIP-144 tx with all-empty witness stacks must be rejected");
        assert!(
            err.contains("superfluous empty witness"),
            "unexpected error: {err}"
        );

        // Two-input tx where input 0 has empty witness stack and input 1 has non-empty witness -> VALID!
        let mut two_in = Vec::new();
        two_in.extend_from_slice(&2u32.to_le_bytes()); // nVersion
        two_in.push(0x00); // marker
        two_in.push(0x01); // flag
        two_in.push(0x02); // vin_count = 2
        for seed in [0x11u8, 0x22u8] {
            two_in.extend_from_slice(&[seed; 32]);
            two_in.extend_from_slice(&0u32.to_le_bytes());
            two_in.push(0x00); // empty scriptSig
            two_in.extend_from_slice(&0xffff_fffeu32.to_le_bytes());
        }
        two_in.push(0x01); // vout_count = 1
        two_in.extend_from_slice(&10_000u64.to_le_bytes());
        two_in.push(22);
        two_in.push(0x00);
        two_in.push(0x14);
        two_in.extend_from_slice(&[0x99u8; 20]);
        // Witness for input 0: empty; witness for input 1: 1 item of 2 bytes
        two_in.push(0x00);
        two_in.push(0x01);
        two_in.push(0x02);
        two_in.extend_from_slice(&[0xaa, 0xbb]);
        two_in.extend_from_slice(&0u32.to_le_bytes()); // nLockTime
        let (_, _, is_sw, _) = parse_raw_tx_txid_and_wtxid(&two_in)
            .expect("2-input SegWit tx with >=1 non-empty witness stack must succeed");
        assert!(is_sw);
    }

    #[test]
    fn a2_blocker3_exact_extranonce2_sizes_2_and_12_and_reject_invalid() {
        // 1. Unit verify encode_extranonce2_bytes packing & disjointness across threads
        let mut seen_1b = HashSet::new();
        for tid in 0..4usize {
            for slice in 0..16u64 {
                let b = encode_extranonce2_bytes(1, tid, 4, slice);
                assert_eq!(b.len(), 1);
                assert!(
                    seen_1b.insert(b[0]),
                    "en2_sz=1 thread {tid} slice {slice} collided on 0x{:02x}",
                    b[0]
                );
            }
        }
        let b2 = encode_extranonce2_bytes(2, 3, 4, 0xab);
        assert_eq!(b2, vec![3, 0xab]);
        let b12 = encode_extranonce2_bytes(12, 5, 8, 0x0102_0304_0506_0708);
        assert_eq!(b12.len(), 12);
        assert_eq!(b12[0], 5);
        assert_eq!(&b12[1..9], &0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(&b12[9..12], &[0, 0, 0]);

        // 2. End-to-end loopback Stratum sessions verifying EXACT 2-byte (4-hex) & 12-byte (24-hex)
        for en2_sz in [2usize, 12usize] {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().unwrap();
            // Easy share diff (~429 hashes/share) so shares are hit immediately in debug & release!
            let share_diff = 0.0000001_f64;
            let share_target_be = share_target_from_difficulty(share_diff);
            let mut srv_job =
                StratumJob::from_template_with_en2_size(840_020, 0x1703_4219, en2_sz, 6000 + en2_sz as u64);
            srv_job.extra_nonce1 = vec![0xca, 0xfe, 0xba, 0xbe];
            srv_job.version_mask = BIP320_VERSION_MASK;
            let srv_job_cl = srv_job.clone();

            let srv_handle = thread::spawn(move || -> Result<Vec<usize>, String> {
                let (mut sock, _) = listener.accept().map_err(|e| e.to_string())?;
                let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
                let r_sock = sock.try_clone().map_err(|e| e.to_string())?;
                let mut reader = BufReader::new(r_sock);
                let mut pending = Vec::new();
                let mut observed_hex_lens = Vec::new();
                let deadline = Instant::now() + Duration::from_secs(6);

                while Instant::now() < deadline {
                    match poll_bounded_line(&mut reader, &mut pending, 65_536, None) {
                        Ok(LineReadStatus::Line(line)) => {
                            let msg = PoolJsonCursor::parse(line.trim())?;
                            let id = msg.get("id").and_then(PoolJson::as_u64).unwrap_or(0);
                            let method = msg.get("method").and_then(PoolJson::as_str).unwrap_or("");
                            match method {
                                "mining.configure" => {
                                    let _ = sock.write_all(
                                        format!(
                                            "{{\"id\":{id},\"result\":{{\"version-rolling\":true,\"version-rolling.mask\":\"1fffe000\"}},\"error\":null}}\n"
                                        )
                                        .as_bytes(),
                                    );
                                }
                                "mining.subscribe" => {
                                    let _ = sock.write_all(
                                        format!(
                                            "{{\"id\":{id},\"result\":[[[\"mining.notify\",\"s1\"]],\"cafebabe\",{en2_sz}],\"error\":null}}\n"
                                        )
                                        .as_bytes(),
                                    );
                                }
                                "mining.authorize" => {
                                    let batch = format!(
                                        "{{\"id\":{id},\"result\":true,\"error\":null}}\n\
                                         {{\"id\":null,\"method\":\"mining.set_difficulty\",\"params\":[{share_diff}]}}\n{}\n",
                                        srv_job_cl.format_mining_notify(true)
                                    );
                                    let _ = sock.write_all(batch.as_bytes());
                                    let _ = sock.flush();
                                }
                                "mining.submit" => {
                                    let params = msg.get("params").and_then(PoolJson::as_arr).unwrap();
                                    let en2_hex = params[2].as_str().unwrap();
                                    observed_hex_lens.push(en2_hex.len());
                                    let en2_raw = decode_hex_bytes(en2_hex)?;
                                    if en2_raw.len() != en2_sz {
                                        return Err(format!(
                                            "expected en2 len {en2_sz}, got {}",
                                            en2_raw.len()
                                        ));
                                    }
                                    // Verify exact coinbase splice length & valid SHA-256d hash!
                                    let cb = srv_job_cl.build_coinbase_tx_bytes(&en2_raw);
                                    let expected_cb_len = srv_job_cl.coinb1.len()
                                        + srv_job_cl.extra_nonce1.len()
                                        + en2_sz
                                        + srv_job_cl.coinb2.len();
                                    if cb.len() != expected_cb_len {
                                        return Err("coinbase splice length mismatch".to_string());
                                    }
                                    let ntime = u32::from_str_radix(params[3].as_str().unwrap(), 16)
                                        .map_err(|e| e.to_string())?;
                                    let nonce = u32::from_str_radix(params[4].as_str().unwrap(), 16)
                                        .map_err(|e| e.to_string())?;
                                    let vroll = params
                                        .get(5)
                                        .and_then(PoolJson::as_str)
                                        .and_then(parse_version_rolling_mask)
                                        .map(|m| (m >> BIP320_VERSION_MASK.trailing_zeros()) as u16)
                                        .unwrap_or(0);
                                    let merkle = compute_merkle_root_from_branches(
                                        sha256d(&cb),
                                        &srv_job_cl.merkle_branches,
                                    );
                                    let hdr = BlockHeader {
                                        version: apply_bip320_version_roll(
                                            srv_job_cl.version,
                                            BIP320_VERSION_MASK,
                                            vroll,
                                        ),
                                        prev_block_hash: srv_job_cl.prev_hash_le,
                                        merkle_root: merkle,
                                        timestamp: ntime,
                                        bits: srv_job_cl.bits,
                                        nonce,
                                    };
                                    let ok = hash_internal_meets_target_be(
                                        &hdr.pow_hash(),
                                        &share_target_be,
                                    );
                                    let _ = sock.write_all(
                                        format!("{{\"id\":{id},\"result\":{ok},\"error\":null}}\n")
                                            .as_bytes(),
                                    );
                                    let _ = sock.flush();
                                }
                                _ => {}
                            }
                        }
                        Ok(LineReadStatus::TimedOut) => {}
                        Ok(LineReadStatus::Eof) | Err(_) => break,
                    }
                }
                Ok(observed_hex_lens)
            });

            let cfg = LiveStratumPoolConfig {
                host_port: addr.to_string(),
                worker: format!("a2.en2_{en2_sz}"),
                password: "x".to_string(),
                duration_secs: 0.5,
                max_hashes: Some(8_192),
                num_threads: 2,
                suggest_difficulty: None,
                connect_timeout_secs: 4,
                measure_openssl_baseline: false,
                seed: 100,
            };
            let rep = run_live_stratum_mining_session(&cfg)
                .unwrap_or_else(|e| panic!("en2_sz={en2_sz} session failed: {e}"));
            let lens = srv_handle.join().unwrap().unwrap();
            assert!(
                rep.shares_accepted >= 1 && !lens.is_empty(),
                "expected >=1 accepted share for en2_sz={en2_sz}"
            );
            assert!(
                lens.iter().all(|&l| l == en2_sz * 2),
                "every submitted extranonce2 hex for en2_sz={en2_sz} must be exactly {} chars, got {:?}",
                en2_sz * 2,
                lens
            );
        }

        // 3. Reject out-of-range (0, 33) or non-integer extranonce2_size in mining.subscribe!
        for bad_en2_json in ["0", "33", "\"bad\""] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let bad_str = bad_en2_json.to_string();
            let srv = thread::spawn(move || {
                if let Ok((mut sock, _)) = listener.accept() {
                    let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 2048];
                    let _ = sock.read(&mut buf);
                    let _ = sock.write_all(
                        format!(
                            "{{\"id\":2,\"result\":[[],\"deadbeef\",{bad_str}],\"error\":null}}\n"
                        )
                        .as_bytes(),
                    );
                    let _ = sock.flush();
                }
            });
            let cfg = LiveStratumPoolConfig {
                host_port: addr.to_string(),
                duration_secs: 1.0,
                connect_timeout_secs: 2,
                ..LiveStratumPoolConfig::default()
            };
            assert!(
                run_live_stratum_mining_session(&cfg).is_err(),
                "extranonce2_size={bad_en2_json} must be rejected without silent clamping/defaulting"
            );
            let _ = srv.join();
        }
    }

    #[test]
    fn a2_blocker4_nan_duration_and_userinfo_rejected_without_panic() {
        for bad_dur in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -3.5] {
            let cfg = LiveStratumPoolConfig {
                host_port: "127.0.0.1:1".to_string(),
                duration_secs: bad_dur,
                ..LiveStratumPoolConfig::default()
            };
            let err = run_live_stratum_mining_session(&cfg)
                .expect_err("non-finite or non-positive duration_secs must return Err cleanly");
            assert!(
                err.contains("duration_secs"),
                "unexpected error for duration_secs={bad_dur:?}: {err}"
            );
        }

        // Reject '@' userinfo in Stratum host_port and HTTP URLs
        let cfg_at = LiveStratumPoolConfig {
            host_port: "secret_user:pass@127.0.0.1:3333".to_string(),
            duration_secs: 1.0,
            ..LiveStratumPoolConfig::default()
        };
        assert!(run_live_stratum_mining_session(&cfg_at).is_err());

        assert!(validate_http_url("http://user:pass@127.0.0.1:8332/").is_err());
        assert!(validate_http_url("https://token@blockstream.info/api").is_err());
        assert!(validate_http_url("http:///missing-host").is_err());
        assert!(validate_http_url("http://127.0.0.1:8332/").is_ok());
    }

    #[test]
    fn a2_blocker5_max_money_overflow_duplicate_txid_and_null_prevout_rejected() {
        let wallet = address_to_script_pubkey("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4").unwrap();
        let prev_hash = MAINNET_HISTORICAL_BLOCKS[3].expected_hash;

        let raw0 = sample_legacy_tx(0x61);
        let (txid0, wtxid0, sw0, wu0) = parse_raw_tx_txid_and_wtxid(&raw0).unwrap();
        let mk_tx = |fee_sats: u64| LiveMempoolTx {
            txid_hex: hash_internal_to_display_hex(&txid0),
            wtxid_hex: hash_internal_to_display_hex(&wtxid0),
            raw_tx: raw0.clone(),
            fee_sats,
            weight_wu: wu0,
            is_segwit: sw0,
        };

        // 1. u64 overflow in fees
        let raw1 = sample_legacy_tx(0x62);
        let (txid1, wtxid1, sw1, wu1) = parse_raw_tx_txid_and_wtxid(&raw1).unwrap();
        let tx_b = LiveMempoolTx {
            txid_hex: hash_internal_to_display_hex(&txid1),
            wtxid_hex: hash_internal_to_display_hex(&wtxid1),
            raw_tx: raw1,
            fee_sats: 100,
            weight_wu: wu1,
            is_segwit: sw1,
        };
        assert!(assemble_full_segwit_mainnet_block(
            840_001,
            prev_hash,
            0x1703_4219,
            1_713_572_367,
            &wallet.script_pubkey,
            &[mk_tx(u64::MAX), tx_b],
            b"OVF",
        )
        .is_err());

        // 2. total_payout_sats > MAX_MONEY_SATS (subsidy 312_500_000 + fee MAX_MONEY_SATS)
        let err_max = assemble_full_segwit_mainnet_block(
            840_001,
            prev_hash,
            0x1703_4219,
            1_713_572_367,
            &wallet.script_pubkey,
            &[mk_tx(MAX_MONEY_SATS)],
            b"MAX",
        )
        .expect_err("total payout > MAX_MONEY must be rejected");
        assert!(err_max.contains("MAX_MONEY"), "unexpected err: {err_max}");

        // 3. Duplicate txid must be rejected
        let err_dup = assemble_full_segwit_mainnet_block(
            840_001,
            prev_hash,
            0x1703_4219,
            1_713_572_367,
            &wallet.script_pubkey,
            &[mk_tx(1_000), mk_tx(1_000)],
            b"DUP",
        )
        .expect_err("duplicate txid must be rejected");
        assert!(err_dup.contains("duplicate"), "unexpected err: {err_dup}");

        // 4. Non-coinbase tx with null prevout (coinbase input) must be rejected!
        let genesis_cb_hex = concat!(
            "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff",
            "4d04ffff001d0104455468652054696d65732030332f4a616e2f32303039204368616e63656c6c6f72",
            "206f6e206272696e6b206f66207365636f6e64206261696c6f757420666f722062616e6b73ffffffff",
            "0100f2052a01000000434104678afdb0fe5548271967f1a67130b7105cd6a828e03909a67962e0ea1f",
            "61deb649f6bc3f4cef38c4f35504e51ec112de5c384df7ba0b8d578a4c702b6bf11d5fac00000000"
        );
        let gcb = decode_hex_bytes(genesis_cb_hex).unwrap();
        let (g_txid, g_wtxid, g_sw, g_wu) = parse_raw_tx_txid_and_wtxid(&gcb).unwrap();
        let fake_non_cb = LiveMempoolTx {
            txid_hex: hash_internal_to_display_hex(&g_txid),
            wtxid_hex: hash_internal_to_display_hex(&g_wtxid),
            raw_tx: gcb,
            fee_sats: 0,
            weight_wu: g_wu,
            is_segwit: g_sw,
        };
        let err_null = assemble_full_segwit_mainnet_block(
            840_001,
            prev_hash,
            0x1703_4219,
            1_713_572_367,
            &wallet.script_pubkey,
            &[fake_non_cb],
            b"NUL",
        )
        .expect_err("non-coinbase tx with null prevout must be rejected");
        assert!(err_null.contains("null prevout"), "unexpected err: {err_null}");
    }

    #[test]
    fn a2_major1_and_major2_clean_jobs_false_late_configure_0x_mask_and_set_version_mask() {
        // 1. Unit verify 0x/0X mask parsing and safe fallback on malformed hex
        assert_eq!(parse_version_rolling_mask("0x1fffe000"), Some(BIP320_VERSION_MASK));
        assert_eq!(parse_version_rolling_mask("0X0000e000"), Some(0x0000_e000));
        assert_eq!(parse_version_rolling_mask("ffffffff"), Some(BIP320_VERSION_MASK));
        assert_eq!(parse_version_rolling_mask("not_hex"), None);
        let bad_cfg_msg = PoolJsonCursor::parse(
            r#"{"id":1,"result":{"version-rolling":true,"version-rolling.mask":"ZZZZ"},"error":null}"#,
        )
        .unwrap();
        assert_eq!(
            parse_configure_version_rolling(&bad_cfg_msg),
            Some((false, 0)),
            "malformed version-rolling.mask MUST fall back to (false, 0), never widen to BIP320_VERSION_MASK"
        );

        // 2. End-to-end loopback test:
        //    - verifies client requests min-bit-count: 2
        //    - delivers LATE id:1 mining.configure response with 0x-prefixed mask AFTER handshake
        //    - sends clean_jobs=false notify (preserving prior shares, not incrementing clean_jobs)
        //    - sends mining.set_version_mask narrowing mask (advancing clean_epoch & aborting!)
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let share_diff = 0.000001_f64;
        let mut job_1 = StratumJob::from_template(840_030, 0x1703_4219, 7101);
        job_1.extra_nonce1 = vec![0x11, 0x22, 0x33, 0x44];
        let mut job_2 = StratumJob::from_template(840_030, 0x1703_4219, 7102);
        job_2.extra_nonce1 = vec![0x11, 0x22, 0x33, 0x44];

        let srv_handle = thread::spawn(move || -> Result<(bool, u64), String> {
            let (mut sock, _) = listener.accept().map_err(|e| e.to_string())?;
            let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
            let r_sock = sock.try_clone().map_err(|e| e.to_string())?;
            let mut reader = BufReader::new(r_sock);
            let mut pending = Vec::new();
            let mut saw_min_bit_count_2 = false;
            let mut stage = 0u8;
            let mut auth_at: Option<Instant> = None;
            let mut stage1_at: Option<Instant> = None;
            let mut accepted_on_job1_after_clean_false = 0u64;
            let deadline = Instant::now() + Duration::from_secs(8);

            while Instant::now() < deadline {
                // Stage 1: after worker starts hashing job_1, send late id:1 mining.configure
                // (with 0x-prefixed mask) + clean_jobs=false notify (job_2)
                if stage == 0
                    && auth_at.is_some_and(|t| t.elapsed() >= Duration::from_millis(120))
                {
                    let late_cfg_and_refresh = format!(
                        "{{\"id\":1,\"result\":{{\"version-rolling\":true,\"version-rolling.mask\":\"0x0000e000\"}},\"error\":null}}\n{}\n",
                        job_2.format_mining_notify(false)
                    );
                    let _ = sock.write_all(late_cfg_and_refresh.as_bytes());
                    let _ = sock.flush();
                    stage = 1;
                    stage1_at = Some(Instant::now());
                } else if stage == 1
                    && stage1_at.is_some_and(|t| t.elapsed() >= Duration::from_millis(150))
                {
                    // Stage 2: narrow version mask via mining.set_version_mask -> MUST abort workers!
                    let narrow =
                        "{\"id\":null,\"method\":\"mining.set_version_mask\",\"params\":[\"0x00006000\"]}\n";
                    let _ = sock.write_all(narrow.as_bytes());
                    let _ = sock.flush();
                    stage = 2;
                }

                match poll_bounded_line(&mut reader, &mut pending, 65_536, None) {
                    Ok(LineReadStatus::Line(line)) => {
                        let msg = PoolJsonCursor::parse(line.trim())?;
                        let id = msg.get("id").and_then(PoolJson::as_u64).unwrap_or(0);
                        let method = msg.get("method").and_then(PoolJson::as_str).unwrap_or("");
                        match method {
                            "mining.configure" => {
                                if line.contains("\"version-rolling.min-bit-count\":2") {
                                    saw_min_bit_count_2 = true;
                                }
                                // Deliberately DO NOT reply yet — send late id:1 in background!
                            }
                            "mining.subscribe" => {
                                let _ = sock.write_all(
                                    format!(
                                        "{{\"id\":{id},\"result\":[[],\"11223344\",8],\"error\":null}}\n"
                                    )
                                    .as_bytes(),
                                );
                            }
                            "mining.authorize" => {
                                let batch = format!(
                                    "{{\"id\":{id},\"result\":true,\"error\":null}}\n\
                                     {{\"id\":null,\"method\":\"mining.set_difficulty\",\"params\":[{share_diff}]}}\n{}\n",
                                    job_1.format_mining_notify(true)
                                );
                                let _ = sock.write_all(batch.as_bytes());
                                let _ = sock.flush();
                                auth_at = Some(Instant::now());
                            }
                            "mining.submit" => {
                                if stage == 1 {
                                    if let Some(sub_jid) = msg
                                        .get("params")
                                        .and_then(PoolJson::as_arr)
                                        .and_then(|p| p.get(1))
                                        .and_then(PoolJson::as_str)
                                    {
                                        if sub_jid == job_1.job_id {
                                            accepted_on_job1_after_clean_false += 1;
                                        }
                                    }
                                }
                                let _ = sock.write_all(
                                    format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n")
                                        .as_bytes(),
                                );
                                let _ = sock.flush();
                            }
                            _ => {}
                        }
                    }
                    Ok(LineReadStatus::TimedOut) => {}
                    Ok(LineReadStatus::Eof) | Err(_) => break,
                }
            }
            Ok((saw_min_bit_count_2, accepted_on_job1_after_clean_false))
        });

        let cfg = LiveStratumPoolConfig {
            host_port: addr.to_string(),
            worker: "a2.major12".to_string(),
            password: "x".to_string(),
            duration_secs: if cfg!(debug_assertions) { 1.4 } else { 0.6 },
            max_hashes: None,
            num_threads: 2,
            suggest_difficulty: None,
            connect_timeout_secs: 4,
            measure_openssl_baseline: false,
            seed: 42,
        };
        let rep = run_live_stratum_mining_session(&cfg)
            .expect("late mining.configure + clean_jobs=false + set_version_mask must succeed");
        let (saw_min_bit_count_2, _job1_after_clean_false) = srv_handle.join().unwrap().unwrap();

        assert!(saw_min_bit_count_2, "client must request version-rolling.min-bit-count: 2");
        assert!(rep.version_rolling_active);
        assert_eq!(rep.version_rolling_mask, 0x0000_6000);
        assert_eq!(
            rep.clean_jobs_received, 1,
            "clean_jobs=false must NOT increment clean_jobs_received"
        );
        assert!(rep.jobs_received >= 2);
        assert!(
            rep.stale_work_swaps >= 1,
            "mining.set_version_mask narrowing mask must trigger clean_epoch abort/swap"
        );
        assert!(rep.shares_accepted >= 1);

        // 3. Dedicated clean_jobs=false preservation test: routine mempool refresh advances epoch
        //    only (NOT clean_epoch), so stale_work_swaps stays 0 and valid shares are NOT discarded!
        let cj_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cj_addr = cj_listener.local_addr().unwrap();
        let mut cj_job1 = StratumJob::from_template(840_031, 0x1703_4219, 7201);
        cj_job1.extra_nonce1 = vec![0x55, 0x66, 0x77, 0x88];
        let mut cj_job2 = StratumJob::from_template(840_031, 0x1703_4219, 7202);
        cj_job2.extra_nonce1 = vec![0x55, 0x66, 0x77, 0x88];
        let cj_srv = thread::spawn(move || {
            let (mut sock, _) = cj_listener.accept().unwrap();
            let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
            let r_sock = sock.try_clone().unwrap();
            let mut reader = BufReader::new(r_sock);
            let mut pending = Vec::new();
            let mut sent_refresh = false;
            let mut auth_at: Option<Instant> = None;
            let deadline = Instant::now() + Duration::from_secs(6);
            while Instant::now() < deadline {
                if !sent_refresh
                    && auth_at.is_some_and(|t| t.elapsed() >= Duration::from_millis(40))
                {
                    let refresh = format!("{}\n", cj_job2.format_mining_notify(false));
                    let _ = sock.write_all(refresh.as_bytes());
                    let _ = sock.flush();
                    sent_refresh = true;
                }
                match poll_bounded_line(&mut reader, &mut pending, 65_536, None) {
                    Ok(LineReadStatus::Line(line)) => {
                        let Ok(msg) = PoolJsonCursor::parse(line.trim()) else {
                            continue;
                        };
                        let id = msg.get("id").and_then(PoolJson::as_u64).unwrap_or(0);
                        let method = msg.get("method").and_then(PoolJson::as_str).unwrap_or("");
                        match method {
                            "mining.configure" => {
                                let _ = sock.write_all(
                                    format!("{{\"id\":{id},\"result\":{{\"version-rolling\":false}},\"error\":null}}\n").as_bytes(),
                                );
                            }
                            "mining.subscribe" => {
                                let _ = sock.write_all(
                                    format!("{{\"id\":{id},\"result\":[[],\"55667788\",8],\"error\":null}}\n").as_bytes(),
                                );
                            }
                            "mining.authorize" => {
                                let batch = format!(
                                    "{{\"id\":{id},\"result\":true,\"error\":null}}\n\
                                     {{\"id\":null,\"method\":\"mining.set_difficulty\",\"params\":[0.0000001]}}\n{}\n",
                                    cj_job1.format_mining_notify(true)
                                );
                                let _ = sock.write_all(batch.as_bytes());
                                let _ = sock.flush();
                                auth_at = Some(Instant::now());
                            }
                            "mining.submit" => {
                                let _ = sock.write_all(
                                    format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n").as_bytes(),
                                );
                                let _ = sock.flush();
                            }
                            _ => {}
                        }
                    }
                    Ok(LineReadStatus::TimedOut) => {}
                    Ok(LineReadStatus::Eof) | Err(_) => break,
                }
            }
        });
        let cj_cfg = LiveStratumPoolConfig {
            host_port: cj_addr.to_string(),
            worker: "a2.clean_false".to_string(),
            password: "x".to_string(),
            duration_secs: 0.4,
            max_hashes: None,
            num_threads: 1,
            suggest_difficulty: None,
            connect_timeout_secs: 4,
            measure_openssl_baseline: false,
            seed: 42,
        };
        let cj_rep = run_live_stratum_mining_session(&cj_cfg)
            .expect("clean_jobs=false session must succeed");
        let _ = cj_srv.join();
        assert!(cj_rep.jobs_received >= 2);
        assert_eq!(cj_rep.clean_jobs_received, 1);
        assert_eq!(
            cj_rep.stale_work_swaps, 0,
            "routine clean_jobs=false refresh must NOT abort workers or advance clean_epoch"
        );
        assert!(cj_rep.shares_accepted >= 1);
    }

    #[test]
    fn a2_major3_major5_and_minors_ip_power_inf_target_and_openssl_alignment() {
        // A2-MAJOR-3: Resolved IP classification (IPv4, CGNAT, IPv6 ULA/LL, IPv4-mapped IPv6)
        assert!(is_local_or_private_ip("127.0.0.1".parse().unwrap()));
        assert!(is_local_or_private_ip("10.0.0.1".parse().unwrap()));
        assert!(is_local_or_private_ip("172.16.0.1".parse().unwrap()));
        assert!(is_local_or_private_ip("192.168.1.1".parse().unwrap()));
        assert!(is_local_or_private_ip("169.254.1.1".parse().unwrap()));
        assert!(is_local_or_private_ip("0.0.0.0".parse().unwrap()));
        assert!(is_local_or_private_ip("100.64.0.1".parse().unwrap()));
        assert!(is_local_or_private_ip("100.127.255.254".parse().unwrap()));
        assert!(!is_local_or_private_ip("100.128.0.1".parse().unwrap()));
        assert!(!is_local_or_private_ip("8.8.8.8".parse().unwrap()));

        assert!(is_local_or_private_ip("::1".parse().unwrap()));
        assert!(is_local_or_private_ip("::".parse().unwrap()));
        assert!(is_local_or_private_ip("fc00::1".parse().unwrap()));
        assert!(is_local_or_private_ip("fd12:3456::1".parse().unwrap()));
        assert!(is_local_or_private_ip("fe80::1".parse().unwrap()));
        assert!(is_local_or_private_ip("::ffff:127.0.0.1".parse().unwrap()));
        assert!(is_local_or_private_ip("::ffff:10.0.0.5".parse().unwrap()));
        assert!(is_local_or_private_ip("::ffff:100.64.1.2".parse().unwrap()));
        assert!(!is_local_or_private_ip("::ffff:8.8.8.8".parse().unwrap()));
        assert!(!is_local_or_private_ip("2606:4700:4700::1111".parse().unwrap()));

        // Improved endpoint string classification
        assert!(is_local_or_private_endpoint("localhost.:3333"));
        assert!(is_local_or_private_endpoint("node.localhost:3333"));
        assert!(is_local_or_private_endpoint("[::]:3333"));
        assert!(is_local_or_private_endpoint("[::ffff:127.0.0.1]:3333"));
        assert!(is_local_or_private_endpoint("[fe80::1%eth0]:3333"));
        assert!(!is_local_or_private_endpoint("public-pool.io:21496"));

        // A2-MAJOR-5: Zero-uW & non-discharging battery power sensors ignored
        assert_eq!(parse_nonzero_microwatts("0"), None);
        assert_eq!(parse_nonzero_microwatts("0\n"), None);
        assert_eq!(parse_nonzero_microwatts("12500000\n"), Some(12_500_000));
        assert!(!is_battery_discharging("Charging\n"));
        assert!(!is_battery_discharging("Full\n"));
        assert!(!is_battery_discharging("Not charging\n"));
        assert!(is_battery_discharging("Discharging\n"));

        // A2-MINOR: share_target_from_difficulty(INFINITY) -> [0u8; 32]
        assert_eq!(share_target_from_difficulty(f64::INFINITY), [0u8; 32]);
        assert_eq!(share_target_from_difficulty(f64::NEG_INFINITY), [0xffu8; 32]);

        // A2-MINOR: OpenSSL strict header-to-rate column alignment
        let misaligned = "\
version: 3.0.13
type             16 bytes     64 bytes    256 bytes   1024 bytes   8192 bytes  16384 bytes
sha256           98737.28k   211315.71k   282834.94k   335577.09k
";
        assert!(
            parse_openssl_speed_sha256_output(misaligned).is_none(),
            "misaligned OpenSSL column counts must return None"
        );
        let with_na_col = "\
version: 3.0.13
type             16 bytes     64 bytes    256 bytes   8192 bytes
sha256                  -    98737.28k   211315.71k   335577.09k
";
        let aligned = parse_openssl_speed_sha256_output(with_na_col)
            .expect("strictly aligned columns with non-numeric 16B column must still align 64B & 8192B");
        assert!((aligned.bytes_per_sec_64b - 98_737_280.0).abs() < 1.0);
        assert!((aligned.bytes_per_sec_8192b - 335_577_090.0).abs() < 1.0);
    }

    #[test]
    fn a2_major4_and_minor_slow_loris_handshake_deadline_and_fast_eof_drain() {
        // 1. Slow-loris server trickling 1 byte every 80ms without '\n' must hit 2s handshake deadline!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop_loris = Arc::new(AtomicBool::new(false));
        let stop_loris_srv = Arc::clone(&stop_loris);
        let loris_srv = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                while !stop_loris_srv.load(Ordering::Acquire) {
                    if sock.write_all(b"{").is_err() {
                        break;
                    }
                    let _ = sock.flush();
                    thread::sleep(Duration::from_millis(80));
                }
            }
        });

        let t0 = Instant::now();
        let cfg = LiveStratumPoolConfig {
            host_port: addr.to_string(),
            duration_secs: 1.0,
            connect_timeout_secs: 2,
            ..LiveStratumPoolConfig::default()
        };
        let res = run_live_stratum_mining_session(&cfg);
        let elapsed = t0.elapsed();
        stop_loris.store(true, Ordering::Release);
        let _ = loris_srv.join();

        assert!(res.is_err(), "slow-loris peer must fail handshake");
        assert!(
            elapsed < Duration::from_millis(3500),
            "slow-loris handshake must abort promptly at 2s deadline, took {:?}",
            elapsed
        );

        // 2. Peer EOF right after receiving a share submit must exit drain loop immediately (< 1s, not 1.5s sleep!)
        let eof_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let eof_addr = eof_listener.local_addr().unwrap();
        let mut job = StratumJob::from_template(840_040, 0x1703_4219, 8101);
        job.extra_nonce1 = vec![0xaa, 0xbb, 0xcc, 0xdd];
        let eof_srv = thread::spawn(move || {
            if let Ok((mut sock, _)) = eof_listener.accept() {
                let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
                let r_sock = sock.try_clone().unwrap();
                let mut reader = BufReader::new(r_sock);
                let mut pending = Vec::new();
                let deadline = Instant::now() + Duration::from_secs(4);
                while Instant::now() < deadline {
                    match poll_bounded_line(&mut reader, &mut pending, 65_536, None) {
                        Ok(LineReadStatus::Line(line)) => {
                            let Ok(msg) = PoolJsonCursor::parse(line.trim()) else {
                                continue;
                            };
                            let id = msg.get("id").and_then(PoolJson::as_u64).unwrap_or(0);
                            let method = msg.get("method").and_then(PoolJson::as_str).unwrap_or("");
                            match method {
                                "mining.subscribe" => {
                                    let _ = sock.write_all(
                                        format!("{{\"id\":{id},\"result\":[[],\"aabbccdd\",8],\"error\":null}}\n").as_bytes(),
                                    );
                                }
                                "mining.authorize" => {
                                    let batch = format!(
                                        "{{\"id\":{id},\"result\":true,\"error\":null}}\n\
                                         {{\"id\":null,\"method\":\"mining.set_difficulty\",\"params\":[0.0000001]}}\n{}\n",
                                        job.format_mining_notify(true)
                                    );
                                    let _ = sock.write_all(batch.as_bytes());
                                    let _ = sock.flush();
                                }
                                "mining.submit" => {
                                    // Drop connection WITHOUT replying -> pending_submits is non-empty!
                                    let _ = sock.shutdown(Shutdown::Both);
                                    break;
                                }
                                _ => {}
                            }
                        }
                        Ok(LineReadStatus::TimedOut) => {}
                        Ok(LineReadStatus::Eof) | Err(_) => break,
                    }
                }
            }
        });

        let t_eof = Instant::now();
        let eof_cfg = LiveStratumPoolConfig {
            host_port: eof_addr.to_string(),
            duration_secs: 5.0,
            num_threads: 1,
            connect_timeout_secs: 3,
            ..LiveStratumPoolConfig::default()
        };
        let eof_rep = run_live_stratum_mining_session(&eof_cfg)
            .expect("peer EOF after submit must terminate session cleanly");
        let eof_elapsed = t_eof.elapsed();
        let _ = eof_srv.join();
        assert!(eof_rep.shares_submitted >= 1);
        assert!(
            eof_elapsed < Duration::from_millis(1200),
            "reader_exited must break drain loop immediately on EOF (took {:?})",
            eof_elapsed
        );
    }
}
