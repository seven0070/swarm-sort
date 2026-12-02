//! Real Bitcoin Mainnet Protocol Compatibility & Historical Verification Suite (`v2.0.0`).
//!
//! Pure zero-dependency, 100% safe `std`-only Rust implementation providing:
//! 1. Verified canonical Bitcoin Mainnet historical block headers spanning 15 years
//!    (Block #0 Genesis, Block #170 Satoshi→Hal Finney, Block #210,000 1st Halving,
//!    and Block #840,000 4th Halving with BIP-320 version rolling) verified bit-for-bit.
//! 2. Exact BIP-34 minimally-encoded little-endian `CScriptNum` block height serialization,
//!    valid serialized coinbase transactions, Bitcoin Core pairwise double-SHA256 Merkle
//!    roots (with odd-leaf duplication), and Stratum v1 Merkle-branch folding.
//! 3. BIP-320 general-purpose `nVersion` version rolling (`0x1fff_e000` mask).
//! 4. Stratum v1 (`mining.notify` / `mining.submit`) and BIP-22 `getblocktemplate` /
//!    `submitblock` wire compatibility.
//! 5. Exact Bitcoin Core mainnet difficulty (`diff1_target / target`), expected hash count
//!    (`difficulty * 2^32`), and honest expected time-to-block calculations in years.

#![forbid(unsafe_code)]

use crate::btc_pow::{
    bytes_to_hex, decode_display_hex_to_internal, hash_internal_to_display_hex, sha256d,
    BlockHeader,
};
use crate::model::{extract_json_bracket_section, split_top_level_objects};
use crate::providers::{extract_json_number_for_key, extract_json_string_for_key, json_escape};

/// BIP-320 general-purpose version-rolling bitmask (bits 13..=28, 16-bit space = 65,536 values).
pub const BIP320_VERSION_MASK: u32 = 0x1fff_e000;

/// Canonical Bitcoin Mainnet historical block header test vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MainnetHistoricalVector {
    pub height: u32,
    pub name: &'static str,
    pub date_utc: &'static str,
    pub header_hex: &'static str,
    pub expected_hash: &'static str,
}

/// Four canonical Bitcoin Mainnet blocks spanning 15 years (2009–2024).
pub const MAINNET_HISTORICAL_BLOCKS: [MainnetHistoricalVector; 4] = [
    MainnetHistoricalVector {
        height: 0,
        name: "Genesis Block #0",
        date_utc: "2009-01-03",
        header_hex: "0100000000000000000000000000000000000000000000000000000000000000000000003ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a29ab5f49ffff001d1dac2b7c",
        expected_hash: "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f",
    },
    MainnetHistoricalVector {
        height: 170,
        name: "Block #170 (First Bitcoin Tx Satoshi->Hal Finney)",
        date_utc: "2009-01-12",
        header_hex: "0100000055bd840a78798ad0da853f68974f3d183e2bd1db6a842c1feecf222a00000000ff104ccb05421ab93e63f8c3ce5c2c2e9dbb37de2764b3a3175c8166562cac7d51b96a49ffff001d283e9e70",
        expected_hash: "00000000d1145790a8694403d4063f323d499e655c83426834d4ce2f8dd4a2ee",
    },
    MainnetHistoricalVector {
        height: 210_000,
        name: "Block #210,000 (First Halving)",
        date_utc: "2012-11-28",
        header_hex: "02000000e13d9a7a0ba7419fac0160842e7fee5d4b29605364649181f300000000000000d803e620d6bdd20ad8c239b43a5b4c7226948e0787096d35c7b12308a640dd3cb62cb650eae0041a64a694f2",
        expected_hash: "000000000000048b95347e83192f69cf0366076336c639f9b7228e9ba171342e",
    },
    MainnetHistoricalVector {
        height: 840_000,
        name: "Block #840,000 (4th Halving w/ BIP-320 Version Rolling)",
        date_utc: "2024-04-20",
        header_hex: "00e05f2aab948491071265ad552351d0ad625745668da54b0172010000000000000000004f89a5d73bd4d4887f25981fe81892ccafda10c27f52d6f3dd28183a7c411b03b7072366194203177d9863ea",
        expected_hash: "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5",
    },
];

/// Verification outcome for a single historical Bitcoin Mainnet block header.
#[derive(Clone, Debug)]
pub struct MainnetVectorVerification {
    pub height: u32,
    pub name: String,
    pub date_utc: String,
    pub version: u32,
    pub bits: u32,
    pub timestamp: u32,
    pub nonce: u32,
    pub expected_hash: String,
    pub computed_hash: String,
    pub hash_matches: bool,
    pub meets_compact_target: bool,
    pub leading_zero_bits: u32,
    pub difficulty: f64,
    pub bip320_roll_bits: u16,
    pub verified: bool,
}

/// Aggregated bit-for-bit verification report across all canonical Bitcoin Mainnet vectors.
#[derive(Clone, Debug)]
pub struct MainnetVectorReport {
    pub all_verified: bool,
    pub verified_count: usize,
    pub total_count: usize,
    pub blocks: Vec<MainnetVectorVerification>,
}

impl MainnetVectorReport {
    /// Formats the verification report as valid JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n");
        out.push_str(&format!("  \"all_verified\": {},\n", self.all_verified));
        out.push_str(&format!("  \"verified_count\": {},\n", self.verified_count));
        out.push_str(&format!("  \"total_count\": {},\n", self.total_count));
        out.push_str("  \"blocks\": [\n");
        for (idx, b) in self.blocks.iter().enumerate() {
            let comma = if idx + 1 < self.blocks.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"height\": {},\n", b.height));
            out.push_str(&format!("      \"name\": \"{}\",\n", json_escape(&b.name)));
            out.push_str(&format!(
                "      \"date_utc\": \"{}\",\n",
                json_escape(&b.date_utc)
            ));
            out.push_str(&format!("      \"version\": \"0x{:08x}\",\n", b.version));
            out.push_str(&format!("      \"bits\": \"0x{:08x}\",\n", b.bits));
            out.push_str(&format!("      \"timestamp\": {},\n", b.timestamp));
            out.push_str(&format!("      \"nonce\": {},\n", b.nonce));
            out.push_str(&format!(
                "      \"expected_hash\": \"{}\",\n",
                json_escape(&b.expected_hash)
            ));
            out.push_str(&format!(
                "      \"computed_hash\": \"{}\",\n",
                json_escape(&b.computed_hash)
            ));
            out.push_str(&format!("      \"hash_matches\": {},\n", b.hash_matches));
            out.push_str(&format!(
                "      \"meets_compact_target\": {},\n",
                b.meets_compact_target
            ));
            out.push_str(&format!(
                "      \"leading_zero_bits\": {},\n",
                b.leading_zero_bits
            ));
            out.push_str(&format!("      \"difficulty\": {:.6},\n", b.difficulty));
            out.push_str(&format!(
                "      \"bip320_roll_bits\": \"0x{:04x}\",\n",
                b.bip320_roll_bits
            ));
            out.push_str(&format!("      \"verified\": {}\n", b.verified));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }
}

#[inline]
fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("invalid hex character '{}'", c as char)),
    }
}

/// Decodes an even-length hexadecimal string into raw bytes.
pub fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let s = hex.trim();
    if s.len() % 2 != 0 {
        return Err(format!("hex string must have even length, got {}", s.len()));
    }
    let raw = s.as_bytes();
    let mut out = Vec::with_capacity(raw.len() / 2);
    for i in (0..raw.len()).step_by(2) {
        let hi = hex_nibble(raw[i])?;
        let lo = hex_nibble(raw[i + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Parses a 160-character (80-byte) Bitcoin block header hex string into a [`BlockHeader`].
pub fn parse_header_from_hex(hex: &str) -> Result<BlockHeader, String> {
    let raw = decode_hex_bytes(hex)?;
    if raw.len() != 80 {
        return Err(format!(
            "expected 80-byte (160 hex char) Bitcoin header, got {} bytes",
            raw.len()
        ));
    }
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let mut prev_block_hash = [0u8; 32];
    prev_block_hash.copy_from_slice(&raw[4..36]);
    let mut merkle_root = [0u8; 32];
    merkle_root.copy_from_slice(&raw[36..68]);
    let timestamp = u32::from_le_bytes([raw[68], raw[69], raw[70], raw[71]]);
    let bits = u32::from_le_bytes([raw[72], raw[73], raw[74], raw[75]]);
    let nonce = u32::from_le_bytes([raw[76], raw[77], raw[78], raw[79]]);

    Ok(BlockHeader {
        version,
        prev_block_hash,
        merkle_root,
        timestamp,
        bits,
        nonce,
    })
}

/// Verifies all 4 canonical historical Bitcoin Mainnet block headers (`#0`, `#170`, `#210,000`,
/// `#840,000`) bit-for-bit (`pow_hash`, expected display hash, `meets_compact_target`,
/// leading zero bits, and exact mainnet difficulty).
pub fn verify_mainnet_historical_blocks() -> MainnetVectorReport {
    let mut blocks = Vec::with_capacity(MAINNET_HISTORICAL_BLOCKS.len());
    let mut verified_count = 0usize;

    for vec in MAINNET_HISTORICAL_BLOCKS {
        match parse_header_from_hex(vec.header_hex) {
            Ok(hdr) => {
                let hash_internal = hdr.pow_hash();
                let computed_hash = hash_internal_to_display_hex(&hash_internal);
                let hash_matches = computed_hash == vec.expected_hash;
                let meets_target = hdr.meets_compact_target();
                let leading_zero_bits = BlockHeader::leading_zero_bits_display(&hash_internal);
                let difficulty = compact_bits_to_difficulty(hdr.bits);
                let bip320_roll_bits = extract_bip320_roll_bits(hdr.version, BIP320_VERSION_MASK);
                let verified = hash_matches
                    && meets_target
                    && hdr.serialize_80_hex() == vec.header_hex
                    && difficulty >= 1.0;
                if verified {
                    verified_count += 1;
                }
                blocks.push(MainnetVectorVerification {
                    height: vec.height,
                    name: vec.name.to_string(),
                    date_utc: vec.date_utc.to_string(),
                    version: hdr.version,
                    bits: hdr.bits,
                    timestamp: hdr.timestamp,
                    nonce: hdr.nonce,
                    expected_hash: vec.expected_hash.to_string(),
                    computed_hash,
                    hash_matches,
                    meets_compact_target: meets_target,
                    leading_zero_bits,
                    difficulty,
                    bip320_roll_bits,
                    verified,
                });
            }
            Err(_) => {
                blocks.push(MainnetVectorVerification {
                    height: vec.height,
                    name: vec.name.to_string(),
                    date_utc: vec.date_utc.to_string(),
                    version: 0,
                    bits: 0,
                    timestamp: 0,
                    nonce: 0,
                    expected_hash: vec.expected_hash.to_string(),
                    computed_hash: String::new(),
                    hash_matches: false,
                    meets_compact_target: false,
                    leading_zero_bits: 0,
                    difficulty: 0.0,
                    bip320_roll_bits: 0,
                    verified: false,
                });
            }
        }
    }

    let total_count = MAINNET_HISTORICAL_BLOCKS.len();
    MainnetVectorReport {
        all_verified: verified_count == total_count,
        verified_count,
        total_count,
        blocks,
    }
}

/// Encodes an unsigned integer using Bitcoin's CompactSize variable-length integer format.
pub fn encode_compact_size(n: u64) -> Vec<u8> {
    if n < 0xfd {
        vec![n as u8]
    } else if n <= 0xffff {
        let mut out = Vec::with_capacity(3);
        out.push(0xfd);
        out.extend_from_slice(&(n as u16).to_le_bytes());
        out
    } else if n <= 0xffff_ffff {
        let mut out = Vec::with_capacity(5);
        out.push(0xfe);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out
    } else {
        let mut out = Vec::with_capacity(9);
        out.push(0xff);
        out.extend_from_slice(&n.to_le_bytes());
        out
    }
}

/// Encodes a block height as a minimally-encoded little-endian signed `CScriptNum` push per BIP-34
/// (matching Bitcoin Core's `CScript() << nHeight`).
///
/// Examples:
/// - `0` -> `[0x00]` (`OP_0` / empty byte push)
/// - `1..=16` -> `[0x51..=0x60]` (`OP_1`..`OP_16` minimal single-opcode push)
/// - `17` -> `[0x01, 0x11]`
/// - `127` -> `[0x01, 0x7f]`
/// - `128` -> `[0x02, 0x80, 0x00]` (sign byte `0x00` keeps value positive)
/// - `227_836` -> `[0x03, 0xfc, 0x79, 0x03]`
/// - `840_000` -> `[0x03, 0x40, 0xd1, 0x0c]`
pub fn encode_bip34_height_script(height: u32) -> Vec<u8> {
    if height == 0 {
        return vec![0x00];
    }
    if height <= 16 {
        return vec![0x50 + (height as u8)];
    }
    let mut num_bytes = Vec::with_capacity(5);
    let mut v = height;
    while v > 0 {
        num_bytes.push((v & 0xff) as u8);
        v >>= 8;
    }
    // Minimally-encoded positive CScriptNum: if MSB has sign bit (0x80) set, append 0x00.
    if (*num_bytes.last().unwrap_or(&0) & 0x80) != 0 {
        num_bytes.push(0x00);
    }
    let mut script = Vec::with_capacity(1 + num_bytes.len());
    script.push(num_bytes.len() as u8);
    script.extend_from_slice(&num_bytes);
    script
}

/// Builds a consensus-valid serialized Bitcoin coinbase transaction containing the BIP-34
/// height push, `extra_nonce1`, 8-byte little-endian `extra_nonce2`, miner `tag`, block
/// `reward_sats`, and `payout_script_pubkey`.
///
/// Enforces Bitcoin's consensus coinbase `scriptSig` size bounds (`2..=100` bytes).
pub fn build_coinbase_tx(
    height: u32,
    extra_nonce1: &[u8],
    extra_nonce2: u64,
    reward_sats: u64,
    payout_script_pubkey: &[u8],
    tag: &[u8],
) -> Vec<u8> {
    build_coinbase_tx_with_witness_commitment(
        height,
        extra_nonce1,
        extra_nonce2,
        reward_sats,
        payout_script_pubkey,
        tag,
        None,
    )
}

/// Builds a consensus-valid serialized Bitcoin coinbase transaction with an optional BIP-141
/// `OP_RETURN` 0-satoshi SegWit witness commitment output appended as `vout[1]`.
pub fn build_coinbase_tx_with_witness_commitment(
    height: u32,
    extra_nonce1: &[u8],
    extra_nonce2: u64,
    reward_sats: u64,
    payout_script_pubkey: &[u8],
    tag: &[u8],
    witness_commitment_script: Option<&[u8]>,
) -> Vec<u8> {
    let mut script_sig = encode_bip34_height_script(height);
    script_sig.extend_from_slice(extra_nonce1);
    script_sig.extend_from_slice(&extra_nonce2.to_le_bytes());

    let remaining = 100usize.saturating_sub(script_sig.len());
    let tag_take = tag.len().min(remaining);
    script_sig.extend_from_slice(&tag[..tag_take]);

    if script_sig.len() > 100 {
        script_sig.truncate(100);
    }
    while script_sig.len() < 2 {
        script_sig.push(0x00);
    }

    let wc = witness_commitment_script.filter(|s| !s.is_empty());
    let vout_count: u8 = if wc.is_some() { 0x02 } else { 0x01 };
    let extra_cap = wc.map_or(0, |s| 10 + s.len());

    let mut tx = Vec::with_capacity(64 + script_sig.len() + payout_script_pubkey.len() + extra_cap);
    // nVersion = 2 (LE)
    tx.extend_from_slice(&2u32.to_le_bytes());
    // vin count = 1
    tx.push(0x01);
    // Coinbase null prevout: 32 zero bytes + index 0xffff_ffff
    tx.extend_from_slice(&[0u8; 32]);
    tx.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
    // scriptSig
    tx.extend_from_slice(&encode_compact_size(script_sig.len() as u64));
    tx.extend_from_slice(&script_sig);
    // nSequence
    tx.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
    // vout count (1, or 2 when BIP-141 witness commitment output is present)
    tx.push(vout_count);
    // vout[0]: reward payout (satoshis, LE) + scriptPubKey
    tx.extend_from_slice(&reward_sats.to_le_bytes());
    tx.extend_from_slice(&encode_compact_size(payout_script_pubkey.len() as u64));
    tx.extend_from_slice(payout_script_pubkey);
    // vout[1]: optional BIP-141 OP_RETURN 0-sat witness commitment output
    if let Some(wc_script) = wc {
        tx.extend_from_slice(&0u64.to_le_bytes());
        tx.extend_from_slice(&encode_compact_size(wc_script.len() as u64));
        tx.extend_from_slice(wc_script);
    }
    // nLockTime = 0
    tx.extend_from_slice(&0u32.to_le_bytes());
    tx
}

/// Computes the exact Bitcoin Core pairwise double-SHA256 Merkle root over internal-order
/// 32-byte transaction hashes, duplicating the trailing leaf on odd-length levels.
pub fn compute_merkle_root(tx_hashes_internal: &[[u8; 32]]) -> [u8; 32] {
    if tx_hashes_internal.is_empty() {
        return [0u8; 32];
    }
    let mut level: Vec<[u8; 32]> = tx_hashes_internal.to_vec();
    let mut pair = [0u8; 64];
    while level.len() > 1 {
        if level.len() % 2 == 1 {
            if let Some(&last) = level.last() {
                level.push(last);
            }
        }
        let mut next = Vec::with_capacity(level.len() / 2);
        for chunk in level.chunks_exact(2) {
            pair[0..32].copy_from_slice(&chunk[0]);
            pair[32..64].copy_from_slice(&chunk[1]);
            next.push(sha256d(&pair));
        }
        level = next;
    }
    level[0]
}

/// Folds Stratum v1 `mining.notify` right-sibling Merkle branches starting from the
/// coinbase transaction hash (internal byte order).
pub fn compute_merkle_root_from_branches(
    coinbase_hash: [u8; 32],
    merkle_branches: &[[u8; 32]],
) -> [u8; 32] {
    let mut acc = coinbase_hash;
    let mut pair = [0u8; 64];
    for branch in merkle_branches {
        pair[0..32].copy_from_slice(&acc);
        pair[32..64].copy_from_slice(branch);
        acc = sha256d(&pair);
    }
    acc
}

/// Applies BIP-320 general-purpose version-rolling bits into `base_version` strictly within `mask`.
#[inline]
pub fn apply_bip320_version_roll(base_version: u32, mask: u32, roll_bits: u16) -> u32 {
    if mask == 0 {
        return base_version;
    }
    let shift = mask.trailing_zeros();
    let rolled = ((roll_bits as u32).wrapping_shl(shift)) & mask;
    (base_version & !mask) | rolled
}

/// Extracts the rolled 16-bit BIP-320 version field from `version` under `mask`.
#[inline]
pub fn extract_bip320_roll_bits(version: u32, mask: u32) -> u16 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    (((version & mask) >> shift) & 0xffff) as u16
}

/// Formats a 32-byte internal little-endian previous block hash into Stratum v1's wire format:
/// each 4-byte chunk of `prev_hash_le` is byte-swapped in place (equivalently: the eight
/// big-endian 32-bit words of the display hash in reverse word order).
pub fn prev_hash_to_stratum_hex(prev_hash_le: &[u8; 32]) -> String {
    let mut out = [0u8; 32];
    for w in 0..8 {
        let b = w * 4;
        out[b] = prev_hash_le[b + 3];
        out[b + 1] = prev_hash_le[b + 2];
        out[b + 2] = prev_hash_le[b + 1];
        out[b + 3] = prev_hash_le[b];
    }
    bytes_to_hex(&out)
}

/// Decodes a 64-character Stratum v1 `prevhash` hex string back into internal little-endian
/// 32-byte order by swapping bytes within each 4-byte word.
pub fn stratum_hex_to_prev_hash_le(stratum_hex: &str) -> Result<[u8; 32], String> {
    let raw = decode_hex_bytes(stratum_hex)?;
    if raw.len() != 32 {
        return Err(format!(
            "expected 32-byte (64 hex char) Stratum prevhash, got {} bytes",
            raw.len()
        ));
    }
    let mut out = [0u8; 32];
    for w in 0..8 {
        let b = w * 4;
        out[b] = raw[b + 3];
        out[b + 1] = raw[b + 2];
        out[b + 2] = raw[b + 1];
        out[b + 3] = raw[b];
    }
    Ok(out)
}

/// Default valid P2WPKH (`OP_0 <20-byte witness program>`) scriptPubKey for template construction.
fn default_p2wpkh_script(seed: u64) -> Vec<u8> {
    let h = sha256d(format!("swarm-sort-v2:payout-pubkey:{seed}").as_bytes());
    let mut script = Vec::with_capacity(22);
    script.push(0x00); // OP_0
    script.push(0x14); // Push 20 bytes
    script.extend_from_slice(&h[..20]);
    script
}

/// Stratum v1 mining job representation (`mining.notify` / `mining.submit` + BIP-320 support).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StratumJob {
    pub job_id: String,
    pub prev_hash_le: [u8; 32],
    pub coinb1: Vec<u8>,
    pub coinb2: Vec<u8>,
    pub merkle_branches: Vec<[u8; 32]>,
    pub version: u32,
    pub bits: u32,
    pub ntime: u32,
    pub extra_nonce1: Vec<u8>,
    pub extranonce2_size: usize,
    pub version_mask: u32,
}

impl StratumJob {
    /// Deterministically constructs a realistic Stratum v1 mining job at `height` with compact
    /// `bits`, properly splitting a valid BIP-34 coinbase transaction into `coinb1` and `coinb2`
    /// around `extra_nonce1` (4 bytes) and `extra_nonce2` (8 bytes).
    pub fn from_template(height: u32, bits: u32, seed: u64) -> Self {
        Self::from_template_with_en2_size(height, bits, 8, seed)
    }

    /// Deterministically constructs a realistic Stratum v1 mining job honoring an explicit
    /// negotiated `extranonce2_size` in `1..=32` bytes.
    pub fn from_template_with_en2_size(
        height: u32,
        bits: u32,
        extranonce2_size: usize,
        seed: u64,
    ) -> Self {
        let en2_sz = extranonce2_size.clamp(1, 32);
        let prev_hash_le = sha256d(
            format!("swarm-sort-v2:stratum:prev:height={height}:seed={seed}").as_bytes(),
        );
        let extra_nonce1 = (seed as u32 ^ height.wrapping_mul(0x9E37_79B9))
            .to_le_bytes()
            .to_vec();
        let bip34 = encode_bip34_height_script(height);
        let tag = b"/swarm-sort-v2/";
        let script_sig_len = bip34.len() + extra_nonce1.len() + en2_sz + tag.len();

        // coinb1: version || vin_count || null prevout || scriptSig_len || bip34_height
        let mut coinb1 = Vec::with_capacity(42 + bip34.len());
        coinb1.extend_from_slice(&2u32.to_le_bytes());
        coinb1.push(0x01);
        coinb1.extend_from_slice(&[0u8; 32]);
        coinb1.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        coinb1.extend_from_slice(&encode_compact_size(script_sig_len as u64));
        coinb1.extend_from_slice(&bip34);

        // coinb2: tag || sequence || vout_count || reward_sats || scriptPubKey || locktime
        let reward_sats: u64 = 312_500_000; // 3.125 BTC post-4th-halving subsidy
        let payout_script = default_p2wpkh_script(seed);
        let mut coinb2 = Vec::with_capacity(tag.len() + 20 + payout_script.len());
        coinb2.extend_from_slice(tag);
        coinb2.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        coinb2.push(0x01);
        coinb2.extend_from_slice(&reward_sats.to_le_bytes());
        coinb2.extend_from_slice(&encode_compact_size(payout_script.len() as u64));
        coinb2.extend_from_slice(&payout_script);
        coinb2.extend_from_slice(&0u32.to_le_bytes());

        // Synthetic sibling Merkle branches representing additional mempool transactions.
        let branch0 = sha256d(
            format!("swarm-sort-v2:stratum:branch0:height={height}:seed={seed}").as_bytes(),
        );
        let branch1 = sha256d(
            format!("swarm-sort-v2:stratum:branch1:height={height}:seed={seed}").as_bytes(),
        );

        let ntime = 1_735_689_600u32.wrapping_add(height.wrapping_mul(600));
        let job_id = format!("{:08x}", (height as u64 ^ seed) as u32);

        Self {
            job_id,
            prev_hash_le,
            coinb1,
            coinb2,
            merkle_branches: vec![branch0, branch1],
            version: 0x2000_0000,
            bits,
            ntime,
            extra_nonce1,
            extranonce2_size: en2_sz,
            version_mask: BIP320_VERSION_MASK,
        }
    }

    /// Assembles the full serialized coinbase transaction using exact `extra_nonce2` bytes
    /// (`coinb1 || extra_nonce1 || extra_nonce2 || coinb2`) without clamping or truncation.
    pub fn build_coinbase_tx_bytes(&self, extra_nonce2: &[u8]) -> Vec<u8> {
        let mut tx = Vec::with_capacity(
            self.coinb1.len() + self.extra_nonce1.len() + extra_nonce2.len() + self.coinb2.len(),
        );
        tx.extend_from_slice(&self.coinb1);
        tx.extend_from_slice(&self.extra_nonce1);
        tx.extend_from_slice(extra_nonce2);
        tx.extend_from_slice(&self.coinb2);
        tx
    }

    /// Assembles the full serialized coinbase transaction for `extra_nonce2`, emitting exact
    /// `self.extranonce2_size.clamp(1, 32)` bytes (zero-extending when `extranonce2_size > 8`).
    pub fn build_coinbase_tx(&self, extra_nonce2: u64) -> Vec<u8> {
        let en2_sz = self.extranonce2_size.clamp(1, 32);
        let en2_le = extra_nonce2.to_le_bytes();
        let mut en2_buf = vec![0u8; en2_sz];
        let copy_len = en2_sz.min(8);
        en2_buf[..copy_len].copy_from_slice(&en2_le[..copy_len]);
        self.build_coinbase_tx_bytes(&en2_buf)
    }

    /// Builds an exact 80-byte [`BlockHeader`] for arbitrary-length `extra_nonce2` bytes,
    /// `ntime_offset`, BIP-320 `version_roll`, and `nonce`.
    pub fn build_header_with_en2_bytes(
        &self,
        extra_nonce2: &[u8],
        ntime_offset: u32,
        version_roll: u16,
        nonce: u32,
    ) -> BlockHeader {
        let coinbase_tx = self.build_coinbase_tx_bytes(extra_nonce2);
        let coinbase_hash = sha256d(&coinbase_tx);
        let merkle_root = compute_merkle_root_from_branches(coinbase_hash, &self.merkle_branches);
        let version = apply_bip320_version_roll(self.version, self.version_mask, version_roll);
        let timestamp = self.ntime.wrapping_add(ntime_offset);

        BlockHeader {
            version,
            prev_block_hash: self.prev_hash_le,
            merkle_root,
            timestamp,
            bits: self.bits,
            nonce,
        }
    }

    /// Builds an exact 80-byte [`BlockHeader`] for the specified `extra_nonce2`, `ntime_offset`,
    /// BIP-320 `version_roll`, and `nonce`.
    pub fn build_header(
        &self,
        extra_nonce2: u64,
        ntime_offset: u32,
        version_roll: u16,
        nonce: u32,
    ) -> BlockHeader {
        let coinbase_tx = self.build_coinbase_tx(extra_nonce2);
        let coinbase_hash = sha256d(&coinbase_tx);
        let merkle_root = compute_merkle_root_from_branches(coinbase_hash, &self.merkle_branches);
        let version = apply_bip320_version_roll(self.version, self.version_mask, version_roll);
        let timestamp = self.ntime.wrapping_add(ntime_offset);

        BlockHeader {
            version,
            prev_block_hash: self.prev_hash_le,
            merkle_root,
            timestamp,
            bits: self.bits,
            nonce,
        }
    }

    /// Formats a standard Stratum v1 `mining.notify` JSON-RPC message for this job.
    pub fn format_mining_notify(&self, clean_jobs: bool) -> String {
        let branches_json: Vec<String> = self
            .merkle_branches
            .iter()
            .map(|b| format!("\"{}\"", bytes_to_hex(b)))
            .collect();
        format!(
            "{{\"id\":null,\"method\":\"mining.notify\",\"params\":[\"{}\",\"{}\",\"{}\",\"{}\",[{}],\"{:08x}\",\"{:08x}\",\"{:08x}\",{}]}}",
            json_escape(&self.job_id),
            prev_hash_to_stratum_hex(&self.prev_hash_le),
            bytes_to_hex(&self.coinb1),
            bytes_to_hex(&self.coinb2),
            branches_json.join(","),
            self.version,
            self.bits,
            self.ntime,
            clean_jobs
        )
    }

    /// Formats an exact Stratum v1 `mining.submit` JSON-RPC wire payload (including optional
    /// 6th parameter `version_bits` when BIP-320 version rolling is enabled).
    pub fn format_mining_submit(
        &self,
        worker: &str,
        extra_nonce2: u64,
        ntime: u32,
        nonce: u32,
        version_bits: Option<u32>,
    ) -> String {
        let en2_sz = self.extranonce2_size.clamp(1, 32);
        let en2_le = extra_nonce2.to_le_bytes();
        let mut en2_buf = vec![0u8; en2_sz];
        let copy_len = en2_sz.min(8);
        en2_buf[..copy_len].copy_from_slice(&en2_le[..copy_len]);
        let en2_hex = bytes_to_hex(&en2_buf);
        match version_bits {
            Some(vbits) => format!(
                "{{\"id\":4,\"method\":\"mining.submit\",\"params\":[\"{}\",\"{}\",\"{}\",\"{:08x}\",\"{:08x}\",\"{:08x}\"]}}",
                json_escape(worker),
                json_escape(&self.job_id),
                en2_hex,
                ntime,
                nonce,
                vbits
            ),
            None => format!(
                "{{\"id\":4,\"method\":\"mining.submit\",\"params\":[\"{}\",\"{}\",\"{}\",\"{:08x}\",\"{:08x}\"]}}",
                json_escape(worker),
                json_escape(&self.job_id),
                en2_hex,
                ntime,
                nonce
            ),
        }
    }
}

/// Parsed BIP-22 Bitcoin Core `getblocktemplate` payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockTemplateBip22 {
    pub version: u32,
    pub previous_block_hash_display: String,
    pub previous_block_hash_le: [u8; 32],
    pub height: u32,
    pub curtime: u32,
    pub bits: u32,
    pub coinbase_value: u64,
    pub tx_hashes_internal: Vec<[u8; 32]>,
    pub payout_script_pubkey: Vec<u8>,
}

impl BlockTemplateBip22 {
    /// Parses a Bitcoin Core BIP-22 `getblocktemplate` JSON response.
    pub fn parse_getblocktemplate_json(json: &str) -> Result<Self, String> {
        let version_f = extract_json_number_for_key(json, "version")
            .ok_or_else(|| "missing numeric 'version' in getblocktemplate JSON".to_string())?;
        if version_f < 0.0 || version_f > u32::MAX as f64 {
            return Err(format!("invalid block version {version_f}"));
        }
        let version = version_f.round() as u32;

        let prev_display = extract_json_string_for_key(json, "previousblockhash")
            .ok_or_else(|| "missing 'previousblockhash' in getblocktemplate JSON".to_string())?;
        let previous_block_hash_le = decode_display_hex_to_internal(&prev_display)?;

        let height_f = extract_json_number_for_key(json, "height")
            .ok_or_else(|| "missing numeric 'height' in getblocktemplate JSON".to_string())?;
        if height_f < 0.0 || height_f > u32::MAX as f64 {
            return Err(format!("invalid block height {height_f}"));
        }
        let height = height_f.round() as u32;

        let curtime_f = extract_json_number_for_key(json, "curtime")
            .ok_or_else(|| "missing numeric 'curtime' in getblocktemplate JSON".to_string())?;
        if curtime_f < 0.0 || curtime_f > u32::MAX as f64 {
            return Err(format!("invalid curtime {curtime_f}"));
        }
        let curtime = curtime_f.round() as u32;

        let bits_hex = extract_json_string_for_key(json, "bits")
            .ok_or_else(|| "missing hex string 'bits' in getblocktemplate JSON".to_string())?;
        let bits = u32::from_str_radix(bits_hex.trim(), 16)
            .map_err(|e| format!("invalid hex 'bits' '{bits_hex}': {e}"))?;

        let coinbase_value = match extract_optional_json_u64_exact(json, "coinbasevalue")? {
            Some(v) => v,
            None => 312_500_000,
        };

        let mut tx_hashes_internal = Vec::new();
        if let Some(txs_section) = extract_json_bracket_section(json, "\"transactions\"", '[', ']') {
            let tx_objs = split_top_level_objects(&txs_section);
            if tx_objs.len() > 10_000 {
                return Err(format!(
                    "getblocktemplate 'transactions' count {} exceeds safety cap 10000",
                    tx_objs.len()
                ));
            }
            tx_hashes_internal.reserve(tx_objs.len());
            for obj in tx_objs {
                let tx_hex = extract_json_string_for_key(&obj, "txid")
                    .or_else(|| extract_json_string_for_key(&obj, "hash"));
                if let Some(hex) = tx_hex {
                    tx_hashes_internal.push(decode_display_hex_to_internal(&hex)?);
                }
            }
        }

        Ok(Self {
            version,
            previous_block_hash_display: prev_display,
            previous_block_hash_le,
            height,
            curtime,
            bits,
            coinbase_value,
            tx_hashes_internal,
            payout_script_pubkey: default_p2wpkh_script(height as u64),
        })
    }

    /// Constructs the template's BIP-34 coinbase transaction for `extra_nonce2`.
    pub fn build_coinbase_tx(&self, extra_nonce2: u64) -> Vec<u8> {
        build_coinbase_tx(
            self.height,
            b"SWM2",
            extra_nonce2,
            self.coinbase_value,
            &self.payout_script_pubkey,
            b"/swarm-sort-v2/",
        )
    }

    /// Builds the 80-byte [`BlockHeader`] from this BIP-22 template for `(extra_nonce2, nonce)`.
    pub fn to_block_header(&self, extra_nonce2: u64, nonce: u32) -> BlockHeader {
        let coinbase_tx = self.build_coinbase_tx(extra_nonce2);
        let coinbase_hash = sha256d(&coinbase_tx);
        let mut all_hashes = Vec::with_capacity(1 + self.tx_hashes_internal.len());
        all_hashes.push(coinbase_hash);
        all_hashes.extend_from_slice(&self.tx_hashes_internal);
        let merkle_root = compute_merkle_root(&all_hashes);

        BlockHeader {
            version: self.version,
            prev_block_hash: self.previous_block_hash_le,
            merkle_root,
            timestamp: self.curtime,
            bits: self.bits,
            nonce,
        }
    }

    /// Formats a serialized 1-transaction Bitcoin block (`header || varint(1) || coinbase_tx`)
    /// as lowercase hex ready for Bitcoin Core's `submitblock` RPC.
    pub fn format_submitblock_hex(header: &BlockHeader, coinbase_tx: &[u8]) -> String {
        format_submitblock_hex(header, coinbase_tx)
    }
}

/// Formats a serialized 1-transaction Bitcoin block (`80B header || varint(1) || coinbase_tx`)
/// as lowercase hex ready for Bitcoin Core's `submitblock` RPC.
pub fn format_submitblock_hex(header: &BlockHeader, coinbase_tx: &[u8]) -> String {
    let mut raw = Vec::with_capacity(81 + coinbase_tx.len());
    raw.extend_from_slice(&header.serialize_80());
    raw.extend_from_slice(&encode_compact_size(1));
    raw.extend_from_slice(coinbase_tx);
    bytes_to_hex(&raw)
}

/// Computes exact Bitcoin Core mainnet difficulty (`diff1_target / target`) from compact `nBits`.
///
/// Reference values:
/// - Genesis Block #0 (`0x1d00ffff`) -> `1.0`
/// - Block #210,000 (`0x1a04e0ea`) -> `~3,438,908.96`
/// - Block #840,000 (`0x17034219`) -> `~86,388,558,925,171.02`
pub fn compact_bits_to_difficulty(bits: u32) -> f64 {
    let mantissa = bits & 0x007f_ffff;
    let is_negative = (bits & 0x0080_0000) != 0;
    if mantissa == 0 || is_negative {
        return 0.0;
    }
    let mut shift = ((bits >> 24) & 0xff) as i32;
    let mut diff = (0x0000_ffffu32 as f64) / (mantissa as f64);
    while shift < 29 {
        diff *= 256.0;
        shift += 1;
    }
    while shift > 29 {
        diff /= 256.0;
        shift -= 1;
    }
    diff
}

/// Computes the exact expected number of SHA-256d hashes required to find a block at compact
/// `bits`: `difficulty * 2^32`.
pub fn expected_hashes_for_bits(bits: u32) -> f64 {
    compact_bits_to_difficulty(bits) * 4_294_967_296.0
}

/// Transparently computes the honest expected time (in Gregorian years) to solo-mine one block
/// at compact target `bits` given sustained `hashrate_hps` (hashes/second).
pub fn estimate_mainnet_block_eta_years(bits: u32, hashrate_hps: f64) -> f64 {
    if !hashrate_hps.is_finite() || hashrate_hps <= 0.0 {
        return f64::INFINITY;
    }
    const SECS_PER_YEAR: f64 = 365.2425 * 86_400.0;
    expected_hashes_for_bits(bits) / (hashrate_hps * SECS_PER_YEAR)
}

fn extract_optional_json_u64_exact(json: &str, key: &str) -> Result<Option<u64>, String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(pos) = json[search_from..].find(&pattern) {
        let abs = search_from + pos + pattern.len();
        let rest = json[abs..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(after_null) = val.strip_prefix("null") {
                if let Some(next_ch) = after_null.chars().next() {
                    if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                        return Err(format!("invalid null token for '{key}'"));
                    }
                }
                return Ok(None);
            }
            if val.starts_with('-') {
                return Err(format!("negative value not permitted for '{key}'"));
            }
            let end = val
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(val.len());
            if end == 0 {
                return Err(format!("invalid unsigned integer for '{key}'"));
            }
            if let Some(next_ch) = val[end..].chars().next() {
                if !matches!(next_ch, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r') {
                    return Err(format!("non-integer token for '{key}'"));
                }
            }
            let parsed = val[..end]
                .parse::<u64>()
                .map_err(|_| format!("u64 overflow for '{key}'"))?;
            return Ok(Some(parsed));
        }
        search_from = abs;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::compact_bits_for_leading_zeros;

    #[test]
    fn all_four_historical_bitcoin_mainnet_blocks_verify_bit_for_bit() {
        let report = verify_mainnet_historical_blocks();
        assert!(
            report.all_verified,
            "all 4 canonical Bitcoin Mainnet blocks must verify bit-for-bit: {:?}",
            report.blocks
        );
        assert_eq!(report.verified_count, 4);
        assert_eq!(report.total_count, 4);

        // Block #0 (Genesis)
        let b0 = &report.blocks[0];
        assert_eq!(b0.height, 0);
        assert_eq!(b0.version, 1);
        assert_eq!(b0.bits, 0x1d00_ffff);
        assert_eq!(b0.nonce, 2_083_236_893);
        assert_eq!(b0.leading_zero_bits, 43);
        assert!((b0.difficulty - 1.0).abs() < 1e-12);

        // Block #170 (Satoshi -> Hal Finney)
        let b170 = &report.blocks[1];
        assert_eq!(b170.height, 170);
        assert_eq!(b170.bits, 0x1d00_ffff);
        assert!(b170.leading_zero_bits >= 32);
        assert!((b170.difficulty - 1.0).abs() < 1e-12);

        // Block #210,000 (First Halving, 2012-11-28)
        let b210k = &report.blocks[2];
        assert_eq!(b210k.height, 210_000);
        assert_eq!(b210k.bits, 0x1a04_e0ea);
        assert!(
            (b210k.difficulty - 3_438_908.96).abs() < 1.0,
            "Block #210,000 difficulty mismatch: {}",
            b210k.difficulty
        );

        // Block #840,000 (4th Halving w/ BIP-320 Version Rolling nVersion=0x2a5fe000, 2024-04-20)
        let b840k = &report.blocks[3];
        assert_eq!(b840k.height, 840_000);
        assert_eq!(b840k.version, 0x2a5f_e000);
        assert_eq!(b840k.bits, 0x1703_4219);
        assert_eq!(b840k.bip320_roll_bits, 0x52ff);
        assert!(
            (b840k.difficulty - 86_388_558_925_171.0).abs() < 100.0,
            "Block #840,000 difficulty mismatch: {}",
            b840k.difficulty
        );
        assert_eq!(
            apply_bip320_version_roll(0x2000_0000, BIP320_VERSION_MASK, b840k.bip320_roll_bits),
            0x2a5f_e000
        );

        // Ensure JSON export is well-formed and contains all 4 hashes.
        let json = report.to_json();
        assert!(json.contains("\"all_verified\": true"));
        for vec in MAINNET_HISTORICAL_BLOCKS {
            assert!(json.contains(vec.expected_hash));
        }
    }

    #[test]
    fn bip34_height_coinbase_and_merkle_root_odd_even_and_branches() {
        // Exact BIP-34 minimal CScriptNum height encodings (OP_0, OP_1..OP_16, and byte pushes)
        assert_eq!(encode_bip34_height_script(0), vec![0x00]);
        for h in 1u32..=16 {
            assert_eq!(
                encode_bip34_height_script(h),
                vec![0x50 + (h as u8)],
                "BIP-34 height {h} must encode as minimal opcode OP_{h} (0x{:02x})",
                0x50 + (h as u8)
            );
        }
        assert_eq!(encode_bip34_height_script(17), vec![0x01, 0x11]);
        assert_eq!(encode_bip34_height_script(127), vec![0x01, 0x7f]);
        assert_eq!(encode_bip34_height_script(128), vec![0x02, 0x80, 0x00]);
        assert_eq!(encode_bip34_height_script(256), vec![0x02, 0x00, 0x01]);
        assert_eq!(encode_bip34_height_script(32_767), vec![0x02, 0xff, 0x7f]);
        assert_eq!(
            encode_bip34_height_script(32_768),
            vec![0x03, 0x00, 0x80, 0x00]
        );
        assert_eq!(
            encode_bip34_height_script(227_836),
            vec![0x03, 0xfc, 0x79, 0x03]
        );
        assert_eq!(
            encode_bip34_height_script(840_000),
            vec![0x03, 0x40, 0xd1, 0x0c]
        );

        // Coinbase tx construction
        let payout = default_p2wpkh_script(99);
        let cb1 = build_coinbase_tx(840_000, b"EN01", 1, 312_500_000, &payout, b"/swarm-sort/");
        let cb2 = build_coinbase_tx(840_000, b"EN01", 2, 312_500_000, &payout, b"/swarm-sort/");
        assert_ne!(sha256d(&cb1), sha256d(&cb2));
        // Version = 2 LE, vin count = 1, null prevout 32 zero bytes + 0xffffffff
        assert_eq!(&cb1[0..4], &2u32.to_le_bytes());
        assert_eq!(cb1[4], 0x01);
        assert_eq!(&cb1[5..37], &[0u8; 32]);
        assert_eq!(&cb1[37..41], &0xffff_ffffu32.to_le_bytes());
        let script_len = cb1[41] as usize;
        assert!((2..=100).contains(&script_len));
        assert_eq!(&cb1[42..46], &[0x03, 0x40, 0xd1, 0x0c]);

        // Merkle root: empty, single, even (2, 4), odd (3, 5), and branch folding equivalence
        assert_eq!(compute_merkle_root(&[]), [0u8; 32]);

        let h0 = sha256d(&cb1);
        let h1 = sha256d(b"tx1");
        let h2 = sha256d(b"tx2");
        let h3 = sha256d(b"tx3");
        let h4 = sha256d(b"tx4");

        assert_eq!(compute_merkle_root(&[h0]), h0);

        let mut pair01 = [0u8; 64];
        pair01[0..32].copy_from_slice(&h0);
        pair01[32..64].copy_from_slice(&h1);
        let expected_2 = sha256d(&pair01);
        assert_eq!(compute_merkle_root(&[h0, h1]), expected_2);
        assert_eq!(compute_merkle_root_from_branches(h0, &[h1]), expected_2);

        // Odd 3 leaves: [h0, h1, h2] -> level1 = [H(h0||h1), H(h2||h2)]
        let mut pair22 = [0u8; 64];
        pair22[0..32].copy_from_slice(&h2);
        pair22[32..64].copy_from_slice(&h2);
        let branch_right = sha256d(&pair22);
        let root_3 = compute_merkle_root(&[h0, h1, h2]);
        assert_eq!(
            compute_merkle_root_from_branches(h0, &[h1, branch_right]),
            root_3
        );

        // 4 leaves vs 5 leaves distinctness & branch equivalence
        let root_4 = compute_merkle_root(&[h0, h1, h2, h3]);
        let root_5 = compute_merkle_root(&[h0, h1, h2, h3, h4]);
        assert_ne!(root_4, root_5);
        let branch_23 = compute_merkle_root(&[h2, h3]);
        assert_eq!(
            compute_merkle_root_from_branches(h0, &[h1, branch_23]),
            root_4
        );
    }

    #[test]
    fn bip320_stratum_v1_and_bip22_getblocktemplate_roundtrip() {
        // BIP-320 version rolling mask invariance
        let base_ver = 0x2000_0004u32;
        for &roll in &[0x0000u16, 0x0001, 0x52ff, 0xabcd, 0xffff] {
            let rolled = apply_bip320_version_roll(base_ver, BIP320_VERSION_MASK, roll);
            assert_eq!(rolled & !BIP320_VERSION_MASK, base_ver & !BIP320_VERSION_MASK);
            assert_eq!(extract_bip320_roll_bits(rolled, BIP320_VERSION_MASK), roll);
        }

        // Stratum v1 job build, header derivation, and mining.submit formatting
        let bits = compact_bits_for_leading_zeros(12);
        let job = StratumJob::from_template(840_001, bits, 1337);
        let hdr_a = job.build_header(0x0102_0304_0506_0708, 0, 0x1234, 42);
        let hdr_b = job.build_header(0x0102_0304_0506_0709, 5, 0x5678, 42);
        assert_ne!(hdr_a.merkle_root, hdr_b.merkle_root);
        assert_ne!(hdr_a.version, hdr_b.version);
        assert_eq!(hdr_b.timestamp, hdr_a.timestamp + 5);
        assert_eq!(extract_bip320_roll_bits(hdr_a.version, BIP320_VERSION_MASK), 0x1234);

        // Verify Stratum assembled coinbase matches build_coinbase_tx bit-for-bit!
        let rebuilt_cb = build_coinbase_tx(
            840_001,
            &job.extra_nonce1,
            0x0102_0304_0506_0708,
            312_500_000,
            &default_p2wpkh_script(1337),
            b"/swarm-sort-v2/",
        );
        assert_eq!(job.build_coinbase_tx(0x0102_0304_0506_0708), rebuilt_cb);

        let notify = job.format_mining_notify(true);
        assert!(notify.contains("\"method\":\"mining.notify\""));

        let submit_plain = job.format_mining_submit("swarm.worker1", 7, hdr_a.timestamp, 99, None);
        assert!(submit_plain.contains("\"method\":\"mining.submit\""));
        assert!(submit_plain.contains("\"swarm.worker1\""));
        assert!(submit_plain.contains("\"00000063\""));

        let submit_bip320 = job.format_mining_submit(
            "swarm.worker1",
            7,
            hdr_a.timestamp,
            99,
            Some(hdr_a.version & BIP320_VERSION_MASK),
        );
        assert!(submit_bip320.contains(&format!("\"{:08x}\"", hdr_a.version & BIP320_VERSION_MASK)));

        // BIP-22 getblocktemplate JSON parse + header + submitblock hex
        let gbt_json = r#"{
            "version": 536870912,
            "previousblockhash": "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5",
            "transactions": [
                {"txid": "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b"},
                {"hash": "0e3e2357e806b6cdb1f70b54c3a3a17b6714ee1f0e68bebb44a74b1efd512098"}
            ],
            "coinbasevalue": 312500000,
            "curtime": 1713571767,
            "bits": "17034219",
            "height": 840001
        }"#;
        let tpl = BlockTemplateBip22::parse_getblocktemplate_json(gbt_json)
            .expect("valid BIP-22 getblocktemplate JSON");
        assert_eq!(tpl.version, 0x2000_0000);
        assert_eq!(tpl.height, 840_001);
        assert_eq!(tpl.bits, 0x1703_4219);
        assert_eq!(tpl.tx_hashes_internal.len(), 2);

        let hdr = tpl.to_block_header(123, 456);
        assert_eq!(hdr.version, 0x2000_0000);
        assert_eq!(hdr.bits, 0x1703_4219);
        assert_eq!(hdr.nonce, 456);
        let parsed_back = parse_header_from_hex(&hdr.serialize_80_hex()).unwrap();
        assert_eq!(parsed_back, hdr);

        let cb_tx = tpl.build_coinbase_tx(123);
        let submit_hex = BlockTemplateBip22::format_submitblock_hex(&hdr, &cb_tx);
        assert_eq!(submit_hex.len(), (80 + 1 + cb_tx.len()) * 2);
        assert!(submit_hex.starts_with(&hdr.serialize_80_hex()));

        // Honest ETA math check: Block #840,000 at 10 MH/s should be ~1.17 billion years!
        let eta_years = estimate_mainnet_block_eta_years(0x1703_4219, 10_000_000.0);
        assert!(eta_years > 1.0e9 && eta_years < 1.5e9, "eta_years={eta_years}");
        assert!(estimate_mainnet_block_eta_years(0x1703_4219, 0.0).is_infinite());
    }

    #[test]
    fn stratum_v1_prevhash_matches_genesis_vector_and_roundtrips() {
        // Canonical Genesis Block #0 internal hash -> exact Stratum v1 wire prevhash
        let genesis = parse_header_from_hex(MAINNET_HISTORICAL_BLOCKS[0].header_hex).unwrap();
        let genesis_le = genesis.pow_hash();
        let stratum_prev = prev_hash_to_stratum_hex(&genesis_le);
        assert_eq!(
            stratum_prev,
            "0a8ce26f72b3f1b646a2a6c14ff763ae65831e939c085ae10019d66800000000"
        );
        assert_eq!(stratum_hex_to_prev_hash_le(&stratum_prev).unwrap(), genesis_le);

        // Verify round-trip across all 4 historical mainnet blocks
        for vec in MAINNET_HISTORICAL_BLOCKS {
            let hdr = parse_header_from_hex(vec.header_hex).unwrap();
            let h_le = hdr.pow_hash();
            let s_hex = prev_hash_to_stratum_hex(&h_le);
            assert_eq!(s_hex.len(), 64);
            assert_eq!(stratum_hex_to_prev_hash_le(&s_hex).unwrap(), h_le);
        }

        // Verify BIP-22 exact u64 coinbasevalue rejects negative & overflowing values
        let neg_gbt = r#"{
            "version": 536870912,
            "previousblockhash": "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5",
            "coinbasevalue": -100,
            "curtime": 1713571767,
            "bits": "17034219",
            "height": 840001
        }"#;
        assert!(BlockTemplateBip22::parse_getblocktemplate_json(neg_gbt).is_err());

        let ovf_gbt = r#"{
            "version": 536870912,
            "previousblockhash": "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5",
            "coinbasevalue": 99999999999999999999999999,
            "curtime": 1713571767,
            "bits": "17034219",
            "height": 840001
        }"#;
        assert!(BlockTemplateBip22::parse_getblocktemplate_json(ovf_gbt).is_err());
    }
}
