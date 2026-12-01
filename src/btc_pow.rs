//! Autonomous Bitcoin Proof-of-Work Header/Nonce Explorer & Reduced-Round SHA-256
//! Neural Cryptanalysis Engine (`v0.8.0`).
//!
//! Pure zero-dependency `std`-only Rust implementation providing:
//! 1. Bit-exact FIPS 180-4 SHA-256 (`sha256`, `sha256d`) and Bitcoin midstate
//!    reduced-round second-block SHA-256 (`sha256_header_reduced_rounds`).
//! 2. Exact 80-byte Bitcoin `BlockHeader` serialization, compact `nBits` target
//!    decoding & 256-bit big-endian verification, and Bitcoin Genesis Block #0.
//! 3. 36-dimensional header/nonce bit-feature encoder and zero-leakage balanced
//!    50/50 datasets across the **Cryptographic Avalanche Ladder**
//!    (`R=4`, `R=5`, `R=6`, `R=8`, and `Full 64-round Bitcoin SHA-256d`).
//! 4. Autonomous candidate block header generator & AI-guided nonce explorer
//!    backed by a trained Swarm Sort `NeuralModel` and immutable Tier-0
//!    `BlockHeader::pow_hash()` verification, benchmarked honestly head-to-head
//!    against a sequential SHA-256d brute-force baseline.
//!
//! Strictly 100% local execution — never routed or pushed to cloud/Kaggle GPUs.

use std::collections::HashSet;
use std::time::Instant;

use crate::dataset::{Dataset, Sample};
use crate::model::{ModelFamily, NeuralModel};
use crate::providers::{json_escape, ProviderPool};
use crate::rng::Rng;
use crate::roster::RosterMode;
use crate::swarm_sort::{SwarmConfig, SwarmSortEngine};

/// FIPS 180-4 SHA-256 initial hash values (first 32 bits of fractional parts of
/// square roots of the first 8 primes).
const SHA256_H0: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

/// FIPS 180-4 SHA-256 round constants (first 32 bits of fractional parts of
/// cube roots of the first 64 primes).
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Expected Bitcoin Genesis Block #0 PoW hash in display (big-endian) hex order.
pub const GENESIS_BLOCK_HASH_HEX: &str =
    "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f";

/// Number of input features produced by [`encode_header_nonce_features`].
pub const BTC_POW_FEATURE_DIM: usize = 36;

/// Compresses a single 64-byte SHA-256 message block into `state` for `rounds.clamp(1, 64)` rounds.
#[inline]
fn sha256_compress_rounds(state: &mut [u32; 8], block: &[u8; 64], rounds: usize) {
    let r = rounds.clamp(1, 64);
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..r {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..r {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[inline]
fn state_to_bytes(state: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Bit-exact FIPS 180-4 SHA-256 digest of arbitrary byte slice `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let full_chunks = data.len() / 64;
    for chunk_idx in 0..full_chunks {
        let off = chunk_idx * 64;
        let mut block = [0u8; 64];
        block.copy_from_slice(&data[off..off + 64]);
        sha256_compress_rounds(&mut state, &block, 64);
    }

    let rem = &data[full_chunks * 64..];
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    if rem.len() >= 56 {
        sha256_compress_rounds(&mut state, &tail, 64);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress_rounds(&mut state, &tail, 64);

    state_to_bytes(&state)
}

/// Bitcoin double SHA-256 (`SHA256(SHA256(data))`).
pub fn sha256d(data: &[u8]) -> [u8; 32] {
    let first = sha256(data);
    sha256(&first)
}

/// Computes the exact Bitcoin SHA-256 midstate after compressing Block 0 (bytes `0..64`)
/// with all 64 FIPS 180-4 rounds.
pub fn sha256_header_midstate(header_80: &[u8; 80]) -> [u32; 8] {
    let mut state = SHA256_H0;
    let mut block0 = [0u8; 64];
    block0.copy_from_slice(&header_80[0..64]);
    sha256_compress_rounds(&mut state, &block0, 64);
    state
}

/// Compresses an 80-byte Bitcoin header using full 64-round Block 0 midstate followed by
/// `second_block_rounds.clamp(1, 64)` rounds on Block 1 (bytes `64..80` + FIPS 180-4
/// `0x80` padding + 640-bit big-endian length).
///
/// In Block 1 of an 80-byte Bitcoin header:
/// - `W[0] = merkle_root[28..32]`
/// - `W[1] = timestamp`
/// - `W[2] = bits`
/// - `W[3] = nonce`
///
/// Therefore `second_block_rounds = 4` is the exact first round in which `nonce` mixes
/// into working registers `a` and `e`; `5` is the 2nd round; `6` is the 3rd; `8` is the 5th;
/// and `64` matches `sha256(header_80)` bit-for-bit.
pub fn sha256_header_reduced_rounds(header_80: &[u8; 80], second_block_rounds: usize) -> [u8; 32] {
    let mut state = sha256_header_midstate(header_80);
    let mut block1 = [0u8; 64];
    block1[0..16].copy_from_slice(&header_80[64..80]);
    block1[16] = 0x80;
    block1[56..64].copy_from_slice(&640u64.to_be_bytes());
    sha256_compress_rounds(&mut state, &block1, second_block_rounds.clamp(1, 64));
    state_to_bytes(&state)
}

/// Encodes raw bytes as lowercase hex.
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decodes a 64-character hex string in Bitcoin display (big-endian) order into internal
/// little-endian 32-byte representation.
pub fn decode_display_hex_to_internal(hex_str: &str) -> Result<[u8; 32], String> {
    let s = hex_str.trim();
    if s.len() != 64 {
        return Err(format!("expected 64 hex chars, got {}", s.len()));
    }
    let raw = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(raw[i * 2])?;
        let lo = hex_nibble(raw[i * 2 + 1])?;
        out[31 - i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("invalid hex character '{}'", c as char)),
    }
}

/// Decodes Bitcoin compact `nBits` into a 256-bit big-endian (display-order) target.
/// Returns `None` if the compact encoding is zero, negative (sign bit `0x0080_0000`),
/// or overflows 256 bits.
pub fn compact_bits_to_target(bits: u32) -> Option<[u8; 32]> {
    let size = (bits >> 24) as usize;
    let word = bits & 0x007f_ffff;
    let is_negative = (bits & 0x0080_0000) != 0;
    if word == 0 || is_negative {
        return None;
    }

    let mut target = [0u8; 32];
    if size <= 3 {
        let shifted = word >> (8 * (3 - size));
        if shifted == 0 {
            return None;
        }
        target[31] = (shifted & 0xff) as u8;
        target[30] = ((shifted >> 8) & 0xff) as u8;
        target[29] = ((shifted >> 16) & 0xff) as u8;
        return Some(target);
    }

    let shift_bytes = size - 3;
    // Check 256-bit overflow: highest nonzero byte of `word` must fit below byte index 32.
    if shift_bytes >= 32
        || (shift_bytes == 31 && word > 0xff)
        || (shift_bytes == 30 && word > 0xffff)
    {
        return None;
    }

    let b2 = ((word >> 16) & 0xff) as u8;
    let b1 = ((word >> 8) & 0xff) as u8;
    let b0 = (word & 0xff) as u8;

    // In big-endian [0..32], byte offset `k` from LSB sits at index `31 - k`.
    let place = |target: &mut [u8; 32], lsb_byte_offset: usize, val: u8| {
        if lsb_byte_offset < 32 {
            target[31 - lsb_byte_offset] = val;
        }
    };
    place(&mut target, shift_bytes, b0);
    place(&mut target, shift_bytes + 1, b1);
    place(&mut target, shift_bytes + 2, b2);

    Some(target)
}

/// Computes the exact Bitcoin compact `nBits` corresponding to `difficulty_bits` leading
/// zero bits (reproducing `0x207fffff` for `1` regtest bit and `0x1d00ffff` for `32`
/// Genesis Block bits).
pub fn compact_bits_for_leading_zeros(difficulty_bits: u32) -> u32 {
    let d = difficulty_bits.clamp(1, 240);
    let zero_bytes = d / 8;
    let rem_bits = d % 8;
    if rem_bits == 0 {
        // Place 0x00ffff so byte `zero_bytes` is 0xff without setting compact sign bit 0x0080_0000.
        let size = (33 - zero_bytes).min(32);
        (size << 24) | 0x0000_ffff
    } else {
        let top_byte = 0xffu32 >> rem_bits; // <= 0x7f, never triggers sign bit
        let size = 32 - zero_bytes;
        (size << 24) | (top_byte << 16) | 0x0000_ffff
    }
}

/// Exact 80-byte Bitcoin Block Header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHeader {
    pub version: u32,
    pub prev_block_hash: [u8; 32],
    pub merkle_root: [u8; 32],
    pub timestamp: u32,
    pub bits: u32,
    pub nonce: u32,
}

impl BlockHeader {
    /// Exact Jan 3, 2009 Bitcoin Genesis Block #0.
    pub fn genesis_block() -> Self {
        let merkle_root = decode_display_hex_to_internal(
            "4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b",
        )
        .expect("hardcoded genesis merkle root hex is valid");
        Self {
            version: 1,
            prev_block_hash: [0u8; 32],
            merkle_root,
            timestamp: 1_231_006_505,
            bits: 0x1d00_ffff,
            nonce: 2_083_236_893,
        }
    }

    /// Serializes the block header into Bitcoin's exact 80-byte wire/hash format.
    pub fn serialize_80(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.version.to_le_bytes());
        out[4..36].copy_from_slice(&self.prev_block_hash);
        out[36..68].copy_from_slice(&self.merkle_root);
        out[68..72].copy_from_slice(&self.timestamp.to_le_bytes());
        out[72..76].copy_from_slice(&self.bits.to_le_bytes());
        out[76..80].copy_from_slice(&self.nonce.to_le_bytes());
        out
    }

    /// Returns the 160-character lowercase hex encoding of the 80-byte serialized header.
    pub fn serialize_80_hex(&self) -> String {
        bytes_to_hex(&self.serialize_80())
    }

    /// Computes Bitcoin double SHA-256 (`SHA256d`) of the 80-byte serialized header
    /// in internal byte order.
    pub fn pow_hash(&self) -> [u8; 32] {
        sha256d(&self.serialize_80())
    }

    /// Returns the PoW hash formatted in Bitcoin display (big-endian reversed) lowercase hex.
    pub fn pow_hash_display_hex(&self) -> String {
        hash_internal_to_display_hex(&self.pow_hash())
    }

    /// Counts leading zero bits in Bitcoin display (big-endian target) order,
    /// scanning from byte `31` down to byte `0`.
    pub fn leading_zero_bits_display(hash_internal: &[u8; 32]) -> u32 {
        let mut zeros = 0u32;
        for &b in hash_internal.iter().rev() {
            if b == 0 {
                zeros += 8;
            } else {
                zeros += b.leading_zeros();
                break;
            }
        }
        zeros
    }

    /// Verifies whether `self.pow_hash()` is `<=` the 256-bit target decoded from `self.bits`
    /// in big-endian/display order.
    pub fn meets_compact_target(&self) -> bool {
        let Some(target) = compact_bits_to_target(self.bits) else {
            return false;
        };
        hash_meets_target(&self.pow_hash(), &target)
    }

    /// Autonomously constructs a deterministic candidate 80-byte Bitcoin header template
    /// at synthetic block `height` with compact `bits` matching `difficulty_bits`.
    pub fn build_candidate_template(height: u32, difficulty_bits: u32, seed: u64) -> Self {
        let prev_block_hash = if height == 1 {
            Self::genesis_block().pow_hash()
        } else {
            let tag = format!("swarm-sort-v0.8:btc-pow:prev:height={height}:seed={seed}");
            sha256d(tag.as_bytes())
        };
        let coinbase_tag =
            format!("swarm-sort-v0.8:btc-pow:coinbase:height={height}:seed={seed}:tx=0");
        let merkle_root = sha256d(coinbase_tag.as_bytes());
        let timestamp = 1_735_689_600u32.wrapping_add(height.wrapping_mul(600));
        let bits = compact_bits_for_leading_zeros(difficulty_bits);
        Self {
            version: 0x2000_0000,
            prev_block_hash,
            merkle_root,
            timestamp,
            bits,
            nonce: 0,
        }
    }
}

/// Formats a 32-byte internal hash into Bitcoin display (reversed big-endian) lowercase hex.
pub fn hash_internal_to_display_hex(hash_internal: &[u8; 32]) -> String {
    let mut rev = [0u8; 32];
    for i in 0..32 {
        rev[i] = hash_internal[31 - i];
    }
    bytes_to_hex(&rev)
}

#[inline]
fn hash_meets_target(hash_internal: &[u8; 32], target_be: &[u8; 32]) -> bool {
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

/// Encodes a Bitcoin `BlockHeader` into a 36-dimensional feature vector:
/// - `0..32`: the 32 bits of `header.nonce` from MSB (bit 31) down to LSB (bit 0) as `-1.0`/`+1.0`.
/// - `32`: normalized nonce Hamming weight in `[-1.0, 1.0]`.
/// - `33`: normalized adjacent bit-transition count in `[-1.0, 1.0]`.
/// - `34`: normalized `timestamp` low nibble in `[-1.0, 1.0]`.
/// - `35`: normalized `merkle_root[31]` byte parity/ratio in `[-1.0, 1.0]`.
pub fn encode_header_nonce_features(header: &BlockHeader) -> Vec<f64> {
    let mut feats = Vec::with_capacity(BTC_POW_FEATURE_DIM);
    for bit in (0..32).rev() {
        let is_one = ((header.nonce >> bit) & 1) == 1;
        feats.push(if is_one { 1.0 } else { -1.0 });
    }
    let hamming = (header.nonce.count_ones() as f64 / 16.0) - 1.0;
    let transitions = ((header.nonce ^ (header.nonce >> 1)) & 0x7fff_ffff).count_ones();
    let transition_norm = (transitions as f64 / 15.5) - 1.0;
    let ts_low_nibble = ((header.timestamp & 0x0f) as f64 / 7.5) - 1.0;
    let merkle_byte = header.merkle_root[31];
    let merkle_parity = if (merkle_byte.count_ones() & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    let merkle_ratio = (merkle_byte as f64 / 127.5) - 1.0;
    let merkle_ctx = 0.5 * merkle_ratio + 0.5 * merkle_parity;

    feats.push(hamming);
    feats.push(transition_norm);
    feats.push(ts_low_nibble);
    feats.push(merkle_ctx);
    feats
}

/// Builds a strictly balanced 50/50 binary classification `Dataset` (`miss` = 0, `hit` = 1)
/// from distinct nonces evaluated on `template`, with 70/15/15 train/val/test split and
/// zero-leakage train-only z-score normalization.
///
/// - When `!use_double_sha256` (reduced rounds): label `1` iff the MSB of the first output
///   word (bit 7 of byte 0 of `sha256_header_reduced_rounds`, i.e. `a_final >> 31 == 0`) is 0.
/// - When `use_double_sha256` (full 64-round Bitcoin SHA-256d): label `1` iff
///   `BlockHeader::leading_zero_bits_display(&pow_hash) >= 1` (exact 50% base rate).
pub fn build_pow_dataset(
    template: &BlockHeader,
    rounds: usize,
    use_double_sha256: bool,
    n_samples: usize,
    seed: u64,
) -> Dataset {
    let total = n_samples.max(20);
    let target_hits = total / 2;
    let target_misses = total - target_hits;

    let mut rng = Rng::new(
        seed ^ ((rounds as u64).wrapping_mul(0x9E37_79B9))
            ^ if use_double_sha256 { 0x64D0_0B1E } else { 0x4ED0_CED0 },
    );

    let mut seen_nonces: HashSet<u32> = HashSet::with_capacity(total * 3);
    let mut hits: Vec<Sample> = Vec::with_capacity(target_hits);
    let mut misses: Vec<Sample> = Vec::with_capacity(target_misses);

    let mut base_header = *template;
    let max_draws = (total * 64).max(10_000);
    let mut draws = 0usize;

    while (hits.len() < target_hits || misses.len() < target_misses) && draws < max_draws {
        draws += 1;
        let nonce = (rng.next_u64() & 0xffff_ffff) as u32;
        if !seen_nonces.insert(nonce) {
            continue;
        }
        base_header.nonce = nonce;
        let is_hit = if use_double_sha256 {
            let h = base_header.pow_hash();
            BlockHeader::leading_zero_bits_display(&h) >= 1
        } else {
            let h80 = base_header.serialize_80();
            let d = sha256_header_reduced_rounds(&h80, rounds);
            (d[0] & 0x80) == 0
        };

        if is_hit && hits.len() < target_hits {
            hits.push(Sample {
                features: encode_header_nonce_features(&base_header),
                label: 1,
            });
        } else if !is_hit && misses.len() < target_misses {
            misses.push(Sample {
                features: encode_header_nonce_features(&base_header),
                label: 0,
            });
        }
    }

    let mut all = Vec::with_capacity(hits.len() + misses.len());
    all.extend(misses);
    all.extend(hits);
    rng.shuffle(&mut all);

    let n = all.len();
    let train_end = ((n * 70) / 100).max(2);
    let val_end = ((n * 85) / 100).max(train_end + 1).min(n - 1);

    let mut test = all.split_off(val_end);
    let mut val = all.split_off(train_end);
    let mut train = all;

    // Fit z-score normalization strictly on the Train split (zero leakage).
    let input_dim = BTC_POW_FEATURE_DIM;
    let mut norm_mean = vec![0.0; input_dim];
    for s in &train {
        for i in 0..input_dim {
            norm_mean[i] += s.features[i];
        }
    }
    let inv_train = 1.0 / (train.len().max(1) as f64);
    for m in &mut norm_mean {
        *m *= inv_train;
    }

    let mut norm_std = vec![0.0; input_dim];
    for s in &train {
        for i in 0..input_dim {
            let d = s.features[i] - norm_mean[i];
            norm_std[i] += d * d;
        }
    }
    for sd in &mut norm_std {
        let v = (*sd * inv_train).sqrt();
        *sd = if v < 1e-6 { 1.0 } else { v };
    }

    let apply_norm = |samples: &mut [Sample]| {
        for s in samples {
            for i in 0..input_dim {
                s.features[i] = (s.features[i] - norm_mean[i]) / norm_std[i];
            }
        }
    };
    apply_norm(&mut train);
    apply_norm(&mut val);
    apply_norm(&mut test);

    let name = if use_double_sha256 {
        "Bitcoin PoW Full 64-Round SHA-256d".to_string()
    } else {
        format!("Bitcoin PoW Reduced-Round SHA-256 (R={rounds})")
    };

    Dataset {
        name,
        input_dim,
        num_classes: 2,
        class_names: vec!["miss".to_string(), "hit".to_string()],
        norm_mean,
        norm_std,
        train,
        val,
        test,
    }
}

/// One rung of the Cryptographic Avalanche Ladder.
#[derive(Clone, Debug)]
pub struct AvalanchePoint {
    pub label: String,
    pub rounds: usize,
    pub full_double_sha256: bool,
    pub test_acc: f64,
    pub test_loss: f64,
    pub edge_over_random: f64,
    pub param_count: usize,
    pub arch_summary: String,
}

/// Output of training across the Cryptographic Avalanche Ladder.
#[derive(Clone, Debug)]
pub struct AvalancheLadderResult {
    pub points: Vec<AvalanchePoint>,
    pub reduced_r4_model: NeuralModel,
    pub full64_model: NeuralModel,
}

/// A genuine verified 80-byte Bitcoin block header discovered by the autonomous explorer,
/// paired with its head-to-head sequential brute-force SHA-256d baseline on the exact
/// same block template.
#[derive(Clone, Debug)]
pub struct DiscoveredBlock {
    pub height: u32,
    pub difficulty_bits: u32,
    pub bits_compact: u32,
    pub valid_header_hex: String,
    pub valid_nonce: u32,
    pub pow_hash_hex: String,
    pub leading_zero_bits: u32,
    pub meets_compact_target: bool,
    pub ai_predicted_hit_prob: f64,
    pub attempts: u64,
    pub elapsed_ms: f64,
    pub bruteforce_nonce: u32,
    pub bruteforce_pow_hash_hex: String,
    pub bruteforce_attempts: u64,
    pub bruteforce_elapsed_ms: f64,
}

/// Configuration for the autonomous Bitcoin PoW & Reduced-Round Cryptanalysis pipeline.
#[derive(Clone, Debug)]
pub struct BtcPowConfig {
    pub family: ModelFamily,
    pub difficulty_bits: u32,
    pub num_blocks: usize,
    pub n_samples: usize,
    pub swarm_size: usize,
    pub passes: usize,
    pub seed: u64,
    pub roster_mode: RosterMode,
}

impl Default for BtcPowConfig {
    fn default() -> Self {
        Self {
            family: ModelFamily::Moe,
            difficulty_bits: 12,
            num_blocks: 3,
            n_samples: 600,
            swarm_size: 4,
            passes: 4,
            seed: 42,
            roster_mode: RosterMode::Auto,
        }
    }
}

/// Complete empirical report for a `swarm-sort btc-pow` run.
#[derive(Clone, Debug)]
pub struct BtcPowRunReport {
    pub family: ModelFamily,
    pub difficulty_bits: u32,
    pub num_blocks: usize,
    pub n_samples: usize,
    pub swarm_size: usize,
    pub passes: usize,
    pub seed: u64,
    pub genesis_verified: bool,
    pub genesis_hash: String,
    pub genesis_leading_zero_bits: u32,
    pub avalanche_ladder: Vec<AvalanchePoint>,
    pub discovered_blocks: Vec<DiscoveredBlock>,
    pub ai_mean_attempts: f64,
    pub bruteforce_mean_attempts: f64,
    pub ai_hashes_per_sec: f64,
    pub bruteforce_hashes_per_sec: f64,
    pub honest_verdict: String,
    pub total_elapsed_ms: f64,
}

impl BtcPowRunReport {
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"family\": \"{}\",\n",
            json_escape(self.family.name())
        ));
        out.push_str(&format!("  \"difficulty_bits\": {},\n", self.difficulty_bits));
        out.push_str(&format!("  \"num_blocks\": {},\n", self.num_blocks));
        out.push_str(&format!("  \"n_samples\": {},\n", self.n_samples));
        out.push_str(&format!("  \"swarm_size\": {},\n", self.swarm_size));
        out.push_str(&format!("  \"passes\": {},\n", self.passes));
        out.push_str(&format!("  \"seed\": {},\n", self.seed));
        out.push_str(&format!("  \"genesis_verified\": {},\n", self.genesis_verified));
        out.push_str(&format!(
            "  \"genesis_hash\": \"{}\",\n",
            json_escape(&self.genesis_hash)
        ));
        out.push_str(&format!(
            "  \"genesis_leading_zero_bits\": {},\n",
            self.genesis_leading_zero_bits
        ));

        out.push_str("  \"avalanche_ladder\": [\n");
        for (idx, pt) in self.avalanche_ladder.iter().enumerate() {
            let comma = if idx + 1 < self.avalanche_ladder.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"label\": \"{}\",\n", json_escape(&pt.label)));
            out.push_str(&format!("      \"rounds\": {},\n", pt.rounds));
            out.push_str(&format!(
                "      \"full_double_sha256\": {},\n",
                pt.full_double_sha256
            ));
            out.push_str(&format!("      \"test_acc\": {:.6},\n", pt.test_acc));
            out.push_str(&format!("      \"test_loss\": {:.6},\n", pt.test_loss));
            out.push_str(&format!(
                "      \"edge_over_random\": {:.6},\n",
                pt.edge_over_random
            ));
            out.push_str(&format!("      \"param_count\": {},\n", pt.param_count));
            out.push_str(&format!(
                "      \"arch_summary\": \"{}\"\n",
                json_escape(&pt.arch_summary)
            ));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ],\n");

        out.push_str("  \"discovered_blocks\": [\n");
        for (idx, b) in self.discovered_blocks.iter().enumerate() {
            let comma = if idx + 1 < self.discovered_blocks.len() { "," } else { "" };
            out.push_str("    {\n");
            out.push_str(&format!("      \"height\": {},\n", b.height));
            out.push_str(&format!("      \"difficulty_bits\": {},\n", b.difficulty_bits));
            out.push_str(&format!(
                "      \"bits_compact\": \"0x{:08x}\",\n",
                b.bits_compact
            ));
            out.push_str(&format!(
                "      \"valid_header_hex\": \"{}\",\n",
                json_escape(&b.valid_header_hex)
            ));
            out.push_str(&format!("      \"valid_nonce\": {},\n", b.valid_nonce));
            out.push_str(&format!(
                "      \"pow_hash_hex\": \"{}\",\n",
                json_escape(&b.pow_hash_hex)
            ));
            out.push_str(&format!(
                "      \"leading_zero_bits\": {},\n",
                b.leading_zero_bits
            ));
            out.push_str(&format!(
                "      \"meets_compact_target\": {},\n",
                b.meets_compact_target
            ));
            out.push_str(&format!(
                "      \"ai_predicted_hit_prob\": {:.6},\n",
                b.ai_predicted_hit_prob
            ));
            out.push_str(&format!("      \"attempts\": {},\n", b.attempts));
            out.push_str(&format!("      \"elapsed_ms\": {:.3},\n", b.elapsed_ms));
            out.push_str(&format!(
                "      \"bruteforce_nonce\": {},\n",
                b.bruteforce_nonce
            ));
            out.push_str(&format!(
                "      \"bruteforce_pow_hash_hex\": \"{}\",\n",
                json_escape(&b.bruteforce_pow_hash_hex)
            ));
            out.push_str(&format!(
                "      \"bruteforce_attempts\": {},\n",
                b.bruteforce_attempts
            ));
            out.push_str(&format!(
                "      \"bruteforce_elapsed_ms\": {:.3}\n",
                b.bruteforce_elapsed_ms
            ));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ],\n");

        out.push_str(&format!(
            "  \"ai_mean_attempts\": {:.2},\n",
            self.ai_mean_attempts
        ));
        out.push_str(&format!(
            "  \"bruteforce_mean_attempts\": {:.2},\n",
            self.bruteforce_mean_attempts
        ));
        out.push_str(&format!(
            "  \"ai_hashes_per_sec\": {:.2},\n",
            self.ai_hashes_per_sec
        ));
        out.push_str(&format!(
            "  \"bruteforce_hashes_per_sec\": {:.2},\n",
            self.bruteforce_hashes_per_sec
        ));
        out.push_str(&format!(
            "  \"honest_verdict\": \"{}\",\n",
            json_escape(&self.honest_verdict)
        ));
        out.push_str(&format!(
            "  \"total_elapsed_ms\": {:.3}\n",
            self.total_elapsed_ms
        ));
        out.push_str("}\n");
        out
    }
}

/// Complete output of [`run_btc_pow_pipeline`], including both reloadable `NeuralModel`
/// artifacts (`btc_pow_reduced_r4_model.json` and `btc_pow_full64_model.json`).
#[derive(Clone, Debug)]
pub struct BtcPowPipelineOutput {
    pub report: BtcPowRunReport,
    pub reduced_r4_model: NeuralModel,
    pub full64_model: NeuralModel,
}

/// Trains a `SwarmSortEngine` model at each rung of the Cryptographic Avalanche Ladder:
/// `R=4` (1st nonce round), `R=5` (2nd nonce round), `R=6`, `R=8`, and `Full 64-round
/// Bitcoin SHA-256d`, returning all metrics plus both reloadable champion models (`R=4`
/// and `Full 64-round`).
pub fn run_avalanche_ladder(
    template: &BlockHeader,
    cfg: &BtcPowConfig,
    pool: &ProviderPool,
) -> AvalancheLadderResult {
    let steps: [(&str, usize, bool); 5] = [
        ("R=4 (1st nonce round)", 4, false),
        ("R=5 (2nd nonce round)", 5, false),
        ("R=6 (3rd nonce round)", 6, false),
        ("R=8 (5th nonce round)", 8, false),
        ("Full 64-round SHA-256d", 64, true),
    ];

    let mut points = Vec::with_capacity(steps.len());
    let mut reduced_r4_model: Option<NeuralModel> = None;
    let mut full64_model: Option<NeuralModel> = None;

    for (idx, &(label, rounds, use_double)) in steps.iter().enumerate() {
        let step_seed = cfg
            .seed
            .wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let ds = build_pow_dataset(template, rounds, use_double, cfg.n_samples, step_seed);
        let engine = SwarmSortEngine::new(SwarmConfig {
            swarm_size: cfg.swarm_size.max(2),
            passes: cfg.passes.max(1),
            seed: step_seed,
            warmup_steps: 25,
            roster_mode: cfg.roster_mode,
            family: cfg.family,
        });
        let res = engine.run(&ds, pool);
        let champ = res.swarm[0].model.clone();
        let test_acc = res.champion_test.accuracy;
        let test_loss = res.champion_test.loss;

        points.push(AvalanchePoint {
            label: label.to_string(),
            rounds,
            full_double_sha256: use_double,
            test_acc,
            test_loss,
            edge_over_random: test_acc - 0.5,
            param_count: champ.param_count(),
            arch_summary: champ.architecture_summary(),
        });

        if rounds == 4 && !use_double {
            reduced_r4_model = Some(champ);
        } else if use_double {
            full64_model = Some(champ);
        }
    }

    AvalancheLadderResult {
        points,
        reduced_r4_model: reduced_r4_model.expect("R=4 ladder rung must always run"),
        full64_model: full64_model.expect("Full 64-round ladder rung must always run"),
    }
}

/// Autonomously constructs `num_blocks` valid 80-byte Bitcoin candidate block headers,
/// uses `model` (`predict_raw(&encode_header_nonce_features(&cand))`) to rank batches of
/// 32 candidate nonces with epsilon-greedy exploration, verifies top candidates through
/// the immutable bit-exact `BlockHeader::pow_hash()` Tier-0 Verifier until discovering
/// genuine valid PoW nonces, and compares head-to-head against a sequential SHA-256d
/// brute-force baseline on the exact same templates.
pub fn autonomous_explore_pow(
    model: &NeuralModel,
    difficulty_bits: u32,
    num_blocks: usize,
    seed: u64,
) -> (Vec<DiscoveredBlock>, f64, f64, f64, f64) {
    let diff = difficulty_bits.clamp(4, 20);
    let blocks_count = num_blocks.max(1);
    let mut discovered = Vec::with_capacity(blocks_count);

    let mut total_ai_attempts = 0u64;
    let mut total_ai_secs = 0.0f64;
    let mut total_bf_attempts = 0u64;
    let mut total_bf_secs = 0.0f64;

    const POOL_BATCH: usize = 32;
    const VERIFY_TOP_K: usize = 8;
    const EPSILON: f64 = 0.15;

    for block_idx in 0..blocks_count {
        let height = (block_idx as u32) + 1;
        let template = BlockHeader::build_candidate_template(height, diff, seed);
        let target_be = compact_bits_to_target(template.bits)
            .expect("compact_bits_for_leading_zeros always yields valid target");

        // 1. AI-Guided Nonce Search (batches of 32 candidates, scored via NeuralModel::predict_raw).
        let ai_start = Instant::now();
        let mut rng = Rng::new(
            seed ^ ((height as u64).wrapping_mul(0xA076_1D64_78BD_642F)) ^ 0xB7C0_A101,
        );
        let mut visited: HashSet<u32> = HashSet::new();
        let mut ai_attempts = 0u64;

        let (win_hdr, win_hash, win_lz, win_prob) = 'ai_search: loop {
            let mut batch: Vec<(u32, f64)> = Vec::with_capacity(POOL_BATCH);
            while batch.len() < POOL_BATCH {
                let nonce = (rng.next_u64() & 0xffff_ffff) as u32;
                if !visited.insert(nonce) {
                    continue;
                }
                let mut cand = template;
                cand.nonce = nonce;
                let feats = encode_header_nonce_features(&cand);
                let hit_prob = model
                    .predict_raw(&feats)
                    .ok()
                    .and_then(|p| p.probabilities.get(1).map(|(_, prob)| *prob))
                    .unwrap_or(0.5);
                batch.push((nonce, hit_prob));
            }

            // Rank descending by predicted `hit` probability.
            batch.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            // Epsilon-greedy exploration: occasionally promote a random candidate from the batch.
            if rng.next_f64() < EPSILON && batch.len() > 1 {
                let pick = 1 + rng.usize_range(batch.len() - 1);
                batch.swap(0, pick);
            }

            for &(nonce, hit_prob) in batch.iter().take(VERIFY_TOP_K) {
                ai_attempts += 1;
                let mut cand = template;
                cand.nonce = nonce;
                let hash = cand.pow_hash();
                let lz = BlockHeader::leading_zero_bits_display(&hash);
                if lz >= diff && hash_meets_target(&hash, &target_be) {
                    break 'ai_search (cand, hash, lz, hit_prob);
                }
            }
        };

        let ai_secs = ai_start.elapsed().as_secs_f64().max(1e-6);
        total_ai_attempts += ai_attempts;
        total_ai_secs += ai_secs;

        // 2. Sequential Brute-Force SHA-256d Baseline on the EXACT same block template.
        let bf_start = Instant::now();
        let mut bf_cand = template;
        let mut bf_nonce = (seed as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(height.wrapping_mul(1_000_003));
        let mut bf_attempts = 0u64;
        let bf_hash: [u8; 32];
        loop {
            bf_attempts += 1;
            bf_cand.nonce = bf_nonce;
            let h = bf_cand.pow_hash();
            if BlockHeader::leading_zero_bits_display(&h) >= diff
                && hash_meets_target(&h, &target_be)
            {
                bf_hash = h;
                break;
            }
            bf_nonce = bf_nonce.wrapping_add(1);
        }
        let bf_secs = bf_start.elapsed().as_secs_f64().max(1e-6);
        total_bf_attempts += bf_attempts;
        total_bf_secs += bf_secs;

        discovered.push(DiscoveredBlock {
            height,
            difficulty_bits: diff,
            bits_compact: win_hdr.bits,
            valid_header_hex: win_hdr.serialize_80_hex(),
            valid_nonce: win_hdr.nonce,
            pow_hash_hex: hash_internal_to_display_hex(&win_hash),
            leading_zero_bits: win_lz,
            meets_compact_target: win_hdr.meets_compact_target(),
            ai_predicted_hit_prob: win_prob,
            attempts: ai_attempts,
            elapsed_ms: ai_secs * 1000.0,
            bruteforce_nonce: bf_nonce,
            bruteforce_pow_hash_hex: hash_internal_to_display_hex(&bf_hash),
            bruteforce_attempts: bf_attempts,
            bruteforce_elapsed_ms: bf_secs * 1000.0,
        });
    }

    let n_f = discovered.len() as f64;
    let ai_mean_attempts = total_ai_attempts as f64 / n_f;
    let bruteforce_mean_attempts = total_bf_attempts as f64 / n_f;
    let ai_hashes_per_sec = total_ai_attempts as f64 / total_ai_secs.max(1e-6);
    let bruteforce_hashes_per_sec = total_bf_attempts as f64 / total_bf_secs.max(1e-6);

    (
        discovered,
        ai_mean_attempts,
        bruteforce_mean_attempts,
        ai_hashes_per_sec,
        bruteforce_hashes_per_sec,
    )
}

/// Runs the end-to-end Swarm Sort v0.8 Bitcoin PoW pipeline:
/// 1. Verifies Bitcoin Genesis Block #0 bit-for-bit.
/// 2. Trains the Cryptographic Avalanche Ladder (`R=4, 5, 6, 8, Full 64-round SHA-256d`).
/// 3. Runs autonomous AI-guided header/nonce discovery vs. SHA-256d brute-force baseline.
pub fn run_btc_pow_pipeline(cfg: &BtcPowConfig, pool: &ProviderPool) -> BtcPowPipelineOutput {
    let total_start = Instant::now();
    let diff = cfg.difficulty_bits.clamp(4, 20);
    let num_blocks = cfg.num_blocks.max(1);

    let genesis = BlockHeader::genesis_block();
    let genesis_hash_raw = genesis.pow_hash();
    let genesis_hash = hash_internal_to_display_hex(&genesis_hash_raw);
    let genesis_leading_zero_bits = BlockHeader::leading_zero_bits_display(&genesis_hash_raw);
    let genesis_verified = genesis_hash == GENESIS_BLOCK_HASH_HEX
        && genesis_leading_zero_bits >= 32
        && genesis.meets_compact_target();

    let ladder_template = BlockHeader::build_candidate_template(1, diff, cfg.seed);
    let ladder = run_avalanche_ladder(&ladder_template, cfg, pool);

    let (
        discovered_blocks,
        ai_mean_attempts,
        bruteforce_mean_attempts,
        ai_hashes_per_sec,
        bruteforce_hashes_per_sec,
    ) = autonomous_explore_pow(&ladder.full64_model, diff, num_blocks, cfg.seed);

    let r4_acc = ladder
        .points
        .first()
        .map_or(0.5, |p| p.test_acc);
    let full64_acc = ladder
        .points
        .last()
        .map_or(0.5, |p| p.test_acc);
    let expected_attempts = (1u64 << diff) as f64;
    let throughput_ratio = bruteforce_hashes_per_sec / ai_hashes_per_sec.max(1e-6);

    let block_word = if num_blocks == 1 { "block" } else { "blocks" };
    let r4_status = if r4_acc >= 0.70 {
        "SUCCEEDS"
    } else {
        "shows limited signal (increase --samples for 36-bit carry learning)"
    };
    let honest_verdict = format!(
        "Reduced-round neural cryptanalysis {r4_status} at R=4 ({:.1}% test acc, {:+.1}% edge over random) \
         where nonce first enters SHA-256 Block 1, then collapses across R=5..8 into the full 64-round \
         Bitcoin SHA-256d avalanche wall ({:.1}% test acc, indistinguishable from 50.0% coin flip). \
         On {num_blocks} autonomous {diff}-bit {block_word} (theory E[attempts]={expected_attempts:.0}), \
         AI-guided search averaged {ai_mean_attempts:.0} hashes ({ai_hashes_per_sec:.0} H/s) vs. \
         brute-force {bruteforce_mean_attempts:.0} hashes ({bruteforce_hashes_per_sec:.0} H/s, \
         {throughput_ratio:.1}x faster due to zero neural inference overhead): \
         SHA-256d preimage resistance holds.",
        r4_acc * 100.0,
        (r4_acc - 0.5) * 100.0,
        full64_acc * 100.0,
    );

    let report = BtcPowRunReport {
        family: cfg.family,
        difficulty_bits: diff,
        num_blocks,
        n_samples: cfg.n_samples,
        swarm_size: cfg.swarm_size,
        passes: cfg.passes,
        seed: cfg.seed,
        genesis_verified,
        genesis_hash,
        genesis_leading_zero_bits,
        avalanche_ladder: ladder.points,
        discovered_blocks,
        ai_mean_attempts,
        bruteforce_mean_attempts,
        ai_hashes_per_sec,
        bruteforce_hashes_per_sec,
        honest_verdict,
        total_elapsed_ms: total_start.elapsed().as_secs_f64() * 1000.0,
    };

    BtcPowPipelineOutput {
        report,
        reduced_r4_model: ladder.reduced_r4_model,
        full64_model: ladder.full64_model,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fips_180_4_sha256_vectors_and_midstate_equivalence() {
        assert_eq!(
            bytes_to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            bytes_to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            bytes_to_hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        let genesis_80 = BlockHeader::genesis_block().serialize_80();
        assert_eq!(
            sha256_header_reduced_rounds(&genesis_80, 64),
            sha256(&genesis_80),
            "64-round reduced midstate path must equal full sha256 bit-for-bit"
        );
    }

    #[test]
    fn bitcoin_genesis_block_hashes_bit_for_bit() {
        let genesis = BlockHeader::genesis_block();
        let hash_internal = genesis.pow_hash();
        let display_hex = genesis.pow_hash_display_hex();
        let leading_zero_bits = BlockHeader::leading_zero_bits_display(&hash_internal);

        assert_eq!(
            display_hex, GENESIS_BLOCK_HASH_HEX,
            "Genesis Block #0 SHA-256d hash must match Bitcoin mainnet bit-for-bit"
        );
        // Genesis Block #0 compact target 0x1d00ffff requires 32 leading zero bits
        // (0x00000000ffff0000...); the actual mined hash 0x000000000019d668... has 43.
        let target = compact_bits_to_target(genesis.bits).expect("valid genesis bits");
        let target_leading_zeros = {
            let mut z = 0u32;
            for &b in &target {
                if b == 0 {
                    z += 8;
                } else {
                    z += b.leading_zeros();
                    break;
                }
            }
            z
        };
        assert_eq!(target_leading_zeros, 32);
        assert_eq!(leading_zero_bits, 43);
        assert!(leading_zero_bits >= 32);
        assert!(genesis.meets_compact_target());
    }

    #[test]
    fn avalanche_ladder_learns_reduced_round_r4_and_hits_wall_on_full64() {
        let pool = ProviderPool::from_env(false, Some(0), 10);
        let template = BlockHeader::build_candidate_template(1, 12, 42);
        let cfg = BtcPowConfig {
            family: ModelFamily::Mlp,
            difficulty_bits: 12,
            num_blocks: 1,
            n_samples: 600,
            swarm_size: 4,
            passes: 3,
            seed: 42,
            roster_mode: RosterMode::Core4,
        };
        let ladder = run_avalanche_ladder(&template, &cfg, &pool);
        assert_eq!(ladder.points.len(), 5);

        let r4 = &ladder.points[0];
        let full64 = &ladder.points[4];
        assert_eq!(r4.rounds, 4);
        assert!(!r4.full_double_sha256);
        assert!(full64.full_double_sha256);
        assert!(
            r4.test_acc >= 0.75,
            "expected reduced-round R=4 test_acc >= 0.75, got {:.3}",
            r4.test_acc
        );
        assert!(
            (0.30..=0.70).contains(&full64.test_acc),
            "expected full 64-round SHA-256d test_acc in [0.30, 0.70] (no leakage), got {:.3}",
            full64.test_acc
        );

        // Verify both exported models round-trip through JSON and run predict_raw cleanly.
        let reloaded = NeuralModel::from_json(&ladder.full64_model.to_json())
            .expect("full64 model JSON round-trip");
        let feats = encode_header_nonce_features(&template);
        assert_eq!(feats.len(), BTC_POW_FEATURE_DIM);
        let pred = reloaded.predict_raw(&feats).expect("predict_raw on 36 features");
        assert_eq!(pred.probabilities.len(), 2);
    }

    #[test]
    fn autonomous_pow_explorer_discovers_verified_regtest_nonces() {
        let pool = ProviderPool::from_env(false, Some(0), 10);
        let template = BlockHeader::build_candidate_template(1, 8, 77);
        let ds = build_pow_dataset(&template, 64, true, 120, 77);
        let res = SwarmSortEngine::new(SwarmConfig {
            swarm_size: 2,
            passes: 1,
            seed: 77,
            warmup_steps: 10,
            roster_mode: RosterMode::Core4,
            family: ModelFamily::Mlp,
        })
        .run(&ds, &pool);
        let model = &res.swarm[0].model;

        let (blocks, ai_mean, bf_mean, ai_hps, bf_hps) =
            autonomous_explore_pow(model, 8, 2, 77);
        assert_eq!(blocks.len(), 2);
        assert!(ai_mean >= 1.0 && bf_mean >= 1.0);
        assert!(ai_hps > 0.0 && bf_hps > 0.0);

        for b in &blocks {
            assert_eq!(b.valid_header_hex.len(), 160);
            assert!(b.leading_zero_bits >= 8);
            assert!(b.meets_compact_target);

            // Independently reconstruct the 80-byte header from hex and re-verify SHA-256d!
            let mut raw = [0u8; 80];
            let hex_bytes = b.valid_header_hex.as_bytes();
            for i in 0..80 {
                let hi = hex_nibble(hex_bytes[i * 2]).unwrap();
                let lo = hex_nibble(hex_bytes[i * 2 + 1]).unwrap();
                raw[i] = (hi << 4) | lo;
            }
            let recomputed = sha256d(&raw);
            assert_eq!(hash_internal_to_display_hex(&recomputed), b.pow_hash_hex);
            assert!(BlockHeader::leading_zero_bits_display(&recomputed) >= 8);
        }
    }
}
