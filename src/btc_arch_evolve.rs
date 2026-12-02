//! Full 64-Round `SHA-256d` Computational Architecture Evolution & Real Benchmark Shootout (`v2.0.0`).
//!
//! Pure zero-dependency, 100% safe (`#![forbid(unsafe_code)]`-clean) `std`-only Rust engine
//! implementing:
//! 1. Eight bit-exact full 64-round Bitcoin `SHA-256d` mining architectures:
//!    - `NaiveFull80Scalar` (full 80-byte double SHA-256 per nonce baseline)
//!    - `MidstateScalar` (cached Chunk 0 midstate + full Chunk 1 + full 2nd SHA-256)
//!    - `MidstatePrecomp3EarlyAbort` (Chunk 0 midstate + 3-round Chunk 1 invariant precomputation
//!      + Round-61 `H7` early-abort with mathematically zero false negatives)
//!    - `SimdLane4PrecompEarlyAbort` (4-lane SoA `[u32; 4]` auto-vectorized safe Rust +
//!      3-round precomputation + Round-61 early-abort)
//!    - `SimdLane8PrecompEarlyAbort` (8-lane SoA `[u32; 8]` auto-vectorized safe Rust +
//!      3-round precomputation + Round-61 early-abort)
//!    - `MultiThreadSimdLane8Bip320` (`std::thread::scope` multi-core 8-lane SoA with
//!      disjoint nonce partitioning & BIP-320 version rolling)
//!    - `MultiThreadSimdLane16Bip320` (`std::thread::scope` multi-core 16-lane dual-accumulator
//!      SoA with disjoint nonce partitioning & BIP-320 version rolling)
//!    - `NeuralGuidedHybrid` (trained `NeuralModel` + `NeatGenome` batch ranker paired with
//!      `MidstatePrecomp3EarlyAbort`, transparently measuring exact neural overhead %)
//! 2. Real energy & compute efficiency telemetry probing Linux Intel RAPL hardware counters
//!    (`/sys/class/powercap/intel-rapl:0/energy_uj`) with transparent fallback to
//!    `/proc/self/stat` active vCPU-time accounting.
//! 3. Autonomous evolutionary mining architecture search enforced by a strict Tier-0
//!    Bit-Exactness Equivalence Gate (64+ randomized nonces + all 4 historical Bitcoin
//!    Mainnet blocks + verified regtest hits).
//! 4. End-to-end verified high-difficulty regtest block discovery producing real Stratum v1
//!    `mining.submit` JSON, BIP-22 `submitblock` hex, and honest mainnet ETA math.

#![forbid(unsafe_code)]

use std::fs;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use crate::btc_live_pool::{mine_16lane_bip320_chunk, precomp3_h7_16lanes};
use crate::btc_mainnet::{
    apply_bip320_version_roll, compact_bits_to_difficulty, estimate_mainnet_block_eta_years,
    expected_hashes_for_bits, format_submitblock_hex, parse_header_from_hex,
    verify_mainnet_historical_blocks, MainnetVectorReport, StratumJob, BIP320_VERSION_MASK,
    MAINNET_HISTORICAL_BLOCKS,
};
use crate::btc_pow::{
    build_pow_dataset, compact_bits_for_leading_zeros, compact_bits_to_target,
    encode_header_nonce_features, hash_internal_to_display_hex, sha256_header_midstate,
    BlockHeader, BTC_POW_FEATURE_DIM,
};
use crate::model::{Activation, HyperParams, NeuralModel};
use crate::neat::{InnovationTracker, NeatGenome};
use crate::providers::json_escape;
use crate::rng::Rng;
use crate::shinka_evolve::StrideMode;

/// FIPS 180-4 SHA-256 initial hash values.
const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// FIPS 180-4 SHA-256 round constants.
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

/// Block #840,000 (4th Halving) compact target bits (`difficulty ≈ 86.39T`).
pub const MAINNET_BLOCK_840K_BITS: u32 = 0x1703_4219;
/// Safety upper bound on benchmark hash count per architecture (`100M` hashes).
pub const MAX_BENCH_HASHES: u64 = 100_000_000;
/// Safety upper bound on regtest blocks mined per shootout invocation.
pub const MAX_MINED_BLOCKS: usize = 64;

#[inline]
pub fn clamp_bench_hashes(hashes: u64) -> u64 {
    hashes.clamp(1_024, MAX_BENCH_HASHES)
}

#[inline]
pub fn clamp_num_blocks(blocks: usize) -> usize {
    blocks.clamp(1, MAX_MINED_BLOCKS)
}

#[inline]
fn align_lane_count(hashes_budget: u64, lanes: u64) -> u64 {
    let l = lanes.max(1);
    let clamped = hashes_budget.clamp(64, MAX_BENCH_HASHES);
    (clamped.saturating_add(l - 1) / l).saturating_mul(l)
}

#[inline]
fn compute_per_thread_lanes8(hashes_budget: u64, n_threads: usize) -> u64 {
    let t = n_threads.max(1) as u64;
    let total_target = hashes_budget
        .clamp(64, MAX_BENCH_HASHES)
        .max(t.saturating_mul(512));
    let raw_per = total_target.saturating_add(t.saturating_sub(1)) / t;
    (raw_per.saturating_add(7) / 8).saturating_mul(8)
}

#[inline]
fn compute_per_thread_lanes16(hashes_budget: u64, n_threads: usize) -> u64 {
    let t = n_threads.max(1) as u64;
    let total_target = hashes_budget
        .clamp(64, MAX_BENCH_HASHES)
        .max(t.saturating_mul(512));
    let raw_per = total_target.saturating_add(t.saturating_sub(1)) / t;
    (raw_per.saturating_add(15) / 16).saturating_mul(16)
}

// -----------------------------------------------------------------------------
// Scalar SHA-256 primitives
// -----------------------------------------------------------------------------

#[inline(always)]
const fn small_s0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[inline(always)]
const fn small_s1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

#[inline(always)]
const fn big_s0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

#[inline(always)]
const fn big_s1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

#[inline(always)]
const fn ch(e: u32, f: u32, g: u32) -> u32 {
    g ^ (e & (f ^ g))
}

#[inline(always)]
const fn maj(a: u32, b: u32, c: u32) -> u32 {
    (a & (b | c)) | (b & c)
}

const S0_80000000: u32 = small_s0(0x8000_0000);
const S0_640: u32 = small_s0(640);
const S1_640: u32 = small_s1(640);
const S0_256: u32 = small_s0(256);
const S1_256: u32 = small_s1(256);

macro_rules! sha256_round_scalar {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $kw:expr) => {{
        let t1 = $h
            .wrapping_add(big_s1($e))
            .wrapping_add(ch($e, $f, $g))
            .wrapping_add($kw);
        let t2 = big_s0($a).wrapping_add(maj($a, $b, $c));
        $d = $d.wrapping_add(t1);
        $h = t1.wrapping_add(t2);
    }};
}

// -----------------------------------------------------------------------------
// Pure value-returning safe Rust SoA (`[u32; N]`) primitives for LLVM SLP/SIMD
// -----------------------------------------------------------------------------

#[inline(always)]
fn splat<const N: usize>(v: u32) -> [u32; N] {
    [v; N]
}

#[inline(always)]
fn vadd<const N: usize>(a: [u32; N], b: [u32; N]) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = a[i].wrapping_add(b[i]);
    }
    out
}

#[inline(always)]
fn vadd_const<const N: usize>(a: [u32; N], k: u32) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = a[i].wrapping_add(k);
    }
    out
}

#[inline(always)]
fn vxor<const N: usize>(a: [u32; N], b: [u32; N]) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = a[i] ^ b[i];
    }
    out
}

#[inline(always)]
fn vand<const N: usize>(a: [u32; N], b: [u32; N]) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = a[i] & b[i];
    }
    out
}

#[inline(always)]
fn vor<const N: usize>(a: [u32; N], b: [u32; N]) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = a[i] | b[i];
    }
    out
}

#[inline(always)]
fn vshr<const N: usize>(x: [u32; N], shift: u32) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = x[i] >> shift;
    }
    out
}

#[inline(always)]
fn vshl<const N: usize>(x: [u32; N], shift: u32) -> [u32; N] {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = x[i] << shift;
    }
    out
}

#[inline(always)]
fn vrotr<const N: usize>(x: [u32; N], shift: u32) -> [u32; N] {
    vor(vshr(x, shift), vshl(x, 32 - shift))
}

#[inline(always)]
fn vs0<const N: usize>(x: [u32; N]) -> [u32; N] {
    vxor(vxor(vrotr(x, 7), vrotr(x, 18)), vshr(x, 3))
}

#[inline(always)]
fn vs1<const N: usize>(x: [u32; N]) -> [u32; N] {
    vxor(vxor(vrotr(x, 17), vrotr(x, 19)), vshr(x, 10))
}

#[inline(always)]
fn vbig_s0<const N: usize>(a: [u32; N]) -> [u32; N] {
    vxor(vxor(vrotr(a, 2), vrotr(a, 13)), vrotr(a, 22))
}

#[inline(always)]
fn vbig_s1<const N: usize>(e: [u32; N]) -> [u32; N] {
    vxor(vxor(vrotr(e, 6), vrotr(e, 11)), vrotr(e, 25))
}

#[inline(always)]
fn vch<const N: usize>(e: [u32; N], f: [u32; N], g: [u32; N]) -> [u32; N] {
    vxor(g, vand(e, vxor(f, g)))
}

#[inline(always)]
fn vmaj<const N: usize>(a: [u32; N], b: [u32; N], c: [u32; N]) -> [u32; N] {
    vor(vand(a, vor(b, c)), vand(b, c))
}

#[inline(always)]
fn vround_step<const N: usize>(
    a: [u32; N],
    b: [u32; N],
    c: [u32; N],
    d: [u32; N],
    e: [u32; N],
    f: [u32; N],
    g: [u32; N],
    h: [u32; N],
    k: u32,
    w: [u32; N],
) -> ([u32; N], [u32; N]) {
    let t1 = vadd(vadd(vadd(h, vbig_s1(e)), vch(e, f, g)), vadd_const(w, k));
    let t2 = vadd(vbig_s0(a), vmaj(a, b, c));
    (vadd(d, t1), vadd(t1, t2))
}

#[inline(always)]
fn vround_const_step<const N: usize>(
    a: [u32; N],
    b: [u32; N],
    c: [u32; N],
    d: [u32; N],
    e: [u32; N],
    f: [u32; N],
    g: [u32; N],
    h: [u32; N],
    kw: u32,
) -> ([u32; N], [u32; N]) {
    let t1 = vadd_const(vadd(vadd(h, vbig_s1(e)), vch(e, f, g)), kw);
    let t2 = vadd(vbig_s0(a), vmaj(a, b, c));
    (vadd(d, t1), vadd(t1, t2))
}

#[inline(always)]
fn vsched_step<const N: usize>(
    w_m16: [u32; N],
    w_m15: [u32; N],
    w_m7: [u32; N],
    w_m2: [u32; N],
) -> [u32; N] {
    vadd(vadd(w_m16, vs0(w_m15)), vadd(w_m7, vs1(w_m2)))
}

/// Precomputed Chunk 0 midstate and Chunk 1 3-round nonce-invariant compression state.
///
/// Because `W[0]` (merkle tail), `W[1]` (`nTime`), and `W[2]` (`nBits`) of Bitcoin's 80-byte
/// header do not depend on `nonce` (`W[3]`), Rounds 0, 1, 2, the constant half of Round 3,
/// `W[16]`, `W[17]`, and the constant terms of `W[18]`, `W[19]`, and `W[31]` are computed
/// ONCE per block template across all `2^32` nonces.
#[derive(Clone, Copy, Debug)]
pub struct Chunk1Precomp3 {
    pub midstate: [u32; 8],
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
    /// Working registers `[a3, b3, c3, d3, e3, f3, g3, h3]` immediately after Round 2.
    pub state_r3: [u32; 8],
    /// Constant part of Round 3 `temp1` (`h3 + S1(e3) + Ch(e3,f3,g3) + K[3]`).
    pub r3_t1_const: u32,
    /// Constant Round 3 `temp2` (`S0(a3) + Maj(a3,b3,c3)`).
    pub r3_t2_const: u32,
    /// Constant `W[16] = W[0] + s0(W[1])`.
    pub w16: u32,
    /// Constant `W[17] = W[1] + s0(W[2]) + s1(640)`.
    pub w17: u32,
    /// Constant base of `W[18] = w18_const + s0(W[3])`.
    pub w18_const: u32,
    /// Constant base of `W[19] = w19_const + W[3]`.
    pub w19_const: u32,
    /// Constant base `640 + s0(W[16])` used in `W[31]`.
    pub w31_const: u32,
}

impl Chunk1Precomp3 {
    /// Computes the exact Chunk 0 midstate and 3-round Chunk 1 invariant precomputation
    /// for `header` (independent of `header.nonce`).
    pub fn from_header(header: &BlockHeader) -> Self {
        let hdr80 = header.serialize_80();
        let midstate = sha256_header_midstate(&hdr80);
        let w0 = u32::from_be_bytes([hdr80[64], hdr80[65], hdr80[66], hdr80[67]]);
        let w1 = u32::from_be_bytes([hdr80[68], hdr80[69], hdr80[70], hdr80[71]]);
        let w2 = u32::from_be_bytes([hdr80[72], hdr80[73], hdr80[74], hdr80[75]]);

        let [a, mut b, mut c, mut d, e, mut f, mut g, mut h] = midstate;
        // Round 0 (w0)
        sha256_round_scalar!(a, b, c, d, e, f, g, h, SHA256_K[0].wrapping_add(w0));
        // Round 1 (w1) — rotated: h is new a, a is new b, ..., g is new h
        sha256_round_scalar!(h, a, b, c, d, e, f, g, SHA256_K[1].wrapping_add(w1));
        // Round 2 (w2) — rotated: g is new a, h is new b, ..., f is new h
        sha256_round_scalar!(g, h, a, b, c, d, e, f, SHA256_K[2].wrapping_add(w2));

        // After 3 rounds, registers in canonical [a3, b3, c3, d3, e3, f3, g3, h3] order are:
        let [a3, b3, c3, d3, e3, f3, g3, h3] = [f, g, h, a, b, c, d, e];

        let r3_t1_const = h3
            .wrapping_add(big_s1(e3))
            .wrapping_add(ch(e3, f3, g3))
            .wrapping_add(SHA256_K[3]);
        let r3_t2_const = big_s0(a3).wrapping_add(maj(a3, b3, c3));

        let w16 = w0.wrapping_add(small_s0(w1));
        let w17 = w1.wrapping_add(small_s0(w2)).wrapping_add(S1_640);
        let w18_const = w2.wrapping_add(small_s1(w16));
        let w19_const = S0_80000000.wrapping_add(small_s1(w17));
        let w31_const = 640u32.wrapping_add(small_s0(w16));

        Self {
            midstate,
            w0,
            w1,
            w2,
            state_r3: [a3, b3, c3, d3, e3, f3, g3, h3],
            r3_t1_const,
            r3_t2_const,
            w16,
            w17,
            w18_const,
            w19_const,
            w31_const,
        }
    }

    /// Engine 2 (`MidstateScalar`): cached Chunk 0 midstate + full 64-round Chunk 1 +
    /// full 64-round 2nd SHA-256 returning exact internal 32-byte digest.
    #[inline]
    pub fn midstate_full_sha256d(&self, nonce: u32) -> [u8; 32] {
        // Chunk 1 message schedule
        let mut w = [0u32; 64];
        w[0] = self.w0;
        w[1] = self.w1;
        w[2] = self.w2;
        w[3] = nonce.swap_bytes();
        w[4] = 0x8000_0000;
        w[15] = 640;
        for i in 16..64 {
            w[i] = w[i - 16]
                .wrapping_add(small_s0(w[i - 15]))
                .wrapping_add(w[i - 7])
                .wrapping_add(small_s1(w[i - 2]));
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.midstate;
        for i in (0..64).step_by(8) {
            sha256_round_scalar!(a, b, c, d, e, f, g, h, SHA256_K[i].wrapping_add(w[i]));
            sha256_round_scalar!(h, a, b, c, d, e, f, g, SHA256_K[i + 1].wrapping_add(w[i + 1]));
            sha256_round_scalar!(g, h, a, b, c, d, e, f, SHA256_K[i + 2].wrapping_add(w[i + 2]));
            sha256_round_scalar!(f, g, h, a, b, c, d, e, SHA256_K[i + 3].wrapping_add(w[i + 3]));
            sha256_round_scalar!(e, f, g, h, a, b, c, d, SHA256_K[i + 4].wrapping_add(w[i + 4]));
            sha256_round_scalar!(d, e, f, g, h, a, b, c, SHA256_K[i + 5].wrapping_add(w[i + 5]));
            sha256_round_scalar!(c, d, e, f, g, h, a, b, SHA256_K[i + 6].wrapping_add(w[i + 6]));
            sha256_round_scalar!(b, c, d, e, f, g, h, a, SHA256_K[i + 7].wrapping_add(w[i + 7]));
        }

        // 2nd SHA-256 directly from registers
        let mut w2 = [0u32; 64];
        w2[0] = self.midstate[0].wrapping_add(a);
        w2[1] = self.midstate[1].wrapping_add(b);
        w2[2] = self.midstate[2].wrapping_add(c);
        w2[3] = self.midstate[3].wrapping_add(d);
        w2[4] = self.midstate[4].wrapping_add(e);
        w2[5] = self.midstate[5].wrapping_add(f);
        w2[6] = self.midstate[6].wrapping_add(g);
        w2[7] = self.midstate[7].wrapping_add(h);
        w2[8] = 0x8000_0000;
        w2[15] = 256;
        for i in 16..64 {
            w2[i] = w2[i - 16]
                .wrapping_add(small_s0(w2[i - 15]))
                .wrapping_add(w2[i - 7])
                .wrapping_add(small_s1(w2[i - 2]));
        }

        let [mut a2, mut b2, mut c2, mut d2, mut e2, mut f2, mut g2, mut h2] = SHA256_H0;
        for i in (0..64).step_by(8) {
            sha256_round_scalar!(a2, b2, c2, d2, e2, f2, g2, h2, SHA256_K[i].wrapping_add(w2[i]));
            sha256_round_scalar!(h2, a2, b2, c2, d2, e2, f2, g2, SHA256_K[i + 1].wrapping_add(w2[i + 1]));
            sha256_round_scalar!(g2, h2, a2, b2, c2, d2, e2, f2, SHA256_K[i + 2].wrapping_add(w2[i + 2]));
            sha256_round_scalar!(f2, g2, h2, a2, b2, c2, d2, e2, SHA256_K[i + 3].wrapping_add(w2[i + 3]));
            sha256_round_scalar!(e2, f2, g2, h2, a2, b2, c2, d2, SHA256_K[i + 4].wrapping_add(w2[i + 4]));
            sha256_round_scalar!(d2, e2, f2, g2, h2, a2, b2, c2, SHA256_K[i + 5].wrapping_add(w2[i + 5]));
            sha256_round_scalar!(c2, d2, e2, f2, g2, h2, a2, b2, SHA256_K[i + 6].wrapping_add(w2[i + 6]));
            sha256_round_scalar!(b2, c2, d2, e2, f2, g2, h2, a2, SHA256_K[i + 7].wrapping_add(w2[i + 7]));
        }

        let final_state = [
            SHA256_H0[0].wrapping_add(a2),
            SHA256_H0[1].wrapping_add(b2),
            SHA256_H0[2].wrapping_add(c2),
            SHA256_H0[3].wrapping_add(d2),
            SHA256_H0[4].wrapping_add(e2),
            SHA256_H0[5].wrapping_add(f2),
            SHA256_H0[6].wrapping_add(g2),
            SHA256_H0[7].wrapping_add(h2),
        ];
        let mut out = [0u8; 32];
        for (i, &word) in final_state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Engine 3 (`MidstatePrecomp3EarlyAbort`): computes the exact final SHA-256d word `H7`
    /// (`digest[28..32]`, whose byte-swap `H7.swap_bytes()` is the top 32-bit big-endian word
    /// of the Bitcoin display hash) using 3-round Chunk 1 precomputation and Round-61 early
    /// termination (`r = 0..=60` in 2nd SHA-256, skipping rounds 61, 62, 63).
    #[inline]
    pub fn precomp3_h7_scalar(&self, nonce: u32) -> u32 {
        let w3 = nonce.swap_bytes();

        // Round 3 directly from precomputed constants:
        let [a3, b3, c3, d3, e3, f3, g3, _h3] = self.state_r3;
        let t1_r3 = self.r3_t1_const.wrapping_add(w3);
        let mut a = t1_r3.wrapping_add(self.r3_t2_const);
        let mut b = a3;
        let mut c = b3;
        let mut d = c3;
        let mut e = d3.wrapping_add(t1_r3);
        let mut f = e3;
        let mut g = f3;
        let mut h = g3;

        // Rounds 4..=15 (W[4]=0x8000_0000, W[5..=14]=0, W[15]=640)
        sha256_round_scalar!(a, b, c, d, e, f, g, h, SHA256_K[4].wrapping_add(0x8000_0000));
        sha256_round_scalar!(h, a, b, c, d, e, f, g, SHA256_K[5]);
        sha256_round_scalar!(g, h, a, b, c, d, e, f, SHA256_K[6]);
        sha256_round_scalar!(f, g, h, a, b, c, d, e, SHA256_K[7]);
        // After 4 rounds (4,5,6,7), canonical state is [e, f, g, h, a, b, c, d]
        sha256_round_scalar!(e, f, g, h, a, b, c, d, SHA256_K[8]);
        sha256_round_scalar!(d, e, f, g, h, a, b, c, SHA256_K[9]);
        sha256_round_scalar!(c, d, e, f, g, h, a, b, SHA256_K[10]);
        sha256_round_scalar!(b, c, d, e, f, g, h, a, SHA256_K[11]);
        // After 8 rounds (4..=11), canonical state is back to [a, b, c, d, e, f, g, h]
        sha256_round_scalar!(a, b, c, d, e, f, g, h, SHA256_K[12]);
        sha256_round_scalar!(h, a, b, c, d, e, f, g, SHA256_K[13]);
        sha256_round_scalar!(g, h, a, b, c, d, e, f, SHA256_K[14]);
        sha256_round_scalar!(f, g, h, a, b, c, d, e, SHA256_K[15].wrapping_add(640));
        // After 12 rounds (4..=15), canonical state is [e, f, g, h, a, b, c, d]

        // Flat 48-word message schedule W[16..64] (zero dynamic modulo indexing)
        let mut w = [0u32; 48];
        w[0] = self.w16;
        w[1] = self.w17;
        w[2] = self.w18_const.wrapping_add(small_s0(w3));
        w[3] = self.w19_const.wrapping_add(w3);
        w[4] = 0x8000_0000u32.wrapping_add(small_s1(w[2]));
        w[5] = small_s1(w[3]);
        w[6] = 640u32.wrapping_add(small_s1(w[4]));
        w[7] = w[0].wrapping_add(small_s1(w[5]));
        w[8] = w[1].wrapping_add(small_s1(w[6]));
        w[9] = w[2].wrapping_add(small_s1(w[7]));
        w[10] = w[3].wrapping_add(small_s1(w[8]));
        w[11] = w[4].wrapping_add(small_s1(w[9]));
        w[12] = w[5].wrapping_add(small_s1(w[10]));
        w[13] = w[6].wrapping_add(small_s1(w[11]));
        w[14] = S0_640.wrapping_add(w[7]).wrapping_add(small_s1(w[12]));
        w[15] = self.w31_const.wrapping_add(w[8]).wrapping_add(small_s1(w[13]));
        for i in 16..48 {
            w[i] = w[i - 16]
                .wrapping_add(small_s0(w[i - 15]))
                .wrapping_add(w[i - 7])
                .wrapping_add(small_s1(w[i - 2]));
        }

        // Re-align canonical variables [a,b,c,d,e,f,g,h] before Rounds 16..64
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = [e, f, g, h, a, b, c, d];

        // Rounds 16..=63
        for i in (0..48).step_by(8) {
            let r = 16 + i;
            sha256_round_scalar!(a, b, c, d, e, f, g, h, SHA256_K[r].wrapping_add(w[i]));
            sha256_round_scalar!(h, a, b, c, d, e, f, g, SHA256_K[r + 1].wrapping_add(w[i + 1]));
            sha256_round_scalar!(g, h, a, b, c, d, e, f, SHA256_K[r + 2].wrapping_add(w[i + 2]));
            sha256_round_scalar!(f, g, h, a, b, c, d, e, SHA256_K[r + 3].wrapping_add(w[i + 3]));
            sha256_round_scalar!(e, f, g, h, a, b, c, d, SHA256_K[r + 4].wrapping_add(w[i + 4]));
            sha256_round_scalar!(d, e, f, g, h, a, b, c, SHA256_K[r + 5].wrapping_add(w[i + 5]));
            sha256_round_scalar!(c, d, e, f, g, h, a, b, SHA256_K[r + 6].wrapping_add(w[i + 6]));
            sha256_round_scalar!(b, c, d, e, f, g, h, a, SHA256_K[r + 7].wrapping_add(w[i + 7]));
        }

        // First SHA-256 digest words d0..d7
        let d0 = self.midstate[0].wrapping_add(a);
        let d1 = self.midstate[1].wrapping_add(b);
        let d2 = self.midstate[2].wrapping_add(c);
        let d3 = self.midstate[3].wrapping_add(d);
        let d4 = self.midstate[4].wrapping_add(e);
        let d5 = self.midstate[5].wrapping_add(f);
        let d6 = self.midstate[6].wrapping_add(g);
        let d7 = self.midstate[7].wrapping_add(h);

        // 2nd SHA-256 (Rounds 0..=60, early-abort before rounds 61, 62, 63!)
        let [mut a2, mut b2, mut c2, mut d2s, mut e2, mut f2, mut g2, mut h2] = SHA256_H0;

        // Rounds 0..=7
        sha256_round_scalar!(a2, b2, c2, d2s, e2, f2, g2, h2, SHA256_K[0].wrapping_add(d0));
        sha256_round_scalar!(h2, a2, b2, c2, d2s, e2, f2, g2, SHA256_K[1].wrapping_add(d1));
        sha256_round_scalar!(g2, h2, a2, b2, c2, d2s, e2, f2, SHA256_K[2].wrapping_add(d2));
        sha256_round_scalar!(f2, g2, h2, a2, b2, c2, d2s, e2, SHA256_K[3].wrapping_add(d3));
        sha256_round_scalar!(e2, f2, g2, h2, a2, b2, c2, d2s, SHA256_K[4].wrapping_add(d4));
        sha256_round_scalar!(d2s, e2, f2, g2, h2, a2, b2, c2, SHA256_K[5].wrapping_add(d5));
        sha256_round_scalar!(c2, d2s, e2, f2, g2, h2, a2, b2, SHA256_K[6].wrapping_add(d6));
        sha256_round_scalar!(b2, c2, d2s, e2, f2, g2, h2, a2, SHA256_K[7].wrapping_add(d7));

        // Rounds 8..=15 (W2[8]=0x8000_0000, W2[9..=14]=0, W2[15]=256)
        sha256_round_scalar!(a2, b2, c2, d2s, e2, f2, g2, h2, SHA256_K[8].wrapping_add(0x8000_0000));
        sha256_round_scalar!(h2, a2, b2, c2, d2s, e2, f2, g2, SHA256_K[9]);
        sha256_round_scalar!(g2, h2, a2, b2, c2, d2s, e2, f2, SHA256_K[10]);
        sha256_round_scalar!(f2, g2, h2, a2, b2, c2, d2s, e2, SHA256_K[11]);
        sha256_round_scalar!(e2, f2, g2, h2, a2, b2, c2, d2s, SHA256_K[12]);
        sha256_round_scalar!(d2s, e2, f2, g2, h2, a2, b2, c2, SHA256_K[13]);
        sha256_round_scalar!(c2, d2s, e2, f2, g2, h2, a2, b2, SHA256_K[14]);
        sha256_round_scalar!(b2, c2, d2s, e2, f2, g2, h2, a2, SHA256_K[15].wrapping_add(256));

        // Flat 45-word message schedule W2[16..=60]
        let mut w2 = [0u32; 45];
        w2[0] = d0.wrapping_add(small_s0(d1));
        w2[1] = d1.wrapping_add(small_s0(d2)).wrapping_add(S1_256);
        w2[2] = d2.wrapping_add(small_s0(d3)).wrapping_add(small_s1(w2[0]));
        w2[3] = d3.wrapping_add(small_s0(d4)).wrapping_add(small_s1(w2[1]));
        w2[4] = d4.wrapping_add(small_s0(d5)).wrapping_add(small_s1(w2[2]));
        w2[5] = d5.wrapping_add(small_s0(d6)).wrapping_add(small_s1(w2[3]));
        w2[6] = d6
            .wrapping_add(small_s0(d7))
            .wrapping_add(256)
            .wrapping_add(small_s1(w2[4]));
        w2[7] = d7
            .wrapping_add(S0_80000000)
            .wrapping_add(w2[0])
            .wrapping_add(small_s1(w2[5]));
        w2[8] = 0x8000_0000u32
            .wrapping_add(w2[1])
            .wrapping_add(small_s1(w2[6]));
        w2[9] = w2[2].wrapping_add(small_s1(w2[7]));
        w2[10] = w2[3].wrapping_add(small_s1(w2[8]));
        w2[11] = w2[4].wrapping_add(small_s1(w2[9]));
        w2[12] = w2[5].wrapping_add(small_s1(w2[10]));
        w2[13] = w2[6].wrapping_add(small_s1(w2[11]));
        w2[14] = S0_256.wrapping_add(w2[7]).wrapping_add(small_s1(w2[12]));
        w2[15] = 256u32
            .wrapping_add(small_s0(w2[0]))
            .wrapping_add(w2[8])
            .wrapping_add(small_s1(w2[13]));
        for i in 16..45 {
            w2[i] = w2[i - 16]
                .wrapping_add(small_s0(w2[i - 15]))
                .wrapping_add(w2[i - 7])
                .wrapping_add(small_s1(w2[i - 2]));
        }

        // Rounds 16..=55 (five 8-round groups)
        for i in (0..40).step_by(8) {
            let r = 16 + i;
            sha256_round_scalar!(a2, b2, c2, d2s, e2, f2, g2, h2, SHA256_K[r].wrapping_add(w2[i]));
            sha256_round_scalar!(h2, a2, b2, c2, d2s, e2, f2, g2, SHA256_K[r + 1].wrapping_add(w2[i + 1]));
            sha256_round_scalar!(g2, h2, a2, b2, c2, d2s, e2, f2, SHA256_K[r + 2].wrapping_add(w2[i + 2]));
            sha256_round_scalar!(f2, g2, h2, a2, b2, c2, d2s, e2, SHA256_K[r + 3].wrapping_add(w2[i + 3]));
            sha256_round_scalar!(e2, f2, g2, h2, a2, b2, c2, d2s, SHA256_K[r + 4].wrapping_add(w2[i + 4]));
            sha256_round_scalar!(d2s, e2, f2, g2, h2, a2, b2, c2, SHA256_K[r + 5].wrapping_add(w2[i + 5]));
            sha256_round_scalar!(c2, d2s, e2, f2, g2, h2, a2, b2, SHA256_K[r + 6].wrapping_add(w2[i + 6]));
            sha256_round_scalar!(b2, c2, d2s, e2, f2, g2, h2, a2, SHA256_K[r + 7].wrapping_add(w2[i + 7]));
        }

        // Round 56 full + Rounds 57..=60 (only live e_58..e_61 -> H7!)
        sha256_round_scalar!(a2, b2, c2, d2s, e2, f2, g2, h2, SHA256_K[56].wrapping_add(w2[40]));
        let t1_57 = g2
            .wrapping_add(big_s1(d2s))
            .wrapping_add(ch(d2s, e2, f2))
            .wrapping_add(SHA256_K[57])
            .wrapping_add(w2[41]);
        c2 = c2.wrapping_add(t1_57);

        let t1_58 = f2
            .wrapping_add(big_s1(c2))
            .wrapping_add(ch(c2, d2s, e2))
            .wrapping_add(SHA256_K[58])
            .wrapping_add(w2[42]);
        b2 = b2.wrapping_add(t1_58);

        let t1_59 = e2
            .wrapping_add(big_s1(b2))
            .wrapping_add(ch(b2, c2, d2s))
            .wrapping_add(SHA256_K[59])
            .wrapping_add(w2[43]);
        a2 = a2.wrapping_add(t1_59);

        let t1_60 = d2s
            .wrapping_add(big_s1(a2))
            .wrapping_add(ch(a2, b2, c2))
            .wrapping_add(SHA256_K[60])
            .wrapping_add(w2[44]);
        let e61 = h2.wrapping_add(t1_60);
        SHA256_H0[7].wrapping_add(e61)
    }

    /// Engines 4 & 5 (`SimdLane4PrecompEarlyAbort` / `SimdLane8PrecompEarlyAbort`):
    /// 100% safe Rust `N`-lane Structure-of-Arrays (`[u32; N]`) SHA-256d engine with 3-round
    /// Chunk 1 invariant precomputation, zero-memset 16-word rolling message schedules,
    /// and Round-61 `H7` early-abort.
    #[inline]
    pub fn precomp3_h7_lanes<const N: usize>(&self, nonces: [u32; N]) -> [u32; N] {
        const CHUNK1_R4_15_KW: [u32; 12] = [
            SHA256_K[4].wrapping_add(0x8000_0000),
            SHA256_K[5],
            SHA256_K[6],
            SHA256_K[7],
            SHA256_K[8],
            SHA256_K[9],
            SHA256_K[10],
            SHA256_K[11],
            SHA256_K[12],
            SHA256_K[13],
            SHA256_K[14],
            SHA256_K[15].wrapping_add(640),
        ];
        const CHUNK2_R8_15_KW: [u32; 8] = [
            SHA256_K[8].wrapping_add(0x8000_0000),
            SHA256_K[9],
            SHA256_K[10],
            SHA256_K[11],
            SHA256_K[12],
            SHA256_K[13],
            SHA256_K[14],
            SHA256_K[15].wrapping_add(256),
        ];

        let mut w3 = [0u32; N];
        for i in 0..N {
            w3[i] = nonces[i].swap_bytes();
        }

        // Round 3 across N lanes from precomputed constants
        let [a3, b3, c3, d3, e3, f3, g3, _h3] = self.state_r3;
        let t1_r3 = vadd_const(w3, self.r3_t1_const);
        let mut a = vadd_const(t1_r3, self.r3_t2_const);
        let mut b = splat::<N>(a3);
        let mut c = splat::<N>(b3);
        let mut d = splat::<N>(c3);
        let mut e = vadd_const(t1_r3, d3);
        let mut f = splat::<N>(e3);
        let mut g = splat::<N>(f3);
        let mut h = splat::<N>(g3);

        // Rounds 4..=15 (loop-vectorizable across N lanes)
        for &kw in &CHUNK1_R4_15_KW {
            let (nd, nh) = vround_const_step(a, b, c, d, e, f, g, h, kw);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // 16-word rolling SoA message schedule initialized directly with W[16..=31] (ZERO memset!)
        let w16 = splat::<N>(self.w16);
        let w17 = splat::<N>(self.w17);
        let w18 = vadd_const(vs0(w3), self.w18_const);
        let w19 = vadd_const(w3, self.w19_const);
        let w20 = vadd_const(vs1(w18), 0x8000_0000);
        let w21 = vs1(w19);
        let w22 = vadd_const(vs1(w20), 640);
        let w23 = vadd(w16, vs1(w21));
        let w24 = vadd(w17, vs1(w22));
        let w25 = vadd(w18, vs1(w23));
        let w26 = vadd(w19, vs1(w24));
        let w27 = vadd(w20, vs1(w25));
        let w28 = vadd(w21, vs1(w26));
        let w29 = vadd(w22, vs1(w27));
        let w30 = vadd_const(vadd(w23, vs1(w28)), S0_640);
        let w31 = vadd_const(vadd(w24, vs1(w29)), self.w31_const);
        let mut w = [
            w16, w17, w18, w19, w20, w21, w22, w23, w24, w25, w26, w27, w28, w29, w30, w31,
        ];

        // Rounds 16..=31
        for i in 0..16 {
            let (nd, nh) = vround_step(a, b, c, d, e, f, g, h, SHA256_K[16 + i], w[i]);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // Rounds 32..=63 (compact rolling 16-word loop enables full 256-bit AVX2 vectorization)
        for r in 32..64 {
            let idx = r & 15;
            let nw = vsched_step(
                w[idx],
                w[(idx + 1) & 15],
                w[(idx + 9) & 15],
                w[(idx + 14) & 15],
            );
            w[idx] = nw;
            let (nd, nh) = vround_step(a, b, c, d, e, f, g, h, SHA256_K[r], nw);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // First SHA-256 digest words across N lanes
        let d_words = [
            vadd_const(a, self.midstate[0]),
            vadd_const(b, self.midstate[1]),
            vadd_const(c, self.midstate[2]),
            vadd_const(d, self.midstate[3]),
            vadd_const(e, self.midstate[4]),
            vadd_const(f, self.midstate[5]),
            vadd_const(g, self.midstate[6]),
            vadd_const(h, self.midstate[7]),
        ];

        // 2nd SHA-256 (Rounds 0..=60)
        a = splat::<N>(SHA256_H0[0]);
        b = splat::<N>(SHA256_H0[1]);
        c = splat::<N>(SHA256_H0[2]);
        d = splat::<N>(SHA256_H0[3]);
        e = splat::<N>(SHA256_H0[4]);
        f = splat::<N>(SHA256_H0[5]);
        g = splat::<N>(SHA256_H0[6]);
        h = splat::<N>(SHA256_H0[7]);

        // Rounds 0..=7
        for i in 0..8 {
            let (nd, nh) = vround_step(a, b, c, d, e, f, g, h, SHA256_K[i], d_words[i]);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // Rounds 8..=15
        for &kw in &CHUNK2_R8_15_KW {
            let (nd, nh) = vround_const_step(a, b, c, d, e, f, g, h, kw);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // 16-word rolling SoA message schedule initialized directly with W2[16..=31] (ZERO memset!)
        let [d0, d1, d2, d3, d4, d5, d6, d7] = d_words;
        let u16 = vadd(d0, vs0(d1));
        let u17 = vadd_const(vadd(d1, vs0(d2)), S1_256);
        let u18 = vadd(vadd(d2, vs0(d3)), vs1(u16));
        let u19 = vadd(vadd(d3, vs0(d4)), vs1(u17));
        let u20 = vadd(vadd(d4, vs0(d5)), vs1(u18));
        let u21 = vadd(vadd(d5, vs0(d6)), vs1(u19));
        let u22 = vadd_const(vadd(vadd(d6, vs0(d7)), vs1(u20)), 256);
        let u23 = vadd_const(vadd(vadd(d7, u16), vs1(u21)), S0_80000000);
        let u24 = vadd_const(vadd(u17, vs1(u22)), 0x8000_0000);
        let u25 = vadd(u18, vs1(u23));
        let u26 = vadd(u19, vs1(u24));
        let u27 = vadd(u20, vs1(u25));
        let u28 = vadd(u21, vs1(u26));
        let u29 = vadd(u22, vs1(u27));
        let u30 = vadd_const(vadd(u23, vs1(u28)), S0_256);
        let u31 = vadd_const(vadd(vadd(vs0(u16), u24), vs1(u29)), 256);
        let mut w2 = [
            u16, u17, u18, u19, u20, u21, u22, u23, u24, u25, u26, u27, u28, u29, u30, u31,
        ];

        // Rounds 16..=31
        for i in 0..16 {
            let (nd, nh) = vround_step(a, b, c, d, e, f, g, h, SHA256_K[16 + i], w2[i]);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // Rounds 32..=56 (full rounds)
        for r in 32..=56 {
            let idx = r & 15;
            let nw = vsched_step(
                w2[idx],
                w2[(idx + 1) & 15],
                w2[(idx + 9) & 15],
                w2[(idx + 14) & 15],
            );
            w2[idx] = nw;
            let (nd, nh) = vround_step(a, b, c, d, e, f, g, h, SHA256_K[r], nw);
            h = g;
            g = f;
            f = e;
            e = nd;
            d = c;
            c = b;
            b = a;
            a = nh;
        }

        // Rounds 57..=60 (only live e_58..e_61 -> H7 = H0[7] + e_61!)
        for r in 57..=60 {
            let idx = r & 15;
            let nw = vsched_step(
                w2[idx],
                w2[(idx + 1) & 15],
                w2[(idx + 9) & 15],
                w2[(idx + 14) & 15],
            );
            w2[idx] = nw;
            let t1 = vadd(
                vadd(vadd(h, vbig_s1(e)), vch(e, f, g)),
                vadd_const(nw, SHA256_K[r]),
            );
            let ne = vadd(d, t1);
            h = g;
            g = f;
            f = e;
            e = ne;
            d = c;
            c = b;
            b = a;
        }

        vadd_const(e, SHA256_H0[7])
    }
}

/// Computes `(target_top_u32, target_be)` from compact `nBits`.
///
/// `target_top_u32` is `u32::from_be_bytes([target_be[0..4]])`. Any hash with
/// `H7.swap_bytes() > target_top_u32` is guaranteed to exceed the 256-bit target.
#[inline]
pub fn target_top_u32_and_bytes(bits: u32) -> Option<(u32, [u8; 32])> {
    let target_be = compact_bits_to_target(bits)?;
    let top = u32::from_be_bytes([target_be[0], target_be[1], target_be[2], target_be[3]]);
    Some((top, target_be))
}

#[inline]
fn hash_meets_target_be(hash_internal: &[u8; 32], target_be: &[u8; 32]) -> bool {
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

// -----------------------------------------------------------------------------
// Energy & Compute Efficiency Telemetry
// -----------------------------------------------------------------------------

/// Real energy & compute efficiency measurement for a mining benchmark run.
#[derive(Clone, Debug)]
pub struct EnergyMeasurement {
    pub wall_ms: f64,
    pub cpu_time_ms: f64,
    pub energy_joules: f64,
    pub joules_per_mh: f64,
    pub kh_per_joule: f64,
    pub source: String,
}

#[derive(Clone, Copy, Debug)]
struct EnergySnapshot {
    rapl_uj: Option<u64>,
    rapl_max_uj: Option<u64>,
    cpu_time_ms: Option<f64>,
}

fn read_rapl_counter() -> (Option<u64>, Option<u64>) {
    const PATHS: [&str; 2] = [
        "/sys/class/powercap/intel-rapl:0/energy_uj",
        "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj",
    ];
    const MAX_PATHS: [&str; 2] = [
        "/sys/class/powercap/intel-rapl:0/max_energy_range_uj",
        "/sys/class/powercap/intel-rapl/intel-rapl:0/max_energy_range_uj",
    ];
    for (p, mp) in PATHS.iter().zip(MAX_PATHS.iter()) {
        if let Ok(s) = fs::read_to_string(p) {
            if let Ok(val) = s.trim().parse::<u64>() {
                let max_val = fs::read_to_string(mp)
                    .ok()
                    .and_then(|ms| ms.trim().parse::<u64>().ok());
                return (Some(val), max_val);
            }
        }
    }
    (None, None)
}

/// Parses Linux `/proc/self/stat` user + system CPU time in milliseconds (`USER_HZ = 100`).
pub fn parse_proc_stat_cpu_ms(stat_content: &str) -> Option<f64> {
    let rparen = stat_content.rfind(')')?;
    let after = stat_content.get(rparen + 1..)?.trim();
    let fields: Vec<&str> = after.split_whitespace().collect();
    // After ')': field 0 is state (col 3), field 11 is utime (col 14), field 12 is stime (col 15).
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some((utime.saturating_add(stime)) as f64 * 10.0)
}

fn read_proc_self_cpu_ms() -> Option<f64> {
    let content = fs::read_to_string("/proc/self/stat").ok()?;
    parse_proc_stat_cpu_ms(&content)
}

fn take_energy_snapshot() -> EnergySnapshot {
    let (rapl_uj, rapl_max_uj) = read_rapl_counter();
    let cpu_time_ms = read_proc_self_cpu_ms();
    EnergySnapshot {
        rapl_uj,
        rapl_max_uj,
        cpu_time_ms,
    }
}

fn finalize_energy_measurement(
    start: EnergySnapshot,
    end: EnergySnapshot,
    wall_ms: f64,
    hashes: u64,
    active_threads: usize,
) -> EnergyMeasurement {
    let wall = wall_ms.max(1e-3);
    let avail_cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let eff_threads = active_threads.clamp(1, avail_cpus) as f64;

    let raw_cpu_delta = match (start.cpu_time_ms, end.cpu_time_ms) {
        (Some(s), Some(e)) if e >= s => e - s,
        _ => 0.0,
    };
    // Because /proc/self/stat has 10ms tick granularity, fall back to wall * eff_threads if 0.
    let cpu_time_ms = if raw_cpu_delta > 0.0 {
        raw_cpu_delta
    } else {
        wall * eff_threads
    };

    let (energy_joules, source) = match (start.rapl_uj, end.rapl_uj) {
        (Some(s), Some(e)) => {
            let delta_uj = if e >= s {
                e - s
            } else if let Some(max_uj) = start.rapl_max_uj.or(end.rapl_max_uj) {
                max_uj.saturating_sub(s).saturating_add(e)
            } else {
                0
            };
            if delta_uj > 0 {
                (
                    delta_uj as f64 * 1e-6,
                    "linux_rapl_hardware_counter".to_string(),
                )
            } else {
                (
                    (cpu_time_ms / 1000.0) * 15.0,
                    "vm_cpu_time_proxy(15W_per_active_vcpu)".to_string(),
                )
            }
        }
        _ => (
            (cpu_time_ms / 1000.0) * 15.0,
            "vm_cpu_time_proxy(15W_per_active_vcpu)".to_string(),
        ),
    };

    let energy_safe = energy_joules.max(1e-9);
    let mh = (hashes as f64 / 1_000_000.0).max(1e-12);
    let kh = hashes as f64 / 1_000.0;
    EnergyMeasurement {
        wall_ms: wall,
        cpu_time_ms,
        energy_joules: energy_safe,
        joules_per_mh: energy_safe / mh,
        kh_per_joule: kh / energy_safe,
        source,
    }
}

// -----------------------------------------------------------------------------
// Architecture Enum, Configuration, and Benchmarking Types
// -----------------------------------------------------------------------------

/// The 8 bit-exact full 64-round `SHA-256d` computational mining architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MiningArchKind {
    NaiveFull80Scalar,
    MidstateScalar,
    MidstatePrecomp3EarlyAbort,
    SimdLane4PrecompEarlyAbort,
    SimdLane8PrecompEarlyAbort,
    MultiThreadSimdLane8Bip320,
    MultiThreadSimdLane16Bip320,
    NeuralGuidedHybrid,
}

impl MiningArchKind {
    pub fn all() -> [Self; 8] {
        [
            Self::NaiveFull80Scalar,
            Self::MidstateScalar,
            Self::MidstatePrecomp3EarlyAbort,
            Self::SimdLane4PrecompEarlyAbort,
            Self::SimdLane8PrecompEarlyAbort,
            Self::MultiThreadSimdLane8Bip320,
            Self::MultiThreadSimdLane16Bip320,
            Self::NeuralGuidedHybrid,
        ]
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::NaiveFull80Scalar => "NaiveFull80Scalar",
            Self::MidstateScalar => "MidstateScalar",
            Self::MidstatePrecomp3EarlyAbort => "MidstatePrecomp3EarlyAbort",
            Self::SimdLane4PrecompEarlyAbort => "SimdLane4PrecompEarlyAbort",
            Self::SimdLane8PrecompEarlyAbort => "SimdLane8PrecompEarlyAbort",
            Self::MultiThreadSimdLane8Bip320 => "MultiThreadSimdLane8Bip320",
            Self::MultiThreadSimdLane16Bip320 => "MultiThreadSimdLane16Bip320",
            Self::NeuralGuidedHybrid => "NeuralGuidedHybrid",
        }
    }

    pub fn is_crypto_only(self) -> bool {
        !matches!(self, Self::NeuralGuidedHybrid)
    }
}

/// Evolvable computational mining architecture genome/configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct MiningArchConfig {
    pub id: usize,
    pub name: String,
    pub kind: MiningArchKind,
    pub stride_mode: StrideMode,
    pub batch_size: usize,
    pub threads: usize,
    pub bip320_roll: bool,
    pub neural_filter_ratio: f64,
}

/// Empirical benchmark result for a single [`MiningArchConfig`].
#[derive(Clone, Debug)]
pub struct MiningArchBenchmark {
    pub config: MiningArchConfig,
    pub bit_exact_verified: bool,
    pub hashes_tested: u64,
    pub elapsed_ms: f64,
    pub hashrate_hps: f64,
    pub speedup_vs_naive: f64,
    pub ns_per_hash: f64,
    pub neural_overhead_pct: f64,
    pub energy: EnergyMeasurement,
}

/// Configuration for [`evolve_btc_mining_architectures`].
#[derive(Clone, Debug)]
pub struct BtcArchEvolveConfig {
    pub difficulty_bits: u32,
    pub num_blocks: usize,
    pub bench_hashes: u64,
    pub iters: usize,
    pub seed: u64,
    pub threads: usize,
}

impl Default for BtcArchEvolveConfig {
    fn default() -> Self {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1);
        Self {
            difficulty_bits: 16,
            num_blocks: 2,
            bench_hashes: 65_536,
            iters: 6,
            seed: 42,
            threads,
        }
    }
}

/// Log record for one generation/mutation in the evolutionary architecture search.
#[derive(Clone, Debug)]
pub struct EvolutionStepLog {
    pub generation: usize,
    pub parent_id: usize,
    pub child_id: usize,
    pub mutation_desc: String,
    pub bit_exact_verified: bool,
    pub hashrate_hps: f64,
    pub speedup_vs_naive: f64,
    pub improved_best: bool,
}

/// Verified block mined head-to-head by the winning evolved architecture vs. naive baseline.
#[derive(Clone, Debug)]
pub struct MinedBlockEvidence {
    pub height: u32,
    pub difficulty_bits: u32,
    pub bits_compact: u32,
    pub winner_arch_name: String,
    pub winner_nonce: u32,
    pub winner_version: u32,
    pub winner_extra_nonce2: u64,
    pub winner_header_hex: String,
    pub winner_pow_hash_hex: String,
    pub winner_leading_zero_bits: u32,
    pub winner_meets_compact_target: bool,
    pub winner_hashes: u64,
    pub winner_elapsed_ms: f64,
    pub winner_hashrate_hps: f64,
    pub winner_stratum_submit_json: String,
    pub winner_submitblock_hex: String,
    pub naive_nonce: u32,
    pub naive_pow_hash_hex: String,
    pub naive_hashes: u64,
    pub naive_elapsed_ms: f64,
    pub naive_hashrate_hps: f64,
    pub mining_hashrate_speedup: f64,
}

/// Complete shootout & evolution report for full 64-round Bitcoin `SHA-256d` architectures.
#[derive(Clone, Debug)]
pub struct BtcMiningShootoutReport {
    pub config: BtcArchEvolveConfig,
    pub mainnet_verification: MainnetVectorReport,
    pub tier0_equivalence_nonces: usize,
    pub all_engines_bit_exact: bool,
    pub baseline_benchmarks: Vec<MiningArchBenchmark>,
    pub evolved_benchmarks: Vec<MiningArchBenchmark>,
    pub evolution_log: Vec<EvolutionStepLog>,
    pub winner: MiningArchBenchmark,
    pub naive_baseline: MiningArchBenchmark,
    pub neural_hybrid_benchmark: MiningArchBenchmark,
    pub mined_blocks: Vec<MinedBlockEvidence>,
    pub mainnet_block840k_difficulty: f64,
    pub mainnet_block840k_expected_hashes: f64,
    pub winner_mainnet_eta_years: f64,
    pub neural_overhead_analysis: String,
    pub cryptographic_limitations: String,
    pub total_elapsed_ms: f64,
}

impl BtcMiningShootoutReport {
    /// Serializes the full architecture evolution & mainnet compatibility report to valid JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(12_288);
        out.push_str("{\n");
        out.push_str("  \"module\": \"swarm-sort-v2.0-btc-arch-evolve\",\n");
        out.push_str("  \"safe_rust_zero_unsafe\": true,\n");
        out.push_str(&format!(
            "  \"difficulty_bits\": {},\n",
            self.config.difficulty_bits
        ));
        out.push_str(&format!("  \"num_blocks\": {},\n", self.config.num_blocks));
        out.push_str(&format!(
            "  \"bench_hashes\": {},\n",
            self.config.bench_hashes
        ));
        out.push_str(&format!("  \"iters\": {},\n", self.config.iters));
        out.push_str(&format!("  \"seed\": {},\n", self.config.seed));
        out.push_str(&format!("  \"threads\": {},\n", self.config.threads));
        out.push_str(&format!(
            "  \"tier0_equivalence_nonces\": {},\n",
            self.tier0_equivalence_nonces
        ));
        out.push_str(&format!(
            "  \"all_engines_bit_exact\": {},\n",
            self.all_engines_bit_exact
        ));

        // Nested mainnet verification summary
        out.push_str("  \"mainnet_verification\": {\n");
        out.push_str(&format!(
            "    \"all_verified\": {},\n",
            self.mainnet_verification.all_verified
        ));
        out.push_str(&format!(
            "    \"verified_count\": {},\n",
            self.mainnet_verification.verified_count
        ));
        out.push_str(&format!(
            "    \"total_count\": {},\n",
            self.mainnet_verification.total_count
        ));
        out.push_str("    \"blocks\": [\n");
        for (i, b) in self.mainnet_verification.blocks.iter().enumerate() {
            let comma = if i + 1 < self.mainnet_verification.blocks.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "      {{\"height\": {}, \"hash\": \"{}\", \"leading_zero_bits\": {}, \"difficulty\": {:.2}, \"verified\": {}}}{comma}\n",
                b.height,
                json_escape(&b.computed_hash),
                b.leading_zero_bits,
                b.difficulty,
                b.verified
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  },\n");

        // Baselines
        out.push_str("  \"baseline_benchmarks\": [\n");
        for (i, bm) in self.baseline_benchmarks.iter().enumerate() {
            let comma = if i + 1 < self.baseline_benchmarks.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format_benchmark_json(bm, "    "));
            out.push_str(comma);
            out.push('\n');
        }
        out.push_str("  ],\n");

        // Evolved candidates
        out.push_str("  \"evolved_benchmarks\": [\n");
        for (i, bm) in self.evolved_benchmarks.iter().enumerate() {
            let comma = if i + 1 < self.evolved_benchmarks.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format_benchmark_json(bm, "    "));
            out.push_str(comma);
            out.push('\n');
        }
        out.push_str("  ],\n");

        // Evolution log
        out.push_str("  \"evolution_log\": [\n");
        for (i, st) in self.evolution_log.iter().enumerate() {
            let comma = if i + 1 < self.evolution_log.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "    {{\"generation\": {}, \"parent_id\": {}, \"child_id\": {}, \"mutation\": \"{}\", \"bit_exact_verified\": {}, \"hashrate_hps\": {:.2}, \"speedup_vs_naive\": {:.3}, \"improved_best\": {}}}{comma}\n",
                st.generation,
                st.parent_id,
                st.child_id,
                json_escape(&st.mutation_desc),
                st.bit_exact_verified,
                st.hashrate_hps,
                st.speedup_vs_naive,
                st.improved_best
            ));
        }
        out.push_str("  ],\n");

        // Winner & Naive & Neural summary
        out.push_str("  \"winner\": ");
        out.push_str(format_benchmark_json(&self.winner, "  ").trim_start());
        out.push_str(",\n");
        out.push_str("  \"naive_baseline\": ");
        out.push_str(format_benchmark_json(&self.naive_baseline, "  ").trim_start());
        out.push_str(",\n");
        out.push_str("  \"neural_hybrid_benchmark\": ");
        out.push_str(format_benchmark_json(&self.neural_hybrid_benchmark, "  ").trim_start());
        out.push_str(",\n");

        // Mined blocks
        out.push_str("  \"mined_blocks\": [\n");
        for (i, mb) in self.mined_blocks.iter().enumerate() {
            let comma = if i + 1 < self.mined_blocks.len() {
                ","
            } else {
                ""
            };
            out.push_str("    {\n");
            out.push_str(&format!("      \"height\": {},\n", mb.height));
            out.push_str(&format!(
                "      \"difficulty_bits\": {},\n",
                mb.difficulty_bits
            ));
            out.push_str(&format!(
                "      \"bits_compact\": \"0x{:08x}\",\n",
                mb.bits_compact
            ));
            out.push_str(&format!(
                "      \"winner_arch_name\": \"{}\",\n",
                json_escape(&mb.winner_arch_name)
            ));
            out.push_str(&format!("      \"winner_nonce\": {},\n", mb.winner_nonce));
            out.push_str(&format!(
                "      \"winner_version\": \"0x{:08x}\",\n",
                mb.winner_version
            ));
            out.push_str(&format!(
                "      \"winner_extra_nonce2\": {},\n",
                mb.winner_extra_nonce2
            ));
            out.push_str(&format!(
                "      \"winner_header_hex\": \"{}\",\n",
                json_escape(&mb.winner_header_hex)
            ));
            out.push_str(&format!(
                "      \"winner_pow_hash_hex\": \"{}\",\n",
                json_escape(&mb.winner_pow_hash_hex)
            ));
            out.push_str(&format!(
                "      \"winner_leading_zero_bits\": {},\n",
                mb.winner_leading_zero_bits
            ));
            out.push_str(&format!(
                "      \"winner_meets_compact_target\": {},\n",
                mb.winner_meets_compact_target
            ));
            out.push_str(&format!("      \"winner_hashes\": {},\n", mb.winner_hashes));
            out.push_str(&format!(
                "      \"winner_elapsed_ms\": {:.3},\n",
                mb.winner_elapsed_ms
            ));
            out.push_str(&format!(
                "      \"winner_hashrate_hps\": {:.2},\n",
                mb.winner_hashrate_hps
            ));
            out.push_str(&format!(
                "      \"winner_stratum_submit_json\": \"{}\",\n",
                json_escape(&mb.winner_stratum_submit_json)
            ));
            out.push_str(&format!(
                "      \"winner_submitblock_hex\": \"{}\",\n",
                json_escape(&mb.winner_submitblock_hex)
            ));
            out.push_str(&format!("      \"naive_nonce\": {},\n", mb.naive_nonce));
            out.push_str(&format!(
                "      \"naive_pow_hash_hex\": \"{}\",\n",
                json_escape(&mb.naive_pow_hash_hex)
            ));
            out.push_str(&format!("      \"naive_hashes\": {},\n", mb.naive_hashes));
            out.push_str(&format!(
                "      \"naive_elapsed_ms\": {:.3},\n",
                mb.naive_elapsed_ms
            ));
            out.push_str(&format!(
                "      \"naive_hashrate_hps\": {:.2},\n",
                mb.naive_hashrate_hps
            ));
            out.push_str(&format!(
                "      \"mining_hashrate_speedup\": {:.3}\n",
                mb.mining_hashrate_speedup
            ));
            out.push_str(&format!("    }}{comma}\n"));
        }
        out.push_str("  ],\n");

        out.push_str(&format!(
            "  \"mainnet_block840k_difficulty\": {:.2},\n",
            self.mainnet_block840k_difficulty
        ));
        out.push_str(&format!(
            "  \"mainnet_block840k_expected_hashes\": {:.6e},\n",
            self.mainnet_block840k_expected_hashes
        ));
        out.push_str(&format!(
            "  \"winner_mainnet_eta_years\": {:.6e},\n",
            self.winner_mainnet_eta_years
        ));
        out.push_str(&format!(
            "  \"neural_overhead_analysis\": \"{}\",\n",
            json_escape(&self.neural_overhead_analysis)
        ));
        out.push_str(&format!(
            "  \"cryptographic_limitations\": \"{}\",\n",
            json_escape(&self.cryptographic_limitations)
        ));
        out.push_str(&format!(
            "  \"total_elapsed_ms\": {:.3}\n",
            self.total_elapsed_ms
        ));
        out.push_str("}\n");
        out
    }
}

fn format_benchmark_json(bm: &MiningArchBenchmark, indent: &str) -> String {
    format!(
        "{indent}{{\n\
         {indent}  \"id\": {},\n\
         {indent}  \"name\": \"{}\",\n\
         {indent}  \"kind\": \"{}\",\n\
         {indent}  \"stride_mode\": \"{}\",\n\
         {indent}  \"batch_size\": {},\n\
         {indent}  \"threads\": {},\n\
         {indent}  \"bip320_roll\": {},\n\
         {indent}  \"neural_filter_ratio\": {:.3},\n\
         {indent}  \"bit_exact_verified\": {},\n\
         {indent}  \"hashes_tested\": {},\n\
         {indent}  \"elapsed_ms\": {:.3},\n\
         {indent}  \"hashrate_hps\": {:.2},\n\
         {indent}  \"speedup_vs_naive\": {:.3},\n\
         {indent}  \"ns_per_hash\": {:.2},\n\
         {indent}  \"neural_overhead_pct\": {:.2},\n\
         {indent}  \"energy\": {{\n\
         {indent}    \"wall_ms\": {:.3},\n\
         {indent}    \"cpu_time_ms\": {:.3},\n\
         {indent}    \"energy_joules\": {:.6},\n\
         {indent}    \"joules_per_mh\": {:.4},\n\
         {indent}    \"kh_per_joule\": {:.3},\n\
         {indent}    \"source\": \"{}\"\n\
         {indent}  }}\n\
         {indent}}}",
        bm.config.id,
        json_escape(&bm.config.name),
        bm.config.kind.name(),
        bm.config.stride_mode.name(),
        bm.config.batch_size,
        bm.config.threads,
        bm.config.bip320_roll,
        bm.config.neural_filter_ratio,
        bm.bit_exact_verified,
        bm.hashes_tested,
        bm.elapsed_ms,
        bm.hashrate_hps,
        bm.speedup_vs_naive,
        bm.ns_per_hash,
        bm.neural_overhead_pct,
        bm.energy.wall_ms,
        bm.energy.cpu_time_ms,
        bm.energy.energy_joules,
        bm.energy.joules_per_mh,
        bm.energy.kh_per_joule,
        json_escape(&bm.energy.source),
    )
}

// -----------------------------------------------------------------------------
// Tier-0 Bit-Exactness Equivalence Gate
// -----------------------------------------------------------------------------

/// Strict Tier-0 Bit-Exactness Equivalence Gate.
///
/// Verifies that `cfg.kind` produces 100% bit-identical `SHA-256d` digests / `H7` top-words
/// and zero-false-negative Round-61 early-abort decisions against canonical
/// `BlockHeader::pow_hash()` across:
/// 1. Every nonce in `verify_nonces` (at least 64 randomized nonces) on `template`.
/// 2. Every historical Bitcoin Mainnet block header in `historical_headers` (`#0`, `#170`,
///    `#210,000`, `#840,000`), verifying that Round-61 `H7.swap_bytes() <= target_top_u32`
///    NEVER rejects a valid mainnet block.
/// 3. Exact multi-threaded + BIP-320 rolled-version verification when `MultiThreadSimdLane8Bip320`
///    or `MultiThreadSimdLane16Bip320`.
pub fn verify_engine_bit_exact(
    cfg: &MiningArchConfig,
    template: &BlockHeader,
    verify_nonces: &[u32],
    historical_headers: &[BlockHeader],
) -> bool {
    if verify_nonces.is_empty() || historical_headers.is_empty() {
        return false;
    }

    let precomp = Chunk1Precomp3::from_header(template);

    // 1. Check all randomized verification nonces on `template`
    match cfg.kind {
        MiningArchKind::NaiveFull80Scalar => {
            for &nonce in verify_nonces {
                let mut h = *template;
                h.nonce = nonce;
                let d1 = h.pow_hash();
                let d2 = precomp.midstate_full_sha256d(nonce);
                if d1 != d2 {
                    return false;
                }
            }
        }
        MiningArchKind::MidstateScalar => {
            for &nonce in verify_nonces {
                let mut h = *template;
                h.nonce = nonce;
                if precomp.midstate_full_sha256d(nonce) != h.pow_hash() {
                    return false;
                }
            }
        }
        MiningArchKind::MidstatePrecomp3EarlyAbort | MiningArchKind::NeuralGuidedHybrid => {
            for &nonce in verify_nonces {
                let mut h = *template;
                h.nonce = nonce;
                let ref_hash = h.pow_hash();
                let ref_h7 = u32::from_be_bytes([
                    ref_hash[28],
                    ref_hash[29],
                    ref_hash[30],
                    ref_hash[31],
                ]);
                if precomp.precomp3_h7_scalar(nonce) != ref_h7 {
                    return false;
                }
            }
        }
        MiningArchKind::SimdLane4PrecompEarlyAbort => {
            for chunk in verify_nonces.chunks(4) {
                let mut batch = [0u32; 4];
                for (i, &n) in chunk.iter().enumerate() {
                    batch[i] = n;
                }
                let h7s = precomp.precomp3_h7_lanes::<4>(batch);
                for (i, &nonce) in chunk.iter().enumerate() {
                    let mut h = *template;
                    h.nonce = nonce;
                    let ref_hash = h.pow_hash();
                    let ref_h7 = u32::from_be_bytes([
                        ref_hash[28],
                        ref_hash[29],
                        ref_hash[30],
                        ref_hash[31],
                    ]);
                    if h7s[i] != ref_h7 {
                        return false;
                    }
                }
            }
        }
        MiningArchKind::SimdLane8PrecompEarlyAbort => {
            for chunk in verify_nonces.chunks(8) {
                let mut batch = [0u32; 8];
                for (i, &n) in chunk.iter().enumerate() {
                    batch[i] = n;
                }
                let h7s = precomp.precomp3_h7_lanes::<8>(batch);
                for (i, &nonce) in chunk.iter().enumerate() {
                    let mut h = *template;
                    h.nonce = nonce;
                    let ref_hash = h.pow_hash();
                    let ref_h7 = u32::from_be_bytes([
                        ref_hash[28],
                        ref_hash[29],
                        ref_hash[30],
                        ref_hash[31],
                    ]);
                    if h7s[i] != ref_h7 {
                        return false;
                    }
                }
            }
        }
        MiningArchKind::MultiThreadSimdLane8Bip320 => {
            let n_threads = cfg.threads.max(1).min(8);
            let all_ok = AtomicBool::new(true);
            let per_thread = (verify_nonces.len() + n_threads - 1) / n_threads;
            thread::scope(|s| {
                for (tid, slice) in verify_nonces.chunks(per_thread.max(1)).enumerate() {
                    let ok_ref = &all_ok;
                    let mut hdr_t = *template;
                    if cfg.bip320_roll {
                        hdr_t.version = apply_bip320_version_roll(
                            hdr_t.version,
                            BIP320_VERSION_MASK,
                            (tid as u16).wrapping_mul(0x0137),
                        );
                    }
                    s.spawn(move || {
                        let pre_t = Chunk1Precomp3::from_header(&hdr_t);
                        for chunk in slice.chunks(8) {
                            let mut batch = [0u32; 8];
                            for (i, &n) in chunk.iter().enumerate() {
                                batch[i] = n;
                            }
                            let h7s = pre_t.precomp3_h7_lanes::<8>(batch);
                            for (i, &nonce) in chunk.iter().enumerate() {
                                let mut h = hdr_t;
                                h.nonce = nonce;
                                let ref_hash = h.pow_hash();
                                let ref_h7 = u32::from_be_bytes([
                                    ref_hash[28],
                                    ref_hash[29],
                                    ref_hash[30],
                                    ref_hash[31],
                                ]);
                                if h7s[i] != ref_h7 {
                                    ok_ref.store(false, Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                    });
                }
            });
            if !all_ok.load(Ordering::Relaxed) {
                return false;
            }
        }
        MiningArchKind::MultiThreadSimdLane16Bip320 => {
            let n_threads = cfg.threads.max(1).min(8);
            let all_ok = AtomicBool::new(true);
            let per_thread = (verify_nonces.len() + n_threads - 1) / n_threads;
            thread::scope(|s| {
                for (tid, slice) in verify_nonces.chunks(per_thread.max(1)).enumerate() {
                    let ok_ref = &all_ok;
                    let mut hdr_t = *template;
                    if cfg.bip320_roll {
                        hdr_t.version = apply_bip320_version_roll(
                            hdr_t.version,
                            BIP320_VERSION_MASK,
                            (tid as u16).wrapping_mul(0x0137),
                        );
                    }
                    s.spawn(move || {
                        let pre_t = Chunk1Precomp3::from_header(&hdr_t);
                        for chunk in slice.chunks(16) {
                            let mut batch = [0u32; 16];
                            for (i, &n) in chunk.iter().enumerate() {
                                batch[i] = n;
                            }
                            let h7s = precomp3_h7_16lanes(&pre_t, batch);
                            for (i, &nonce) in chunk.iter().enumerate() {
                                let mut h = hdr_t;
                                h.nonce = nonce;
                                let ref_hash = h.pow_hash();
                                let ref_h7 = u32::from_be_bytes([
                                    ref_hash[28],
                                    ref_hash[29],
                                    ref_hash[30],
                                    ref_hash[31],
                                ]);
                                if h7s[i] != ref_h7 {
                                    ok_ref.store(false, Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                    });
                }
            });
            if !all_ok.load(Ordering::Relaxed) {
                return false;
            }
        }
    }

    // 2. Verify zero false negatives on ALL historical Bitcoin Mainnet blocks!
    for hist in historical_headers {
        let Some((target_top, target_be)) = target_top_u32_and_bytes(hist.bits) else {
            return false;
        };
        let ref_hash = hist.pow_hash();
        let ref_h7 = u32::from_be_bytes([ref_hash[28], ref_hash[29], ref_hash[30], ref_hash[31]]);
        if !hash_meets_target_be(&ref_hash, &target_be) {
            return false;
        }
        let hp = Chunk1Precomp3::from_header(hist);
        let check_h7 = match cfg.kind {
            MiningArchKind::NaiveFull80Scalar => ref_h7,
            MiningArchKind::MidstateScalar => {
                let d = hp.midstate_full_sha256d(hist.nonce);
                if d != ref_hash {
                    return false;
                }
                u32::from_be_bytes([d[28], d[29], d[30], d[31]])
            }
            MiningArchKind::MidstatePrecomp3EarlyAbort | MiningArchKind::NeuralGuidedHybrid => {
                hp.precomp3_h7_scalar(hist.nonce)
            }
            MiningArchKind::SimdLane4PrecompEarlyAbort => {
                let h7s = hp.precomp3_h7_lanes::<4>([
                    hist.nonce.wrapping_sub(1),
                    hist.nonce,
                    hist.nonce.wrapping_add(1),
                    hist.nonce.wrapping_add(2),
                ]);
                h7s[1]
            }
            MiningArchKind::SimdLane8PrecompEarlyAbort
            | MiningArchKind::MultiThreadSimdLane8Bip320 => {
                let h7s = hp.precomp3_h7_lanes::<8>([
                    hist.nonce.wrapping_sub(3),
                    hist.nonce.wrapping_sub(2),
                    hist.nonce.wrapping_sub(1),
                    hist.nonce,
                    hist.nonce.wrapping_add(1),
                    hist.nonce.wrapping_add(2),
                    hist.nonce.wrapping_add(3),
                    hist.nonce.wrapping_add(4),
                ]);
                h7s[3]
            }
            MiningArchKind::MultiThreadSimdLane16Bip320 => {
                let mut batch = [0u32; 16];
                for (i, slot) in batch.iter_mut().enumerate() {
                    *slot = hist.nonce.wrapping_add(i as u32).wrapping_sub(7);
                }
                let h7s = precomp3_h7_16lanes(&hp, batch);
                h7s[7]
            }
        };
        if check_h7 != ref_h7 || check_h7.swap_bytes() > target_top {
            return false;
        }
    }

    true
}

// -----------------------------------------------------------------------------
// Lightweight default NeuralModel & NeatGenome constructor for Hybrid engine
// -----------------------------------------------------------------------------

fn build_default_neural_and_neat(template: &BlockHeader, seed: u64) -> (NeuralModel, NeatGenome) {
    let ds = build_pow_dataset(template, 64, true, 128, seed);
    let mut rng = Rng::new(seed ^ 0xA1B2_C3D4);
    let mut model = NeuralModel::new_seed(
        0,
        BTC_POW_FEATURE_DIM,
        12,
        2,
        Activation::Tanh,
        HyperParams {
            lr: 0.02,
            ..HyperParams::default()
        },
        &mut rng,
    );
    model.norm_mean = ds.norm_mean.clone();
    model.norm_std = ds.norm_std.clone();
    model.class_names = ds.class_names.clone();
    model.train_adam(&ds.train, 6, None);

    let mut tracker = InnovationTracker::new(BTC_POW_FEATURE_DIM + 1);
    let mut genome = NeatGenome::new_minimal(0, BTC_POW_FEATURE_DIM, 1, 0.25, &mut tracker, &mut rng);
    genome.mutate_add_node(&mut tracker, &mut rng);
    genome.mutate_weights(&mut rng);
    (model, genome)
}

#[inline]
fn score_nonce_neural_hybrid(
    template: &BlockHeader,
    nonce: u32,
    model: &NeuralModel,
    genome: &NeatGenome,
) -> f64 {
    let mut cand = *template;
    cand.nonce = nonce;
    let feats = encode_header_nonce_features(&cand);
    let p_model = model
        .predict_raw(&feats)
        .ok()
        .and_then(|p| p.probabilities.get(1).map(|(_, v)| *v))
        .unwrap_or(0.5);
    let p_neat = genome.evaluate(&feats).first().copied().unwrap_or(0.5);
    0.5 * (p_model + p_neat)
}

// -----------------------------------------------------------------------------
// Real Timed Throughput Benchmarking Across All 8 Architectures
// -----------------------------------------------------------------------------

/// Benchmarks a single [`MiningArchConfig`] over a real full 64-round `SHA-256d` workload,
/// collecting exact hashrate, latency, neural overhead %, and energy telemetry.
pub fn benchmark_mining_architecture(
    cfg: &MiningArchConfig,
    template: &BlockHeader,
    hashes_budget: u64,
    naive_hps_ref: Option<f64>,
    model: &NeuralModel,
    genome: &NeatGenome,
    bit_exact_verified: bool,
) -> MiningArchBenchmark {
    let hashes_budget = hashes_budget.min(MAX_BENCH_HASHES);
    let (target_top, target_be) = target_top_u32_and_bytes(template.bits)
        .unwrap_or((0x0000_ffff, [0xff; 32]));
    let stride = cfg.stride_mode;
    let base_nonce = 0x1357_9bdfu32;
    let anchor = 0x2468_ace0u32;

    let snap_start = take_energy_snapshot();
    let wall_start = Instant::now();

    let mut actual_hashes: u64 = 0;
    let mut neural_overhead_pct: f64 = 0.0;
    let mut checksum: u32 = 0;
    let mut hits: u64 = 0;

    match cfg.kind {
        MiningArchKind::NaiveFull80Scalar => {
            let mut hdr = *template;
            let count = hashes_budget.max(64);
            for step in 0..count {
                let nonce = stride.next_nonce(base_nonce, step as u32, anchor);
                hdr.nonce = nonce;
                let h = hdr.pow_hash();
                checksum ^= u32::from_be_bytes([h[28], h[29], h[30], h[31]]);
                if hash_meets_target_be(&h, &target_be) {
                    hits += 1;
                }
            }
            actual_hashes = count;
        }
        MiningArchKind::MidstateScalar => {
            let pre = Chunk1Precomp3::from_header(template);
            let count = hashes_budget.max(64);
            for step in 0..count {
                let nonce = stride.next_nonce(base_nonce, step as u32, anchor);
                let h = pre.midstate_full_sha256d(nonce);
                checksum ^= u32::from_be_bytes([h[28], h[29], h[30], h[31]]);
                if hash_meets_target_be(&h, &target_be) {
                    hits += 1;
                }
            }
            actual_hashes = count;
        }
        MiningArchKind::MidstatePrecomp3EarlyAbort => {
            let pre = Chunk1Precomp3::from_header(template);
            let count = hashes_budget.max(64);
            let mut hdr = *template;
            for step in 0..count {
                let nonce = stride.next_nonce(base_nonce, step as u32, anchor);
                let h7 = pre.precomp3_h7_scalar(nonce);
                checksum ^= h7;
                if h7.swap_bytes() <= target_top {
                    hdr.nonce = nonce;
                    if hash_meets_target_be(&hdr.pow_hash(), &target_be) {
                        hits += 1;
                    }
                }
            }
            actual_hashes = count;
        }
        MiningArchKind::SimdLane4PrecompEarlyAbort => {
            let pre = Chunk1Precomp3::from_header(template);
            let count = align_lane_count(hashes_budget, 4);
            let mut hdr = *template;
            let mut step = 0u64;
            if matches!(stride, StrideMode::Sequential) {
                while step < count {
                    let b = base_nonce.wrapping_add(step as u32);
                    let nonces = [b, b.wrapping_add(1), b.wrapping_add(2), b.wrapping_add(3)];
                    let h7s = pre.precomp3_h7_lanes::<4>(nonces);
                    for lane in 0..4 {
                        checksum ^= h7s[lane];
                        if h7s[lane].swap_bytes() <= target_top {
                            hdr.nonce = nonces[lane];
                            if hash_meets_target_be(&hdr.pow_hash(), &target_be) {
                                hits += 1;
                            }
                        }
                    }
                    step += 4;
                }
            } else {
                while step < count {
                    let nonces = [
                        stride.next_nonce(base_nonce, step as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 1) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 2) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 3) as u32, anchor),
                    ];
                    let h7s = pre.precomp3_h7_lanes::<4>(nonces);
                    for lane in 0..4 {
                        checksum ^= h7s[lane];
                        if h7s[lane].swap_bytes() <= target_top {
                            hdr.nonce = nonces[lane];
                            if hash_meets_target_be(&hdr.pow_hash(), &target_be) {
                                hits += 1;
                            }
                        }
                    }
                    step += 4;
                }
            }
            actual_hashes = count;
        }
        MiningArchKind::SimdLane8PrecompEarlyAbort => {
            let pre = Chunk1Precomp3::from_header(template);
            let count = align_lane_count(hashes_budget, 8);
            let mut hdr = *template;
            let mut step = 0u64;
            if matches!(stride, StrideMode::Sequential) {
                while step < count {
                    let b = base_nonce.wrapping_add(step as u32);
                    let nonces = [
                        b,
                        b.wrapping_add(1),
                        b.wrapping_add(2),
                        b.wrapping_add(3),
                        b.wrapping_add(4),
                        b.wrapping_add(5),
                        b.wrapping_add(6),
                        b.wrapping_add(7),
                    ];
                    let h7s = pre.precomp3_h7_lanes::<8>(nonces);
                    for lane in 0..8 {
                        checksum ^= h7s[lane];
                        if h7s[lane].swap_bytes() <= target_top {
                            hdr.nonce = nonces[lane];
                            if hash_meets_target_be(&hdr.pow_hash(), &target_be) {
                                hits += 1;
                            }
                        }
                    }
                    step += 8;
                }
            } else {
                while step < count {
                    let nonces = [
                        stride.next_nonce(base_nonce, step as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 1) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 2) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 3) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 4) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 5) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 6) as u32, anchor),
                        stride.next_nonce(base_nonce, (step + 7) as u32, anchor),
                    ];
                    let h7s = pre.precomp3_h7_lanes::<8>(nonces);
                    for lane in 0..8 {
                        checksum ^= h7s[lane];
                        if h7s[lane].swap_bytes() <= target_top {
                            hdr.nonce = nonces[lane];
                            if hash_meets_target_be(&hdr.pow_hash(), &target_be) {
                                hits += 1;
                            }
                        }
                    }
                    step += 8;
                }
            }
            actual_hashes = count;
        }
        MiningArchKind::MultiThreadSimdLane8Bip320 => {
            let n_threads = cfg.threads.max(1);
            // Scale total budget mildly so thread spawn overhead is well amortized (overflow-safe)
            let per_thread = compute_per_thread_lanes8(hashes_budget, n_threads);
            let total_done = AtomicU64::new(0);
            let total_hits = AtomicU64::new(0);
            let xor_acc = AtomicU64::new(0);
            let bip320 = cfg.bip320_roll;

            let thread_stride = u32::MAX / (n_threads as u32).max(1);
            thread::scope(|s| {
                for tid in 0..n_threads {
                    let total_done_ref = &total_done;
                    let total_hits_ref = &total_hits;
                    let xor_acc_ref = &xor_acc;
                    let mut hdr_t = *template;
                    if bip320 {
                        hdr_t.version = apply_bip320_version_roll(
                            hdr_t.version,
                            BIP320_VERSION_MASK,
                            (tid as u16).wrapping_add(1),
                        );
                    }
                    let t_base = base_nonce.wrapping_add((tid as u32).wrapping_mul(thread_stride));
                    s.spawn(move || {
                        let pre = Chunk1Precomp3::from_header(&hdr_t);
                        let mut local_xor = 0u32;
                        let mut local_hits = 0u64;
                        let mut step = 0u64;
                        if matches!(stride, StrideMode::Sequential) {
                            while step < per_thread {
                                let b = t_base.wrapping_add(step as u32);
                                let nonces = [
                                    b,
                                    b.wrapping_add(1),
                                    b.wrapping_add(2),
                                    b.wrapping_add(3),
                                    b.wrapping_add(4),
                                    b.wrapping_add(5),
                                    b.wrapping_add(6),
                                    b.wrapping_add(7),
                                ];
                                let h7s = pre.precomp3_h7_lanes::<8>(nonces);
                                for lane in 0..8 {
                                    local_xor ^= h7s[lane];
                                    if h7s[lane].swap_bytes() <= target_top {
                                        hdr_t.nonce = nonces[lane];
                                        if hash_meets_target_be(&hdr_t.pow_hash(), &target_be) {
                                            local_hits += 1;
                                        }
                                    }
                                }
                                step += 8;
                            }
                        } else {
                            while step < per_thread {
                                let nonces = [
                                    stride.next_nonce(t_base, step as u32, anchor),
                                    stride.next_nonce(t_base, (step + 1) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 2) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 3) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 4) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 5) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 6) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 7) as u32, anchor),
                                ];
                                let h7s = pre.precomp3_h7_lanes::<8>(nonces);
                                for lane in 0..8 {
                                    local_xor ^= h7s[lane];
                                    if h7s[lane].swap_bytes() <= target_top {
                                        hdr_t.nonce = nonces[lane];
                                        if hash_meets_target_be(&hdr_t.pow_hash(), &target_be) {
                                            local_hits += 1;
                                        }
                                    }
                                }
                                step += 8;
                            }
                        }
                        total_done_ref.fetch_add(per_thread, Ordering::Relaxed);
                        total_hits_ref.fetch_add(local_hits, Ordering::Relaxed);
                        xor_acc_ref.fetch_xor(local_xor as u64, Ordering::Relaxed);
                    });
                }
            });
            actual_hashes = total_done.load(Ordering::Relaxed);
            hits = total_hits.load(Ordering::Relaxed);
            checksum = xor_acc.load(Ordering::Relaxed) as u32;
        }
        MiningArchKind::MultiThreadSimdLane16Bip320 => {
            let n_threads = cfg.threads.max(1);
            let per_thread = compute_per_thread_lanes16(hashes_budget, n_threads);
            let total_done = AtomicU64::new(0);
            let total_hits = AtomicU64::new(0);
            let xor_acc = AtomicU64::new(0);
            let never_stale = AtomicBool::new(false);
            let bip320 = cfg.bip320_roll;

            let thread_stride = u32::MAX / (n_threads as u32).max(1);
            thread::scope(|s| {
                for tid in 0..n_threads {
                    let total_done_ref = &total_done;
                    let total_hits_ref = &total_hits;
                    let xor_acc_ref = &xor_acc;
                    let stale_ref = &never_stale;
                    let mut hdr_t = *template;
                    if bip320 {
                        hdr_t.version = apply_bip320_version_roll(
                            hdr_t.version,
                            BIP320_VERSION_MASK,
                            (tid as u16).wrapping_add(1),
                        );
                    }
                    let t_base = base_nonce.wrapping_add((tid as u32).wrapping_mul(thread_stride));
                    s.spawn(move || {
                        if matches!(stride, StrideMode::Sequential) {
                            let res = mine_16lane_bip320_chunk(
                                &hdr_t,
                                t_base,
                                per_thread,
                                &target_be,
                                Some(&target_be),
                                stale_ref,
                            );
                            total_done_ref.fetch_add(res.hashes_done, Ordering::Relaxed);
                            total_hits_ref
                                .fetch_add(res.candidates.len() as u64, Ordering::Relaxed);
                            xor_acc_ref.fetch_xor(res.checksum as u64, Ordering::Relaxed);
                        } else {
                            let pre = Chunk1Precomp3::from_header(&hdr_t);
                            let mut local_xor = 0u32;
                            let mut local_hits = 0u64;
                            let mut step = 0u64;
                            while step < per_thread {
                                let mut nonces = [0u32; 16];
                                for lane in 0..16 {
                                    nonces[lane] = stride.next_nonce(
                                        t_base,
                                        (step + lane as u64) as u32,
                                        anchor,
                                    );
                                }
                                let h7s = precomp3_h7_16lanes(&pre, nonces);
                                for lane in 0..16 {
                                    local_xor ^= h7s[lane];
                                    if h7s[lane].swap_bytes() <= target_top {
                                        hdr_t.nonce = nonces[lane];
                                        if hash_meets_target_be(&hdr_t.pow_hash(), &target_be) {
                                            local_hits += 1;
                                        }
                                    }
                                }
                                step += 16;
                            }
                            total_done_ref.fetch_add(per_thread, Ordering::Relaxed);
                            total_hits_ref.fetch_add(local_hits, Ordering::Relaxed);
                            xor_acc_ref.fetch_xor(local_xor as u64, Ordering::Relaxed);
                        }
                    });
                }
            });
            actual_hashes = total_done.load(Ordering::Relaxed);
            hits = total_hits.load(Ordering::Relaxed);
            checksum = xor_acc.load(Ordering::Relaxed) as u32;
        }
        MiningArchKind::NeuralGuidedHybrid => {
            let pre = Chunk1Precomp3::from_header(template);
            let batch_sz = cfg.batch_size.clamp(8, 128);
            let ratio = cfg.neural_filter_ratio.clamp(0.125, 1.0);
            let top_k = ((batch_sz as f64) * ratio).round().max(1.0) as usize;
            // Cap wall time to ~180ms while evaluating at least 128 real hashed nonces
            let max_hashes = hashes_budget.min(2_048).max(128);
            let mut neural_ns: u128 = 0;
            let mut crypto_ns: u128 = 0;
            let mut step = 0u32;
            let mut hdr = *template;
            let mut ranked: Vec<(u32, f64)> = Vec::with_capacity(batch_sz);

            while actual_hashes < max_hashes {
                let n_start = Instant::now();
                ranked.clear();
                for _ in 0..batch_sz {
                    let nonce = stride.next_nonce(base_nonce, step, anchor);
                    step = step.wrapping_add(1);
                    let score = score_nonce_neural_hybrid(template, nonce, model, genome);
                    ranked.push((nonce, score));
                }
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                neural_ns += n_start.elapsed().as_nanos();

                let c_start = Instant::now();
                for &(nonce, _) in ranked.iter().take(top_k) {
                    let h7 = pre.precomp3_h7_scalar(nonce);
                    checksum ^= h7;
                    if h7.swap_bytes() <= target_top {
                        hdr.nonce = nonce;
                        if hash_meets_target_be(&hdr.pow_hash(), &target_be) {
                            hits += 1;
                        }
                    }
                    actual_hashes += 1;
                    if actual_hashes >= max_hashes {
                        break;
                    }
                }
                crypto_ns += c_start.elapsed().as_nanos();

                if actual_hashes >= 128 && wall_start.elapsed().as_millis() >= 180 {
                    break;
                }
            }
            let total_measured = (neural_ns + crypto_ns).max(1);
            neural_overhead_pct = (neural_ns as f64 / total_measured as f64) * 100.0;
        }
    }

    black_box((checksum, hits));

    let elapsed_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
    let elapsed_ms = elapsed_secs * 1000.0;
    let snap_end = take_energy_snapshot();

    let active_threads = match cfg.kind {
        MiningArchKind::MultiThreadSimdLane8Bip320
        | MiningArchKind::MultiThreadSimdLane16Bip320 => cfg.threads.max(1),
        _ => 1,
    };
    let energy = finalize_energy_measurement(snap_start, snap_end, elapsed_ms, actual_hashes, active_threads);

    let hashrate_hps = actual_hashes as f64 / elapsed_secs;
    let ns_per_hash = (elapsed_secs * 1e9) / (actual_hashes.max(1) as f64);
    let speedup_vs_naive = match naive_hps_ref {
        Some(naive) if naive > 0.0 => hashrate_hps / naive,
        _ => 1.0,
    };

    MiningArchBenchmark {
        config: cfg.clone(),
        bit_exact_verified,
        hashes_tested: actual_hashes,
        elapsed_ms,
        hashrate_hps,
        speedup_vs_naive,
        ns_per_hash,
        neural_overhead_pct,
        energy,
    }
}

// -----------------------------------------------------------------------------
// Real Verified Block Discovery (Winner vs. Naive Baseline)
// -----------------------------------------------------------------------------

struct MinedOutcome {
    header: BlockHeader,
    extra_nonce2: u64,
    hashes: u64,
    elapsed_ms: f64,
}

fn mine_stratum_job_with_config(
    job: &StratumJob,
    cfg: &MiningArchConfig,
    difficulty_bits: u32,
    start_nonce: u32,
) -> MinedOutcome {
    let (target_top, target_be) = target_top_u32_and_bytes(job.bits)
        .expect("StratumJob bits must decode to valid target");
    let stride = cfg.stride_mode;
    let anchor = start_nonce ^ 0x5a5a_a5a5;
    let t0 = Instant::now();

    match cfg.kind {
        MiningArchKind::MultiThreadSimdLane8Bip320 => {
            let n_threads = cfg.threads.max(1);
            let found = AtomicBool::new(false);
            let total_hashes = AtomicU64::new(0);
            let winner_slot: Mutex<Option<(BlockHeader, u64)>> = Mutex::new(None);
            let bip320 = cfg.bip320_roll;

            let thread_stride = u32::MAX / (n_threads as u32).max(1);
            thread::scope(|s| {
                for tid in 0..n_threads {
                    let found_ref = &found;
                    let hashes_ref = &total_hashes;
                    let slot_ref = &winner_slot;
                    let en2 = if bip320 { 0u64 } else { tid as u64 };
                    let vroll = if bip320 { tid as u16 } else { 0u16 };
                    let mut hdr_t = job.build_header(en2, 0, vroll, 0);
                    let pre = Chunk1Precomp3::from_header(&hdr_t);
                    let t_base = start_nonce.wrapping_add((tid as u32).wrapping_mul(thread_stride));

                    s.spawn(move || {
                        let mut step = 0u64;
                        let mut local_hashes = 0u64;
                        while !found_ref.load(Ordering::Relaxed) {
                            let nonces = if matches!(stride, StrideMode::Sequential) {
                                let b = t_base.wrapping_add(step as u32);
                                [
                                    b,
                                    b.wrapping_add(1),
                                    b.wrapping_add(2),
                                    b.wrapping_add(3),
                                    b.wrapping_add(4),
                                    b.wrapping_add(5),
                                    b.wrapping_add(6),
                                    b.wrapping_add(7),
                                ]
                            } else {
                                [
                                    stride.next_nonce(t_base, step as u32, anchor),
                                    stride.next_nonce(t_base, (step + 1) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 2) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 3) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 4) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 5) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 6) as u32, anchor),
                                    stride.next_nonce(t_base, (step + 7) as u32, anchor),
                                ]
                            };
                            let h7s = pre.precomp3_h7_lanes::<8>(nonces);
                            for lane in 0..8 {
                                local_hashes += 1;
                                if h7s[lane].swap_bytes() <= target_top {
                                    hdr_t.nonce = nonces[lane];
                                    let full = hdr_t.pow_hash();
                                    if BlockHeader::leading_zero_bits_display(&full) >= difficulty_bits
                                        && hash_meets_target_be(&full, &target_be)
                                    {
                                        if !found_ref.swap(true, Ordering::AcqRel) {
                                            if let Ok(mut guard) = slot_ref.lock() {
                                                *guard = Some((hdr_t, en2));
                                            }
                                        }
                                        hashes_ref.fetch_add(local_hashes, Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                            step += 8;
                        }
                        hashes_ref.fetch_add(local_hashes, Ordering::Relaxed);
                    });
                }
            });

            let elapsed_ms = t0.elapsed().as_secs_f64().max(1e-9) * 1000.0;
            let (header, extra_nonce2) = winner_slot
                .into_inner()
                .ok()
                .flatten()
                .expect("multi-threaded mining loop must locate a valid nonce");
            MinedOutcome {
                header,
                extra_nonce2,
                hashes: total_hashes.load(Ordering::Relaxed).max(1),
                elapsed_ms,
            }
        }
        MiningArchKind::MultiThreadSimdLane16Bip320 => {
            let n_threads = cfg.threads.max(1);
            let found = AtomicBool::new(false);
            let total_hashes = AtomicU64::new(0);
            let winner_slot: Mutex<Option<(BlockHeader, u64)>> = Mutex::new(None);
            let bip320 = cfg.bip320_roll;
            let thread_stride = u32::MAX / (n_threads as u32).max(1);

            thread::scope(|s| {
                for tid in 0..n_threads {
                    let found_ref = &found;
                    let hashes_ref = &total_hashes;
                    let slot_ref = &winner_slot;
                    let en2 = if bip320 { 0u64 } else { tid as u64 };
                    let vroll = if bip320 { tid as u16 } else { 0u16 };
                    let mut hdr_t = job.build_header(en2, 0, vroll, 0);
                    let pre = Chunk1Precomp3::from_header(&hdr_t);
                    let t_base = start_nonce.wrapping_add((tid as u32).wrapping_mul(thread_stride));

                    s.spawn(move || {
                        let mut step = 0u64;
                        let mut local_hashes = 0u64;
                        while !found_ref.load(Ordering::Relaxed) {
                            let nonces = if matches!(stride, StrideMode::Sequential) {
                                let b = t_base.wrapping_add(step as u32);
                                [
                                    b,
                                    b.wrapping_add(1),
                                    b.wrapping_add(2),
                                    b.wrapping_add(3),
                                    b.wrapping_add(4),
                                    b.wrapping_add(5),
                                    b.wrapping_add(6),
                                    b.wrapping_add(7),
                                    b.wrapping_add(8),
                                    b.wrapping_add(9),
                                    b.wrapping_add(10),
                                    b.wrapping_add(11),
                                    b.wrapping_add(12),
                                    b.wrapping_add(13),
                                    b.wrapping_add(14),
                                    b.wrapping_add(15),
                                ]
                            } else {
                                let mut arr = [0u32; 16];
                                for lane in 0..16 {
                                    arr[lane] = stride.next_nonce(
                                        t_base,
                                        (step + lane as u64) as u32,
                                        anchor,
                                    );
                                }
                                arr
                            };
                            let h7s = precomp3_h7_16lanes(&pre, nonces);
                            for lane in 0..16 {
                                local_hashes += 1;
                                if h7s[lane].swap_bytes() <= target_top {
                                    let full = pre.midstate_full_sha256d(nonces[lane]);
                                    if BlockHeader::leading_zero_bits_display(&full)
                                        >= difficulty_bits
                                        && hash_meets_target_be(&full, &target_be)
                                    {
                                        hdr_t.nonce = nonces[lane];
                                        if !found_ref.swap(true, Ordering::AcqRel) {
                                            if let Ok(mut guard) = slot_ref.lock() {
                                                *guard = Some((hdr_t, en2));
                                            }
                                        }
                                        hashes_ref.fetch_add(local_hashes, Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                            step += 16;
                        }
                        hashes_ref.fetch_add(local_hashes, Ordering::Relaxed);
                    });
                }
            });

            let elapsed_ms = t0.elapsed().as_secs_f64().max(1e-9) * 1000.0;
            let (header, extra_nonce2) = winner_slot
                .into_inner()
                .ok()
                .flatten()
                .expect("multi-threaded 16-lane mining loop must locate a valid nonce");
            MinedOutcome {
                header,
                extra_nonce2,
                hashes: total_hashes.load(Ordering::Relaxed).max(1),
                elapsed_ms,
            }
        }
        MiningArchKind::SimdLane8PrecompEarlyAbort => {
            let mut hdr = job.build_header(0, 0, 0, 0);
            let pre = Chunk1Precomp3::from_header(&hdr);
            let mut step = 0u64;
            let mut hashes = 0u64;
            loop {
                let nonces = if matches!(stride, StrideMode::Sequential) {
                    let b = start_nonce.wrapping_add(step as u32);
                    [
                        b,
                        b.wrapping_add(1),
                        b.wrapping_add(2),
                        b.wrapping_add(3),
                        b.wrapping_add(4),
                        b.wrapping_add(5),
                        b.wrapping_add(6),
                        b.wrapping_add(7),
                    ]
                } else {
                    [
                        stride.next_nonce(start_nonce, step as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 1) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 2) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 3) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 4) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 5) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 6) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 7) as u32, anchor),
                    ]
                };
                let h7s = pre.precomp3_h7_lanes::<8>(nonces);
                for lane in 0..8 {
                    hashes += 1;
                    if h7s[lane].swap_bytes() <= target_top {
                        hdr.nonce = nonces[lane];
                        let full = hdr.pow_hash();
                        if BlockHeader::leading_zero_bits_display(&full) >= difficulty_bits
                            && hash_meets_target_be(&full, &target_be)
                        {
                            return MinedOutcome {
                                header: hdr,
                                extra_nonce2: 0,
                                hashes,
                                elapsed_ms: t0.elapsed().as_secs_f64().max(1e-9) * 1000.0,
                            };
                        }
                    }
                }
                step += 8;
            }
        }
        MiningArchKind::SimdLane4PrecompEarlyAbort => {
            let mut hdr = job.build_header(0, 0, 0, 0);
            let pre = Chunk1Precomp3::from_header(&hdr);
            let mut step = 0u64;
            let mut hashes = 0u64;
            loop {
                let nonces = if matches!(stride, StrideMode::Sequential) {
                    let b = start_nonce.wrapping_add(step as u32);
                    [b, b.wrapping_add(1), b.wrapping_add(2), b.wrapping_add(3)]
                } else {
                    [
                        stride.next_nonce(start_nonce, step as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 1) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 2) as u32, anchor),
                        stride.next_nonce(start_nonce, (step + 3) as u32, anchor),
                    ]
                };
                let h7s = pre.precomp3_h7_lanes::<4>(nonces);
                for lane in 0..4 {
                    hashes += 1;
                    if h7s[lane].swap_bytes() <= target_top {
                        hdr.nonce = nonces[lane];
                        let full = hdr.pow_hash();
                        if BlockHeader::leading_zero_bits_display(&full) >= difficulty_bits
                            && hash_meets_target_be(&full, &target_be)
                        {
                            return MinedOutcome {
                                header: hdr,
                                extra_nonce2: 0,
                                hashes,
                                elapsed_ms: t0.elapsed().as_secs_f64().max(1e-9) * 1000.0,
                            };
                        }
                    }
                }
                step += 4;
            }
        }
        MiningArchKind::MidstatePrecomp3EarlyAbort | MiningArchKind::NeuralGuidedHybrid => {
            let mut hdr = job.build_header(0, 0, 0, 0);
            let pre = Chunk1Precomp3::from_header(&hdr);
            let mut step = 0u32;
            let mut hashes = 0u64;
            loop {
                let nonce = stride.next_nonce(start_nonce, step, anchor);
                step = step.wrapping_add(1);
                hashes += 1;
                let h7 = pre.precomp3_h7_scalar(nonce);
                if h7.swap_bytes() <= target_top {
                    hdr.nonce = nonce;
                    let full = hdr.pow_hash();
                    if BlockHeader::leading_zero_bits_display(&full) >= difficulty_bits
                        && hash_meets_target_be(&full, &target_be)
                    {
                        return MinedOutcome {
                            header: hdr,
                            extra_nonce2: 0,
                            hashes,
                            elapsed_ms: t0.elapsed().as_secs_f64().max(1e-9) * 1000.0,
                        };
                    }
                }
            }
        }
        MiningArchKind::MidstateScalar => {
            let mut hdr = job.build_header(0, 0, 0, 0);
            let pre = Chunk1Precomp3::from_header(&hdr);
            let mut step = 0u32;
            let mut hashes = 0u64;
            loop {
                let nonce = stride.next_nonce(start_nonce, step, anchor);
                step = step.wrapping_add(1);
                hashes += 1;
                let full = pre.midstate_full_sha256d(nonce);
                if BlockHeader::leading_zero_bits_display(&full) >= difficulty_bits
                    && hash_meets_target_be(&full, &target_be)
                {
                    hdr.nonce = nonce;
                    return MinedOutcome {
                        header: hdr,
                        extra_nonce2: 0,
                        hashes,
                        elapsed_ms: t0.elapsed().as_secs_f64().max(1e-9) * 1000.0,
                    };
                }
            }
        }
        MiningArchKind::NaiveFull80Scalar => {
            let mut hdr = job.build_header(0, 0, 0, 0);
            let mut step = 0u32;
            let mut hashes = 0u64;
            loop {
                let nonce = stride.next_nonce(start_nonce, step, anchor);
                step = step.wrapping_add(1);
                hashes += 1;
                hdr.nonce = nonce;
                let full = hdr.pow_hash();
                if BlockHeader::leading_zero_bits_display(&full) >= difficulty_bits
                    && hash_meets_target_be(&full, &target_be)
                {
                    return MinedOutcome {
                        header: hdr,
                        extra_nonce2: 0,
                        hashes,
                        elapsed_ms: t0.elapsed().as_secs_f64().max(1e-9) * 1000.0,
                    };
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Autonomous Evolutionary Mining Architecture Search
// -----------------------------------------------------------------------------

fn canonical_baseline_configs(threads: usize) -> Vec<MiningArchConfig> {
    let t = threads.max(1);
    vec![
        MiningArchConfig {
            id: 0,
            name: "baseline_naive_full80_scalar".to_string(),
            kind: MiningArchKind::NaiveFull80Scalar,
            stride_mode: StrideMode::Sequential,
            batch_size: 1,
            threads: 1,
            bip320_roll: false,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 1,
            name: "baseline_midstate_scalar".to_string(),
            kind: MiningArchKind::MidstateScalar,
            stride_mode: StrideMode::Sequential,
            batch_size: 1,
            threads: 1,
            bip320_roll: false,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 2,
            name: "baseline_midstate_precomp3_early_abort".to_string(),
            kind: MiningArchKind::MidstatePrecomp3EarlyAbort,
            stride_mode: StrideMode::Sequential,
            batch_size: 1,
            threads: 1,
            bip320_roll: false,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 3,
            name: "baseline_simd_lane4_precomp_early_abort".to_string(),
            kind: MiningArchKind::SimdLane4PrecompEarlyAbort,
            stride_mode: StrideMode::Sequential,
            batch_size: 4,
            threads: 1,
            bip320_roll: false,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 4,
            name: "baseline_simd_lane8_precomp_early_abort".to_string(),
            kind: MiningArchKind::SimdLane8PrecompEarlyAbort,
            stride_mode: StrideMode::Sequential,
            batch_size: 8,
            threads: 1,
            bip320_roll: false,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 5,
            name: format!("baseline_mt{t}_simd_lane8_bip320"),
            kind: MiningArchKind::MultiThreadSimdLane8Bip320,
            stride_mode: StrideMode::Sequential,
            batch_size: 8 * t,
            threads: t,
            bip320_roll: true,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 6,
            name: format!("baseline_mt{t}_simd_lane16_bip320"),
            kind: MiningArchKind::MultiThreadSimdLane16Bip320,
            stride_mode: StrideMode::Sequential,
            batch_size: 16 * t,
            threads: t,
            bip320_roll: true,
            neural_filter_ratio: 1.0,
        },
        MiningArchConfig {
            id: 7,
            name: "baseline_neural_guided_hybrid".to_string(),
            kind: MiningArchKind::NeuralGuidedHybrid,
            stride_mode: StrideMode::GoldenRatioStride,
            batch_size: 32,
            threads: 1,
            bip320_roll: false,
            neural_filter_ratio: 0.25,
        },
    ]
}

fn mutate_arch_config(
    parent: &MiningArchConfig,
    child_id: usize,
    max_threads: usize,
    rng: &mut Rng,
) -> (MiningArchConfig, String) {
    let mut child = parent.clone();
    child.id = child_id;

    let strides = StrideMode::all();
    let mutation_choice = rng.usize_range(5);
    let desc = match mutation_choice {
        0 => {
            // Mutate stride mode
            let new_stride = strides[rng.usize_range(strides.len())];
            child.stride_mode = new_stride;
            format!("stride->{:?}", new_stride)
        }
        1 => {
            // Mutate thread count & multi-thread SIMD engine (8-lane or 16-lane)
            let choices = [1, max_threads.max(1), (max_threads * 2).min(8).max(1)];
            let new_t = choices[rng.usize_range(choices.len())];
            child.threads = new_t;
            if new_t > 1 {
                if rng.next_f64() < 0.55 {
                    child.kind = MiningArchKind::MultiThreadSimdLane16Bip320;
                    child.batch_size = 16 * new_t;
                } else {
                    child.kind = MiningArchKind::MultiThreadSimdLane8Bip320;
                    child.batch_size = 8 * new_t;
                }
            } else {
                child.kind = if rng.next_f64() < 0.5 {
                    MiningArchKind::SimdLane8PrecompEarlyAbort
                } else {
                    MiningArchKind::SimdLane4PrecompEarlyAbort
                };
                child.batch_size = if matches!(child.kind, MiningArchKind::SimdLane8PrecompEarlyAbort) {
                    8
                } else {
                    4
                };
            }
            format!("threads->{new_t},kind->{}", child.kind.name())
        }
        2 => {
            // Toggle BIP-320 version rolling on multi-thread SIMD (8-lane or 16-lane)
            child.kind = if rng.next_f64() < 0.55 {
                MiningArchKind::MultiThreadSimdLane16Bip320
            } else {
                MiningArchKind::MultiThreadSimdLane8Bip320
            };
            child.threads = max_threads.max(1);
            child.bip320_roll = !child.bip320_roll;
            child.batch_size = if matches!(child.kind, MiningArchKind::MultiThreadSimdLane16Bip320) {
                16 * child.threads
            } else {
                8 * child.threads
            };
            format!("kind->{},bip320_roll->{}", child.kind.name(), child.bip320_roll)
        }
        3 => {
            // Switch between Lane4 / Lane8 / MultiThreadLane8 / MultiThreadLane16 keeping fast stride
            let fast_kinds = [
                MiningArchKind::SimdLane4PrecompEarlyAbort,
                MiningArchKind::SimdLane8PrecompEarlyAbort,
                MiningArchKind::MultiThreadSimdLane8Bip320,
                MiningArchKind::MultiThreadSimdLane16Bip320,
            ];
            let k = fast_kinds[rng.usize_range(fast_kinds.len())];
            child.kind = k;
            child.threads = if matches!(
                k,
                MiningArchKind::MultiThreadSimdLane8Bip320
                    | MiningArchKind::MultiThreadSimdLane16Bip320
            ) {
                max_threads.max(1)
            } else {
                1
            };
            child.batch_size = match k {
                MiningArchKind::MultiThreadSimdLane16Bip320 => 16 * child.threads,
                MiningArchKind::MultiThreadSimdLane8Bip320 => 8 * child.threads,
                MiningArchKind::SimdLane8PrecompEarlyAbort => 8,
                _ => 4,
            };
            child.stride_mode = if rng.next_f64() < 0.65 {
                StrideMode::Sequential
            } else {
                StrideMode::GoldenRatioStride
            };
            format!("kind->{},stride->{}", k.name(), child.stride_mode.name())
        }
        _ => {
            // Hybrid exploration: test batch_size & stride on current top architecture
            let new_stride = if rng.next_f64() < 0.5 {
                StrideMode::Sequential
            } else {
                strides[rng.usize_range(strides.len())]
            };
            child.stride_mode = new_stride;
            child.bip320_roll = rng.next_f64() < 0.5;
            format!(
                "combo(stride={},bip320={})",
                child.stride_mode.name(),
                child.bip320_roll
            )
        }
    };

    child.name = format!(
        "evolved_gen{}_{}_{}_t{}",
        child_id,
        child.kind.name().to_ascii_lowercase(),
        child.stride_mode.name().to_ascii_lowercase(),
        child.threads
    );
    (child, desc)
}

/// Runs the autonomous Bitcoin Mainnet compatibility + full 64-round `SHA-256d` computational
/// architecture evolution pipeline using self-contained default `NeuralModel` and `NeatGenome`.
pub fn evolve_btc_mining_architectures(cfg: &BtcArchEvolveConfig) -> BtcMiningShootoutReport {
    evolve_btc_mining_architectures_with_models(cfg, None, None)
}

/// Runs the autonomous full 64-round `SHA-256d` computational architecture evolution shootout
/// with optional pre-trained `NeuralModel` and `NeatGenome` for the `NeuralGuidedHybrid` engine.
pub fn evolve_btc_mining_architectures_with_models(
    cfg: &BtcArchEvolveConfig,
    neural_model: Option<&NeuralModel>,
    neat_genome: Option<&NeatGenome>,
) -> BtcMiningShootoutReport {
    let total_start = Instant::now();
    let diff_bits = cfg.difficulty_bits.clamp(8, 20);
    let num_blocks = clamp_num_blocks(cfg.num_blocks);
    let threads = cfg.threads.clamp(1, 64);
    let bench_hashes = clamp_bench_hashes(cfg.bench_hashes);

    // 1. Canonical Bitcoin Mainnet historical verification (all 4 blocks spanning 2009..2024)
    let mainnet_verification = verify_mainnet_historical_blocks();
    let historical_headers: Vec<BlockHeader> = MAINNET_HISTORICAL_BLOCKS
        .iter()
        .filter_map(|v| parse_header_from_hex(v.header_hex).ok())
        .collect();

    // 2. Deterministic verification nonce suite (64 randomized nonces + boundary nonces)
    let mut rng = Rng::new(cfg.seed ^ 0xB7C2_0260);
    let mut verify_nonces: Vec<u32> = vec![0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff];
    while verify_nonces.len() < 72 {
        verify_nonces.push((rng.next_u64() & 0xffff_ffff) as u32);
    }

    let bench_bits = compact_bits_for_leading_zeros(diff_bits.max(16));
    let bench_job = StratumJob::from_template(840_001, bench_bits, cfg.seed);
    let bench_template = bench_job.build_header(0, 0, 0, 0);

    // Prepare NeuralModel & NeatGenome for NeuralGuidedHybrid
    let owned_models = if neural_model.is_none() || neat_genome.is_none() {
        Some(build_default_neural_and_neat(&bench_template, cfg.seed))
    } else {
        None
    };
    let model_ref = neural_model.unwrap_or_else(|| &owned_models.as_ref().unwrap().0);
    let genome_ref = neat_genome.unwrap_or_else(|| &owned_models.as_ref().unwrap().1);

    // 3. Evaluate & verify all 8 canonical baseline architectures
    let baselines_cfg = canonical_baseline_configs(threads);
    let mut baseline_benchmarks: Vec<MiningArchBenchmark> = Vec::with_capacity(baselines_cfg.len());
    let mut all_engines_bit_exact = true;
    let mut naive_hps: Option<f64> = None;

    for bcfg in &baselines_cfg {
        let verified =
            verify_engine_bit_exact(bcfg, &bench_template, &verify_nonces, &historical_headers);
        if !verified {
            all_engines_bit_exact = false;
        }
        let bm = benchmark_mining_architecture(
            bcfg,
            &bench_template,
            bench_hashes,
            naive_hps,
            model_ref,
            genome_ref,
            verified,
        );
        if matches!(bcfg.kind, MiningArchKind::NaiveFull80Scalar) {
            naive_hps = Some(bm.hashrate_hps);
        }
        baseline_benchmarks.push(bm);
    }

    let naive_baseline = baseline_benchmarks[0].clone();
    let neural_hybrid_benchmark = baseline_benchmarks
        .iter()
        .find(|b| matches!(b.config.kind, MiningArchKind::NeuralGuidedHybrid))
        .cloned()
        .unwrap_or_else(|| naive_baseline.clone());

    // Maintain archive of Tier-0-verified candidates sorted by hashrate
    let mut archive: Vec<MiningArchBenchmark> = baseline_benchmarks
        .iter()
        .filter(|b| b.bit_exact_verified)
        .cloned()
        .collect();
    archive.sort_by(|a, b| {
        b.hashrate_hps
            .partial_cmp(&a.hashrate_hps)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 4. Autonomous Evolutionary Search across `cfg.iters` generations
    let mut evolved_benchmarks = Vec::with_capacity(cfg.iters);
    let mut evolution_log = Vec::with_capacity(cfg.iters);
    let mut next_id = baselines_cfg.len();

    for gen in 0..cfg.iters {
        if archive.is_empty() {
            break;
        }
        let best_hps_before = archive.first().map_or(0.0, |b| b.hashrate_hps);
        // Elitist + exploration parent pick from top 3 verified architectures
        let top_k = archive.len().min(3).max(1);
        let parent_idx = if rng.next_f64() < 0.65 {
            0
        } else {
            rng.usize_range(top_k)
        };
        let parent = &archive[parent_idx].config;
        let (child_cfg, mutation_desc) = mutate_arch_config(parent, next_id, threads, &mut rng);
        next_id += 1;

        let verified = verify_engine_bit_exact(
            &child_cfg,
            &bench_template,
            &verify_nonces,
            &historical_headers,
        );
        if !verified {
            all_engines_bit_exact = false;
            evolution_log.push(EvolutionStepLog {
                generation: gen + 1,
                parent_id: parent.id,
                child_id: child_cfg.id,
                mutation_desc,
                bit_exact_verified: false,
                hashrate_hps: 0.0,
                speedup_vs_naive: 0.0,
                improved_best: false,
            });
            continue;
        }

        let bm = benchmark_mining_architecture(
            &child_cfg,
            &bench_template,
            bench_hashes,
            Some(naive_baseline.hashrate_hps),
            model_ref,
            genome_ref,
            verified,
        );
        let improved = bm.hashrate_hps > best_hps_before;
        evolution_log.push(EvolutionStepLog {
            generation: gen + 1,
            parent_id: parent.id,
            child_id: child_cfg.id,
            mutation_desc,
            bit_exact_verified: true,
            hashrate_hps: bm.hashrate_hps,
            speedup_vs_naive: bm.speedup_vs_naive,
            improved_best: improved,
        });
        archive.push(bm.clone());
        archive.sort_by(|a, b| {
            b.hashrate_hps
                .partial_cmp(&a.hashrate_hps)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        evolved_benchmarks.push(bm);
    }

    let winner = archive
        .first()
        .cloned()
        .unwrap_or_else(|| naive_baseline.clone());

    // 5. Real Verified High-Difficulty Regtest Block Discovery: Winner vs. Naive Baseline
    let mine_bits = compact_bits_for_leading_zeros(diff_bits);
    let mut mined_blocks = Vec::with_capacity(num_blocks);
    for idx in 0..num_blocks {
        let height = 840_001 + idx as u32;
        let job = StratumJob::from_template(height, mine_bits, cfg.seed.wrapping_add(idx as u64));
        let start_nonce = (cfg.seed as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(height.wrapping_mul(1_000_003));

        let win_out = mine_stratum_job_with_config(&job, &winner.config, diff_bits, start_nonce);
        let naive_out =
            mine_stratum_job_with_config(&job, &naive_baseline.config, diff_bits, start_nonce);

        // Strict independent Tier-0 verification of both discovered blocks
        let win_hash = win_out.header.pow_hash();
        let win_lz = BlockHeader::leading_zero_bits_display(&win_hash);
        let win_meets = win_out.header.meets_compact_target();
        let win_cb = job.build_coinbase_tx(win_out.extra_nonce2);
        let win_vbits = if winner.config.bip320_roll {
            Some(win_out.header.version & BIP320_VERSION_MASK)
        } else {
            None
        };
        let win_submit_json = job.format_mining_submit(
            "swarm_sort_v2.carbon",
            win_out.extra_nonce2,
            win_out.header.timestamp,
            win_out.header.nonce,
            win_vbits,
        );
        let win_submitblock_hex = format_submitblock_hex(&win_out.header, &win_cb);

        let naive_hash = naive_out.header.pow_hash();
        let win_hps = win_out.hashes as f64 / (win_out.elapsed_ms / 1000.0).max(1e-9);
        let naive_hps_block = naive_out.hashes as f64 / (naive_out.elapsed_ms / 1000.0).max(1e-9);

        mined_blocks.push(MinedBlockEvidence {
            height,
            difficulty_bits: diff_bits,
            bits_compact: mine_bits,
            winner_arch_name: winner.config.name.clone(),
            winner_nonce: win_out.header.nonce,
            winner_version: win_out.header.version,
            winner_extra_nonce2: win_out.extra_nonce2,
            winner_header_hex: win_out.header.serialize_80_hex(),
            winner_pow_hash_hex: hash_internal_to_display_hex(&win_hash),
            winner_leading_zero_bits: win_lz,
            winner_meets_compact_target: win_meets,
            winner_hashes: win_out.hashes,
            winner_elapsed_ms: win_out.elapsed_ms,
            winner_hashrate_hps: win_hps,
            winner_stratum_submit_json: win_submit_json,
            winner_submitblock_hex: win_submitblock_hex,
            naive_nonce: naive_out.header.nonce,
            naive_pow_hash_hex: hash_internal_to_display_hex(&naive_hash),
            naive_hashes: naive_out.hashes,
            naive_elapsed_ms: naive_out.elapsed_ms,
            naive_hashrate_hps: naive_hps_block,
            mining_hashrate_speedup: win_hps / naive_hps_block.max(1e-6),
        });
    }

    // 6. Honest Mainnet Block #840,000 ETA & Cryptographic Analysis
    let mainnet_block840k_difficulty = compact_bits_to_difficulty(MAINNET_BLOCK_840K_BITS);
    let mainnet_block840k_expected_hashes = expected_hashes_for_bits(MAINNET_BLOCK_840K_BITS);
    let winner_mainnet_eta_years =
        estimate_mainnet_block_eta_years(MAINNET_BLOCK_840K_BITS, winner.hashrate_hps);

    let neural_ratio_vs_winner = winner.hashrate_hps / neural_hybrid_benchmark.hashrate_hps.max(1e-6);
    let neural_overhead_analysis = format!(
        "NeuralGuidedHybrid spent {:.2}% of wall time in NeuralModel+NeatGenome inference, \
         delivering {:.0} H/s ({:.3}x of naive scalar; {:.1}x slower than winning crypto architecture '{}'). \
         Because full 64-round SHA-256d exhibits full cryptographic avalanche with zero exploitable \
         nonce-to-digest correlation, neural pre-filtering strictly reduces effective hashes/sec and \
         hashes/joule compared to pure computational architecture optimizations.",
        neural_hybrid_benchmark.neural_overhead_pct,
        neural_hybrid_benchmark.hashrate_hps,
        neural_hybrid_benchmark.speedup_vs_naive,
        neural_ratio_vs_winner,
        winner.config.name
    );

    let cryptographic_limitations = format!(
        "HONEST CRYPTOGRAPHIC REALITY: Full 64-round Bitcoin SHA-256d preimage resistance holds unconditionally. \
         Evolutionary optimization accelerates real throughput ({:.2}x over naive scalar via Chunk 0 midstate, \
         3-round Chunk 1 invariant precomputation, Round-61 H7 early-abort, safe Rust 8-lane/16-lane SoA SIMD, \
         multi-threading, and BIP-320 version rolling), reaching {:.2} MH/s on this CPU. \
         However, at Bitcoin Mainnet Block #840,000 difficulty ({:.2e}, E[hashes]={:.3e}), solo-mining one \
         mainnet block at {:.2} MH/s still requires an expected {:.3e} years (compared to modern 200+ TH/s ASICs). \
         No AI model or evolutionary search reduces the O(2^d) cryptographic work required by SHA-256d.",
        winner.speedup_vs_naive,
        winner.hashrate_hps / 1_000_000.0,
        mainnet_block840k_difficulty,
        mainnet_block840k_expected_hashes,
        winner.hashrate_hps / 1_000_000.0,
        winner_mainnet_eta_years,
    );

    BtcMiningShootoutReport {
        config: BtcArchEvolveConfig {
            difficulty_bits: diff_bits,
            num_blocks,
            bench_hashes,
            iters: cfg.iters,
            seed: cfg.seed,
            threads,
        },
        mainnet_verification,
        tier0_equivalence_nonces: verify_nonces.len(),
        all_engines_bit_exact,
        baseline_benchmarks,
        evolved_benchmarks,
        evolution_log,
        winner,
        naive_baseline,
        neural_hybrid_benchmark,
        mined_blocks,
        mainnet_block840k_difficulty,
        mainnet_block840k_expected_hashes,
        winner_mainnet_eta_years,
        neural_overhead_analysis,
        cryptographic_limitations,
        total_elapsed_ms: total_start.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_seven_crypto_engines_match_pow_hash_bit_for_bit_with_zero_false_negatives() {
        let historical_headers: Vec<BlockHeader> = MAINNET_HISTORICAL_BLOCKS
            .iter()
            .map(|v| parse_header_from_hex(v.header_hex).expect("canonical mainnet hex"))
            .collect();
        assert_eq!(historical_headers.len(), 4);

        // 1. Verify all 64+ randomized nonces on a template + all 4 mainnet historical blocks
        let bits12 = compact_bits_for_leading_zeros(12);
        let job = StratumJob::from_template(840_005, bits12, 2026);
        let template = job.build_header(99, 0, 0x0042, 0);

        let mut rng = Rng::new(98765);
        let mut nonces: Vec<u32> = vec![0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff];
        while nonces.len() < 80 {
            nonces.push((rng.next_u64() & 0xffff_ffff) as u32);
        }

        // Mine a real 12-bit regtest block header first and include it in low-hash zero-FN checks!
        let mut regtest_hit = template;
        let pre = Chunk1Precomp3::from_header(&template);
        let (top12, target12) = target_top_u32_and_bytes(bits12).unwrap();
        let mut found_hit = false;
        for n in 0..200_000u32 {
            let h7 = pre.precomp3_h7_scalar(n);
            if h7.swap_bytes() <= top12 {
                regtest_hit.nonce = n;
                let h = regtest_hit.pow_hash();
                if BlockHeader::leading_zero_bits_display(&h) >= 12
                    && hash_meets_target_be(&h, &target12)
                {
                    found_hit = true;
                    break;
                }
            }
        }
        assert!(found_hit, "must find a real 12-bit regtest hit");
        assert!(regtest_hit.meets_compact_target());

        let mut low_hash_suite = historical_headers.clone();
        low_hash_suite.push(regtest_hit);

        // Test every single crypto engine (plus NeuralGuidedHybrid) through the Tier-0 gate
        for kind in MiningArchKind::all() {
            let cfg = MiningArchConfig {
                id: 0,
                name: kind.name().to_string(),
                kind,
                stride_mode: StrideMode::Sequential,
                batch_size: if matches!(kind, MiningArchKind::MultiThreadSimdLane16Bip320) {
                    16
                } else {
                    8
                },
                threads: 2,
                bip320_roll: matches!(
                    kind,
                    MiningArchKind::MultiThreadSimdLane8Bip320
                        | MiningArchKind::MultiThreadSimdLane16Bip320
                ),
                neural_filter_ratio: 0.25,
            };
            assert!(
                verify_engine_bit_exact(&cfg, &template, &nonces, &low_hash_suite),
                "engine {} failed strict Tier-0 bit-exact equivalence gate!",
                kind.name()
            );
        }

        // Explicitly confirm byte-for-byte H7 equality between scalar, Lane4, Lane8, Lane16, and pow_hash
        for &n in &nonces[..16] {
            let mut h = template;
            h.nonce = n;
            let exact = h.pow_hash();
            let exact_h7 = u32::from_be_bytes([exact[28], exact[29], exact[30], exact[31]]);
            assert_eq!(pre.midstate_full_sha256d(n), exact);
            assert_eq!(pre.precomp3_h7_scalar(n), exact_h7);
            assert_eq!(pre.precomp3_h7_lanes::<4>([n, n, n, n])[0], exact_h7);
            assert_eq!(pre.precomp3_h7_lanes::<8>([n; 8])[7], exact_h7);
            assert_eq!(precomp3_h7_16lanes(&pre, [n; 16])[15], exact_h7);
        }
    }

    #[test]
    fn proc_stat_parser_and_energy_telemetry_are_valid() {
        let sample = "226486 (swarm-sort test) R 226472 226472 226472 0 -1 4194304 224 0 0 0 125 35 0 0 20 0 2 0 3731888";
        let cpu_ms = parse_proc_stat_cpu_ms(sample).expect("must parse utime+stime");
        assert!((cpu_ms - 1600.0).abs() < 1e-6);
    }

    #[test]
    fn evolve_btc_mining_architectures_achieves_speedup_mines_verified_blocks_and_exports_json() {
        let (diff_bits, bench_hashes, iters) = if cfg!(debug_assertions) {
            (12u32, 8_192u64, 4usize)
        } else {
            (16u32, 120_000u64, 6usize)
        };
        let cfg = BtcArchEvolveConfig {
            difficulty_bits: diff_bits,
            num_blocks: 2,
            bench_hashes,
            iters,
            seed: 42,
            threads: thread::available_parallelism().map(|n| n.get()).unwrap_or(2),
        };
        let report = evolve_btc_mining_architectures(&cfg);

        println!("\n=== BTC Full 64-Round SHA-256d Architecture Shootout ({} hashes/engine, {}-bit blocks) ===", bench_hashes, diff_bits);
        for bm in &report.baseline_benchmarks {
            println!(
                "  [BASE] {:42} | {:10.0} H/s | {:6.2}x | {:7.1} ns/H | {:7.3} J/MH | {:7.2} kH/J | neural={:5.1}% | src={}",
                bm.config.name,
                bm.hashrate_hps,
                bm.speedup_vs_naive,
                bm.ns_per_hash,
                bm.energy.joules_per_mh,
                bm.energy.kh_per_joule,
                bm.neural_overhead_pct,
                bm.energy.source
            );
        }
        for bm in &report.evolved_benchmarks {
            println!(
                "  [EVOL] {:42} | {:10.0} H/s | {:6.2}x | {:7.1} ns/H | {:7.3} J/MH | {:7.2} kH/J",
                bm.config.name,
                bm.hashrate_hps,
                bm.speedup_vs_naive,
                bm.ns_per_hash,
                bm.energy.joules_per_mh,
                bm.energy.kh_per_joule,
            );
        }
        println!(
            "  WINNER: {} => {:.2} MH/s ({:.2}x vs naive) | Block#840k ETA: {:.3e} years",
            report.winner.config.name,
            report.winner.hashrate_hps / 1_000_000.0,
            report.winner.speedup_vs_naive,
            report.winner_mainnet_eta_years
        );
        for mb in &report.mined_blocks {
            println!(
                "  BLOCK #{}: {}-bit | hash={} ({} lz) | winner={} hashes in {:.2}ms ({:.2} MH/s) vs naive={} hashes in {:.2}ms ({:.2} MH/s) -> {:.2}x mining speedup",
                mb.height,
                mb.difficulty_bits,
                mb.winner_pow_hash_hex,
                mb.winner_leading_zero_bits,
                mb.winner_hashes,
                mb.winner_elapsed_ms,
                mb.winner_hashrate_hps / 1_000_000.0,
                mb.naive_hashes,
                mb.naive_elapsed_ms,
                mb.naive_hashrate_hps / 1_000_000.0,
                mb.mining_hashrate_speedup
            );
        }

        assert!(report.mainnet_verification.all_verified);
        assert_eq!(report.mainnet_verification.verified_count, 4);
        assert!(report.all_engines_bit_exact);
        assert_eq!(report.baseline_benchmarks.len(), 8);
        assert_eq!(report.evolved_benchmarks.len(), iters);
        assert_eq!(report.mined_blocks.len(), 2);

        // Winning architecture MUST beat naive baseline cleanly!
        assert!(
            report.winner.speedup_vs_naive > 1.2,
            "expected winning engine speedup > 1.2x over naive scalar, got {:.3}x ({} {:.0} H/s vs naive {:.0} H/s)",
            report.winner.speedup_vs_naive,
            report.winner.config.name,
            report.winner.hashrate_hps,
            report.naive_baseline.hashrate_hps
        );

        // Energy & throughput metrics must be finite and positive across all engines
        for bm in report
            .baseline_benchmarks
            .iter()
            .chain(report.evolved_benchmarks.iter())
        {
            assert!(bm.bit_exact_verified);
            assert!(bm.hashrate_hps.is_finite() && bm.hashrate_hps > 0.0);
            assert!(bm.ns_per_hash.is_finite() && bm.ns_per_hash > 0.0);
            assert!(bm.energy.energy_joules.is_finite() && bm.energy.energy_joules > 0.0);
            assert!(bm.energy.joules_per_mh.is_finite() && bm.energy.joules_per_mh > 0.0);
            assert!(bm.energy.kh_per_joule.is_finite() && bm.energy.kh_per_joule > 0.0);
        }

        // NeuralGuidedHybrid must transparently report measurable neural inference overhead
        assert!(
            report.neural_hybrid_benchmark.neural_overhead_pct > 50.0,
            "expected neural overhead > 50%, got {:.2}%",
            report.neural_hybrid_benchmark.neural_overhead_pct
        );

        // Independently verify every mined block from raw serialized 80-byte header hex!
        for mb in &report.mined_blocks {
            assert!(mb.winner_meets_compact_target);
            assert!(mb.winner_leading_zero_bits >= cfg.difficulty_bits);
            let parsed = parse_header_from_hex(&mb.winner_header_hex).expect("valid 80B header");
            assert_eq!(parsed.pow_hash_display_hex(), mb.winner_pow_hash_hex);
            assert!(parsed.meets_compact_target());
            assert!(mb.winner_stratum_submit_json.contains("\"method\":\"mining.submit\""));
            assert!(mb.winner_submitblock_hex.starts_with(&mb.winner_header_hex));
        }

        // Honest mainnet ETA check
        assert!(report.mainnet_block840k_difficulty > 8.6e13);
        assert!(report.winner_mainnet_eta_years.is_finite() && report.winner_mainnet_eta_years > 1e6);

        // Valid JSON export check
        let json = report.to_json();
        assert!(json.starts_with("{\n"));
        assert!(json.trim_end().ends_with('}'));
        assert!(json.contains("\"all_engines_bit_exact\": true"));
        assert!(json.contains("\"winner_mainnet_eta_years\""));
        assert!(json.contains("\"cryptographic_limitations\""));
    }

    #[test]
    fn extreme_hashes_budget_and_blocks_clamp_safely_without_overflow() {
        assert_eq!(clamp_bench_hashes(0), 1_024);
        assert_eq!(clamp_bench_hashes(u64::MAX), MAX_BENCH_HASHES);
        assert_eq!(clamp_num_blocks(0), 1);
        assert_eq!(clamp_num_blocks(usize::MAX), MAX_MINED_BLOCKS);

        let lane4_max = align_lane_count(u64::MAX, 4);
        let lane8_max = align_lane_count(u64::MAX, 8);
        let per_t_max = compute_per_thread_lanes8(u64::MAX, 8);
        let per_t16_max = compute_per_thread_lanes16(u64::MAX, 8);
        assert!(lane4_max >= MAX_BENCH_HASHES && lane4_max % 4 == 0);
        assert!(lane8_max >= MAX_BENCH_HASHES && lane8_max % 8 == 0);
        assert!(per_t_max > 0 && per_t_max % 8 == 0);
        assert!(per_t16_max > 0 && per_t16_max % 16 == 0);

        // Verify zero/underflow inputs clamp cleanly inside evolve_btc_mining_architectures
        let rep = evolve_btc_mining_architectures(&BtcArchEvolveConfig {
            difficulty_bits: 8,
            num_blocks: 0,
            bench_hashes: 0,
            iters: 1,
            seed: 99,
            threads: 0,
        });
        assert_eq!(rep.config.bench_hashes, 1_024);
        assert_eq!(rep.config.num_blocks, 1);
        assert_eq!(rep.config.threads, 1);
        assert_eq!(rep.mined_blocks.len(), 1);
        assert!(rep.all_engines_bit_exact);
    }

    #[test]
    fn mt_simd_lane16_bip320_mines_regtest_block_with_disjoint_stride_and_early_exit() {
        let bits10 = compact_bits_for_leading_zeros(10);
        let job = StratumJob::from_template(840_099, bits10, 2026);
        let cfg = MiningArchConfig {
            id: 99,
            name: "test_mt_lane16_bip320".to_string(),
            kind: MiningArchKind::MultiThreadSimdLane16Bip320,
            stride_mode: StrideMode::Sequential,
            batch_size: 64,
            threads: 4,
            bip320_roll: true,
            neural_filter_ratio: 1.0,
        };
        let out = mine_stratum_job_with_config(&job, &cfg, 10, 0x1234_5678);
        let h = out.header.pow_hash();
        assert!(out.header.meets_compact_target());
        assert!(BlockHeader::leading_zero_bits_display(&h) >= 10);
        assert!(out.hashes >= 1);

        // Verify thread_stride = u32::MAX / n_threads produces strictly disjoint starts even at 32 threads
        let n_threads = 32usize;
        let stride = u32::MAX / (n_threads as u32);
        let mut bases = std::collections::HashSet::new();
        for tid in 0..n_threads {
            assert!(bases.insert(0x1234_5678u32.wrapping_add((tid as u32).wrapping_mul(stride))));
        }
        assert_eq!(bases.len(), n_threads);
    }
}
