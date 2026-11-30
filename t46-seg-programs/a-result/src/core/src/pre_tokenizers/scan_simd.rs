//! Bit-parallel pre-tokenizer scanner — the dependency-free port of the
//! `bitcannon` approach (see `docs/hf-tokenizers-v1-comparison-and-port-plan.md`,
//! P1b). It is staged; this module is **milestone 1**: the SIMD/SWAR *classify*
//! kernel (the shared foundation for every grammar's boundary program) and the
//! first cl100k boundary logic built on it.
//!
//! # Why bit-parallel
//!
//! The scalar [`super::scan`] scanner works one pre-token at a time — on prose
//! that is ~4 bytes per pre-token, i.e. millions of per-token dispatches. This
//! engine instead classifies **64 bytes per block** into per-class *bitmaps*
//! (one bit per byte) and derives every token boundary from those bitmaps with
//! whole-register bitwise ops, regardless of how short the tokens are. Only the
//! final "emit one span per set start-bit" step is per-token, and it is a bare
//! `trailing_zeros` + callback with no re-classification.
//!
//! # Portability
//!
//! The classify kernel is plain `u64` SWAR (8 bytes per step, then a bit-gather),
//! so it is correct and reasonably fast on every target with no `unsafe` arch
//! intrinsics. A NEON/AVX2 kernel is a later, drop-in optimisation behind the
//! same [`Classes`] interface.

/// Per-class bitmaps for a block of up to 64 bytes: bit `j` is set when byte `j`
/// of the block belongs to that class. The classes are exactly the ones the
/// tiktoken-family grammars test over ASCII; `nonascii` marks bytes `>= 0x80`,
/// which the caller resolves through the Unicode tables (a run can cross into a
/// non-ASCII `\p{L}`/`\p{M}`), so no ASCII class bit is set for them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Classes {
    /// `[A-Za-z]`
    pub alpha: u64,
    /// `[0-9]`
    pub digit: u64,
    /// `\s` — whitespace including newline: tab, LF, VT, FF, CR, space.
    pub ws: u64,
    /// `[\r\n]` — the newline subset of `ws`.
    pub nl: u64,
    /// ASCII and none of the above: exactly `[^\s\p{L}\p{N}]` restricted to
    /// ASCII (this includes the apostrophe `'`).
    pub other: u64,
    /// byte `>= 0x80`.
    pub nonascii: u64,
    /// `' '` (space, 0x20) — the one whitespace byte the grammars treat specially
    /// (the `? ` punct prefix). Subset of `ws`.
    pub sp: u64,
    /// `'` (apostrophe, 0x27) — where contractions start. Subset of `other`.
    pub ap: u64,
}

#[allow(dead_code)]
const HI: u64 = 0x8080_8080_8080_8080;
#[allow(dead_code)]
const LO: u64 = 0x0101_0101_0101_0101;

/// Gather the high bit of each of the 8 bytes of `x` into the low 8 bits of the
/// result, byte `j` → bit `j` (little-endian). The classic SWAR movemask.
#[inline(always)]
#[allow(dead_code)]
fn movemask8(x: u64) -> u64 {
    (((x >> 7) & LO).wrapping_mul(0x0102_0408_1020_4080)) >> 56
}

/// High bit set per lane whose byte is in `[lo, hi]` (bytes must be `< 0x80`).
/// Same range-test form as the scalar scanner's `ascii_lower_run_end`.
#[inline(always)]
#[allow(dead_code)]
fn in_range(word: u64, lo: u8, hi: u8) -> u64 {
    let lob = LO.wrapping_mul(lo as u64);
    let hib = LO.wrapping_mul(0x80 + hi as u64);
    (word | HI).wrapping_sub(lob) & hib.wrapping_sub(word) & HI
}

/// Portable `u64` SWAR classify (8 bytes/step + a movemask gather).
#[inline]
#[allow(dead_code)]
pub(crate) fn classify_block_swar(bytes: &[u8], off: usize) -> Classes {
    let mut c = Classes::default();
    let end = (off + 64).min(bytes.len());
    let mut j = 0usize; // bit position within the block
    let mut p = off;
    while p < end {
        let take = (end - p).min(8);
        let word = read_word(bytes, p, take);
        let na = word & HI; // high bit set per non-ASCII lane
        let ascii = !na & HI; // high bit set per ASCII lane
        // Clear each lane's high bit before the range tests so a non-ASCII lane's
        // subtraction cannot borrow into an adjacent lane (all lanes now < 0x80).
        // Non-ASCII lanes may match a class here spuriously; `& ascii` drops them.
        let a = word & !HI;
        let lower = a | 0x2020_2020_2020_2020;
        let alpha = in_range(lower, b'a', b'z') & ascii;
        let digit = in_range(a, b'0', b'9') & ascii;
        let ws_ctrl = in_range(a, 0x09, 0x0D) & ascii; // \t \n \v \f \r
        let ws_sp = in_range(a, b' ', b' ') & ascii;
        let ws = ws_ctrl | ws_sp;
        let nl = (in_range(a, b'\n', b'\n') | in_range(a, b'\r', b'\r')) & ascii;
        let other = ascii & !(alpha | digit | ws);
        let sp = ws_sp; // space only (0x20), already `& ascii` via ws_sp components
        let ap = in_range(a, b'\'', b'\'') & ascii;
        // Only the low `take` lanes are valid; mask the gathered bits.
        let valid: u64 = if take == 8 { !0 } else { (1u64 << take) - 1 };
        c.alpha |= (movemask8(alpha) & valid) << j;
        c.digit |= (movemask8(digit) & valid) << j;
        c.ws |= (movemask8(ws) & valid) << j;
        c.nl |= (movemask8(nl) & valid) << j;
        c.other |= (movemask8(other) & valid) << j;
        c.nonascii |= (movemask8(na) & valid) << j;
        c.sp |= (movemask8(sp) & valid) << j;
        c.ap |= (movemask8(ap) & valid) << j;
        j += take;
        p += take;
    }
    c
}

/// Read up to 8 bytes at `p` into a `u64` (little-endian), zero-filling lanes past
/// `take`. Zero-filled lanes classify as `other` (NUL), but they are masked out by
/// `valid` in [`classify_block`], so they never contribute a bit.
#[inline(always)]
#[allow(dead_code)]
fn read_word(bytes: &[u8], p: usize, take: usize) -> u64 {
    if take == 8 {
        // SAFETY: caller guarantees p + 8 <= bytes.len().
        unsafe { (bytes.as_ptr().add(p) as *const u64).read_unaligned() }
    } else {
        let mut buf = [0u8; 8];
        buf[..take].copy_from_slice(&bytes[p..p + take]);
        u64::from_le_bytes(buf)
    }
}

/// The class words the bulk cl100k path needs from one 64-byte block: `other` is
/// derived at the bitmap level (`!(alpha|digit|ws)`), which the pure-ASCII bulk
/// path can do because `nonascii == 0`, so it needs no `other`/`nonascii`/`ap`
/// movemasks — only a single "any bad byte?" reduction. `bad` is set when the
/// block holds a non-ASCII byte or an apostrophe (both send the caller to the
/// scalar fallback).
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct BulkClasses {
    pub alpha: u64,
    pub digit: u64,
    pub ws: u64,
    pub nl: u64,
    pub sp: u64,
    /// Apostrophes (`'`). Classed as "other" for every run rule (so a word prefix or
    /// punct run absorbs one naturally); the separate bitmap only drives the
    /// contraction post-pass, which needs the few apostrophe positions.
    pub ap: u64,
    /// Uppercase ASCII letters (`A`..=`Z`). Only computed for the `CASED` (o200k)
    /// classify — o200k splits letter runs at each lower→upper transition.
    pub up: u64,
    /// ASCII `/`. Only computed for the `CASED` (o200k) classify — o200k's punct
    /// trailing is `[\r\n/]*` (cl100k's is `[\r\n]*`).
    pub slash: u64,
    /// Kimi's transcoded Han stand-in byte (`0x80`), only computed for `HAN`
    /// classifies (where `0x80` is then not "bad").
    pub han: u64,
    /// Only non-ASCII now — apostrophes are handled, not bailed on.
    pub bad: bool,
}

/// NEON bulk classify (aarch64): 5 movemasks + one "any bad" reduction, vs the
/// full kernel's 8 movemasks.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn classify_block_bulk<const CASED: bool, const HAN: bool>(
    bytes: &[u8],
    off: usize,
) -> BulkClasses {
    use std::arch::aarch64::*;
    #[inline]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn movemask(v: uint8x16_t) -> u64 {
        const POWERS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let bits = vandq_u8(v, vld1q_u8(POWERS.as_ptr()));
        (vaddv_u8(vget_low_u8(bits)) as u64) | ((vaddv_u8(vget_high_u8(bits)) as u64) << 8)
    }
    let mut c = BulkClasses::default();
    if off + 64 <= bytes.len() {
        return classify_full_block_bulk::<CASED, HAN>(bytes.as_ptr().add(off));
    }
    let end = (off + 64).min(bytes.len());
    let mut p = off;
    let mut j = 0usize;
    let hi80 = vdupq_n_u8(0x80);
    let mut bad_acc = vdupq_n_u8(0);
    while p < end {
        let take = (end - p).min(16);
        let v = if take == 16 && p + 16 <= bytes.len() {
            vld1q_u8(bytes.as_ptr().add(p))
        } else {
            let mut buf = [0u8; 16];
            buf[..take].copy_from_slice(&bytes[p..p + take]);
            vld1q_u8(buf.as_ptr())
        };
        let ascii = vcltq_u8(v, hi80);
        let lower = vorrq_u8(v, vdupq_n_u8(0x20));
        let alpha = vandq_u8(
            vandq_u8(
                vcgeq_u8(lower, vdupq_n_u8(b'a')),
                vcleq_u8(lower, vdupq_n_u8(b'z')),
            ),
            ascii,
        );
        let digit = vandq_u8(
            vandq_u8(vcgeq_u8(v, vdupq_n_u8(b'0')), vcleq_u8(v, vdupq_n_u8(b'9'))),
            ascii,
        );
        let ws_sp = vceqq_u8(v, vdupq_n_u8(0x20));
        let ws = vandq_u8(
            vorrq_u8(
                vandq_u8(vcgeq_u8(v, vdupq_n_u8(0x09)), vcleq_u8(v, vdupq_n_u8(0x0D))),
                ws_sp,
            ),
            ascii,
        );
        let nl = vandq_u8(
            vorrq_u8(vceqq_u8(v, vdupq_n_u8(0x0A)), vceqq_u8(v, vdupq_n_u8(0x0D))),
            ascii,
        );
        let sp = vandq_u8(ws_sp, ascii);
        // "bad" = non-ASCII only; accumulate, reduce once at the end.
        // Non-ASCII is bad — except Kimi's Han stand-in `0x80` when `HAN`.
        let na = if HAN {
            vcgtq_u8(v, hi80)
        } else {
            vmvnq_u8(ascii)
        };
        let ap = vceqq_u8(v, vdupq_n_u8(b'\''));
        bad_acc = vorrq_u8(bad_acc, na);

        let valid: u64 = if take == 16 {
            0xFFFF
        } else {
            (1u64 << take) - 1
        };
        c.alpha |= (movemask(alpha) & valid) << j;
        c.digit |= (movemask(digit) & valid) << j;
        c.ws |= (movemask(ws) & valid) << j;
        c.nl |= (movemask(nl) & valid) << j;
        c.sp |= (movemask(sp) & valid) << j;
        if HAN {
            let h = vceqq_u8(v, hi80);
            if vmaxvq_u8(h) != 0 {
                c.han |= (movemask(h) & valid) << j;
            }
        }
        // Apostrophes are ~0.1–0.7 % of bytes, so most 16-byte chunks have none: a
        // cheap horizontal any-check skips the movemask entirely on those chunks.
        if vmaxvq_u8(ap) != 0 {
            c.ap |= (movemask(ap) & valid) << j;
        }
        if CASED {
            // o200k only: uppercase `A`..=`Z` (before the `| 0x20` lowercase fold) and
            // `/`. `lower` already folded case, so recover the upper set from `v`.
            let up = vandq_u8(
                vandq_u8(vcgeq_u8(v, vdupq_n_u8(b'A')), vcleq_u8(v, vdupq_n_u8(b'Z'))),
                ascii,
            );
            let slash = vceqq_u8(v, vdupq_n_u8(b'/'));
            c.up |= (movemask(up) & valid) << j;
            c.slash |= (movemask(slash) & valid) << j;
        }
        j += take;
        p += take;
    }
    c.bad = vmaxvq_u8(bad_acc) != 0;
    c
}

/// [`classify_block_bulk`] for a full 64-byte block: the four 16-byte vectors are
/// classified side by side and each class's 64-bit mask is built in one
/// pairwise-add reduction (`vpaddq` ×4), instead of two horizontal adds per
/// 16-byte chunk — the movemasks were half the cost of the whole bulk scan.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn classify_full_block_bulk<const CASED: bool, const HAN: bool>(
    ptr: *const u8,
) -> BulkClasses {
    use std::arch::aarch64::*;
    const POWERS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let pw = vld1q_u8(POWERS.as_ptr());
    // Bit `i` of the result = lane `i % 16` of vector `i / 16` is set.
    let mm = |a: uint8x16_t, b: uint8x16_t, c: uint8x16_t, d: uint8x16_t| -> u64 {
        let s0 = vpaddq_u8(vandq_u8(a, pw), vandq_u8(b, pw));
        let s1 = vpaddq_u8(vandq_u8(c, pw), vandq_u8(d, pw));
        let s = vpaddq_u8(s0, s1);
        vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(s, s)), 0)
    };
    let v = [
        vld1q_u8(ptr),
        vld1q_u8(ptr.add(16)),
        vld1q_u8(ptr.add(32)),
        vld1q_u8(ptr.add(48)),
    ];
    let hi80 = vdupq_n_u8(0x80);
    let classes = |v: uint8x16_t| {
        let ascii = vcltq_u8(v, hi80);
        let lower = vorrq_u8(v, vdupq_n_u8(0x20));
        let alpha = vandq_u8(
            vandq_u8(
                vcgeq_u8(lower, vdupq_n_u8(b'a')),
                vcleq_u8(lower, vdupq_n_u8(b'z')),
            ),
            ascii,
        );
        let digit = vandq_u8(vcgeq_u8(v, vdupq_n_u8(b'0')), vcleq_u8(v, vdupq_n_u8(b'9')));
        let sp = vceqq_u8(v, vdupq_n_u8(0x20));
        let ws = vorrq_u8(
            vandq_u8(vcgeq_u8(v, vdupq_n_u8(0x09)), vcleq_u8(v, vdupq_n_u8(0x0D))),
            sp,
        );
        let nl = vorrq_u8(vceqq_u8(v, vdupq_n_u8(0x0A)), vceqq_u8(v, vdupq_n_u8(0x0D)));
        let ap = vceqq_u8(v, vdupq_n_u8(b'\''));
        (alpha, digit, ws, nl, sp, ap)
    };
    let (a0, d0, w0, n0, s0, p0) = classes(v[0]);
    let (a1, d1, w1, n1, s1, p1) = classes(v[1]);
    let (a2, d2, w2, n2, s2, p2) = classes(v[2]);
    let (a3, d3, w3, n3, s3, p3) = classes(v[3]);
    let any_hi = vmaxq_u8(vmaxq_u8(v[0], v[1]), vmaxq_u8(v[2], v[3]));
    let any_ap = vorrq_u8(vorrq_u8(p0, p1), vorrq_u8(p2, p3));
    let mut c = BulkClasses {
        alpha: mm(a0, a1, a2, a3),
        digit: mm(d0, d1, d2, d3),
        ws: mm(w0, w1, w2, w3),
        nl: mm(n0, n1, n2, n3),
        sp: mm(s0, s1, s2, s3),
        ap: if vmaxvq_u8(any_ap) != 0 {
            mm(p0, p1, p2, p3)
        } else {
            0
        },
        up: 0,
        slash: 0,
        han: 0,
        // Any non-ASCII byte is bad — except Kimi's Han stand-in `0x80` when `HAN`.
        bad: vmaxvq_u8(any_hi) >= if HAN { 0x81 } else { 0x80 },
    };
    if HAN && vmaxvq_u8(any_hi) == 0x80 {
        let h = |v: uint8x16_t| vceqq_u8(v, hi80);
        c.han = mm(h(v[0]), h(v[1]), h(v[2]), h(v[3]));
    }
    if CASED {
        let up =
            |v: uint8x16_t| vandq_u8(vcgeq_u8(v, vdupq_n_u8(b'A')), vcleq_u8(v, vdupq_n_u8(b'Z')));
        let sl = |v: uint8x16_t| vceqq_u8(v, vdupq_n_u8(b'/'));
        c.up = mm(up(v[0]), up(v[1]), up(v[2]), up(v[3]));
        c.slash = mm(sl(v[0]), sl(v[1]), sl(v[2]), sl(v[3]));
    }
    c
}

/// Non-aarch64 bulk classify: the AVX2 kernel where the CPU has it, else the
/// portable one.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn classify_block_bulk<const CASED: bool, const HAN: bool>(
    bytes: &[u8],
    off: usize,
) -> BulkClasses {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512::available() {
            // SAFETY: AVX-512BW support was just detected.
            return unsafe { avx512::classify_block_bulk::<CASED, HAN>(bytes, off) };
        }
        if avx2::available() {
            // SAFETY: AVX2 support was just detected.
            return unsafe { avx2::classify_block_bulk::<CASED, HAN>(bytes, off) };
        }
    }
    classify_block_bulk_portable::<CASED, HAN>(bytes, off)
}

/// Portable fallback: derive `BulkClasses` from the full SWAR classify.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn classify_block_bulk_portable<const CASED: bool, const HAN: bool>(
    bytes: &[u8],
    off: usize,
) -> BulkClasses {
    let c = classify_block_swar(bytes, off);
    let (mut up, mut slash) = (0u64, 0u64);
    if CASED {
        // Portable path: recover uppercase `A`..=`Z` and `/` scalar-wise.
        let end = (off + 64).min(bytes.len());
        for (bit, &b) in bytes[off..end].iter().enumerate() {
            if b.wrapping_sub(b'A') < 26 {
                up |= 1u64 << bit;
            }
            if b == b'/' {
                slash |= 1u64 << bit;
            }
        }
    }
    BulkClasses {
        alpha: c.alpha,
        digit: c.digit,
        ws: c.ws,
        nl: c.nl,
        sp: c.sp,
        ap: c.ap,
        up,
        slash,
        han: if HAN { han_mask(bytes, off) } else { 0 },
        bad: if HAN {
            c.nonascii & !han_mask(bytes, off) != 0
        } else {
            c.nonascii != 0
        },
    }
}

/// Portable: bits of the `0x80` bytes (Kimi's Han stand-in) of the block at `off`.
#[cfg(not(target_arch = "aarch64"))]
fn han_mask(bytes: &[u8], off: usize) -> u64 {
    let end = (off + 64).min(bytes.len());
    bytes[off..end]
        .iter()
        .enumerate()
        .fold(0, |m, (i, &b)| m | ((b == 0x80) as u64) << i)
}

/// Arch-dispatching wrapper for [`classify_block_bulk`]. `CASED` requests the o200k
/// extra masks (uppercase, `/`).
#[inline]
fn unsafe_bulk_classify<const CASED: bool, const HAN: bool>(
    bytes: &[u8],
    off: usize,
) -> BulkClasses {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { classify_block_bulk::<CASED, HAN>(bytes, off) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        classify_block_bulk::<CASED, HAN>(bytes, off)
    }
}

// ── Milestone 2: cl100k boundary scanner over the class bitmaps ──────────────

/// Length of a cl100k contraction at `bytes[p]` (which must be `'`), or 0 —
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`. Mirrors `scan::contraction_len`.
#[inline]
fn contraction_len(bytes: &[u8], p: usize) -> usize {
    let n = bytes.len();
    if p + 1 >= n || bytes[p + 1] >= 0x80 {
        return 0;
    }
    match bytes[p + 1] | 0x20 {
        b's' | b't' | b'm' | b'd' => 2,
        b'r' | b'v' if p + 2 < n && (bytes[p + 2] | 0x20) == b'e' => 3,
        b'l' if p + 2 < n && (bytes[p + 2] | 0x20) == b'l' => 3,
        _ => 0,
    }
}

// ── Milestone 2b: bulk start-bitmap for cl100k (no apostrophes) ───────────────

/// A whole-text bitmap: bit `i` = property of byte `i`, packed 64 bits/word.
struct Bitmap {
    w: Vec<u64>,
}

thread_local! {
    /// Recycled bitmap storage. A bulk scan builds ~10 bitmaps; on mixed text the
    /// bulk scanner runs on many short ASCII stretches between non-ASCII islands,
    /// where fresh allocations would cost as much as the scan itself.
    static BITMAP_POOL: std::cell::RefCell<Vec<Vec<u64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Bitmaps kept in the pool, and the largest (in words) worth keeping — bigger
/// ones belong to huge single documents, where one allocation is amortized.
const BITMAP_POOL_MAX: usize = 32;
const BITMAP_POOL_MAX_WORDS: usize = 1 << 16;

impl Bitmap {
    fn zeros(n: usize) -> Self {
        Self::zeroed_words(n.div_ceil(64).max(1))
    }

    /// An empty bitmap with room for `n` bits, to be filled word by word with
    /// [`Self::push`] — for bitmaps a pass writes in full, sparing the zero fill.
    fn with_capacity(n: usize) -> Self {
        let mut w = BITMAP_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten()
            .unwrap_or_default();
        w.clear();
        w.reserve(n.div_ceil(64).max(1));
        Self { w }
    }

    #[inline(always)]
    fn push(&mut self, word: u64) {
        self.w.push(word);
    }

    fn zeroed_words(nw: usize) -> Self {
        let mut w = BITMAP_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten()
            .unwrap_or_default();
        w.clear();
        w.resize(nw, 0);
        Self { w }
    }
    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.w[i >> 6] >> (i & 63)) & 1 != 0
    }
    #[inline]
    #[allow(dead_code)]
    fn set(&mut self, i: usize) {
        self.w[i >> 6] |= 1u64 << (i & 63);
    }
}

impl Drop for Bitmap {
    fn drop(&mut self) {
        let w = std::mem::take(&mut self.w);
        if w.capacity() == 0 || w.capacity() > BITMAP_POOL_MAX_WORDS {
            return;
        }
        let _ = BITMAP_POOL.try_with(|p| {
            let mut p = p.borrow_mut();
            if p.len() < BITMAP_POOL_MAX {
                p.push(w);
            }
        });
    }
}

/// Forward fill: every position of `c` at or after a marker of `m` inside the same
/// run of `c` (Parabix `MatchStar`: adding `c` carries each marker to its run's
/// end). `carry_in` is a virtual marker at bit 0 — the run crossing in from the
/// previous word was already filled. Returns the fill and whether the run touching
/// bit 63 is filled (the next word's carry).
#[inline(always)]
fn fill_forward(m: u64, c: u64, carry_in: bool) -> (u64, bool) {
    let m = (m | carry_in as u64) & c;
    let fill = (m.wrapping_add(c) ^ c | m) & c;
    (fill, fill >> 63 != 0)
}

/// Punct trailing run (`[\r\n]*`, or `[\r\n/]*` for o200k): a `class` run that
/// begins with a newline immediately preceded by an `other` char belongs to that
/// punct token. Word-parallel (was a per-newline scalar walk, whose cost scaled
/// with the newline count — 6× the bitstream cost on line-heavy documents).
fn punct_trailing_runs(nl: &Bitmap, o: &Bitmap, class: &Bitmap) -> Bitmap {
    let nwords = nl.w.len();
    let mut out = Bitmap::zeroed_words(nwords);
    let (mut carry, mut nl_hi, mut o_hi) = (false, 0u64, 0u64);
    for w in 0..nwords {
        let (nlw, ow) = (nl.w[w], o.w[w]);
        // A newline that starts a newline run and follows an `other` char.
        let start = nlw & !((nlw << 1) | nl_hi) & ((ow << 1) | o_hi);
        let (fill, co) = fill_forward(start, class.w[w], carry);
        out.w[w] = fill;
        carry = co;
        nl_hi = nlw >> 63;
        o_hi = ow >> 63;
    }
    out
}

/// `\s*[\r\n]+` newline split: a token opens right after a whitespace run's last
/// newline. Position `q` opens one iff byte `q-1` is a newline, `q` is whitespace
/// content, and no newline lies at or after `q` within `q`'s `(ws & !trailing)`
/// run. That last test is a *backward* fill, so it runs on bit-reversed words from
/// the last word down, carrying "the run entering from above has a later newline".
fn newline_split(
    nl: &Bitmap,
    ws: &Bitmap,
    trailing: &Bitmap,
    ws_content: &Bitmap,
    starts: &mut Bitmap,
) {
    let nwords = nl.w.len();
    let mut carry = false;
    for w in (0..nwords).rev() {
        let after_nl = (nl.w[w] << 1) | if w > 0 { nl.w[w - 1] >> 63 } else { 0 };
        // No newline here and none later in a run entering from above: nothing
        // to fill back (and no carry out) — skip the bit reversals.
        if nl.w[w] == 0 && !carry {
            starts.w[w] |= after_nl & ws_content.w[w];
            continue;
        }
        let run = ws.w[w] & !trailing.w[w];
        let (rev_fill, co) =
            fill_forward((nl.w[w] & run).reverse_bits(), run.reverse_bits(), carry);
        carry = co;
        let later_nl = rev_fill.reverse_bits();
        starts.w[w] |= after_nl & ws_content.w[w] & !later_nl;
    }
}

/// Index of the first byte `>= 0x80` in `b`, 8 bytes at a time.
#[inline]
fn first_non_ascii(b: &[u8]) -> Option<usize> {
    const HI: u64 = 0x8080_8080_8080_8080;
    let mut i = 0;
    while i + 8 <= b.len() {
        let w = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if w & HI != 0 {
            return Some(i + ((w & HI).trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    b[i..].iter().position(|&x| x >= 0x80).map(|r| i + r)
}

/// A whole-text start bitmap from a bulk scanner, for callers that walk the spans
/// themselves ([`BulkStarts::spans`]) instead of taking a per-span callback — so
/// the per-span work inlines into one loop. Over transcoded text the bitmap is in
/// char offsets and `mb` maps them to bytes (see [`emit_spans_mapped`]); the
/// buffers go back to the thread-local pool on drop.
pub(crate) struct BulkStarts {
    starts: Bitmap,
    mb: Vec<MbRun>,
    buf: Vec<u8>,
    pooled: bool,
}

impl Drop for BulkStarts {
    fn drop(&mut self) {
        if self.pooled {
            TRANSCODE.set((std::mem::take(&mut self.buf), std::mem::take(&mut self.mb)));
        }
    }
}

impl BulkStarts {
    /// The `(start, end)` byte spans, in order, for a text of `n_bytes`.
    #[inline(always)]
    /// The start bitmap's words and the multibyte runs its bit offsets map
    /// through ([`ByteMap`]; empty when the text was scanned as is, so bit
    /// offsets are byte offsets). Bit `i` set ⟺ a span starts at char offset `i`;
    /// the spans run from each start to the next, the last to the end.
    pub(crate) fn starts_and_runs(&self) -> (&[u64], &[MbRun]) {
        (&self.starts.w, &self.mb)
    }

}


/// The start bitmap of `text` under `kind` when one bulk pass covers all of it —
/// pure ASCII for every bulk grammar, and any text for cl100k / Qwen / DeepSeek
/// (transcoded) — else `None` (o200k with non-ASCII, other grammars: use
/// [`scan_fast`]). Same spans as [`scan_fast`].
pub(crate) fn bulk_starts(kind: super::scan::ScanKind, text: &str) -> Option<BulkStarts> {
    use super::scan::ScanKind;
    let b = text.as_bytes();
    let plain = |starts: Bitmap| BulkStarts {
        starts,
        mb: Vec::new(),
        buf: Vec::new(),
        pooled: false,
    };
    let Some(first_na) = first_non_ascii(b) else {
        return match kind {
            ScanKind::Cl100k => cl100k_bulk_starts::<3>(text).map(plain),
        };
    };
    let t = super::unicode_class::tables();
    let (mut buf, mut mb) = TRANSCODE.take();
    let starts = match kind {
        ScanKind::Cl100k => {
            transcode(b, first_na, &mut buf, &mut mb, cl100k_reps(t));
            // SAFETY: every byte pushed is ASCII.
            let ascii = unsafe { std::str::from_utf8_unchecked(&buf) };
            cl100k_bulk_starts::<3>(ascii)
        }
    };
    match starts {
        Some(starts) => Some(BulkStarts {
            starts,
            mb,
            buf,
            pooled: true,
        }),
        None => {
            TRANSCODE.set((buf, mb));
            None
        }
    }
}

/// cl100k's one-byte stand-in for a non-ASCII char (see [`scan_cl100k_transcoded`]).
#[inline(always)]
fn cl100k_rep(t: &super::unicode_class::Tables, cp: u32) -> u8 {
    if t.is_letter(cp) {
        b'a'
    } else if t.is_number(cp) {
        b'0'
    } else if t.is_ws(cp) {
        b'\t'
    } else {
        b'!'
    }
}

/// A per-codepoint stand-in for the BMP as a two-level table: 256-codepoint
/// blocks, identical blocks shared (whole scripts — the CJK ideographs, Hangul —
/// are one block each), so the hot part of it stays in L1 where the class
/// bitsets it replaces are 139 KiB apiece. Astral chars use the function itself.
struct RepTable {
    index: [u16; 256],
    blocks: Box<[[u8; 256]]>,
}

impl RepTable {
    fn build(rep: impl Fn(u32) -> u8) -> Self {
        let mut index = [0u16; 256];
        let mut blocks: Vec<[u8; 256]> = Vec::new();
        let mut seen: std::collections::HashMap<[u8; 256], u16> = Default::default();
        for (hi, slot) in index.iter_mut().enumerate() {
            let mut blk = [0u8; 256];
            for (lo, v) in blk.iter_mut().enumerate() {
                let cp = (hi << 8 | lo) as u32;
                // Surrogates are no chars; ASCII never reaches a stand-in.
                if cp >= 0x80 && !(0xD800..0xE000).contains(&cp) {
                    *v = rep(cp);
                }
            }
            *slot = *seen.entry(blk).or_insert_with(|| {
                blocks.push(blk);
                (blocks.len() - 1) as u16
            });
        }
        Self {
            index,
            blocks: blocks.into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn get(&self, cp: u32) -> u8 {
        debug_assert!(cp < 0x10000);
        let b = self.index[(cp >> 8) as usize & 0xFF] as usize;
        // SAFETY: `index` holds indices into `blocks`.
        unsafe { self.blocks.get_unchecked(b)[cp as usize & 0xFF] }
    }
}


/// [`cl100k_rep_fast`] with its table fetched once, for a per-char loop.
#[inline(always)]
fn cl100k_reps(t: &super::unicode_class::Tables) -> impl Fn(u32) -> u8 + '_ {
    static TABLE: std::sync::OnceLock<RepTable> = std::sync::OnceLock::new();
    let table =
        TABLE.get_or_init(|| RepTable::build(|cp| cl100k_rep(super::unicode_class::tables(), cp)));
    move |cp| {
        if cp < 0x10000 {
            table.get(cp)
        } else {
            cl100k_rep(t, cp)
        }
    }
}


/// Scan `text` into pretoken spans with the fastest byte-exact scanner for its
/// grammar and content, all bit-parallel except where noted:
/// - pure ASCII: the grammar's bulk scanner over the text itself;
/// - cl100k / Qwen / DeepSeek with non-ASCII: the bulk scanner over a one-byte-
///   per-char stand-in ([`scan_cl100k_transcoded`], [`scan_deepseek_transcoded`]);
/// - o200k with non-ASCII: scalar [`scan::scan_core`] islands around each
///   non-ASCII run, bulk-scanned ASCII stretches between them;
/// - other grammars (Kimi): [`scan::scan_core`].
///
/// `emit` receives offsets relative to `text`.
pub(crate) fn scan_fast<F>(
    kind: super::scan::ScanKind,
    text: &str,
    mut emit: F,
) -> Result<(), String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    use super::scan::ScanKind;
    let try_bulk = |piece: &str, base: usize, emit: &mut F| -> Result<bool, String> {
        let e = |a: usize, b: usize| emit(a + base, b + base);
        match kind {
            ScanKind::Cl100k => try_scan_cl100k_bulk_cap::<3, _>(piece, e),
        }
    };
    let b = text.as_bytes();
    let Some(first_na) = first_non_ascii(b) else {
        let ok = try_bulk(text, 0, &mut emit)?;
        debug_assert!(ok);
        return Ok(());
    };
    match kind {
        ScanKind::Cl100k => scan_cl100k_transcoded::<3, F>(text, first_na, emit),
    }
}


thread_local! {
    /// Reused buffers for the transcoded scans (see [`transcode`]): the stand-in
    /// text and its multibyte runs.
    static TRANSCODE: std::cell::Cell<TranscodeBufs> =
        const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

/// The stand-in text of a transcoded scan and its `(char index, extra bytes)`
/// multibyte table (see [`transcode`]).
type TranscodeBufs = (Vec<u8>, Vec<MbRun>);

/// Bits over a transcoded text's stand-in bytes (see [`transcode_opt`]): chars in
/// both o200k case classes (`\p{Lm}\p{Lo}\p{M}`, written as `a`), and which of
/// them are marks (`\p{M}`, no letter).
type SideBits = (Vec<u64>, Vec<u64>);

const REP_MARK: u8 = 0xFD;

thread_local! {
    /// [`SideBits`] storage of the o200k family's transcoded scans, reused.
    static O200K_SIDE: std::cell::Cell<SideBits> = const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

/// A run of consecutive multibyte chars of one width in a transcoded text: `n`
/// chars from char index `c`, each `w1 + 1` bytes; `acc` = extra bytes (beyond one
/// per char) of all multibyte chars before the run. CJK text is long runs of
/// 3-byte chars, so this stays small where a per-char table would not.
#[derive(Clone, Copy, Default)]
pub(crate) struct MbRun {
    c: u32,
    n: u32,
    w1: u32,
    acc: u32,
}

/// Maps ascending char offsets of a transcoded text to byte offsets of the
/// original, walking its [`MbRun`]s once.
pub(crate) struct ByteMap<'a> {
    runs: &'a [MbRun],
    k: usize,
    /// Extra bytes of all runs already passed.
    done: u32,
}

impl<'a> ByteMap<'a> {
    #[inline(always)]
    pub(crate) fn new(runs: &'a [MbRun]) -> Self {
        Self {
            runs,
            k: 0,
            done: 0,
        }
    }

    /// Byte offset of char offset `c` (`c` never below the previous call's).
    #[inline(always)]
    pub(crate) fn byte(&mut self, c: usize) -> usize {
        let c = c as u32;
        while let Some(r) = self.runs.get(self.k) {
            if r.c + r.n <= c {
                self.done = r.acc + r.n * r.w1;
                self.k += 1;
                continue;
            }
            if r.c <= c {
                return (c + r.acc + (c - r.c) * r.w1) as usize;
            }
            break;
        }
        (c + self.done) as usize
    }
}

/// Fill `buf` with the one-byte-per-char stand-in of `b` (whose first non-ASCII
/// byte is at `first_na`): ASCII is copied, each non-ASCII char becomes
/// `rep(codepoint)`. `runs` records where the multibyte chars were ([`MbRun`]), so
/// a [`ByteMap`] can take char offsets back to bytes.
#[inline(always)]
fn transcode(
    b: &[u8],
    first_na: usize,
    buf: &mut Vec<u8>,
    runs: &mut Vec<MbRun>,
    mut rep: impl FnMut(u32) -> u8,
) {
    let full = transcode_opt::<false>(b, first_na, buf, runs, &mut SideBits::default(), |cp| {
        Some(rep(cp))
    });
    debug_assert!(full);
}

/// [`transcode`] with a stand-in that may refuse a char (`None`): stops there and
/// returns `false` (the buffers are then to be discarded).
///
/// Non-Latin text comes in stretches of one char width (2 bytes: Cyrillic,
/// Greek, Hebrew, Arabic; 3: CJK, Devanagari, Thai, Ethiopic), each decoded with
/// that width's fixed shifts and recorded as a single [`MbRun`] — the runs a
/// char-at-a-time walk would merge them into.
#[inline(always)]
fn transcode_opt<const SIDE: bool>(
    b: &[u8],
    first_na: usize,
    buf: &mut Vec<u8>,
    runs: &mut Vec<MbRun>,
    side: &mut SideBits,
    mut rep: impl FnMut(u32) -> Option<u8>,
) -> bool {
    buf.clear();
    runs.clear();
    if SIDE {
        // One bit per stand-in byte (at most one per input byte).
        let nw = b.len().div_ceil(64);
        for v in [&mut side.0, &mut side.1] {
            v.clear();
            v.resize(nw, 0);
        }
    }
    // One stand-in byte per input char at most: written through `out` into this
    // room, the length set once at the end (per-char pushes cost a check each).
    buf.reserve(b.len());
    let out = buf.as_mut_ptr();
    let mut o = first_na;
    // SAFETY: `first_na <= b.len()` bytes fit the reserved room.
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out, first_na) };
    let mut acc = 0u32;
    let mut i = first_na;
    // The chars of one width from `i` on: stand-ins written, `i` past them, count.
    // SAFETY (of the unchecked reads): `b` is UTF-8 and `i` a char boundary, so a
    // lead byte of width `w` at `i` has its `w - 1` continuation bytes in bounds;
    // (of the writes) `o <= i` throughout, as every char is at least a byte.
    macro_rules! stretch {
        ($w:literal, $mask:literal, $lead:literal, |$at:ident| $cp:expr) => {{
            let mut n = 0u32;
            while i < b.len() && unsafe { *b.get_unchecked(i) } & $mask == $lead {
                let $at = |k: usize| unsafe { *b.get_unchecked(i + k) } as u32;
                let Some(mut r) = rep($cp) else { return false };
                if SIDE && r >= REP_MARK {
                    // A char in both o200k case classes: `a`, marked in `side`.
                    let (w, bit) = (o >> 6, 1u64 << (o & 63));
                    // SAFETY: `o < b.len()`, and the bitmaps hold `b.len()` bits.
                    unsafe {
                        *side.0.get_unchecked_mut(w) |= bit;
                        if r == REP_MARK {
                            *side.1.get_unchecked_mut(w) |= bit;
                        }
                    }
                    r = b'a';
                }
                unsafe { *out.add(o) = r };
                o += 1;
                i += $w;
                n += 1;
            }
            n
        }};
    }
    loop {
        while i < b.len() && b[i] >= 0x80 {
            let c = o as u32;
            let (w1, n) = if b[i] < 0xE0 {
                let n = stretch!(2, 0xE0, 0xC0, |at| ((at(0) & 0x1F) << 6) | (at(1) & 0x3F));
                (1, n)
            } else if b[i] < 0xF0 {
                let n = stretch!(3, 0xF0, 0xE0, |at| ((at(0) & 0x0F) << 12)
                    | ((at(1) & 0x3F) << 6)
                    | (at(2) & 0x3F));
                (2, n)
            } else {
                let n = stretch!(4, 0xF8, 0xF0, |at| ((at(0) & 0x07) << 18)
                    | ((at(1) & 0x3F) << 12)
                    | ((at(2) & 0x3F) << 6)
                    | (at(3) & 0x3F));
                (3, n)
            };
            runs.push(MbRun { c, n, w1, acc });
            acc += n * w1;
        }
        // The ASCII between: byte by byte while short (between the words of a
        // script, mostly a space or two), then a word-parallel search.
        let gap = i;
        while i < b.len() && i - gap < 8 && b[i] < 0x80 {
            // SAFETY: `o <= i < b.len()`.
            unsafe { *out.add(o) = b[i] };
            o += 1;
            i += 1;
        }
        if i < b.len() && b[i] < 0x80 {
            let r = first_non_ascii(&b[i..]).unwrap_or(b.len() - i);
            // SAFETY: `o <= i` and `i + r <= b.len()`, so the copy fits the room.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(i), out.add(o), r) };
            o += r;
            i += r;
        }
        if i == b.len() {
            // SAFETY: the first `o` bytes are written.
            unsafe { buf.set_len(o) };
            return true;
        }
    }
}

/// cl100k over text with non-ASCII chars (the first at byte `first_na`), still on
/// the bit-parallel scanner: every char becomes one ASCII byte of the same class
/// under the grammar — `\p{L}` → `a`, `\p{N}` → `0`, other `\s` → `\t`, anything
/// else → `!` — the stand-in text is bulk-scanned, and its char offsets are mapped
/// back to bytes.
///
/// Exact because cl100k only ever inspects a non-ASCII char through those four
/// classes: `\r`, `\n`, space and `'` are ASCII, and the contraction letters
/// match ASCII only (see `scan::contraction_len`) — `a` is none of them, so no
/// contraction forms or breaks. Every quantity the grammar counts (the one-char
/// prefix, `\p{N}{1,3}`, the whitespace back-off of `\s+(?!\S)`) counts chars,
/// which the stand-in makes one byte each.
fn scan_cl100k_transcoded<const CAP: u32, F>(
    text: &str,
    first_na: usize,
    mut emit: F,
) -> Result<(), String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    let t = super::unicode_class::tables();
    let b = text.as_bytes();
    let (mut buf, mut mb) = TRANSCODE.take();
    transcode(b, first_na, &mut buf, &mut mb, cl100k_reps(t));
    // SAFETY: every byte pushed is ASCII.
    let ascii = unsafe { std::str::from_utf8_unchecked(&buf) };
    let starts = cl100k_bulk_starts::<CAP>(ascii).expect("transcoded text is ASCII");
    let r = emit_spans_mapped(&starts, &mb, b.len(), &mut emit);
    TRANSCODE.set((buf, mb));
    r
}

// ── GPT-2 ByteLevel regex ─────────────────────────────────────────────────────

// ── DeepSeek: bit-parallel scan of its three sequenced splits ────────────────




/// Per-phase profiling for the bulk cl100k scanner. Off by default; the bench
/// enables it, runs a batch, then reads the accumulated per-phase seconds.
#[doc(hidden)]
pub mod prof {
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;
    pub static ENABLED: AtomicBool = AtomicBool::new(false);
    thread_local! {
        pub static SUMS: Cell<[f64; 7]> = const { Cell::new([0.0; 7]) };
        pub static CALLS: Cell<u64> = const { Cell::new(0) };
    }
}

/// [`try_scan_cl100k_bulk`] with the `\p{N}{1,CAP}` digit cap as a parameter:
/// `3` is cl100k, `1` is Qwen's single-digit `\p{N}` (same grammar otherwise).
pub(crate) fn try_scan_cl100k_bulk_cap<const CAP: u32, F>(
    text: &str,
    emit: F,
) -> Result<bool, String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    match cl100k_bulk_starts::<CAP>(text) {
        None => Ok(false),
        Some(starts) => {
            emit_spans(&starts, text.len(), emit)?;
            Ok(true)
        }
    }
}

/// The start bitmap of [`try_scan_cl100k_bulk_cap`] (`None`: not pure ASCII):
/// the fused one-pass scan ([`family_starts_fused`]), or this grammar's
/// multi-pass scan for the one shape the fused scan hands back.
fn cl100k_bulk_starts<const CAP: u32>(text: &str) -> Option<Bitmap> {
    const { assert!(CAP == 1 || CAP == 3) };
    match family_starts_fused::<true, false, false, CAP, false, false>(
        text.as_bytes(),
        &SideBits::default(),
    ) {
        Fused::Done(starts) => Some(starts),
        Fused::Bad => None,
        Fused::LongRun => cl100k_bulk_starts_multipass::<CAP>(text),
    }
}

/// [`cl100k_bulk_starts`] as separate whole-text passes (classes, punct
/// trailing runs, word rules, newline split, digit cap, contractions): the fused
/// scan's fallback and its differential-test oracle.
fn cl100k_bulk_starts_multipass<const CAP: u32>(text: &str) -> Option<Bitmap> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return Some(Bitmap::zeros(0));
    }
    let prof = prof::ENABLED.load(std::sync::atomic::Ordering::Relaxed);
    let tnow = || std::time::Instant::now();
    let t_start = prof.then(tnow);
    // Materialize class bitmaps via the cheaper bulk classify (5 movemasks); the
    // pure-ASCII bulk path derives `other` at the bitmap level below. `ap`
    // (apostrophes) is kept only for the contraction post-pass.
    let (mut a, mut d, mut o, mut ws, mut nl, mut sp, mut ap) = (
        Bitmap::with_capacity(n),
        Bitmap::with_capacity(n),
        Bitmap::with_capacity(n),
        Bitmap::with_capacity(n),
        Bitmap::with_capacity(n),
        Bitmap::with_capacity(n),
        Bitmap::with_capacity(n),
    );
    let mut off = 0;
    let mut any_ap = 0u64; // OR of all apostrophe words — skip the post-pass if none
    while off < n {
        // SAFETY: NEON is baseline on aarch64; on other targets this is the SWAR path.
        let c = unsafe_bulk_classify::<false, false>(bytes, off);
        if c.bad {
            return None;
        }
        a.push(c.alpha);
        d.push(c.digit);
        ws.push(c.ws);
        nl.push(c.nl);
        sp.push(c.sp);
        ap.push(c.ap);
        any_ap |= c.ap;
        // `other = !(alpha|digit|ws)` (pure ASCII, so exactly `[^\s\p{L}\p{N}]`);
        // apostrophes fall in here naturally, matching the scalar rule. Derived here
        // to avoid a second whole-bitmap pass; the last word's bits past `n` are
        // masked to 0 below.
        o.push(!(c.alpha | c.digit | c.ws));
        off += 64;
    }

    let t_classify = prof.then(tnow);
    let nwords = a.w.len();
    // Bits past `n` in the last `other` word must stay 0 (they read as set from the
    // negation above).
    let last = nwords - 1;
    let tail_bits = n - last * 64; // 1..=64 valid bits in the last word
    if tail_bits < 64 {
        o.w[last] &= (1u64 << tail_bits) - 1;
    }
    let t_other = prof.then(tnow);
    // Run-reduction #2 — punct trailing `[\r\n]*`: newlines in a newline-run whose
    // first char is preceded by `O` belong to that punct token. Iterate only the
    // (sparse) newline bits; fill each qualifying run.
    let punct_trailing = punct_trailing_runs(&nl, &o, &nl);

    let t_pt = prof.then(tnow);
    // Single fused word-loop: word / number / punct starts + whitespace run-start
    // and tail-split, straight into the start bitmap. `ws_content` is kept so the
    // newline-split can be added next (as a sparse write, not a whole pass).
    let mut starts = Bitmap::zeros(n);
    let mut ws_content = Bitmap::zeros(n);
    let mut prev_wp = 0u64; // word_prefix of word w-1 (for the LRS prefix shift)
    let mut prev_wsc = 0u64; // ws_content of word w-1
    // Rolling window: each class vec is read once per word (the lookahead word),
    // the current word is carried forward, and only the previous word's top bit is
    // kept — no per-word re-indexing / bounds checks / edge branches.
    let (av, dv, ov, wsv, nlv, spv, ptvv) =
        (&a.w, &d.w, &o.w, &ws.w, &nl.w, &sp.w, &punct_trailing.w);
    let (mut ca, mut cd, mut co, mut cws, mut cnl, mut csp, mut cpt) =
        (av[0], dv[0], ov[0], wsv[0], nlv[0], spv[0], ptvv[0]);
    let (mut ha, mut ho, mut hsp, mut hd, mut hnl) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for w in 0..nwords {
        let nx = w + 1;
        let na = av.get(nx).copied().unwrap_or(0);
        let nd = dv.get(nx).copied().unwrap_or(0);
        let no = ov.get(nx).copied().unwrap_or(0);
        let nws = wsv.get(nx).copied().unwrap_or(0);
        let nnl = nlv.get(nx).copied().unwrap_or(0);
        let nsp = spv.get(nx).copied().unwrap_or(0);
        let npt = punct_trailing.w.get(nx).copied().unwrap_or(0);

        let aw = ca;
        let dw = cd;
        let ow = co;
        let wsw = cws;
        let nlw = cnl;
        let spw = csp;
        let ptw = cpt;
        let ap_ = (aw << 1) | ha;
        let an = (aw >> 1) | (na << 63);
        let op = (ow << 1) | ho;
        let on = (ow >> 1) | (no << 63);
        let spp = (spw << 1) | hsp;
        let dp = (dw << 1) | hd;
        let nlp = (nlw << 1) | hnl;

        let wp = (ow & an & !op & !spp) | ((wsw & !nlw) & an); // word_prefix
        let wp_prev = (wp << 1) | (prev_wp >> 63);
        let lrs = aw & !ap_;
        let psp = spw & on; // punct space-prefix
        let nonws = wp | (lrs & !wp_prev) | (dw & !dp) | (ow & !op & !spp & !an) | psp;

        let wcw = (wsw & !ptw) & !wp & !psp; // ws_content
        let wsc_prev = (wcw << 1) | (prev_wsc >> 63);
        let wsc_run_start = wcw & !wsc_prev;
        let ws_eff_next = ((wsw & !ptw) >> 1) | ((nws & !npt) << 63);
        let non_nl = !nlw & !nlp;
        let mut ws_tail = wcw & wsc_prev & !ws_eff_next & non_nl;
        if w == nwords - 1 {
            ws_tail &= !(1u64 << ((n - 1) & 63)); // no real non-ws follows the last byte
        }
        starts.w[w] = nonws | wsc_run_start | ws_tail;
        ws_content.w[w] = wcw;
        prev_wp = wp;
        prev_wsc = wcw;
        // advance the window
        ha = aw >> 63;
        ho = ow >> 63;
        hsp = spw >> 63;
        hd = dw >> 63;
        hnl = nlw >> 63;
        ca = na;
        cd = nd;
        co = no;
        cws = nws;
        cnl = nnl;
        csp = nsp;
        cpt = npt;
    }

    let t_compute = prof.then(tnow);
    // Run-reduction #1 — newline split at (last-nl-of-run)+1, written straight into
    // `starts`. Iterates only the sparse newline bits; a newline is its
    // effective-ws run's last iff no newline follows before the run ends. Keeping
    // it in the bitmap (vs re-scanning per token at emit) keeps emit branch-light.
    newline_split(&nl, &ws, &punct_trailing, &ws_content, &mut starts);

    let t_nl = prof.then(tnow);
    // Digit `\p{N}{1,3}` cap, computed word-parallel (bitcannon's fast ASCII path).
    // Instead of walking each digit run scalar-wise, mark every 3rd digit of every
    // run in a whole 64-bit word at once: `nk` holds each position whose two
    // predecessors are also digits (`n & n<<1 & n<<2`), so group boundaries fall out
    // of `m = (m << 3) & nk` iterated only a handful of times per word. Runs that
    // cross a word edge carry `open`/`since` (digits consumed toward the current
    // group at the edge) exactly as bitcannon's `Digits` does. Every bit produced is
    // a legitimate token start, so OR-ing into `starts` is safe (the run-start bits
    // are already set by the compute loop; this adds the interior `{1,3}` cuts). Kept
    // as its own streaming pass — folding it into the compute loop measurably slowed
    // that loop's otherwise branch-free pipeline.
    const { assert!(CAP == 1 || CAP == 3) };
    let mut dopen = false; // a digit run was still open at the previous word's top edge
    let mut dsince = 0u32; // digits of the current group consumed by that open run
    let mut prev_dw = 0u64;
    for w in 0..nwords {
        if CAP == 1 {
            // `\p{N}`: every digit is its own token.
            starts.w[w] |= d.w[w];
            continue;
        }
        let dw = d.w[w];
        let vld = if w == last {
            if tail_bits == 64 {
                !0
            } else {
                (1u64 << tail_bits) - 1
            }
        } else {
            !0
        };
        if dw == 0 {
            dopen = false;
            dsince = 0;
            prev_dw = 0;
            continue;
        }
        let prev_is_digit = (prev_dw >> 63) & 1 != 0;
        // fresh run starts: a digit with no digit immediately before it
        let mut m = dw & vld & !((dw << 1) | u64::from(prev_is_digit));
        // resume a run crossing the edge: place its first in-word group boundary
        // `(CAP - since % CAP) % CAP` digits in from bit 0.
        if dopen && prev_is_digit {
            let mut s = 1u64 & dw; // bit 0 if it is a digit (the run continues)
            for _ in 0..((CAP - dsince % CAP) % CAP) {
                s = (s << 1) & dw & vld;
            }
            m |= s;
        }
        let mut groups = m;
        let nk = dw & (dw << 1) & (dw << 2); // p, p-1, p-2 all digits (cap = 3)
        let mut mm = m;
        while mm != 0 {
            mm = (mm << CAP) & nk;
            groups |= mm;
        }
        starts.w[w] |= groups;
        // carry the run into the next word
        let len = if w == last { tail_bits } else { 64 };
        let next_is_digit = w + 1 < nwords && d.w[w + 1] & 1 != 0;
        // trailing digit run of this word (bitcannon's `trail_run`)
        let tn = if dw & (1u64 << (len - 1)) == 0 {
            0
        } else {
            let z = !dw & vld;
            if z == 0 {
                vld
            } else {
                vld & !((1u64 << (64 - z.leading_zeros())) - 1)
            }
        };
        dopen = tn != 0 && next_is_digit;
        dsince = if dopen {
            // bitcannon's `digits_since`: digits into the current group at the edge
            let g = groups & tn;
            let counted = if g == 0 {
                dsince + (dw & vld & tn).count_ones()
            } else {
                (dw & vld & tn & !((1u64 << (63 - g.leading_zeros())) - 1)).count_ones()
            };
            counted % CAP
        } else {
            0
        };
        prev_dw = dw;
    }

    // Contraction alternative `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — highest priority, so a
    // contraction cuts the letter run behind it (`'store` → `'s`, `tore`). The
    // apostrophe already opens a token (word-prefix rule), so two things remain: the
    // literal is one token (clear any interior start), and the char after it opens the
    // next token. Apostrophes are ~0.1–0.7 % of bytes, so read the literal scalar-side
    // at the sparse apostrophe start-bits rather than as a per-suffix-letter stream.
    // No chaining loop is needed: the char after a contraction, if itself an
    // apostrophe, has a letter predecessor and so is already a natural start-bit.
    if any_ap != 0 {
        for w in 0..nwords {
            let mut bits = ap.w[w] & starts.w[w];
            while bits != 0 {
                let p = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let k = contraction_len(bytes, p);
                if k == 0 {
                    continue;
                }
                // the literal `(p, p + k)` is interior — it opens nothing (letters
                // never carry an interior start, but clear defensively for parity)
                for q in (p + 1)..(p + k) {
                    starts.w[q >> 6] &= !(1u64 << (q & 63));
                }
                // ...and the char after the literal opens the next token
                if p + k < n {
                    starts.w[(p + k) >> 6] |= 1u64 << ((p + k) & 63);
                }
            }
        }
    }

    let t_digit = prof.then(tnow);
    if prof {
        let t_emit = tnow();
        let secs = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64();
        let ts = [
            secs(t_start.unwrap(), t_classify.unwrap()),
            secs(t_classify.unwrap(), t_other.unwrap()),
            secs(t_other.unwrap(), t_pt.unwrap()),
            secs(t_pt.unwrap(), t_compute.unwrap()),
            secs(t_compute.unwrap(), t_nl.unwrap()),
            secs(t_nl.unwrap(), t_digit.unwrap()),
            secs(t_digit.unwrap(), t_emit),
        ];
        prof::SUMS.with(|s| {
            let mut acc = s.get();
            for i in 0..7 {
                acc[i] += ts[i];
            }
            s.set(acc);
        });
        prof::CALLS.with(|c| c.set(c.get() + 1));
    }
    Some(starts)
}

/// Emit one span per consecutive pair of start bits — branch-free. No start bit is
/// ever set at a position `>= n`, so the walk needs no per-span range check.
#[inline(always)]
fn emit_spans<F>(starts: &Bitmap, n: usize, mut emit: F) -> Result<(), String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    let mut prev_start = usize::MAX;
    for wk in 0..starts.w.len() {
        let base = wk * 64;
        let mut bits = starts.w[wk];
        while bits != 0 {
            let s = base + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if prev_start != usize::MAX {
                emit(prev_start, s)?;
            }
            prev_start = s;
        }
    }
    if prev_start != usize::MAX {
        emit(prev_start, n)?;
    }
    Ok(())
}

/// [`emit_spans`] for a start bitmap over transcoded text (one byte per char):
/// char offsets become byte offsets on the fly through a [`ByteMap`] cursor over
/// the multibyte runs.
#[inline(always)]
fn emit_spans_mapped<F>(
    starts: &Bitmap,
    runs: &[MbRun],
    n_bytes: usize,
    mut emit: F,
) -> Result<(), String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    let mut map = ByteMap::new(runs);
    let mut prev = usize::MAX;
    for wk in 0..starts.w.len() {
        let base = wk * 64;
        let mut bits = starts.w[wk];
        while bits != 0 {
            let c = base + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let b = map.byte(c);
            if prev != usize::MAX {
                emit(prev, b)?;
            }
            prev = b;
        }
    }
    if prev != usize::MAX {
        emit(prev, n_bytes)?;
    }
    Ok(())
}

/// Bulk o200k pretoken scan over pure-ASCII `text`. Same bit-parallel engine as
/// [`scan_cl100k_bulk`], with o200k's three grammar differences:
///  1. **word case-split** — a letter run splits at every lower→upper transition
///     (`HelloWorld` → `Hello`, `World`; `HTTPRequest` stays whole), which for ASCII
///     is exactly the `[A-Z]*[a-z]+` / `[A-Z]+[a-z]*` alternation;
///  2. **contraction is a suffix** glued onto the word (`don't` → one token), the
///     inverse of cl100k — a scalar post-pass *merges* it rather than splitting;
///  3. **punct trailing is `[\r\n/]*`** (cl100k's is `[\r\n]*`) — a punct run's tail
///     absorbs `/` as well as newlines.
///
/// Returns `Err` on any non-ASCII byte (caller falls back to the scalar path).
/// Verified byte-exact against `scan::scan_core(O200k, …)` (`o200k_bulk_matches_scalar`).
pub(crate) fn try_scan_o200k_bulk<F>(text: &str, emit: F) -> Result<bool, String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    match o200k_bulk_starts::<true, true, 3, false>(text.as_bytes()) {
        None => Ok(false),
        Some(starts) => {
            emit_spans(&starts, text.len(), emit)?;
            Ok(true)
        }
    }
}

/// The start bitmap of [`try_scan_o200k_bulk`] (`None`: not pure ASCII), for the
/// o200k family: `SLASH` = the punct tail is `[\r\n/]*` (o200k, tekken; Kimi's is
/// `[\r\n]*`), `CONTR` = letter tokens take the contraction suffix (not tekken),
/// `CAP` = the `\p{N}{1,CAP}` digit cap (tekken: 1). Kimi differs from o200k in
/// ASCII only by its tail (its `[\p{Han}]+` arm and Han-less classes are non-ASCII).
///
/// One forward pass: each 64-byte block is classified one block ahead and its
/// start bits derived in place — the boundary algebra of
/// [`o200k_bulk_starts_multipass`], whose passes each need at most the next
/// word, fused into one loop with only the start bitmap materialized. The one
/// rule that can look further, the newline split's "a newline later in this
/// whitespace run", reads the next word; a run spanning a whole word without a
/// newline (64 blanks — rare) takes the multi-pass scan instead.
fn o200k_bulk_starts<const SLASH: bool, const CONTR: bool, const CAP: u32, const HAN: bool>(
    bytes: &[u8],
) -> Option<Bitmap> {
    const { assert!(CAP == 1 || CAP == 3) };
    match family_starts_fused::<false, SLASH, CONTR, CAP, HAN, false>(bytes, &SideBits::default()) {
        Fused::Done(starts) => Some(starts),
        Fused::Bad => None,
        Fused::LongRun => o200k_bulk_starts_multipass::<SLASH, CONTR, CAP, HAN>(bytes),
    }
}

/// Outcome of [`family_starts_fused`].
enum Fused {
    Done(Bitmap),
    /// A char no class covers (the caller's fallback).
    Bad,
    /// A whitespace run spans a whole word with no newline: use the multi-pass scan.
    LongRun,
}

/// One word's classes for [`family_starts_fused`] (`o` masked to the text).
#[derive(Clone, Copy, Default)]
struct OWord {
    a: u64,
    d: u64,
    o: u64,
    ws: u64,
    nl: u64,
    sp: u64,
    ap: u64,
    up: u64,
    slash: u64,
    han: u64,
    /// With `BOTH`: letters in both case classes (`a` stand-ins), and marks.
    both: u64,
    mark: u64,
}

/// See [`o200k_bulk_starts`]; with `CL` the cl100k grammar instead (see
/// [`cl100k_bulk_starts`]): its letter runs are not case-split, and its
/// contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)` is a token of its own rather than a
/// suffix (`SLASH`, `CONTR` and `HAN` are then false).
#[inline(always)]
fn family_starts_fused<
    const CL: bool,
    const SLASH: bool,
    const CONTR: bool,
    const CAP: u32,
    const HAN: bool,
    const BOTH: bool,
>(
    bytes: &[u8],
    side: &SideBits,
) -> Fused {
    const { assert!(!CL || !(SLASH || CONTR || HAN || BOTH)) };
    let n = bytes.len();
    if n == 0 {
        return Fused::Done(Bitmap::zeros(0));
    }
    let nwords = n.div_ceil(64);
    let last = nwords - 1;
    let tail_bits = n - last * 64;
    let classify = |k: usize| -> Option<OWord> {
        // cl100k needs no case classes.
        let c = if CL {
            unsafe_bulk_classify::<false, false>(bytes, k * 64)
        } else {
            unsafe_bulk_classify::<true, HAN>(bytes, k * 64)
        };
        if c.bad {
            return None;
        }
        // A Han stand-in is none of letter / digit / space / punct (Kimi).
        let mut o = !(c.alpha | c.digit | c.ws | c.han);
        if k == last && tail_bits < 64 {
            o &= (1u64 << tail_bits) - 1;
        }
        Some(OWord {
            a: c.alpha,
            d: c.digit,
            o,
            ws: c.ws,
            nl: c.nl,
            sp: c.sp,
            ap: c.ap,
            up: c.up,
            slash: c.slash,
            han: if HAN { c.han } else { 0 },
            both: if BOTH {
                side.0.get(k).copied().unwrap_or(0)
            } else {
                0
            },
            mark: if BOTH {
                side.1.get(k).copied().unwrap_or(0)
            } else {
                0
            },
        })
    };
    // Punct trailing `[\r\n/]*` of a word (`fill_forward` of the newline-run starts
    // right after an `other` char), given the previous word and the carry.
    let trailing = |c: &OWord, prev_nl: u64, prev_o: u64, carry: bool| -> (u64, bool) {
        let start = c.nl & !((c.nl << 1) | (prev_nl >> 63)) & ((c.o << 1) | (prev_o >> 63));
        let class = if SLASH { c.nl | c.slash } else { c.nl };
        fill_forward(start, class, carry)
    };

    let mut starts = Bitmap::zeros(n);
    let Some(mut cur) = classify(0) else {
        return Fused::Bad;
    };
    let (mut pt, mut pt_carry) = trailing(&cur, 0, 0, false);
    // Carries from the previous word.
    let (mut prev, mut prev_wp, mut prev_wsc) = (OWord::default(), 0u64, 0u64);
    let mut prev_ow_open = 0u64;
    // Digit cap state (see `o200k_bulk_starts_multipass`).
    let (mut dopen, mut dsince) = (false, 0u32);
    // Contraction merges reaching into this word from the previous one.
    let (mut pend_clear, mut pend_set, mut after_contraction) = (0u64, 0u64, usize::MAX);
    // With `BOTH`: whether the letter before this word is in a lower run that holds
    // a lower-only letter (see the case split below).
    let mut lower_seen = false;
    for w in 0..nwords {
        // The next word, one block ahead, and its punct trailing.
        let (next, npt, npt_carry) = if w < last {
            let Some(nx) = classify(w + 1) else {
                return Fused::Bad;
            };
            let (t, c) = trailing(&nx, cur.nl, cur.o, pt_carry);
            (nx, t, c)
        } else {
            (OWord::default(), 0, false)
        };

        // Word rules — o200k's case split, trailing chars kept out of punct runs.
        let ow_open = cur.o & !pt;
        let no_open = next.o & !npt;
        let ap_ = (cur.a << 1) | (prev.a >> 63);
        let an = (cur.a >> 1) | (next.a << 63);
        let op = (ow_open << 1) | (prev_ow_open >> 63);
        let on = (ow_open >> 1) | ((no_open & 1) << 63);
        let spp = (cur.sp << 1) | (prev.sp >> 63);
        let dp = (cur.d << 1) | (prev.d >> 63);
        // An uppercase letter opens a token after a lowercase one (o200k splits
        // `[U]*[L]+` runs at each lower→upper step). With letters in both classes
        // (`\p{Lm}\p{Lo}\p{M}`: `U` and `L` share them), after the run of lower-or-
        // both letters before it holds a lower-only one. When that run holds none,
        // the uppercase run continues the token — unless it is the last of its
        // `[U]` run: then `[U]*` backtracks to the both-class letter before it (the
        // `[L]+`) and the run opens a token (`both_split`).
        let (lop, both_split) = if BOTH {
            let lower = cur.a & !cur.up;
            let (q, carry) = fill_forward(lower & !cur.both, lower, lower_seen);
            let lop = (q << 1) | u64::from(lower_seen);
            lower_seen = carry;
            // A mark right after punct may belong to the punct run instead (the
            // grammar's `[^\s\p{L}\p{N}]` holds marks): the scalar scan's call.
            if cur.mark & ((cur.o << 1) | (prev.o >> 63)) != 0 {
                return Fused::Bad;
            }
            let bp = (cur.both << 1) | (prev.both >> 63);
            let (mut cand, mut split) = (cur.up & bp & !lop, 0u64);
            while cand != 0 {
                let c = cand.trailing_zeros();
                cand &= cand - 1;
                let after = c + (cur.up >> c).trailing_ones();
                if after >= 64 {
                    return Fused::Bad; // (the run crosses into the next word: rare)
                }
                if cur.a >> after & 1 == 0 {
                    split |= 1 << c;
                }
            }
            (lop, split)
        } else {
            let low = cur.a & !cur.up;
            ((low << 1) | ((prev.a & !prev.up) >> 63), 0)
        };
        let wp = (ow_open & an & !op & !spp) | ((cur.ws & !cur.nl) & an);
        let wp_prev = (wp << 1) | (prev_wp >> 63);
        let lrs = cur.a & !ap_;
        let case_split = if CL { 0 } else { cur.up & lop | both_split };
        let psp = cur.sp & on;
        let nonws =
            wp | (lrs & !wp_prev) | case_split | (cur.d & !dp) | (ow_open & !op & !spp & !an) | psp;
        let wcw = (cur.ws & !pt) & !wp & !psp;
        let wsc_prev = (wcw << 1) | (prev_wsc >> 63);
        let wsc_run_start = wcw & !wsc_prev;
        let ws_eff_next = ((cur.ws & !pt) >> 1) | ((next.ws & !npt) << 63);
        let non_nl = !cur.nl & !((cur.nl << 1) | (prev.nl >> 63));
        let mut ws_tail = wcw & wsc_prev & !ws_eff_next & non_nl;
        if w == last {
            ws_tail &= !(1u64 << ((n - 1) & 63));
        }
        let mut st = nonws | wsc_run_start | ws_tail;

        // Newline split: a token opens right after a whitespace run's last newline —
        // where no newline follows in the run. That run may continue into the next
        // word: whether a newline lies in its part there is the backward carry.
        let run = cur.ws & !pt;
        let after_nl = (cur.nl << 1) | (prev.nl >> 63);
        let carry_in = {
            let r = next.ws & !npt;
            if r & 1 == 0 {
                false
            } else {
                let len = r.trailing_ones();
                if len == 64 && next.nl & r == 0 {
                    // The run spans the next word and holds no newline there.
                    return Fused::LongRun;
                }
                let head = if len == 64 { !0 } else { (1u64 << len) - 1 };
                next.nl & r & head != 0
            }
        };
        let later_nl = if cur.nl & run == 0 && !carry_in {
            0
        } else {
            fill_forward((cur.nl & run).reverse_bits(), run.reverse_bits(), carry_in)
                .0
                .reverse_bits()
        };
        st |= after_nl & wcw & !later_nl;

        // Digit cap `\p{N}{1,CAP}`.
        let dw = cur.d;
        if CAP == 1 {
            st |= dw;
        } else if dw == 0 {
            dopen = false;
            dsince = 0;
        } else {
            let vld = if w == last && tail_bits < 64 {
                (1u64 << tail_bits) - 1
            } else {
                !0
            };
            let prev_is_digit = (prev.d >> 63) & 1 != 0;
            let mut m = dw & vld & !((dw << 1) | u64::from(prev_is_digit));
            if dopen && prev_is_digit {
                let mut s = 1u64 & dw;
                for _ in 0..((CAP - dsince % CAP) % CAP) {
                    s = (s << 1) & dw & vld;
                }
                m |= s;
            }
            let mut groups = m;
            let nk = dw & (dw << 1) & (dw << 2);
            let mut mm = m;
            while mm != 0 {
                mm = (mm << CAP) & nk;
                groups |= mm;
            }
            st |= groups;
            let len = if w == last { tail_bits } else { 64 };
            let next_is_digit = w < last && next.d & 1 != 0;
            let tn = if dw & (1u64 << (len - 1)) == 0 {
                0
            } else {
                let z = !dw & vld;
                if z == 0 {
                    vld
                } else {
                    vld & !((1u64 << (64 - z.leading_zeros())) - 1)
                }
            };
            dopen = tn != 0 && next_is_digit;
            dsince = if dopen {
                let g = groups & tn;
                let counted = if g == 0 {
                    dsince + (dw & vld & tn).count_ones()
                } else {
                    (dw & vld & tn & !((1u64 << (63 - g.leading_zeros())) - 1)).count_ones()
                };
                counted % CAP
            } else {
                0
            };
        }

        // Contraction suffix, glued onto the preceding word (see the multi-pass
        // scan): first what a contraction from the previous word did here.
        if CONTR {
            st = (st & !pend_clear) | pend_set;
            (pend_clear, pend_set) = (0, 0);
            let mut bits = cur.ap & st;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = w * 64 + b;
                if p == after_contraction {
                    continue; // opens a new word, not a suffix of the previous one
                }
                let letter_before = if b == 0 {
                    prev.a >> 63 != 0
                } else {
                    cur.a >> (b - 1) & 1 != 0
                };
                if p == 0 || !letter_before {
                    continue;
                }
                let k = contraction_len(bytes, p);
                if k == 0 {
                    continue;
                }
                // Clear `[p, p + k)` and open a token at `p + k` (possibly in the
                // next word).
                let (e, set) = (p + k, p + k < n);
                // The token after the suffix starts a new case run, which the case
                // split above (run through the suffix's letter) did not see: when it
                // begins with a both-class letter, the scalar scan decides.
                if BOTH && set && side.0.get(e >> 6).is_some_and(|&x| x >> (e & 63) & 1 != 0) {
                    return Fused::Bad;
                }
                if e <= (w + 1) * 64 {
                    let hi = e - w * 64; // <= 64
                    let m = if hi == 64 { !0 } else { (1u64 << hi) - 1 };
                    st &= !(m & !((1u64 << b) - 1));
                    if set {
                        if hi < 64 {
                            st |= 1u64 << hi;
                        } else {
                            pend_set |= 1;
                        }
                    }
                } else {
                    st &= !(!0u64 << b);
                    let hi = e - (w + 1) * 64; // 1..=2
                    pend_clear |= (1u64 << hi) - 1;
                    if set {
                        pend_set |= 1u64 << hi;
                    }
                }
                after_contraction = e;
            }
        }

        // cl100k's contraction alternative — highest priority, so it cuts the letter
        // run behind it (`'store` → `'s`, `tore`). The apostrophe already opens a
        // token (word-prefix rule); the literal's interior opens nothing, and the
        // char after it opens the next token — possibly in the next word.
        if CL {
            st = (st & !pend_clear) | pend_set;
            (pend_clear, pend_set) = (0, 0);
            let mut bits = cur.ap & st;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = w * 64 + b;
                let k = contraction_len(bytes, p);
                if k == 0 {
                    continue;
                }
                let (e, set) = (p + k, p + k < n);
                let keep = u64::MAX >> (63 - b); // bits 0..=b
                let hi = e - w * 64; // b + 2 ..= b + 3
                if hi <= 64 {
                    let upto = if hi == 64 { !0 } else { (1u64 << hi) - 1 };
                    st &= !(upto & !keep);
                    if set {
                        if hi < 64 {
                            st |= 1u64 << hi;
                        } else {
                            pend_set |= 1;
                        }
                    }
                } else {
                    st &= keep;
                    let h = hi - 64; // 1..=2
                    pend_clear |= (1u64 << h) - 1;
                    if set {
                        pend_set |= 1u64 << h;
                    }
                }
            }
        }

        // Kimi's `[\p{Han}]+`: a run of Han letters opens a token.
        if HAN {
            st |= cur.han & !((cur.han << 1) | (prev.han >> 63));
        }
        starts.w[w] = st;

        prev = cur;
        prev_wp = wp;
        prev_wsc = wcw;
        prev_ow_open = ow_open;
        cur = next;
        pt = npt;
        pt_carry = npt_carry;
    }
    Fused::Done(starts)
}

/// [`o200k_bulk_starts`] as separate passes over whole-text class bitmaps: the
/// reference the fused scan is checked against, and its fallback for long runs.
fn o200k_bulk_starts_multipass<
    const SLASH: bool,
    const CONTR: bool,
    const CAP: u32,
    const HAN: bool,
>(
    bytes: &[u8],
) -> Option<Bitmap> {
    const { assert!(CAP == 1 || CAP == 3) };
    let n = bytes.len();
    if n == 0 {
        return Some(Bitmap::zeros(0));
    }
    // Materialize class bitmaps (o200k needs case + `/`): `up` (uppercase) and
    // `slash` are the `CASED` extras; `lo` (lowercase letters) is derived below.
    let (mut a, mut d, mut o, mut ws, mut nl, mut sp, mut ap, mut up, mut slash) = (
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
        Bitmap::zeros(n),
    );
    let mut hb = if HAN {
        Bitmap::zeros(n)
    } else {
        Bitmap::zeros(0)
    };
    let mut any_han = 0u64;
    let mut off = 0;
    let mut wk = 0;
    let mut any_ap = 0u64;
    while off < n {
        // SAFETY: NEON is baseline on aarch64; on other targets this is the SWAR path.
        let c = unsafe_bulk_classify::<true, HAN>(bytes, off);
        if c.bad {
            return None;
        }
        a.w[wk] = c.alpha;
        d.w[wk] = c.digit;
        ws.w[wk] = c.ws;
        nl.w[wk] = c.nl;
        sp.w[wk] = c.sp;
        ap.w[wk] = c.ap;
        up.w[wk] = c.up;
        slash.w[wk] = c.slash;
        any_ap |= c.ap;
        // A Han stand-in is none of letter / digit / space / punct (Kimi).
        o.w[wk] = !(c.alpha | c.digit | c.ws | c.han);
        if HAN {
            hb.w[wk] = c.han;
            any_han |= c.han;
        }
        off += 64;
        wk += 1;
    }

    let nwords = a.w.len();
    let last = nwords - 1;
    let tail_bits = n - last * 64;
    if tail_bits < 64 {
        o.w[last] &= (1u64 << tail_bits) - 1;
    }

    // Run-reduction #2 — punct trailing `[\r\n/]*`: a `[\r\n/]` run whose first char
    // is a newline immediately after an `O` char (the other-run stopped at the
    // newline; `/` inside the run continues it). Iterate the sparse newline bits.
    let mut trail_class = Bitmap::zeroed_words(nl.w.len());
    for ((t, a), b) in trail_class.w.iter_mut().zip(&nl.w).zip(&slash.w) {
        *t = if SLASH { a | b } else { *a };
    }
    let punct_trailing = punct_trailing_runs(&nl, &o, &trail_class);

    // Fused word-loop → start bitmap. Adds o200k's case-split term `up & lo_prev`
    // and excludes trailing-run chars (`ptw`) from the token-opening `other` uses.
    let mut starts = Bitmap::zeros(n);
    let mut ws_content = Bitmap::zeros(n);
    let mut prev_wp = 0u64;
    let mut prev_wsc = 0u64;
    let (av, dv, ov, wsv, nlv, spv, upv, ptvv) = (
        &a.w,
        &d.w,
        &o.w,
        &ws.w,
        &nl.w,
        &sp.w,
        &up.w,
        &punct_trailing.w,
    );
    let (mut ca, mut cd, mut co, mut cws, mut cnl, mut csp, mut cup, mut cpt) =
        (av[0], dv[0], ov[0], wsv[0], nlv[0], spv[0], upv[0], ptvv[0]);
    let (mut ha, mut ho, mut hsp, mut hlo) = (0u64, 0u64, 0u64, 0u64);
    for w in 0..nwords {
        let nx = w + 1;
        let na = av.get(nx).copied().unwrap_or(0);
        let nd = dv.get(nx).copied().unwrap_or(0);
        let no = ov.get(nx).copied().unwrap_or(0);
        let nws = wsv.get(nx).copied().unwrap_or(0);
        let nnl = nlv.get(nx).copied().unwrap_or(0);
        let nsp = spv.get(nx).copied().unwrap_or(0);
        let nup = upv.get(nx).copied().unwrap_or(0);
        let npt = ptvv.get(nx).copied().unwrap_or(0);

        let aw = ca;
        let dw = cd;
        let ow = co;
        let wsw = cws;
        let nlw = cnl;
        let spw = csp;
        let upw = cup;
        let ptw = cpt;
        let low = aw & !upw; // lowercase letters
        // An `other` that can open/body a punct token — i.e. not a `[\r\n/]*` trailing
        // char. `op`/`on` (prev/next is a body-other) are computed from this so a
        // trailing char never chains onto the punct token before or after it.
        let ow_open = ow & !ptw;
        let no_open = no & !npt;
        let ap_ = (aw << 1) | ha;
        let an = (aw >> 1) | (na << 63);
        let op = (ow_open << 1) | ho;
        let on = (ow_open >> 1) | ((no_open & 1) << 63);
        let spp = (spw << 1) | hsp;
        let dp = (dw << 1) | hd_zero(w, &d.w);
        let lop = (low << 1) | hlo; // lowercase shifted: previous byte was lowercase

        let wp = (ow_open & an & !op & !spp) | ((wsw & !nlw) & an);
        let wp_prev = (wp << 1) | (prev_wp >> 63);
        let lrs = aw & !ap_;
        let case_split = upw & lop; // uppercase preceded by lowercase
        let psp = spw & on;
        let nonws =
            wp | (lrs & !wp_prev) | case_split | (dw & !dp) | (ow_open & !op & !spp & !an) | psp;

        let wcw = (wsw & !ptw) & !wp & !psp;
        let wsc_prev = (wcw << 1) | (prev_wsc >> 63);
        let wsc_run_start = wcw & !wsc_prev;
        let ws_eff_next = ((wsw & !ptw) >> 1) | ((nws & !npt) << 63);
        let non_nl = !nlw & !((nlw << 1) | hnl_zero(w, &nl.w));
        let mut ws_tail = wcw & wsc_prev & !ws_eff_next & non_nl;
        if w == last {
            ws_tail &= !(1u64 << ((n - 1) & 63));
        }
        starts.w[w] = nonws | wsc_run_start | ws_tail;
        ws_content.w[w] = wcw;
        prev_wp = wp;
        prev_wsc = wcw;

        ha = aw >> 63;
        ho = ow_open >> 63;
        hsp = spw >> 63;
        hlo = low >> 63;
        ca = na;
        cd = nd;
        co = no;
        cws = nws;
        cnl = nnl;
        csp = nsp;
        cup = nup;
        cpt = npt;
    }

    // Run-reduction #1 — newline split (identical to cl100k: `\s*[\r\n]+` runs
    // through its run's last newline; a token opens right after it).
    newline_split(&nl, &ws, &punct_trailing, &ws_content, &mut starts);

    // Digit `\p{N}{1,3}` cap — identical to cl100k.
    if CAP == 1 {
        // `\p{N}`: every digit is its own token.
        for (st, &dw) in starts.w.iter_mut().zip(&d.w) {
            *st |= dw;
        }
    } else {
        let mut dopen = false;
        let mut dsince = 0u32;
        let mut prev_dw = 0u64;
        for w in 0..nwords {
            let dw = d.w[w];
            let vld = if w == last {
                if tail_bits == 64 {
                    !0
                } else {
                    (1u64 << tail_bits) - 1
                }
            } else {
                !0
            };
            if dw == 0 {
                dopen = false;
                dsince = 0;
                prev_dw = 0;
                continue;
            }
            let prev_is_digit = (prev_dw >> 63) & 1 != 0;
            let mut m = dw & vld & !((dw << 1) | u64::from(prev_is_digit));
            if dopen && prev_is_digit {
                let mut s = 1u64 & dw;
                for _ in 0..((CAP - dsince % CAP) % CAP) {
                    s = (s << 1) & dw & vld;
                }
                m |= s;
            }
            let mut groups = m;
            let nk = dw & (dw << 1) & (dw << 2);
            let mut mm = m;
            while mm != 0 {
                mm = (mm << CAP) & nk;
                groups |= mm;
            }
            starts.w[w] |= groups;
            let len = if w == last { tail_bits } else { 64 };
            let next_is_digit = w + 1 < nwords && d.w[w + 1] & 1 != 0;
            let tn = if dw & (1u64 << (len - 1)) == 0 {
                0
            } else {
                let z = !dw & vld;
                if z == 0 {
                    vld
                } else {
                    vld & !((1u64 << (64 - z.leading_zeros())) - 1)
                }
            };
            dopen = tn != 0 && next_is_digit;
            dsince = if dopen {
                let g = groups & tn;
                let counted = if g == 0 {
                    dsince + (dw & vld & tn).count_ones()
                } else {
                    (dw & vld & tn & !((1u64 << (63 - g.leading_zeros())) - 1)).count_ones()
                };
                counted % CAP
            } else {
                0
            };
            prev_dw = dw;
        }
    }

    // Contraction suffix `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — o200k glues it onto the
    // preceding word, so *merge* rather than split: at each apostrophe start-bit that
    // follows a letter and opens a valid contraction, clear the token starts across
    // `[p, p + k)` (the apostrophe and its letters) and open the next token after it.
    // A word takes at most ONE contraction (`(contraction)?`), so this is a
    // left-to-right pass: an apostrophe sitting exactly where a just-merged
    // contraction ended is a NEW word's prefix (its preceding letter is a contraction
    // letter, not a base-word letter), so it does not merge — that is how
    // `'all'd've` becomes `'all'd`, `'ve` rather than one token.
    if CONTR && any_ap != 0 {
        let mut after_contraction = usize::MAX;
        for w in 0..nwords {
            let mut bits = ap.w[w] & starts.w[w];
            while bits != 0 {
                let p = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if p == after_contraction {
                    continue; // opens a new word, not a suffix of the previous one
                }
                if p == 0 || !a.get(p - 1) {
                    continue; // not a word suffix — leave to the normal rules
                }
                let k = contraction_len(bytes, p);
                if k == 0 {
                    continue;
                }
                for q in p..(p + k) {
                    starts.w[q >> 6] &= !(1u64 << (q & 63));
                }
                if p + k < n {
                    starts.w[(p + k) >> 6] |= 1u64 << ((p + k) & 63);
                }
                after_contraction = p + k;
            }
        }
    }

    // Kimi's `[\p{Han}]+` over Han letters (the stand-in `0x80`, see `kimi_rep`): a
    // run of them is always its own token — no prefix joins it, and no other class
    // contains a Han letter — so its first char opens one; what follows it opens one
    // by its own rules.
    if HAN && any_han != 0 {
        let mut prev = 0u64;
        for (st, &h) in starts.w.iter_mut().zip(&hb.w) {
            *st |= h & !((h << 1) | prev);
            prev = h >> 63;
        }
    }
    Some(starts)
}

/// [`try_scan_o200k_bulk`], with "not pure ASCII" reported as an `Err` (nothing emitted).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn scan_o200k_bulk<F>(text: &str, emit: F) -> Result<(), String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    if try_scan_o200k_bulk(text, emit)? {
        Ok(())
    } else {
        Err("non-ascii".into())
    }
}

/// Previous-word carry bit for `digit` at word `w` (bit 63 of word `w-1`, else 0).
#[inline]
fn hd_zero(w: usize, dw: &[u64]) -> u64 {
    if w > 0 { dw[w - 1] >> 63 } else { 0 }
}

/// Previous-word carry bit for `nl` at word `w` (bit 63 of word `w-1`, else 0).
#[inline]
fn hnl_zero(w: usize, nlw: &[u64]) -> u64 {
    if w > 0 { nlw[w - 1] >> 63 } else { 0 }
}

// ── x86-64 AVX2 classify kernels ─────────────────────────────────────────────

/// AVX2 versions of the classify kernels (x86-64), selected at runtime. Each
/// classifies a 64-byte block as two 32-byte vectors and gathers every class with
/// one `movemask` per half — the portable SWAR kernel spends ~25x the instructions
/// on the same block. Outputs are bit-identical to the portable kernels
/// (`avx2_matches_portable`), including the zeroed bits past a short final block.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)] // AVX2 intrinsics; every fn is an unsafe contract
mod avx2 {
    use std::arch::x86_64::*;

    use super::{BulkClasses, Classes};

    /// Whether this CPU runs the AVX2 kernels (cached by `std` after the first call).
    #[inline(always)]
    pub(super) fn available() -> bool {
        std::is_x86_feature_detected!("avx2")
    }

    /// The 64-byte block at `off` as two vectors, zero-filled past the end of
    /// `bytes`, plus the mask of its valid bits.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load(bytes: &[u8], off: usize) -> (__m256i, __m256i, u64) {
        if off + 64 <= bytes.len() {
            let p = bytes.as_ptr().add(off);
            return (
                _mm256_loadu_si256(p as *const __m256i),
                _mm256_loadu_si256(p.add(32) as *const __m256i),
                !0,
            );
        }
        let tail = &bytes[off.min(bytes.len())..];
        let mut buf = [0u8; 64];
        buf[..tail.len()].copy_from_slice(tail);
        let p = buf.as_ptr();
        (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_loadu_si256(p.add(32) as *const __m256i),
            (1u64 << tail.len()) - 1, // tail.len() < 64 here
        )
    }

    /// Lane masks of both halves → one 64-bit class word (lane `j` → bit `j`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mm(lo: __m256i, hi: __m256i) -> u64 {
        (_mm256_movemask_epi8(lo) as u32 as u64) | ((_mm256_movemask_epi8(hi) as u32 as u64) << 32)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eq(v: __m256i, c: u8) -> __m256i {
        _mm256_cmpeq_epi8(v, _mm256_set1_epi8(c as i8))
    }

    /// Lanes in `[lo, hi]` for ASCII bounds `1 <= lo <= hi < 0x7F`. The compare is
    /// signed, so bytes `>= 0x80` (negative) never match.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn range(v: __m256i, lo: u8, hi: u8) -> __m256i {
        _mm256_and_si256(
            _mm256_cmpgt_epi8(v, _mm256_set1_epi8(lo as i8 - 1)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8(hi as i8 + 1), v),
        )
    }

    /// `[A-Za-z]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn alpha(v: __m256i) -> __m256i {
        range(_mm256_or_si256(v, _mm256_set1_epi8(0x20)), b'a', b'z')
    }

    /// `\s` over ASCII: `\t`..=`\r` and space.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn ws(v: __m256i) -> __m256i {
        _mm256_or_si256(range(v, 0x09, 0x0D), eq(v, b' '))
    }

    /// `[\r\n]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn nl(v: __m256i) -> __m256i {
        _mm256_or_si256(eq(v, b'\n'), eq(v, b'\r'))
    }

    /// Apply a per-vector class test to both halves and gather the class word.
    macro_rules! word {
        ($lo:expr, $hi:expr, $f:expr) => {
            mm($f($lo), $f($hi))
        };
    }


    /// AVX2 [`super::classify_block_bulk_portable`].
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn classify_block_bulk<const CASED: bool, const HAN: bool>(
        bytes: &[u8],
        off: usize,
    ) -> BulkClasses {
        let (lo, hi, valid) = load(bytes, off);
        let nonascii = mm(lo, hi) & valid;
        let han = if HAN {
            word!(lo, hi, |v| eq(v, 0x80)) & valid
        } else {
            0
        };
        let (up, slash) = if CASED {
            (
                word!(lo, hi, |v| range(v, b'A', b'Z')) & valid,
                word!(lo, hi, |v| eq(v, b'/')) & valid,
            )
        } else {
            (0, 0)
        };
        BulkClasses {
            alpha: word!(lo, hi, alpha) & valid,
            digit: word!(lo, hi, |v| range(v, b'0', b'9')) & valid,
            ws: word!(lo, hi, ws) & valid,
            nl: word!(lo, hi, nl) & valid,
            sp: word!(lo, hi, |v| eq(v, b' ')) & valid,
            ap: word!(lo, hi, |v| eq(v, b'\'')) & valid,
            up,
            slash,
            han,
            // Only non-ASCII is bad — except Kimi's Han stand-in `0x80` when `HAN`.
            bad: nonascii & !han != 0,
        }
    }

}

/// AVX-512BW class kernels: the 64-byte block is one vector and every class
/// test lands in a mask register — a third of the AVX2 kernels' instructions
/// (two halves, a `movemask` each), and the tail is a masked load, not a copy.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx512 {
    use std::arch::x86_64::*;

    use super::BulkClasses;

    /// Whether this CPU runs the AVX-512BW kernels (cached by `std`).
    #[inline(always)]
    pub(super) fn available() -> bool {
        std::is_x86_feature_detected!("avx512bw")
    }

    /// Lanes equal to `c`.
    #[target_feature(enable = "avx512bw")]
    #[inline]
    unsafe fn eq(v: __m512i, c: u8) -> u64 {
        _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(c as i8))
    }

    /// Lanes in `[lo, hi]`, ASCII bounds: `v - lo < hi - lo + 1` unsigned (a byte
    /// `>= 0x80` wraps to at least `0x80 - lo`, past the width).
    #[target_feature(enable = "avx512bw")]
    #[inline]
    unsafe fn range(v: __m512i, lo: u8, hi: u8) -> u64 {
        _mm512_cmplt_epu8_mask(
            _mm512_sub_epi8(v, _mm512_set1_epi8(lo as i8)),
            _mm512_set1_epi8((hi - lo + 1) as i8),
        )
    }

    /// AVX-512BW [`super::classify_block_bulk_portable`].
    #[target_feature(enable = "avx512bw")]
    pub(super) unsafe fn classify_block_bulk<const CASED: bool, const HAN: bool>(
        bytes: &[u8],
        off: usize,
    ) -> BulkClasses {
        let n = bytes.len().saturating_sub(off).min(64);
        let valid = if n == 64 { !0u64 } else { (1u64 << n) - 1 };
        // Lanes past the end load as zero (a NUL: no class below).
        let v =
            _mm512_maskz_loadu_epi8(valid, bytes.as_ptr().add(off.min(bytes.len())) as *const i8);
        let nonascii = _mm512_movepi8_mask(v);
        let han = if HAN { eq(v, 0x80) } else { 0 };
        let (up, slash) = if CASED {
            (range(v, b'A', b'Z'), eq(v, b'/'))
        } else {
            (0, 0)
        };
        let sp = eq(v, b' ');
        BulkClasses {
            alpha: range(_mm512_or_si512(v, _mm512_set1_epi8(0x20)), b'a', b'z'),
            digit: range(v, b'0', b'9'),
            ws: range(v, 0x09, 0x0D) | sp,
            nl: eq(v, b'\n') | eq(v, b'\r'),
            sp,
            ap: eq(v, b'\''),
            up,
            slash,
            han,
            // Only non-ASCII is bad — except Kimi's Han stand-in `0x80` when `HAN`.
            bad: nonascii & !han != 0,
        }
    }
}

