//! AArch64 SVE / SVE2 Teddy prefilter for added-token scanning.
//!
//! `aho-corasick` implements 256-bit AVX2 Teddy on x86-64, but only 128-bit
//! NEON Slim Teddy on aarch64. This module provides vector-length-agnostic
//! SVE1 and SVE2 prefilters over the distinct 1..=4-byte prefixes of
//! [`crate::added_tokens::AddedTokens`]:
//!
//! - **SVE1 (`tbl` Slim Teddy)**: 8-bucket nibble-lookup fingerprint using
//!   `ld1rqb` + `tbl` across the full hardware vector length (`cntb` bytes per
//!   iteration: 32 bytes on 256-bit SVE, 64 bytes on 512-bit, etc.). Works for
//!   any prefix set up to 64 entries.
//! - **SVE2 (`match` cascade)**: when the distinct bytes at each checked
//!   position fit in 16 bytes (true for GLM, DeepSeek, Qwen, Kimi, Llama,
//!   gpt-oss and Gemma), scans `cntb` bytes per iteration with `ld1b` +
//!   `match`, confirming bytes 2..3 inside the assembly loop before exiting on
//!   a candidate. Falls back to the SVE1 `tbl` kernel when a byte position has
//!   more than 16 distinct values.
//!
//! Both kernels stay strictly register-to-register (`cmpne`/`match` sets NZCV
//! flags directly; `brkb` + `cntp` recovers the exact lane index on a hit) with
//! zero stack predicate spills.

#[cfg(target_arch = "aarch64")]
use core::arch::asm;

#[cfg(target_arch = "aarch64")]
use crate::pre_tokenizers::scan_simd::simd::Kernel;

/// Maximum number of distinct 1..=4-byte prefixes accepted (matches `QUAD_MAX`).
const MAX_PATTERNS: usize = 64;

/// Compiled SVE / SVE2 Teddy prefilter over a set of 1..=4-byte prefixes.
pub(crate) struct TeddySve {
    /// Number of fingerprint bytes checked (`1..=4`, `min(pat.len()).min(4)`).
    mask_len: usize,
    /// 8-bucket Slim Teddy low-nibble lookup tables (`lo_masks[k][nibble]`).
    lo_masks: [[u8; 16]; 4],
    /// 8-bucket Slim Teddy high-nibble lookup tables (`hi_masks[k][nibble]`).
    hi_masks: [[u8; 16]; 4],
    /// Longest prefix `0..=mask_len` where every byte position has `<= 16`
    /// distinct values across all patterns.
    match_len: usize,
    /// Padded 16-byte sets for SVE2 `match` (`match_sets[k]`).
    match_sets: [[u8; 16]; 4],
    /// Exact `(little_endian_val, mask, byte_len)` entries for verifying
    /// candidates returned by the SIMD fingerprint.
    quad: Vec<(u32, u32, u8)>,
}

impl TeddySve {
    /// Build from the distinct `(val, mask)` prefix list in `AddedTokens::quad`.
    pub(crate) fn new(quad_in: &[(u32, u32)]) -> Option<Self> {
        if quad_in.is_empty() || quad_in.len() > MAX_PATTERNS {
            return None;
        }

        let mut quad = Vec::with_capacity(quad_in.len());
        let mut mask_len = 4usize;
        for &(v, m) in quad_in {
            let len = (m.count_ones() / 8) as usize;
            if len == 0 || len > 4 {
                return None;
            }
            mask_len = mask_len.min(len);
            quad.push((v, m, len as u8));
        }

        let mut lo_masks = [[0u8; 16]; 4];
        let mut hi_masks = [[0u8; 16]; 4];
        for (idx, &(v, _, _)) in quad.iter().enumerate() {
            let bytes = v.to_le_bytes();
            let bit = 1u8 << (idx & 7);
            for k in 0..mask_len {
                let b = bytes[k];
                lo_masks[k][(b & 0x0f) as usize] |= bit;
                hi_masks[k][(b >> 4) as usize] |= bit;
            }
        }

        let mut match_sets = [[0u8; 16]; 4];
        let mut match_len = 0usize;
        for (k, set) in match_sets.iter_mut().enumerate().take(mask_len) {
            let mut distinct = [0u8; 17];
            let mut count = 0usize;
            for &(v, _, _) in &quad {
                let b = v.to_le_bytes()[k];
                if !distinct[..count].contains(&b) {
                    if count == 16 {
                        count = 17;
                        break;
                    }
                    distinct[count] = b;
                    count += 1;
                }
            }
            if count == 0 || count > 16 {
                break;
            }
            let fill = distinct[0];
            set[..count].copy_from_slice(&distinct[..count]);
            for slot in &mut set[count..] {
                *slot = fill;
            }
            match_len = k + 1;
        }

        Some(Self {
            mask_len,
            lo_masks,
            hi_masks,
            match_len,
            match_sets,
            quad,
        })
    }

    /// Whether the SVE2 `match` fast path applies to this pattern set.
    #[inline(always)]
    pub(crate) fn uses_sve2_match(&self) -> bool {
        (self.mask_len == 1 && self.match_len == 1) || self.match_len >= 2
    }

    /// Whether `hay[pos..]` starts with any exact prefix in `self.quad`.
    #[inline(always)]
    fn quad_matches(&self, hay: &[u8], pos: usize) -> bool {
        let rem = hay.len() - pos;
        let mut buf = [0u8; 4];
        let k = rem.min(4);
        buf[..k].copy_from_slice(&hay[pos..pos + k]);
        let w = u32::from_le_bytes(buf);
        self.quad
            .iter()
            .any(|&(v, m, len)| rem >= len as usize && (w & m) == v)
    }

    /// Return the smallest `pos` in `from..hi` where a prefix in `self.quad`
    /// matches `hay[pos..]` (the match may extend into `hay[hi..]`).
    ///
    /// # Safety
    /// When `kernel` is `Kernel::Sve` the CPU must support SVE; when `Kernel::Sve2`
    /// the CPU must support SVE2.
    #[cfg(target_arch = "aarch64")]
    pub(crate) unsafe fn find_in(
        &self,
        hay: &[u8],
        from: usize,
        hi: usize,
        kernel: Kernel,
    ) -> Option<usize> {
        let hi = hi.min(hay.len());
        if from >= hi {
            return None;
        }

        // SAFETY: caller guarantees SVE when `kernel` is Sve/Sve2.
        let vl = unsafe { vl_bytes() };
        let limit = (hay.len() + 1)
            .saturating_sub(vl + self.mask_len - 1)
            .min(hi);

        let use_sve2 = kernel == Kernel::Sve2 && self.uses_sve2_match();
        let mut pos = from;

        while pos < limit {
            let (next_pos, found) = if use_sve2 {
                // SAFETY: caller guarantees SVE2; `limit + vl + mask_len - 2 < hay.len()`,
                // and `match_len <= mask_len`, so all vector loads stay inside `hay`.
                unsafe { self.scan_sve2(hay.as_ptr(), pos, limit) }
            } else {
                // SAFETY: caller guarantees SVE; all vector loads stay inside `hay`.
                unsafe { self.scan_sve1(hay.as_ptr(), pos, limit) }
            };

            if found {
                if next_pos >= hi {
                    return None;
                }
                if self.quad_matches(hay, next_pos) {
                    return Some(next_pos);
                }
                pos = next_pos + 1;
            } else {
                pos = next_pos;
                break;
            }
        }

        while pos < hi {
            if self.quad_matches(hay, pos) {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn scan_sve1(&self, src: *const u8, start: usize, limit: usize) -> (usize, bool) {
        let lo = self.lo_masks.as_ptr().cast::<u8>();
        let hi = self.hi_masks.as_ptr().cast::<u8>();
        match self.mask_len {
            1 => unsafe { scan_sve1_1(src, start, limit, lo, hi) },
            2 => unsafe { scan_sve1_2(src, start, limit, lo, hi) },
            3 => unsafe { scan_sve1_3(src, start, limit, lo, hi) },
            _ => unsafe { scan_sve1_4(src, start, limit, lo, hi) },
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn scan_sve2(&self, src: *const u8, start: usize, limit: usize) -> (usize, bool) {
        let ms = self.match_sets.as_ptr().cast::<u8>();
        match self.match_len {
            1 => unsafe { scan_sve2_match_1(src, start, limit, ms) },
            2 => unsafe { scan_sve2_match_2(src, start, limit, ms) },
            3 => unsafe { scan_sve2_match_3(src, start, limit, ms) },
            _ => unsafe { scan_sve2_match_4(src, start, limit, ms) },
        }
    }
}

/// Hardware SVE vector length in bytes (`VL / 8`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vl_bytes() -> usize {
    let vl: usize;
    // SAFETY: caller guarantees SVE.
    unsafe {
        asm!(
            ".arch_extension sve",
            "cntb {vl}",
            vl = out(reg) vl,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    vl
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve1_1(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    lo: *const u8,
    hi: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve",
            "ptrue p0.b",
            "mov z31.b, #0x0f",
            "ld1rqb {{z16.b}}, p0/z, [{lo}]",
            "ld1rqb {{z17.b}}, p0/z, [{hi}]",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z16.b}}, z1.b",
            "tbl z0.b, {{z17.b}}, z0.b",
            "and z4.d, z1.d, z0.d",
            "cmpne p1.b, p0/z, z4.b, #0",
            "b.ne 3f",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            i = inout(reg) i,
            limit = in(reg) limit,
            lo = in(reg) lo,
            hi = in(reg) hi,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z4") _,
            out("z16") _, out("z17") _, out("z31") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve1_2(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    lo: *const u8,
    hi: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve",
            "ptrue p0.b",
            "mov z31.b, #0x0f",
            "ld1rqb {{z16.b}}, p0/z, [{lo}]",
            "ld1rqb {{z17.b}}, p0/z, [{hi}]",
            "ld1rqb {{z18.b}}, p0/z, [{lo}, #16]",
            "ld1rqb {{z19.b}}, p0/z, [{hi}, #16]",
            "add {src1}, {src0}, #1",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z16.b}}, z1.b",
            "tbl z0.b, {{z17.b}}, z0.b",
            "and z4.d, z1.d, z0.d",
            "ld1b {{z0.b}}, p0/z, [{src1}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z18.b}}, z1.b",
            "tbl z0.b, {{z19.b}}, z0.b",
            "and z4.d, z4.d, z1.d",
            "and z4.d, z4.d, z0.d",
            "cmpne p1.b, p0/z, z4.b, #0",
            "b.ne 3f",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            src1 = out(reg) _,
            i = inout(reg) i,
            limit = in(reg) limit,
            lo = in(reg) lo,
            hi = in(reg) hi,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z4") _,
            out("z16") _, out("z17") _, out("z18") _, out("z19") _, out("z31") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve1_3(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    lo: *const u8,
    hi: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve",
            "ptrue p0.b",
            "mov z31.b, #0x0f",
            "ld1rqb {{z16.b}}, p0/z, [{lo}]",
            "ld1rqb {{z17.b}}, p0/z, [{hi}]",
            "ld1rqb {{z18.b}}, p0/z, [{lo}, #16]",
            "ld1rqb {{z19.b}}, p0/z, [{hi}, #16]",
            "ld1rqb {{z20.b}}, p0/z, [{lo}, #32]",
            "ld1rqb {{z21.b}}, p0/z, [{hi}, #32]",
            "add {src1}, {src0}, #1",
            "add {src2}, {src0}, #2",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z16.b}}, z1.b",
            "tbl z0.b, {{z17.b}}, z0.b",
            "and z4.d, z1.d, z0.d",
            "ld1b {{z0.b}}, p0/z, [{src1}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z18.b}}, z1.b",
            "tbl z0.b, {{z19.b}}, z0.b",
            "and z4.d, z4.d, z1.d",
            "and z4.d, z4.d, z0.d",
            "ld1b {{z0.b}}, p0/z, [{src2}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z20.b}}, z1.b",
            "tbl z0.b, {{z21.b}}, z0.b",
            "and z4.d, z4.d, z1.d",
            "and z4.d, z4.d, z0.d",
            "cmpne p1.b, p0/z, z4.b, #0",
            "b.ne 3f",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            src1 = out(reg) _,
            src2 = out(reg) _,
            i = inout(reg) i,
            limit = in(reg) limit,
            lo = in(reg) lo,
            hi = in(reg) hi,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z4") _,
            out("z16") _, out("z17") _, out("z18") _, out("z19") _,
            out("z20") _, out("z21") _, out("z31") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve1_4(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    lo: *const u8,
    hi: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve",
            "ptrue p0.b",
            "mov z31.b, #0x0f",
            "ld1rqb {{z16.b}}, p0/z, [{lo}]",
            "ld1rqb {{z17.b}}, p0/z, [{hi}]",
            "ld1rqb {{z18.b}}, p0/z, [{lo}, #16]",
            "ld1rqb {{z19.b}}, p0/z, [{hi}, #16]",
            "ld1rqb {{z20.b}}, p0/z, [{lo}, #32]",
            "ld1rqb {{z21.b}}, p0/z, [{hi}, #32]",
            "ld1rqb {{z22.b}}, p0/z, [{lo}, #48]",
            "ld1rqb {{z23.b}}, p0/z, [{hi}, #48]",
            "add {src1}, {src0}, #1",
            "add {src2}, {src0}, #2",
            "add {src3}, {src0}, #3",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z16.b}}, z1.b",
            "tbl z0.b, {{z17.b}}, z0.b",
            "and z4.d, z1.d, z0.d",
            "ld1b {{z0.b}}, p0/z, [{src1}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z18.b}}, z1.b",
            "tbl z0.b, {{z19.b}}, z0.b",
            "and z4.d, z4.d, z1.d",
            "and z4.d, z4.d, z0.d",
            "ld1b {{z0.b}}, p0/z, [{src2}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z20.b}}, z1.b",
            "tbl z0.b, {{z21.b}}, z0.b",
            "and z4.d, z4.d, z1.d",
            "and z4.d, z4.d, z0.d",
            "ld1b {{z0.b}}, p0/z, [{src3}, {i}]",
            "and z1.d, z0.d, z31.d",
            "lsr z0.b, z0.b, #4",
            "tbl z1.b, {{z22.b}}, z1.b",
            "tbl z0.b, {{z23.b}}, z0.b",
            "and z4.d, z4.d, z1.d",
            "and z4.d, z4.d, z0.d",
            "cmpne p1.b, p0/z, z4.b, #0",
            "b.ne 3f",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            src1 = out(reg) _,
            src2 = out(reg) _,
            src3 = out(reg) _,
            i = inout(reg) i,
            limit = in(reg) limit,
            lo = in(reg) lo,
            hi = in(reg) hi,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z4") _,
            out("z16") _, out("z17") _, out("z18") _, out("z19") _,
            out("z20") _, out("z21") _, out("z22") _, out("z23") _, out("z31") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve2_match_1(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    ms: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve2",
            "ptrue p0.b",
            "ld1rqb {{z24.b}}, p0/z, [{ms}]",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "match p1.b, p0/z, z0.b, z24.b",
            "b.ne 3f",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            i = inout(reg) i,
            limit = in(reg) limit,
            ms = in(reg) ms,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z24") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve2_match_2(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    ms: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve2",
            "ptrue p0.b",
            "ld1rqb {{z24.b}}, p0/z, [{ms}]",
            "ld1rqb {{z25.b}}, p0/z, [{ms}, #16]",
            "add {src1}, {src0}, #1",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "ld1b {{z1.b}}, p0/z, [{src1}, {i}]",
            "match p1.b, p0/z, z0.b, z24.b",
            "match p1.b, p1/z, z1.b, z25.b",
            "b.ne 3f",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            src1 = out(reg) _,
            i = inout(reg) i,
            limit = in(reg) limit,
            ms = in(reg) ms,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z24") _, out("z25") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve2_match_3(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    ms: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve2",
            "ptrue p0.b",
            "ld1rqb {{z24.b}}, p0/z, [{ms}]",
            "ld1rqb {{z25.b}}, p0/z, [{ms}, #16]",
            "ld1rqb {{z26.b}}, p0/z, [{ms}, #32]",
            "add {src1}, {src0}, #1",
            "add {src2}, {src0}, #2",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "ld1b {{z1.b}}, p0/z, [{src1}, {i}]",
            "match p1.b, p0/z, z0.b, z24.b",
            "match p1.b, p1/z, z1.b, z25.b",
            "b.ne 3f",
            "5:",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "ld1b {{z2.b}}, p1/z, [{src2}, {i}]",
            "match p1.b, p1/z, z2.b, z26.b",
            "b.eq 5b",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            src1 = out(reg) _,
            src2 = out(reg) _,
            i = inout(reg) i,
            limit = in(reg) limit,
            ms = in(reg) ms,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z2") _,
            out("z24") _, out("z25") _, out("z26") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_sve2_match_4(
    src0: *const u8,
    mut i: usize,
    limit: usize,
    ms: *const u8,
) -> (usize, bool) {
    let mut found: usize = 0;
    unsafe {
        asm!(
            ".arch_extension sve2",
            "ptrue p0.b",
            "ld1rqb {{z24.b}}, p0/z, [{ms}]",
            "ld1rqb {{z25.b}}, p0/z, [{ms}, #16]",
            "ld1rqb {{z26.b}}, p0/z, [{ms}, #32]",
            "ld1rqb {{z27.b}}, p0/z, [{ms}, #48]",
            "add {src1}, {src0}, #1",
            "add {src2}, {src0}, #2",
            "add {src3}, {src0}, #3",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{src0}, {i}]",
            "ld1b {{z1.b}}, p0/z, [{src1}, {i}]",
            "match p1.b, p0/z, z0.b, z24.b",
            "match p1.b, p1/z, z1.b, z25.b",
            "b.ne 3f",
            "5:",
            "incb {i}",
            "cmp {i}, {limit}",
            "b.lo 2b",
            "b 4f",
            "3:",
            "ld1b {{z2.b}}, p1/z, [{src2}, {i}]",
            "match p1.b, p1/z, z2.b, z26.b",
            "b.eq 5b",
            "ld1b {{z3.b}}, p1/z, [{src3}, {i}]",
            "match p1.b, p1/z, z3.b, z27.b",
            "b.eq 5b",
            "brkb p2.b, p0/z, p1.b",
            "cntp {tmp}, p0, p2.b",
            "add {i}, {i}, {tmp}",
            "mov {found}, #1",
            "4:",
            src0 = in(reg) src0,
            src1 = out(reg) _,
            src2 = out(reg) _,
            src3 = out(reg) _,
            i = inout(reg) i,
            limit = in(reg) limit,
            ms = in(reg) ms,
            found = inout(reg) found,
            tmp = out(reg) _,
            out("z0") _, out("z1") _, out("z2") _, out("z3") _,
            out("z24") _, out("z25") _, out("z26") _, out("z27") _,
            out("p0") _, out("p1") _, out("p2") _,
            options(readonly, nostack),
        );
    }
    (i, found != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quads_from(patterns: &[&[u8]]) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for p in patterns {
            if p.is_empty() {
                continue;
            }
            let k = p.len().min(4);
            let mut v = [0u8; 4];
            v[..k].copy_from_slice(&p[..k]);
            let mask = if k == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * k)) - 1
            };
            let e = (u32::from_le_bytes(v), mask);
            if !out.contains(&e) {
                out.push(e);
            }
        }
        out
    }

    fn ref_searcher(quad: &[(u32, u32)]) -> aho_corasick::packed::Searcher {
        let mut b = aho_corasick::packed::Config::new()
            .match_kind(aho_corasick::packed::MatchKind::LeftmostFirst)
            .builder();
        for &(v, m) in quad {
            b.add(&v.to_le_bytes()[..(m.count_ones() / 8) as usize]);
        }
        b.build().expect("reference packed searcher")
    }

    /// Reference model of the SVE1 `tbl` + SVE2 `match` scan loops at arbitrary
    /// vector length `vl` (16..=256 bytes), so table construction, boundary
    /// arithmetic and false-positive recovery are verified even on NEON-only CPUs.
    fn simulate_find_in(
        ts: &TeddySve,
        hay: &[u8],
        from: usize,
        hi: usize,
        vl: usize,
        use_sve2: bool,
    ) -> Option<usize> {
        let hi = hi.min(hay.len());
        if from >= hi {
            return None;
        }
        let limit = (hay.len() + 1).saturating_sub(vl + ts.mask_len - 1).min(hi);
        let mut pos = from;
        while pos < limit {
            let mut hit = None;
            let mut i = pos;
            while i < limit {
                if use_sve2 && ts.uses_sve2_match() {
                    let mut p1 = vec![false; vl];
                    let mut any = false;
                    for lane in 0..vl {
                        let b0 = hay[i + lane];
                        let ok0 = ts.match_sets[0].contains(&b0);
                        let ok1 = if ts.match_len >= 2 {
                            ok0 && ts.match_sets[1].contains(&hay[i + 1 + lane])
                        } else {
                            ok0
                        };
                        if ok1 {
                            p1[lane] = true;
                            any = true;
                        }
                    }
                    if any {
                        for k in 2..ts.match_len {
                            any = false;
                            for lane in 0..vl {
                                if p1[lane] {
                                    if ts.match_sets[k].contains(&hay[i + k + lane]) {
                                        any = true;
                                    } else {
                                        p1[lane] = false;
                                    }
                                }
                            }
                            if !any {
                                break;
                            }
                        }
                        if any {
                            let lane = p1.iter().position(|&b| b).unwrap();
                            hit = Some(i + lane);
                            break;
                        }
                    }
                } else {
                    for lane in 0..vl {
                        let mut acc = 0xffu8;
                        for k in 0..ts.mask_len {
                            let b = hay[i + k + lane];
                            acc &= ts.lo_masks[k][(b & 0x0f) as usize];
                            acc &= ts.hi_masks[k][(b >> 4) as usize];
                        }
                        if acc != 0 {
                            hit = Some(i + lane);
                            break;
                        }
                    }
                    if hit.is_some() {
                        break;
                    }
                }
                i += vl;
            }
            if let Some(cand) = hit {
                if cand >= hi {
                    return None;
                }
                if ts.quad_matches(hay, cand) {
                    return Some(cand);
                }
                pos = cand + 1;
            } else {
                pos = i;
                break;
            }
        }
        while pos < hi {
            if ts.quad_matches(hay, pos) {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    fn collect_ref(
        s: &aho_corasick::packed::Searcher,
        b: &[u8],
        lo: usize,
        hi: usize,
    ) -> Vec<usize> {
        let hay = &b[..(hi + 3).min(b.len())];
        let mut from = lo;
        let mut out = Vec::new();
        while let Some(m) = s.find_in(hay, aho_corasick::Span::from(from..hay.len())) {
            if m.start() >= hi {
                break;
            }
            out.push(m.start());
            from = m.start() + 1;
        }
        out
    }

    fn sample_pattern_sets() -> Vec<(&'static str, Vec<&'static [u8]>)> {
        vec![
            (
                "glm_like_4byte",
                vec![
                    b"<|system|>",
                    b"<|user|>",
                    b"<|assistant|>",
                    b"<|observation|>",
                    b"<|endoftext|>",
                    b"[MASK]",
                    b"[gMASK]",
                    b"[sMASK]",
                    b"/nothink",
                ],
            ),
            (
                "mixed_len_1_to_4",
                vec![b"<", b"[[", b"<<<", b"<|user|>", b"/no"],
            ),
            (
                "len_2_and_3",
                vec![b"aa", b"ab", b"ba", b"<|", b"[/]", b"\xe2\x96\x81<"],
            ),
            (
                "wide_second_byte_over_16",
                vec![
                    b"<a00", b"<b00", b"<c00", b"<d00", b"<e00", b"<f00", b"<g00", b"<h00",
                    b"<i00", b"<j00", b"<k00", b"<l00", b"<m00", b"<n00", b"<o00", b"<p00",
                    b"<q00", b"<r00",
                ],
            ),
            ("single_byte_only", vec![b"<", b"[", b"/", b"\n"]),
            (
                "overlapping_self",
                vec![b"<<<<", b"<<|<", b"||||", b"a\0bc"],
            ),
        ]
    }

    #[test]
    fn simulated_sve1_and_sve2_match_aho_corasick_all_vls() {
        let haystacks: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"<".to_vec(),
            b"<|user|>".to_vec(),
            b"plain ascii text without any markers at all, repeated to cross multiple vector widths 0123456789abcdefghijklmnopqrstuvwxyz".to_vec(),
            b"prefix <foo> [bar] /baz <|user|> middle <<<|<<|< [gMASK] /nothink \xe2\x96\x81<s> a\0bc <q00 tail <a00".repeat(5),
            (0..256u16).map(|x| x as u8).collect(),
        ];

        for (name, pats) in sample_pattern_sets() {
            let quad = quads_from(&pats);
            let ts = TeddySve::new(&quad).expect(name);
            let reference = ref_searcher(&quad);
            if name == "glm_like_4byte" {
                assert_eq!(ts.mask_len, 4);
                assert_eq!(ts.match_len, 4);
                assert!(ts.uses_sve2_match());
            } else if name == "wide_second_byte_over_16" {
                assert_eq!(ts.mask_len, 4);
                assert_eq!(ts.match_len, 1);
                assert!(!ts.uses_sve2_match());
            }

            for hay in &haystacks {
                let spans = [
                    (0, hay.len()),
                    (0, hay.len().min(7)),
                    (hay.len().min(3), hay.len()),
                    (
                        hay.len().min(13),
                        hay.len().saturating_sub(5).max(hay.len().min(13)),
                    ),
                ];
                for &(lo, hi) in &spans {
                    let want = collect_ref(&reference, hay, lo, hi);
                    let search_hay = &hay[..(hi + 3).min(hay.len())];
                    for vl in [16usize, 32, 48, 64, 128, 256] {
                        for use_sve2 in [false, true] {
                            let mut got = Vec::new();
                            let mut from = lo;
                            while let Some(p) =
                                simulate_find_in(&ts, search_hay, from, hi, vl, use_sve2)
                            {
                                got.push(p);
                                from = p + 1;
                            }
                            assert_eq!(
                                got,
                                want,
                                "mismatch for {name} vl={vl} sve2={use_sve2} lo={lo} hi={hi} len={}",
                                hay.len()
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn teddy_sve_hw_matches_aho_corasick() {
        let has_sve = std::arch::is_aarch64_feature_detected!("sve");
        let has_sve2 = std::arch::is_aarch64_feature_detected!("sve2");
        if !has_sve {
            return;
        }

        let haystacks: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"<|user|>".to_vec(),
            b"prefix <foo> [bar] /baz <|user|> middle <<<|<<|< [gMASK] /nothink \xe2\x96\x81<s> a\0bc <q00 tail <a00".repeat(16),
            (0..512usize).map(|x| (x * 73 + 17) as u8).collect(),
        ];

        for (name, pats) in sample_pattern_sets() {
            let quad = quads_from(&pats);
            let ts = TeddySve::new(&quad).expect(name);
            let reference = ref_searcher(&quad);
            for hay in &haystacks {
                for &(lo, hi) in &[
                    (0, hay.len()),
                    (
                        3.min(hay.len()),
                        hay.len().saturating_sub(2).max(3.min(hay.len())),
                    ),
                ] {
                    let want = collect_ref(&reference, hay, lo, hi);
                    let search_hay = &hay[..(hi + 3).min(hay.len())];
                    let kernels = if has_sve2 {
                        vec![Kernel::Sve, Kernel::Sve2]
                    } else {
                        vec![Kernel::Sve]
                    };
                    for k in kernels {
                        let mut got = Vec::new();
                        let mut from = lo;
                        while let Some(p) = unsafe { ts.find_in(search_hay, from, hi, k) } {
                            got.push(p);
                            from = p + 1;
                        }
                        assert_eq!(
                            got, want,
                            "hw mismatch for {name} kernel={k:?} lo={lo} hi={hi}"
                        );
                    }
                }
            }
        }
    }
}
