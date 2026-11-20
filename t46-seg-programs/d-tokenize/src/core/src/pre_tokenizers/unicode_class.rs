//! Unicode codepoint classification tables for the pretokenizer scanner, and
//! the `\w` class of the added tokens' `single_word` check.
//!
//! The tables are built from [`regex_syntax`] — the same crate `fancy-regex`
//! (and therefore tiktoken's reference matcher) is built on — so a codepoint's
//! membership here is identical to `\p{…}` under that engine, with no
//! Unicode-version drift. This is what lets the scanner classify non-ASCII
//! codepoints natively instead of falling back to a regex.

use std::sync::OnceLock;

use regex_syntax::hir::{Class, HirKind};

/// A dense bitset over all Unicode scalar values (`0..=0x10FFFF`).
struct ClassSet {
    bits: Box<[u64]>,
}

impl ClassSet {
    /// Build the set of codepoints matched by a single-class regex `pattern`
    /// (e.g. `r"\p{Han}"` or `r"[\p{Lu}\p{Lt}]"`).
    fn from_pattern(pattern: &str) -> Self {
        let hir = regex_syntax::parse(pattern)
            .unwrap_or_else(|e| panic!("invalid class pattern {pattern:?}: {e}"));
        let mut bits = vec![0u64; 0x110000_usize.div_ceil(64)].into_boxed_slice();
        match hir.kind() {
            HirKind::Class(Class::Unicode(cls)) => {
                for range in cls.iter() {
                    for cp in (range.start() as u32)..=(range.end() as u32) {
                        bits[(cp >> 6) as usize] |= 1u64 << (cp & 63);
                    }
                }
            }
            other => panic!("pattern {pattern:?} is not a unicode class: {other:?}"),
        }
        Self { bits }
    }

    #[inline(always)]
    fn contains(&self, cp: u32) -> bool {
        (self.bits[(cp >> 6) as usize] >> (cp & 63)) & 1 != 0
    }
}

/// The classification tables the scanner needs.
pub struct Tables {
    letter: ClassSet, // \p{L}
    number: ClassSet, // \p{N}
    ws: ClassSet,     // \s
}

impl Tables {
    #[inline(always)]
    pub fn is_letter(&self, cp: u32) -> bool {
        self.letter.contains(cp)
    }
    #[inline(always)]
    pub fn is_number(&self, cp: u32) -> bool {
        self.number.contains(cp)
    }
    #[inline(always)]
    pub fn is_ws(&self, cp: u32) -> bool {
        self.ws.contains(cp)
    }
}

/// The process-wide tables, built once on first use (~a few ms).
pub fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| Tables {
        letter: ClassSet::from_pattern(r"\p{L}"),
        number: ClassSet::from_pattern(r"\p{N}"),
        ws: ClassSet::from_pattern(r"\s"),
    })
}

