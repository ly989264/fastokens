//! Hand-written pretokenizer scanner for the cl100k / o200k / Kimi tiktoken
//! pattern family, fully replacing the regex engine on the hot path.
//!
//! The scanner reproduces the pattern's pretoken boundaries directly over the
//! UTF-8 text. ASCII (the common case for English, code, and structured text)
//! is classified with direct byte checks; non-ASCII codepoints are classified
//! with [`unicode_class`] tables built from the same `regex-syntax` data
//! `fancy-regex` uses, so results match the reference matcher (and tiktoken)
//! exactly — **there is no regex fallback**.
//!
//! The behaviour was derived from, and validated bit-for-bit against, the
//! reference regex / tiktoken over large multilingual corpora and an
//! adversarial suite.


/// Which recognized tiktoken pattern this scanner reproduces (t46: only cl100k,
/// GLM-5.2's pattern, is copied; the o200k, Qwen, Tekken, Kimi, GPT-2 and DeepSeek
/// kinds and their scanners are not).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanKind {
    Cl100k,
}



// ── Codepoint classifiers (ASCII fast path inline, tables for the rest) ───────



