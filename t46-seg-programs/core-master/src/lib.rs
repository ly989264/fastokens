pub mod added_tokens;
pub(crate) mod huge;
pub mod json_structs;
pub mod models;
pub mod post_processors;
pub mod pre_tokenized;
pub mod pre_tokenizers;
pub mod tiktoken;

/// Benchmark-only hook for `examples/segcells.rs`: the tokenization of one text
/// segment between added tokens that an encode's scanner path makes when the
/// segment is not cached ([`Tokenizer`]'s `scan_text_segment`), appended to
/// `out`, called through a pointer so that it stays a frame of its own in a
/// profile. `Ok(false)`: the tokenizer has no scanner, nothing appended. Built
/// only with the `bench-cells` feature.
#[doc(hidden)]
pub fn __bench_scan_text_segment(
    tok: &Tokenizer,
    text: &str,
    out: &mut Vec<u32>,
) -> Result<bool, Error> {
    let kind = tok.scan_kind;
    type Scan = for<'t, 's, 'o> fn(
        &'t Tokenizer,
        crate::pre_tokenizers::scan::ScanKind,
        &'s str,
        &'o mut Vec<u32>,
    ) -> Result<(), Error>;
    let f: Scan = Tokenizer::scan_text_segment;
    std::hint::black_box(f)(tok, kind, text, out)?;
    Ok(true)
}

/// Benchmark-only hook for `examples/segcells.rs`: the added-token split of
/// `input` that the scanner path of an encode makes ([`Tokenizer`]'s
/// `identity_segments` under [`AddedTokenPolicy::All`], what the Python
/// `encode` uses), called through a pointer so that it stays a frame of its own
/// in a profile. `None`: the whole input is one text segment.
#[doc(hidden)]
pub fn __bench_identity_segments<'a>(
    tok: &Tokenizer,
    input: &'a str,
) -> Option<Vec<added_tokens::Segment<'a>>> {
    type Split = for<'t, 'i> fn(
        &'t Tokenizer,
        &'i str,
        AddedTokenPolicy,
    ) -> Option<Vec<added_tokens::Segment<'i>>>;
    let f: Split = Tokenizer::identity_segments;
    std::hint::black_box(f)(tok, input, AddedTokenPolicy::All)
}

use serde_json::Value;

pub use self::{
    added_tokens::AddedTokens,
    json_structs::TokenizerJson,
    models::Model,
    pre_tokenizers::Pcre2Limits,
    tiktoken::CL100K_BASE_PATTERN,
};

use self::{added_tokens::Segment, post_processors::Encoding};

/// Errors that can occur when constructing a [`Tokenizer`].
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to parse tokenizer files: {0}")]
    Json(#[from] serde_json::Error),

    #[error("model error: {0}")]
    Model(String),

    /// t46: `tokenizer.json` does not have GLM-5.2's configuration.
    #[error("this program contains only the code paths GLM-5.2's tokenizer.json uses: {0}")]
    NotGlm52(String),
}

/// Options applied while constructing a [`Tokenizer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenizerOptions {
    pub pcre2_limits: Pcre2Limits,
}

/// Which added-vocabulary entries an encode recognizes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AddedTokenPolicy {
    /// Recognize every added token. The default.
    #[default]
    All,
    /// Recognize only the added tokens that are not flagged `special`; special
    /// ones are encoded as ordinary text. Mirrors `encode_special_tokens` in
    /// HuggingFace `tokenizers`, which is what `transformers` sets for
    /// `split_special_tokens=True`.
    SkipSpecial,
    /// Recognize none: the whole input goes through the base pipeline.
    None,
}

/// An LLM tokenizer backed by `tokenizer.json`.
pub struct Tokenizer {
    added_tokens: AddedTokens,
    model: Model,
    /// The scanner family for the fused scan+BPE fast path (t46: GLM-5.2's
    /// `Split` is the cl100k pattern, checked at construction).
    scan_kind: crate::pre_tokenizers::scan::ScanKind,
}

impl Tokenizer {
    fn build_with_options(json: TokenizerJson, options: TokenizerOptions) -> Result<Self, Error> {
        let added_tokens = AddedTokens::from_configs(&json.added_tokens).map_err(Error::Model)?;
        let model = Model::from_config(json.model).map_err(Error::Model)?;
        // t46: the scanner family follows from the pre-tokenizer, which
        // `check_glm52_config` has checked is GLM-5.2's (the cl100k `Split` plus a
        // bulk `ByteLevel`); `options` only configured the regex `Split`, not copied.
        let _ = options;
        let scan_kind = crate::pre_tokenizers::scan::ScanKind::Cl100k;
        let Some(added_tokens) = added_tokens else {
            return Err(Error::NotGlm52("no added tokens".into()));
        };

        Ok(Self {
            added_tokens,
            model,
            scan_kind,
        })
    }

    /// Create a tokenizer from a raw JSON value for `tokenizer.json` with construction options.
    pub fn from_json_with_options(json: Value, options: TokenizerOptions) -> Result<Self, Error> {
        check_glm52_config(&json)?;
        let json: TokenizerJson = serde_json::from_value(json)?;
        Self::build_with_options(json, options)
    }

    /// Return the vocabulary size.
    ///
    /// A vocabulary is a token -> ID map, so its size is the number of *distinct
    /// token strings*, which is how HuggingFace `tokenizers` computes it
    /// (`get_vocab_size(true) == get_vocab(true).len()`). Adding the two counts
    /// instead overcounts whenever `added_tokens` restates a string that is
    /// already present, in either of two ways:
    ///
    /// - the string is also in `model.vocab` (e.g. a checkpoint that lists
    ///   BOS/EOS/PAD in both places), or
    /// - two `added_tokens` entries share a content under different IDs.
    ///
    /// Both collapse in a real vocabulary, so both are deduplicated here:
    /// [`AddedTokens::contents`] yields distinct strings, and the model lookup
    /// drops the ones the model already provides. Overcounting is not cosmetic —
    /// callers size embedding tables from this and index every ID below it, so an
    /// inflated count points at IDs that do not exist.
    pub fn vocab_size(&self) -> usize {
        let model_size = self.model.vocab_size();
        let added_size = self
            .added_tokens
            .contents()
            .filter(|content| self.model.token_to_id(content).is_none())
            .count();
        model_size + added_size
    }

    /// The added-token segments of `input` (t46: GLM-5.2 has no normalizer, so
    /// the scanner runs on the caller's text in place). `None`: the whole input is
    /// one text segment (nothing allocated).
    fn identity_segments<'a>(
        &self,
        input: &'a str,
        policy: AddedTokenPolicy,
    ) -> Option<Vec<Segment<'a>>> {
        let skip_special = match policy {
            AddedTokenPolicy::None => return None,
            AddedTokenPolicy::All => false,
            AddedTokenPolicy::SkipSpecial => true,
        };
        self.added_tokens.split_with_opt(input, skip_special)
    }

    /// [`Self::encode_with_policy`] without `tokenizer.json`'s padding, which
    /// depends on the other encodings of a batch; see [`Self::padding`].
    pub fn encode_unpadded<E: Encoding>(
        &self,
        input: &str,
        add_special_tokens: bool,
        policy: AddedTokenPolicy,
    ) -> Result<E, Error> {
        let ids = self.encode_pipeline(input, policy)?;
        self.truncate_and_post_process(ids, add_special_tokens)
    }

    /// Truncate model ids, then post-process them, in HF's order: truncation
    /// leaves room for the special tokens the post-processor then adds.
    fn truncate_and_post_process<E: Encoding>(
        &self,
        ids: Vec<u32>,
        add_special_tokens: bool,
    ) -> Result<E, Error> {
        Ok(self.post_process(E::from_ids(ids), add_special_tokens))
    }

    /// Post-process model ids (or a [`post_processors::ProcessedEncoding`] of
    /// them, for per-token metadata as well).
    pub fn post_process<E: Encoding>(&self, encoded: E, add_special_tokens: bool) -> E {
        let _ = add_special_tokens;
        encoded
    }

    /// The model's ids for `input`, before truncation and post-processing.
    fn encode_pipeline(&self, input: &str, policy: AddedTokenPolicy) -> Result<Vec<u32>, Error> {
        if input.is_empty() {
            return Ok(Vec::new());
        }

        // Scanner fast path, straight on the caller's text when normalization leaves
        // it unchanged: one plain segment goes to the fused encoder whole; with
        // added/special tokens matched, each text segment is scanned in place (a
        // regex `Split` refines each independently, so this is exact) and the token
        // ids are spliced between — no normalized copy, one added-token pass.
        let kind = self.scan_kind;
        let Some(segs) = self.identity_segments(input, policy) else {
            return self.encode_scanned(kind, input);
        };
        if let [Segment::Text(_)] = segs.as_slice() {
            return self.encode_scanned(kind, input);
        }
        let mut ids = Vec::with_capacity(ids_capacity(input.len()));
        for seg in &segs {
            match *seg {
                Segment::Token(id) => ids.push(id),
                Segment::Text("") => {}
                // Chat-template text: many short segments between special
                // tokens, each scanned straight into the output (t46: the
                // segment cache is off).
                Segment::Text(t) => self.scan_text_segment(kind, t, &mut ids)?,
            }
        }
        Ok(ids)

    }

    /// The scanner fast path: fused scan + BPE of one plain-text buffer (no
    /// added/special tokens in it, already normalized), with the prefix cache.
    fn encode_scanned(
        &self,
        kind: crate::pre_tokenizers::scan::ScanKind,
        buffer: &str,
    ) -> Result<Vec<u32>, Error> {
        // Fused scan+BPE of a plain-text segment: one pass, split at
        // newline boundaries, each segment scanned and BPE'd inline
        // while hot in cache — no range list is materialized.
        let scan_seg = |seg: &str| {
            let mut ids = Vec::with_capacity(ids_capacity(seg.len()));
            self.model.tokenize_scanned_segment(kind, seg, &mut ids)?;
            Ok(ids)
        };

        crate::pre_tokenized::tokenize_scanned(buffer, kind, scan_seg).map_err(Error::Model)
    }

    /// Scan one text segment of a scanner-family input into `ids` (t46: with the
    /// pool off it always runs as one chunk).
    fn scan_text_segment(
        &self,
        kind: crate::pre_tokenizers::scan::ScanKind,
        text: &str,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        self.model
            .tokenize_scanned_segment(kind, text, ids)
            .map_err(Error::Model)
    }
}

/// Initial capacity of the ids of `len` bytes of text: a token per ~3 bytes, but
/// at least the slots per span (~4 bytes) the encode loop reserves for its first
/// chunk of spans, so a short text is not reallocated right away.
fn ids_capacity(len: usize) -> usize {
    (len / 3).max((len * 3 / 4).min(models::bpe::SPAN_CHUNK_RESERVE)) + 8
}

/// t46: the startup check of 8.1. This copy keeps only the code paths GLM-5.2's
/// `tokenizer.json` takes; any other configuration is refused here, before
/// anything is built, instead of failing in code that was not copied.
fn check_glm52_config(j: &Value) -> Result<(), Error> {
    let bad = |what: &str| Err(Error::NotGlm52(format!("{what} differs from GLM-5.2's")));
    let null = |k: &str| j.get(k).is_none_or(Value::is_null);
    for k in ["normalizer", "truncation", "padding"] {
        if !null(k) {
            return bad(k);
        }
    }
    let pt = &j["pre_tokenizer"];
    let steps = pt["pretokenizers"].as_array();
    let ok_pt = pt["type"] == "Sequence"
        && steps.is_some_and(|s| {
            s.len() == 2
                && s[0]["type"] == "Split"
                && s[0]["pattern"]["Regex"] == CL100K_BASE_PATTERN
                && s[0]["behavior"] == "Isolated"
                && s[0]["invert"] == false
                && s[1]["type"] == "ByteLevel"
                && s[1]["add_prefix_space"] == false
                && s[1]["use_regex"] == false
        });
    if !ok_pt {
        return bad("pre_tokenizer");
    }
    let m = &j["model"];
    let is_null = |v: &Value| v.is_null();
    let ok_model = m["type"] == "BPE"
        && is_null(&m["dropout"])
        && is_null(&m["unk_token"])
        && m.get("continuing_subword_prefix").is_none_or(is_null)
        && m.get("end_of_word_suffix").is_none_or(is_null)
        && m["fuse_unk"] == false
        && m["byte_fallback"] == false
        && m["ignore_merges"] == true;
    if !ok_model {
        return bad("model");
    }
    if j["post_processor"]["type"] != "ByteLevel" || j["decoder"]["type"] != "ByteLevel" {
        return bad("post_processor or decoder");
    }
    let added = j["added_tokens"].as_array();
    let ok_added = added.is_some_and(|a| {
        !a.is_empty()
            && a.iter().all(|t| {
                ["single_word", "lstrip", "rstrip", "normalized"]
                    .iter()
                    .all(|k| t.get(*k).is_none_or(|v| v == false))
            })
    });
    if !ok_added {
        return bad("added_tokens");
    }
    Ok(())
}
