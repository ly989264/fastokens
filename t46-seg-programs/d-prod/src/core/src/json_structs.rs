use serde::Deserialize;

use crate::models;

/// An entry in the `added_tokens` array of `tokenizer.json`.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct AddedTokenConfig {
    /// Token ID.
    pub id: u32,
    /// Literal text content that triggers this token.
    pub content: String,
    /// Whether the token should only match as a whole word.
    #[serde(default)]
    pub single_word: bool,
    /// Whether to strip whitespace on the left when matching.
    #[serde(default)]
    pub lstrip: bool,
    /// Whether to strip whitespace on the right when matching.
    #[serde(default)]
    pub rstrip: bool,
    /// Whether the content should be matched against normalized
    /// text.
    #[serde(default)]
    pub normalized: bool,
    /// Whether this is a "special" token (e.g. BOS/EOS). All added
    /// tokens are matched regardless of this flag; it only affects
    /// post-processing.
    #[serde(default)]
    pub special: bool,
}

/// Parsed `tokenizer.json`.
///
/// t46: only the added tokens and the model are deserialized; the other top-level
/// keys (normalizer, pre_tokenizer, post_processor, decoder, truncation, padding,
/// version) are left to `check_glm52_config` (serde ignores them here).
#[derive(Deserialize)]
pub struct TokenizerJson {
    #[serde(default)]
    pub added_tokens: Vec<AddedTokenConfig>,
    pub model: ModelConfig,
}

/// Tokenization model from `tokenizer.json`.
#[derive(Deserialize)]
#[serde(tag = "type")]
pub enum ModelConfig {
    #[serde(rename = "BPE")]
    Bpe(Box<models::bpe::Bpe>),
}
