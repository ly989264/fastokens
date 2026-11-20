pub mod bpe;

use self::bpe::Bpe;
use crate::json_structs::ModelConfig;

pub(crate) type Result<T> = std::result::Result<T, String>;

/// A constructed tokenization model ready for encoding.
pub enum Model {
    Bpe(Bpe),
}

impl Model {
    /// Build a model from its JSON configuration.
    ///
    /// Takes the config by value to avoid cloning large structures like the BPE
    /// automaton.
    pub fn from_config(config: ModelConfig) -> Result<Self> {
        match config {
            ModelConfig::Bpe(bpe) => Ok(Self::Bpe(*bpe)),
        }
    }

    /// Fused scan+BPE of one segment (see [`bpe::Bpe::tokenize_scanned_segment`]).
    #[inline(always)]
    pub fn tokenize_scanned_segment(
        &self,
        kind: crate::pre_tokenizers::scan::ScanKind,
        seg: &str,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.tokenize_scanned_segment(kind, seg, out),
        }
    }

    /// Look up the token ID for a string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Bpe(bpe) => bpe.token_to_id(token),
        }
    }

    /// Return the vocabulary size (number of model tokens).
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Bpe(bpe) => bpe.vocab_size(),
        }
    }
}
