/// A single sequence's encoding, as post-processing extends it: bare ids
/// (`Vec<u32>`), or a [`ProcessedEncoding`] that also carries per-token
/// metadata.
pub trait Encoding {
    /// A model's ids, before post-processing.
    fn from_ids(ids: Vec<u32>) -> Self;
}

impl Encoding for Vec<u32> {
    fn from_ids(ids: Vec<u32>) -> Self {
        ids
    }
}

/// A post-processed single sequence with the per-token metadata HF's
/// `Encoding` carries: the type id of each token, and which tokens the
/// post-processor inserted (`special_tokens_mask`, 1 for those).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProcessedEncoding {
    pub ids: Vec<u32>,
    pub type_ids: Vec<u32>,
    pub special_tokens_mask: Vec<u32>,
}

impl Encoding for ProcessedEncoding {
    /// Type id 0 and mask 0 for every token.
    fn from_ids(ids: Vec<u32>) -> Self {
        let n = ids.len();
        Self {
            ids,
            type_ids: vec![0; n],
            special_tokens_mask: vec![0; n],
        }
    }
}
