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

/// Benchmark-only hook for `examples/segcells.rs`: the result arrays an encode
/// builds for `ids` and the Python binding then checks. Built only with the
/// `bench-cells` feature; not part of the public API.
pub(crate) mod bench {
    use super::{Encoding, ProcessedEncoding};

    /// [`ProcessedEncoding::from_ids`] of `ids` (called through a pointer, so
    /// that it stays a frame of its own in a profile), then the binding's check
    /// of each side array for a non-default value (`EncodingData::from_processed`
    /// scans both), then the side arrays are freed. Returns the ids and whether a
    /// side array held a non-default value.
    pub fn __bench_result_arrays(ids: Vec<u32>) -> (Vec<u32>, bool) {
        let f: fn(Vec<u32>) -> ProcessedEncoding = <ProcessedEncoding as Encoding>::from_ids;
        let p = std::hint::black_box(f)(ids);
        let nondefault = |v: &[u32]| v.iter().any(|&x| x != 0);
        let type_ids = nondefault(&p.type_ids);
        let mask = nondefault(&p.special_tokens_mask);
        (p.ids, type_ids | mask)
    }
}
