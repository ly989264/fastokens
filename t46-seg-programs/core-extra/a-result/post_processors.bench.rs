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
