/// Fused scan+BPE driver for the scanner fast path (t46: with the pool off,
/// `scans_whole` is always true, so the buffer always runs as one chunk).
///
/// This is a single pass over the buffer — each segment's bytes are scanned and
/// tokenized while still hot in cache — and never materializes a whole-document
/// range list, unlike scanning to a `Vec<(u32,u32)>` then tokenizing it.
pub fn tokenize_scanned<F>(
    buffer: &str,
    _kind: crate::pre_tokenizers::scan::ScanKind,
    per_chunk: F,
) -> Result<Vec<u32>, String>
where
    F: Fn(&str) -> Result<Vec<u32>, String> + Sync,
{
    per_chunk(buffer)
}
