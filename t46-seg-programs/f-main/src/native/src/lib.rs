// t46: the Python binding of fastokens 0.3.4 + segment cache (python/src/lib.rs at 22979b9),
// cut to the code `Tokenizer.from_file`, `Tokenizer.encode` and `Encoding.ids` run for GLM-5.2
// with the worker pool off, the segment cache off, add_special_tokens and split_special_tokens
// false and no padding (COPY_LEDGER.zh-CN.md lists every item, its source lines and changes).
use std::borrow::Cow;
use std::sync::RwLock;

use fastokens::post_processors::ProcessedEncoding;
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyList, PyString};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Fast conversions
// ---------------------------------------------------------------------------

/// Inputs at least this long are encoded with the GIL released. Shorter ones take
/// microseconds, less than a contended GIL handoff could cost them.
const GIL_RELEASE_MIN_BYTES: usize = 32 * 1024;

// `abi3-py39` builds (the published wheels): pyo3 has no borrowing `str` access
// there, because `PyUnicode_AsUTF8AndSize` only joined the stable ABI in 3.10.
// CPython has exported it since 3.3, so call it directly when the running
// interpreter is 3.10+ — except on Windows, where abi3 modules link against
// `python3.dll`, which exports it only from 3.10 (a 3.9 import would fail).
#[cfg(all(Py_LIMITED_API, not(Py_3_10), not(windows)))]
unsafe extern "C" {
    fn PyUnicode_AsUTF8AndSize(
        unicode: *mut ffi::PyObject,
        size: *mut ffi::Py_ssize_t,
    ) -> *const std::os::raw::c_char;
}

/// The UTF-8 text of a Python `str`, borrowed from the string's own UTF-8 buffer
/// wherever the build and interpreter allow; otherwise pyo3 encodes it into a
/// temporary `bytes` and copies that into a `String`, on every call.
fn utf8<'a>(s: &'a Bound<'_, PyString>) -> PyResult<Cow<'a, str>> {
    #[cfg(any(Py_3_10, not(Py_LIMITED_API)))]
    return s.to_str().map(Cow::Borrowed);

    #[cfg(all(Py_LIMITED_API, not(Py_3_10)))]
    {
        #[cfg(not(windows))]
        {
            static ZERO_COPY: GILOnceCell<bool> = GILOnceCell::new();
            let py = s.py();
            if *ZERO_COPY.get_or_init(py, || py.version_info() >= (3, 10)) {
                let mut size: ffi::Py_ssize_t = 0;
                // SAFETY: `s` is a live `str`; the returned buffer is owned by it and
                // immutable for its lifetime, which outlives the `'a` borrow.
                let data = unsafe { PyUnicode_AsUTF8AndSize(s.as_ptr(), &mut size) };
                if data.is_null() {
                    return Err(PyErr::fetch(py));
                }
                // SAFETY: CPython guarantees the buffer is valid UTF-8 of `size` bytes.
                return Ok(Cow::Borrowed(unsafe {
                    std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                        data.cast(),
                        size as usize,
                    ))
                }));
            }
        }
        s.to_cow()
    }
}

/// Python `int` objects for token ids `0..len`, created on first use and shared
/// by every tokenizer's encodings for the life of the process, so materializing
/// `Encoding.ids` bumps one refcount per token instead of allocating an `int` for
/// each. Holds owned references, never released (a bounded table: one entry per
/// id of the largest vocabulary loaded), as raw pointers only touched with the GIL
/// held.
static ID_OBJECTS: RwLock<Vec<usize>> = RwLock::new(Vec::new());

/// Extend [`ID_OBJECTS`] to cover ids `0..len`.
fn ensure_id_objects(py: Python<'_>, len: usize) -> PyResult<()> {
    if ID_OBJECTS.read().unwrap().len() >= len {
        return Ok(());
    }
    let mut table = ID_OBJECTS.write().unwrap();
    while table.len() < len {
        // SAFETY: the GIL is held (`py`).
        let p = unsafe { ffi::PyLong_FromUnsignedLong(table.len() as std::os::raw::c_ulong) };
        if p.is_null() {
            return Err(PyErr::fetch(py));
        }
        table.push(p as usize);
    }
    Ok(())
}

/// Where a list's item array lives, if this interpreter lays `PyListObject` out
/// as CPython does (`PyObject_VAR_HEAD` then `PyObject **ob_item`), which is
/// verified once against a real list. `None` when the check fails.
fn list_items_offset(py: Python<'_>) -> Option<usize> {
    static OFFSET: GILOnceCell<Option<usize>> = GILOnceCell::new();
    *OFFSET.get_or_init(py, || {
        let off = 3 * std::mem::size_of::<usize>();
        // SAFETY: plain C-API calls on objects created here; the read at `off` stays
        // inside the list object, whose size is at least that of `PyVarObject`
        // plus the item pointer on every CPython.
        unsafe {
            let probe = ffi::PyLong_FromLong(123_456_789);
            let list = ffi::PyList_New(1);
            if probe.is_null() || list.is_null() || ffi::PyList_SetItem(list, 0, probe) != 0 {
                ffi::PyErr_Clear();
                return None;
            }
            let items = *((list as *const u8).add(off) as *const *const *mut ffi::PyObject);
            let ok = !items.is_null() && *items == probe;
            ffi::Py_DecRef(list);
            ok.then_some(off)
        }
    })
}

/// `values` as a Python list of ints, taking the int objects from
/// [`ID_OBJECTS`] where it covers them.
///
/// The fast path stores straight into the list's item array (see
/// [`list_items_offset`]) and bumps the cached ints' refcounts in place, as C
/// extensions built against the Python 3.9 limited API do with `Py_INCREF`; that
/// avoids two C-API calls per token. Ids below 257 are CPython's shared small ints
/// (immortal from 3.12), so they take the regular `Py_INCREF`.
fn u32_list<'py>(py: Python<'py>, values: &[u32]) -> PyResult<Bound<'py, PyList>> {
    let table = ID_OBJECTS.read().unwrap();
    let cached: &[usize] = &table;
    if let (Some(off), false) = (list_items_offset(py), cached.is_empty()) {
        // SAFETY: a fresh list of `values.len()` NULL slots; each slot is written
        // exactly once with an owned reference, and on error the list is dropped
        // (NULL slots are allowed). `cached` holds live ints we own references to.
        unsafe {
            let list = ffi::PyList_New(values.len() as ffi::Py_ssize_t);
            if list.is_null() {
                return Err(PyErr::fetch(py));
            }
            let list = Bound::from_owned_ptr(py, list);
            let items = *((list.as_ptr() as *const u8).add(off) as *const *mut *mut ffi::PyObject);
            for (i, &v) in values.iter().enumerate() {
                let item = match cached.get(v as usize) {
                    Some(&o) if v > 256 => {
                        let p = o as *mut ffi::PyObject;
                        *(p as *mut ffi::Py_ssize_t) += 1;
                        p
                    }
                    Some(&o) => {
                        let p = o as *mut ffi::PyObject;
                        ffi::Py_INCREF(p);
                        p
                    }
                    None => {
                        let p = ffi::PyLong_FromUnsignedLong(v as std::os::raw::c_ulong);
                        if p.is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        p
                    }
                };
                *items.add(i) = item;
            }
            return Ok(list.downcast_into_unchecked());
        }
    }
    // SAFETY: a fresh list of `values.len()` NULL slots, each filled exactly once
    // with an owned reference (`PyList_SetItem` steals it) before it is returned;
    // on an early error the list is dropped, which tolerates NULL slots.
    unsafe {
        let list = ffi::PyList_New(values.len() as ffi::Py_ssize_t);
        if list.is_null() {
            return Err(PyErr::fetch(py));
        }
        let list = Bound::from_owned_ptr(py, list);
        for (i, &v) in values.iter().enumerate() {
            let item = match cached.get(v as usize) {
                Some(&o) => {
                    let p = o as *mut ffi::PyObject;
                    ffi::Py_INCREF(p);
                    p
                }
                None => {
                    let p = ffi::PyLong_FromUnsignedLong(v as std::os::raw::c_ulong);
                    if p.is_null() {
                        return Err(PyErr::fetch(py));
                    }
                    p
                }
            };
            ffi::PyList_SetItem(list.as_ptr(), i as ffi::Py_ssize_t, item);
        }
        Ok(list.downcast_into_unchecked())
    }
}

// ---------------------------------------------------------------------------
// PyEncoding
// ---------------------------------------------------------------------------

/// Minimal stand-in for `tokenizers.Encoding`.
///
/// Returned directly by `Tokenizer.encode` and `Tokenizer.encode_batch` so
/// no Python-side wrapping is needed.  Fields that `fastokens` does not
/// track (`tokens`, `offsets`, `sequence_ids`, `word_ids`) have getters that
/// raise `NotImplementedError` to match the HuggingFace API surface.
///
/// Only `ids` is stored eagerly. The per-token side arrays are `None` while they
/// hold their defaults for the current length — all ones for `attention_mask`,
/// zeros for `type_ids` / `special_tokens_mask` — and are materialized only when
/// set, padded, or merged.
#[pyclass(name = "Encoding")]
pub struct PyEncoding {
    data: EncodingData,
}

/// An encoding's contents (see [`PyEncoding`]), free of Python objects.
pub struct EncodingData {
    pub ids: Vec<u32>,
    // t46: written by from_processed's scan (window work, kept), read only by
    // getters and padding that are not copied.
    #[allow(dead_code)]
    type_ids: Option<Vec<u32>>,
    #[allow(dead_code)]
    special_tokens_mask: Option<Vec<u32>>,
}
impl EncodingData {
    pub fn make(ids: Vec<u32>) -> Self {
        Self {
            ids,
            type_ids: None,
            special_tokens_mask: None,
        }
    }

    /// The encoding of post-processed ids. Side arrays holding only their
    /// defaults (no template tokens, type 0 throughout) stay `None`.
    fn from_processed(processed: ProcessedEncoding) -> Self {
        let nondefault = |v: Vec<u32>| v.iter().any(|&x| x != 0).then_some(v);
        Self {
            type_ids: nondefault(processed.type_ids),
            special_tokens_mask: nondefault(processed.special_tokens_mask),
            ..Self::make(processed.ids)
        }
    }
}

#[pymethods]
impl PyEncoding {
    #[getter(ids)]
    fn py_ids<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        u32_list(py, &self.data.ids)
    }
    #[setter(ids)]
    fn set_py_ids(&mut self, value: Vec<u32>) {
        self.data.ids = value;
    }
}
// ---------------------------------------------------------------------------
// Padding
// ---------------------------------------------------------------------------

/// An encoding of `processed` (t46: no padding, GLM-5.2 has none).
fn build_encoding(processed: ProcessedEncoding) -> EncodingData {
    let enc = EncodingData::from_processed(processed);
    enc
}
// PyTokenizer
// ---------------------------------------------------------------------------

/// Mutable state guarded by `PyTokenizer::state`.
///
/// All read paths (encode/decode/getters) hold a read lock; mutators
/// (`enable_truncation`, `set_post_processor`, …) hold a write lock so they
/// cannot race with concurrent reads when the GIL is released.
struct TokenizerState {
    /// Also holds the truncation and padding (`enable_truncation`, ...).
    inner: fastokens::Tokenizer,
}

fn tokenizer_options(
    pcre2_match_limit: Option<u32>,
    pcre2_depth_limit: Option<u32>,
    pcre2_heap_limit: Option<u32>,
    pcre2_max_jit_stack_size: Option<usize>,
) -> fastokens::TokenizerOptions {
    fastokens::TokenizerOptions {
        pcre2_limits: fastokens::Pcre2Limits {
            match_limit: pcre2_match_limit,
            depth_limit: pcre2_depth_limit,
            heap_limit: pcre2_heap_limit,
            max_jit_stack_size: pcre2_max_jit_stack_size,
        },
    }
}
impl TokenizerState {
    /// An encoding of one input, padded on its own.
    fn single_encoding(&self, processed: ProcessedEncoding) -> EncodingData {
        build_encoding(processed)
    }

}
fn added_token_policy(_split_special_tokens: bool) -> fastokens::AddedTokenPolicy {
    fastokens::AddedTokenPolicy::All
}

/// An LLM tokenizer backed by `tokenizer.json`.
// Python aligns object memory to 16 bytes only; a pyclass needing more would be
// misaligned (see `PyTokenizer::state`).
const _: () = {
    assert!(std::mem::align_of::<PyTokenizer>() <= 16);
    assert!(std::mem::align_of::<PyEncoding>() <= 16);
};

#[pyclass(name = "Tokenizer")]
struct PyTokenizer {
    /// Boxed: the tokenizer holds over-aligned values (e.g. `memchr`'s AVX2
    /// searchers, 32-byte aligned), but Python allocates a pyclass object with
    /// only 16-byte alignment, so storing them inline would misplace them — and
    /// an aligned SIMD load of one then faults. The Rust heap honors alignment.
    state: Box<RwLock<TokenizerState>>,
    /// Set once [`ID_OBJECTS`] covers this tokenizer's ids.
    id_objs_ready: GILOnceCell<()>,
}

impl PyTokenizer {
    fn with_state(state: TokenizerState) -> Self {
        Self {
            state: Box::new(RwLock::new(state)),
            id_objs_ready: GILOnceCell::new(),
        }
    }

    /// Make [`ID_OBJECTS`] cover the vocabulary plus headroom for id gaps and
    /// added tokens (ids past its end are simply converted one by one).
    fn ensure_id_objects(&self, py: Python<'_>) -> PyResult<()> {
        self.id_objs_ready
            .get_or_try_init(py, || {
                ensure_id_objects(py, self.read().inner.vocab_size() + 4096)
            })
            .map(|_| ())
    }

    /// Pad `processed` on its own and wrap it as a Python `Encoding`.
    fn single_encoding(
        &self,
        py: Python<'_>,
        processed: ProcessedEncoding,
    ) -> PyResult<Py<PyEncoding>> {
        self.ensure_id_objects(py)?;
        let data = self.read().single_encoding(processed);
        Py::new(py, PyEncoding { data })
    }
    fn read(&self) -> std::sync::RwLockReadGuard<'_, TokenizerState> {
        self.state.read().expect("PyTokenizer state lock poisoned")
    }

    /// Build from a raw JSON string, extracting the post-processor field so
    /// the getter can return it without needing to re-serialize.
    fn build_from_str(
        json: &str,
        py: Python<'_>,
        options: fastokens::TokenizerOptions,
    ) -> PyResult<Self> {
        let value: Value =
            serde_json::from_str(json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let inner = py
            .allow_threads(|| {
                fastokens::Tokenizer::from_json_with_options(value, options)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self::with_state(TokenizerState { inner }))
    }
}

#[pymethods]
impl PyTokenizer {
    /// Create a tokenizer from a `tokenizer.json` file.
    #[staticmethod]
    #[pyo3(signature = (path, pcre2_match_limit = None, pcre2_depth_limit = None, pcre2_heap_limit = None, pcre2_max_jit_stack_size = None))]
    fn from_file(
        path: &str,
        pcre2_match_limit: Option<u32>,
        pcre2_depth_limit: Option<u32>,
        pcre2_heap_limit: Option<u32>,
        pcre2_max_jit_stack_size: Option<usize>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let json = std::fs::read_to_string(path)
            .map_err(|e| PyValueError::new_err(format!("cannot read {path}: {e}")))?;
        Self::build_from_str(
            &json,
            py,
            tokenizer_options(
                pcre2_match_limit,
                pcre2_depth_limit,
                pcre2_heap_limit,
                pcre2_max_jit_stack_size,
            ),
        )
    }
    // ── Encoding ──────────────────────────────────────────────────────

    /// Run the full encoding pipeline.
    ///
    /// With `split_special_tokens`, special added tokens in `input` are encoded
    /// as ordinary text instead of as control-token IDs; the rest of the added
    /// vocabulary still matches. This is what `transformers` asks for when a
    /// caller passes `split_special_tokens=True` to keep untrusted text from
    /// producing control tokens.
    ///
    /// Truncation and padding configured via `enable_truncation` /
    /// `enable_padding` are applied before returning.
    #[pyo3(signature = (input, add_special_tokens = false, split_special_tokens = false))]
    fn encode(
        &self,
        input: &Bound<'_, PyString>,
        add_special_tokens: bool,
        split_special_tokens: bool,
        py: Python<'_>,
    ) -> PyResult<Py<PyEncoding>> {
        let text = utf8(input)?;
        let policy = added_token_policy(split_special_tokens);
        let run = || {
            self.read()
                .inner
                .encode_unpadded(&text, add_special_tokens, policy)
                .map_err(|e| e.to_string())
        };
        let processed = if text.len() >= GIL_RELEASE_MIN_BYTES {
            py.allow_threads(run)
        } else {
            run()
        }
        .map_err(PyValueError::new_err)?;
        self.single_encoding(py, processed)
    }
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEncoding>()?;
    m.add_class::<PyTokenizer>()?;
    Ok(())
}
