//! t46: of the regex `Split` only `Pcre2Limits` is copied: the Python binding builds
//! one (all limits unset) and passes it to construction, which no longer compiles a
//! regex (GLM-5.2 runs the hand-written scanner).

/// PCRE2 resource limits applied while compiling Split regexes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pcre2Limits {
    pub match_limit: Option<u32>,
    pub depth_limit: Option<u32>,
    /// Heap limit in KiB, matching PCRE2's `(*LIMIT_HEAP=...)` units.
    pub heap_limit: Option<u32>,
    pub max_jit_stack_size: Option<usize>,
}
