use std::collections::HashMap;
use std::fmt;


use crate::json_structs::AddedTokenConfig;


pub struct AddedTokens {
    /// The same patterns, leftmost-longest, for the prefiltered paths: a text
    /// short enough to split sequentially is one search over it (the automaton's
    /// own prefilter and verification in one pass), and a parallel split's
    /// candidate is one anchored search — the longest token starting exactly
    /// there, a transition per byte of it.
    ac: aho_corasick::AhoCorasick,
    /// `ac`'s pattern index -> token id.
    ac_ids: Vec<u32>,
    /// Token lengths (in bytes) indexed by token ID, for matched tokens only.
    /// Non-added token IDs map to 0.
    token_lens: Vec<usize>,
    /// First bytes of the added tokens not covered by [`Self::finders`]: a SIMD
    /// memchr skips positions that cannot start one of those (at most 3).
    start_bytes: Vec<u8>,
    /// Longest added token in bytes. Limits the DAAC scan window.
    max_token_len: usize,
    /// Bit `b0 << 8 | b1` set iff some added token starts with bytes `b0 b1`
    /// (or is exactly the single byte `b0`, which then admits every `b1`). A
    /// prefilter candidate failing it cannot start a match, so the DAAC probe is
    /// skipped — first bytes alone are weak for common ones like `/` or `<`.
    pair_ok: Box<[u64]>,
    /// First bytes of single-byte added tokens (the only ones that can match at
    /// the last input byte).
    single_ok: [bool; 256],
    /// The distinct first-4-byte prefixes of the tokens, as `(value, mask)` over a
    /// little-endian `u32` (shorter tokens mask their missing bytes), when there
    /// are few enough to test each candidate against — a sharper filter than
    /// `pair_ok` when tokens share a common multibyte first char (Llama-2's
    /// normalized `▁<s>`, `▁</s>`: every `▁` passes the 2-byte test). Empty: off.
    quad: Vec<(u32, u32)>,
    /// The tokens grouped by first byte: a finder for each group's longest common
    /// prefix when it is 2+ bytes (`<|` of ChatML specials, `▁<` of Llama-2's
    /// normalized ones, DeepSeek's lone `｜DSML｜` next to its `<…>` tokens), so
    /// candidates come from a SIMD substring search instead of a first-byte
    /// `memchr` that would stop at every occurrence of a common byte (`/`, or
    /// the lead byte of CJK full-width punctuation). At most 3.
    finders: Vec<memchr::memmem::Finder<'static>>,
    /// A packed SIMD (Teddy) searcher over the distinct token prefixes of
    /// [`Self::quad`], when it builds (a supported CPU): the candidates come from
    /// its fingerprint search, which on chat text (HTML, code, Markdown: a `<`
    /// or `[` every ~50 bytes) rarely stops at one that begins no token prefix —
    /// where a first-byte `memchr` would stop and restart at every one.
    teddy: Option<aho_corasick::packed::Searcher>,
    /// Reverse mapping: token content string → token ID.
    content_to_id: HashMap<String, u32>,
}


/// Most distinct 4-byte token prefixes [`AddedTokens::quad`] holds (GLM-5.3 has
/// 21): as many as its packed searcher takes.
const QUAD_MAX: usize = 64;

/// Added-token count from which a sequential split is one automaton search
/// (see [`AddedTokens::ac_scan`]).
const AC_SCAN_MIN_TOKENS: usize = 128;

/// A segment of the input after added-token splitting.
#[derive(Debug, PartialEq, Eq)]
pub enum Segment<'a> {
    /// A span that matched an added token. The `u32` is the token ID to emit
    /// directly.
    Token(u32),
    /// A span that did not match any added token. The `&str` should be run
    /// through the normal pipeline.
    Text(&'a str),
}

impl AddedTokens {
    /// Build from the `added_tokens` array in `tokenizer.json`.
    ///
    /// Returns `None` if there are no added tokens.
    pub fn from_configs(configs: &[AddedTokenConfig]) -> Result<Option<Self>, String> {
        if configs.is_empty() {
            return Ok(None);
        }

        let max_id = configs.iter().map(|c| c.id).max().unwrap_or(0);
        let mut token_lens = vec![0usize; (max_id + 1) as usize];
        let mut content_to_id = HashMap::with_capacity(configs.len());

        let patterns: Vec<(&str, u32)> = configs
            .iter()
            .map(|c| {
                token_lens[c.id as usize] = c.content.len();
                content_to_id.insert(c.content.clone(), c.id);
                (c.content.as_str(), c.id)
            })
            .collect();

        let ac = aho_corasick::AhoCorasick::builder()
            .match_kind(aho_corasick::MatchKind::LeftmostLongest)
            .start_kind(aho_corasick::StartKind::Both)
            .build(patterns.iter().map(|&(p, _)| p))
            .map_err(|e| format!("error building added-tokens automaton: {e}"))?;
        let ac_ids: Vec<u32> = patterns.iter().map(|&(_, id)| id).collect();
        let ac_scan = patterns.len() >= AC_SCAN_MIN_TOKENS;

        let max_token_len = configs.iter().map(|c| c.content.len()).max().unwrap_or(0);
        let mut pair_ok = vec![0u64; 1024].into_boxed_slice();
        let mut single_ok = [false; 256];
        for c in configs {
            match *c.content.as_bytes() {
                [] => {}
                [b0] => {
                    single_ok[b0 as usize] = true;
                    for b1 in 0..256usize {
                        let k = (b0 as usize) << 8 | b1;
                        pair_ok[k >> 6] |= 1 << (k & 63);
                    }
                }
                [b0, b1, ..] => {
                    let k = (b0 as usize) << 8 | b1 as usize;
                    pair_ok[k >> 6] |= 1 << (k & 63);
                }
            }
        }
        let mut quad: Vec<(u32, u32)> = Vec::new();
        for c in configs {
            let b = c.content.as_bytes();
            if b.is_empty() {
                continue;
            }
            let k = b.len().min(4);
            let mut v = [0u8; 4];
            v[..k].copy_from_slice(&b[..k]);
            let mask = if k == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * k)) - 1
            };
            let e = (u32::from_le_bytes(v), mask);
            if !quad.contains(&e) {
                quad.push(e);
            }
        }
        if quad.len() > QUAD_MAX {
            quad.clear();
        }
        // Group by first byte; a group whose common prefix spans 2+ bytes gets a
        // finder, the others' first bytes a memchr.
        let mut groups: std::collections::BTreeMap<u8, Vec<&[u8]>> = Default::default();
        for c in configs {
            let b = c.content.as_bytes();
            if let Some(&b0) = b.first() {
                groups.entry(b0).or_default().push(b);
            }
        }
        let mut finders = Vec::new();
        let mut start_bytes = Vec::new();
        for (&b0, members) in &groups {
            let first = members[0];
            let mut n = first.len();
            for b in &members[1..] {
                n = n.min(
                    first
                        .iter()
                        .zip(b.iter())
                        .take_while(|(x, y)| x == y)
                        .count(),
                );
            }
            // Char-aligned so the finder never starts inside a UTF-8 sequence of
            // a token (every match position is then a char boundary of the input).
            while n > 0 && std::str::from_utf8(&first[..n]).is_err() {
                n -= 1;
            }
            if n >= 2 {
                finders.push(memchr::memmem::Finder::new(&first[..n]).into_owned());
            } else {
                start_bytes.push(b0);
            }
        }
        if finders.len() > 3 {
            // Too many streams to merge: first bytes only.
            finders.clear();
            start_bytes = groups.keys().copied().collect();
        }
        let prefilter = start_bytes.len() <= 3 && !(finders.is_empty() && start_bytes.is_empty());
        // t46: only the prefiltered, non-`ac_scan` split of a small token set is
        // copied (GLM-5.2's 36 tokens); refuse a set that needs another path.
        if ac_scan || !prefilter {
            return Err("this program contains only the added-token split GLM-5.2's tokens use \
                        (a prefiltered split of fewer than AC_SCAN_MIN_TOKENS tokens)"
                .to_string());
        }
        let teddy = if quad.is_empty() {
            None
        } else {
            let mut b = aho_corasick::packed::Config::new()
                .match_kind(aho_corasick::packed::MatchKind::LeftmostFirst)
                .builder();
            for &(v, m) in &quad {
                b.add(&v.to_le_bytes()[..(m.count_ones() / 8) as usize]);
            }
            b.build()
        };

        Ok(Some(Self {
            ac,
            ac_ids,
            token_lens,
            start_bytes,
            max_token_len,
            pair_ok,
            single_ok,
            quad,
            finders,
            teddy,
            content_to_id,
        }))
    }

    /// Iterate the distinct content strings of the added tokens.
    ///
    /// Unlike [`Self::iter`], which yields one entry per ID, this yields one
    /// entry per string: two added tokens sharing a content collapse to one.
    /// That is the granularity a vocabulary count needs, since a vocabulary is a
    /// token -> ID map and cannot hold the same string twice.
    pub fn contents(&self) -> impl Iterator<Item = &str> {
        self.content_to_id.keys().map(String::as_str)
    }

    /// [`Self::split_with`], but `None` when nothing matched — the whole input is
    /// one text segment — so the common case (plain text) allocates nothing.
    pub fn split_with_opt<'a>(
        &self,
        input: &'a str,
        skip_special: bool,
    ) -> Option<Vec<Segment<'a>>> {
        // t46: GLM-5.2's 36 added tokens keep the prefilter (checked in
        // `from_configs`) and the pool is off, so the full-scan, parallel and
        // `ac_scan` paths are not copied; Teddy or, where it does not build on the
        // CPU, the first-byte candidates remain.
        let n = input.len();
        let hits = if let Some(t) = &self.teddy {
            self.hits(input, Self::teddy_candidates(t, input.as_bytes(), 0, n))
        } else {
            self.hits(input, self.candidates(input.as_bytes(), 0, n))
        };
        if hits.is_empty() {
            return None;
        }
        Some(self.segments_from_hits(input, &hits, skip_special))
    }

    /// The Teddy prefilter's candidates in `lo..hi` (see [`Self::candidates`]), as
    /// a concrete iterator.
    fn teddy_candidates<'h>(
        t: &'h aho_corasick::packed::Searcher,
        b: &'h [u8],
        lo: usize,
        hi: usize,
    ) -> impl Iterator<Item = usize> + 'h {
        // Every start of a prefix in `lo..hi` (a match may run past `hi`),
        // overlapping ones included: resume one byte past each.
        let hay = &b[..(hi + 3).min(b.len())];
        let mut from = lo;
        std::iter::from_fn(move || {
            let m = t.find_in(hay, aho_corasick::Span::from(from..hay.len()))?;
            (m.start() < hi).then(|| {
                from = m.start() + 1;
                m.start()
            })
        })
    }

    /// Positions in `lo..hi` where an added token may start, per the prefilter
    /// (every occurrence, overlapping ones included: a token may start inside a
    /// self-overlapping prefix like `<<`), ascending. Needs [`Self::prefilter`].
    fn candidates<'h>(
        &'h self,
        b: &'h [u8],
        lo: usize,
        hi: usize,
    ) -> Box<dyn Iterator<Item = usize> + 'h> {
        if let Some(t) = &self.teddy {
            return Box::new(Self::teddy_candidates(t, b, lo, hi));
        }
        let mut streams: Vec<Box<dyn Iterator<Item = usize> + 'h>> = Vec::new();
        for f in &self.finders {
            // Matches starting before `hi` may end past it.
            let end = (hi + f.needle().len() - 1).min(b.len());
            let hay = &b[..end];
            let mut from = lo;
            streams.push(Box::new(std::iter::from_fn(move || {
                let p = from + f.find(hay.get(from..)?)?;
                (p < hi).then(|| {
                    from = p + 1;
                    p
                })
            })));
        }
        let sb = &self.start_bytes;
        let hay = &b[lo..hi];
        match sb.len() {
            0 => {}
            1 => streams.push(Box::new(
                memchr::memchr_iter(sb[0], hay).map(move |p| lo + p),
            )),
            2 => streams.push(Box::new(
                memchr::memchr2_iter(sb[0], sb[1], hay).map(move |p| lo + p),
            )),
            _ => streams.push(Box::new(
                memchr::memchr3_iter(sb[0], sb[1], sb[2], hay).map(move |p| lo + p),
            )),
        }
        if streams.len() == 1 {
            return streams.pop().unwrap();
        }
        // Merge the ascending streams (their positions differ: each stream's
        // candidates start with its own first bytes).
        let mut heads: Vec<(usize, Box<dyn Iterator<Item = usize> + 'h>)> = streams
            .into_iter()
            .filter_map(|mut it| it.next().map(|p| (p, it)))
            .collect();
        Box::new(std::iter::from_fn(move || {
            let (k, _) = heads.iter().enumerate().min_by_key(|(_, (p, _))| *p)?;
            let p = heads[k].0;
            match heads[k].1.next() {
                Some(q) => heads[k].0 = q,
                None => drop(heads.swap_remove(k)),
            }
            Some(p)
        }))
    }

    /// Whether the 4 bytes at `b[pos..]` (zero past the end) begin with a quad.
    #[inline(always)]
    fn quad_ok(&self, b: &[u8], pos: usize) -> bool {
        let mut w = [0u8; 4];
        let k = (b.len() - pos).min(4);
        w[..k].copy_from_slice(&b[pos..pos + k]);
        let w = u32::from_le_bytes(w);
        self.quad.iter().any(|&(v, m)| w & m == v)
    }

    /// The added-token matches starting at `candidates` (ascending): each as
    /// `(start, end, id)`. Every candidate is checked on its own — including ones
    /// inside an earlier match, which [`Self::segments_from_hits`] then skips —
    /// so disjoint ranges of candidates can be checked independently.
    fn hits(
        &self,
        input: &str,
        candidates: impl Iterator<Item = usize>,
    ) -> Vec<(usize, usize, u32)> {
        let mut hits = Vec::new();
        let b = input.as_bytes();
        for pos in candidates {
            let may_start = if pos + 1 < b.len() {
                let k = (b[pos] as usize) << 8 | b[pos + 1] as usize;
                self.pair_ok[k >> 6] >> (k & 63) & 1 != 0
            } else {
                self.single_ok[b[pos] as usize]
            };
            if !may_start {
                continue;
            }
            // Past the end the bytes read 0, so a prefix longer than what is left
            // cannot match — nor could its token.
            if !self.quad.is_empty() && !self.quad_ok(b, pos) {
                continue;
            }
            // The longest token starting exactly here.
            let end = (pos + self.max_token_len).min(b.len());
            let at = aho_corasick::Input::new(b)
                .span(pos..end)
                .anchored(aho_corasick::Anchored::Yes);
            if let Some(m) = self.ac.find(at) {
                hits.push((pos, m.end(), self.ac_ids[m.pattern().as_usize()]));
            }
        }
        hits
    }

    /// Resolve [`Self::hits`] into segments, left to right: a hit inside an
    /// earlier match (emitted or skipped) is not a match.
    fn segments_from_hits<'a>(
        &self,
        input: &'a str,
        hits: &[(usize, usize, u32)],
        _skip_special: bool,
    ) -> Vec<Segment<'a>> {
        let mut segments = Vec::new();
        let mut prev_end = 0;
        // End of the last match, emitted or not. A match consumes its own span
        // (not whitespace it strips), so a candidate inside it cannot start a
        // second match — the full-scan path's automaton advances the same way.
        let mut scan_from = 0;
        for &(pos, end, id) in hits {
            if pos < scan_from {
                continue;
            }
            scan_from = end;
            // t46: GLM-5.2's added tokens are all non-single-word, no lstrip, no
            // rstrip (checked at startup), so `resolve_match` returns the match
            // as it is; `skip_special` is false (policy All).
            let (start, end) = (pos, end);
            if start > prev_end {
                segments.push(Segment::Text(&input[prev_end..start]));
            }
            segments.push(Segment::Token(id));
            prev_end = end;
        }

        if prev_end < input.len() {
            segments.push(Segment::Text(&input[prev_end..]));
        }
        if segments.is_empty() && !input.is_empty() {
            segments.push(Segment::Text(input));
        }

        segments
    }


}

impl fmt::Debug for AddedTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.token_lens.iter().filter(|&&len| len > 0).count();
        f.debug_struct("AddedTokens")
            .field("count", &count)
            .finish()
    }
}

