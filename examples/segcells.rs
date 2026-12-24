//! Segment cells: parts of a segment-cache encode run on their own, one part per
//! process, for profilers that count a whole process (top-down, flame graphs).
//!
//! ```text
//! segcells list
//! segcells run       --cell C --config K --dir D --kit-tok DIR --tokenizer FILE
//!                    [--expected FILE] --iterations N [--pass-label L]
//! segcells calibrate --cell C --config K --dir D --kit-tok DIR --tokenizer FILE [--expected FILE]
//! ```
//!
//! The cells, and the part each one runs in its measured loop (`list` prints the
//! default ones in the cell-list format of the measurement kit's CONTRACT;
//! `list --all` adds the optional `E-insert.seg-on1` and `CE-replay.seg-on512`):
//!
//! - `E-insert.seg-on512`, `E-insert.seg-on1`: a new cache, then
//!   `SegmentCache::insert` of every distinct segment of the requests in the
//!   order they first send it, keys and ids computed beforehand; the cache is
//!   freed after each pass. The cache's write path alone: copying text and ids,
//!   locking, inserting, and at 1 MiB turning generations old and dropping them.
//! - `CE-replay.seg-on512`: a new cache, then every request in order, each
//!   segment looked up and, on a miss, inserted with its precomputed ids: lookups
//!   and writes in the proportion the traffic gives, without tokenizing.
//! - `B-split.seg-off`: the added-token split of every request, nothing else.
//! - `A-result.seg-off`: for every request's ids, the result arrays an encode
//!   builds (`ProcessedEncoding::from_ids`: zeroed `type_ids` and
//!   `special_tokens_mask`) and the Python binding's scan of both for a
//!   non-default value, then freed.
//! - `D-tokenize.seg-off`: every request's text segments tokenized one by one
//!   (`scan_text_segment`, what an encode does for a segment it does not take
//!   from the cache) into one reused vector.
//! - `C-hits.seg-on512`: a cache filled with every segment beforehand, then every
//!   request in order through `SegmentCache::encode`, all hits: the hit path
//!   alone, on the requests the Python driver's `C-prod` cell encodes.
//!
//! Setup, not measured: read the requests (each client's first 64 of the rendered
//! prompts, without the warm-up request), split each at its added tokens with the
//! tokenizer's own split, encode every distinct text segment once with the
//! segment cache off, and check that every request's ids rebuilt from its
//! segments equal a whole encode of it.
//!
//! No random numbers: `insert` and `replay` key the cache with fixed keys, so a
//! pass makes the same inserts into the same shards in every process. `hits`
//! uses the cache's own random keys (the function a wheel runs); its passes see
//! only hits.
//!
//! The process never runs a profiler. It follows the kit's file contract so that
//! whoever profiles it can attach to its PID and count exactly the measured
//! passes: `cell.pid` first; `phases.jsonl` and `PHASE` lines on stdout for
//! setup, warmup, measure and drain; `ready`, then a sleeping wait for `go` (at
//! most `CELL_GO_WAIT_S` seconds, default 10); `measure.json` at the end of the
//! measured passes; a busy-wait of `CELL_DRAIN_S` seconds (default 10); then
//! `exit.json` and exit code 0. A run that fails exits non-zero without
//! `exit.json`. Every setting comes from the command line: the process replaces
//! the `FASTOKENS_*` variables the caller exported (recorded in `measure.json`).

use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use clap::{Args, Parser, Subcommand};
use fastokens::{
    __bench_identity_segments, __bench_result_arrays, __bench_scan_text_segment,
    __bench_segcache_fixed_key, __bench_segcache_get, __bench_segcache_hit,
    __bench_segcache_insert, __bench_segcache_key, __bench_segcache_new, __bench_segcache_stats,
    __bench_simd, AddedTokenPolicy, BenchSegmentCache, SegmentCacheStats, Tokenizer,
    TokenizerOptions, added_tokens::Segment,
};
use serde_json::{Map, Value, json};

const FORMAT_VERSION: u64 = 1;
const TOKENIZER_SHA256: &str = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d";
/// Under kit-tok/, made and checked by its gen_workload.sh.
const PROMPTS: &str = "workload/seed0.glm-5.2.prompts";
/// The real-traffic subset: each client's first 64 requests.
const PROD_PER_CLIENT: usize = 64;
const CALIBRATE_S: f64 = 3.0;
const FASTOKENS_VARS: [&str; 4] = [
    "FASTOKENS_SEGMENT_CACHE",
    "FASTOKENS_BPE_THREADS",
    "FASTOKENS_SPIN_US",
    "FASTOKENS_INPUT_CACHE",
];
const LIST_COLUMNS: [&str; 11] = [
    "id", "type", "args", "cell", "config", "input", "pool", "spin_us", "op", "target", "role",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Insert,
    Replay,
    Split,
    Hits,
    Result,
    Tokenize,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Insert => "insert",
            Mode::Replay => "replay",
            Mode::Split => "split",
            Mode::Hits => "hits",
            Mode::Result => "result",
            Mode::Tokenize => "tokenize",
        }
    }
}

/// One cell: what it measures and the configs it runs in (a config names the
/// segment cache budget, `seg-on<MiB>`, or `seg-off` for none).
struct CellSpec {
    name: &'static str,
    /// The input: `prod` (the requests) or `prod-segments` (their distinct text
    /// segments).
    input: &'static str,
    /// The thread pool: always off (`FASTOKENS_BPE_THREADS=1`).
    pool: &'static str,
    op: Mode,
    target: &'static str,
    role: &'static str,
    /// The configs, each with whether the default cell list (`list`) has it;
    /// `list --all` lists every one.
    configs: &'static [(&'static str, bool)],
}

const CELLS: &[CellSpec] = &[
    CellSpec {
        name: "E-insert",
        input: "prod-segments",
        pool: "off",
        op: Mode::Insert,
        target: "E",
        role: "dominant",
        configs: &[("seg-on512", true), ("seg-on1", false)],
    },
    CellSpec {
        name: "B-split",
        input: "prod",
        pool: "off",
        op: Mode::Split,
        target: "B",
        role: "dominant",
        configs: &[("seg-off", true)],
    },
    CellSpec {
        name: "C-hits",
        input: "prod",
        pool: "off",
        op: Mode::Hits,
        target: "C",
        role: "dominant",
        configs: &[("seg-on512", true)],
    },
    CellSpec {
        name: "A-result",
        input: "prod",
        pool: "off",
        op: Mode::Result,
        target: "A",
        role: "dominant",
        configs: &[("seg-off", true)],
    },
    CellSpec {
        name: "D-tokenize",
        input: "prod",
        pool: "off",
        op: Mode::Tokenize,
        target: "D",
        role: "dominant",
        configs: &[("seg-off", true)],
    },
    CellSpec {
        name: "CE-replay",
        input: "prod",
        pool: "off",
        op: Mode::Replay,
        target: "CE",
        role: "mixed",
        configs: &[("seg-on512", false)],
    },
];

#[derive(Parser, Debug)]
#[command(about = "One part of a segment-cache encode per process, for whole-process profiling")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// The default cell list, one line per (cell, config), tab-separated with a
    /// header; with --all, also the optional cells.
    List {
        #[arg(long)]
        all: bool,
    },
    /// One measured run under the file contract.
    Run(RunArgs),
    /// Time a few iterations after the warm-up and write calibrate.json.
    Calibrate(CommonArgs),
}

#[derive(Args, Debug)]
struct CommonArgs {
    #[arg(long)]
    cell: String,
    #[arg(long)]
    config: String,
    /// A new directory for this one run (one with a cell.pid is refused).
    #[arg(long)]
    dir: PathBuf,
    /// The full kit's kit-tok directory, after its gen_workload.sh.
    #[arg(long)]
    kit_tok: PathBuf,
    /// GLM-5.2's tokenizer.json.
    #[arg(long)]
    tokenizer: PathBuf,
    /// Input sha256 and ids digests to check after the warm-up.
    #[arg(long)]
    expected: Option<PathBuf>,
    /// Requests per client (testing only; the cells use 64).
    #[arg(long, hide = true, default_value_t = PROD_PER_CLIENT)]
    per_client: usize,
}

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    c: CommonArgs,
    /// Passes over the input in the measured window.
    #[arg(long)]
    iterations: u64,
    #[arg(long, default_value = "pass1")]
    pass_label: String,
}

// ── clocks and process facts ────────────────────────────────────────

fn clock_ns(id: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec to write to.
    let r = unsafe { libc::clock_gettime(id, &mut ts) };
    assert_eq!(r, 0, "clock_gettime");
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

fn mono_ns() -> u64 {
    clock_ns(libc::CLOCK_MONOTONIC)
}

fn epoch_ns() -> u64 {
    clock_ns(libc::CLOCK_REALTIME)
}

#[derive(Clone, Copy, Default)]
struct Usage {
    minflt: i64,
    majflt: i64,
    nvcsw: i64,
    nivcsw: i64,
}

fn rusage() -> Usage {
    // SAFETY: an all-zero rusage is valid, and getrusage writes a whole one.
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `r` is a valid rusage to write to.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) };
    Usage {
        minflt: r.ru_minflt as i64,
        majflt: r.ru_majflt as i64,
        nvcsw: r.ru_nvcsw as i64,
        nivcsw: r.ru_nivcsw as i64,
    }
}

fn thread_names() -> Option<Vec<String>> {
    let mut tids: Vec<String> = fs::read_dir("/proc/self/task")
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect();
    tids.sort();
    tids.iter()
        .map(|t| {
            fs::read_to_string(format!("/proc/self/task/{t}/comm"))
                .ok()
                .map(|s| s.trim().to_string())
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn affinity_cpus() -> Option<usize> {
    // SAFETY: an all-zero cpu_set_t is empty, and sched_getaffinity fills it.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a cpu_set_t of the size passed.
    let r = unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    // SAFETY: `set` was filled by sched_getaffinity.
    (r == 0).then(|| unsafe { libc::CPU_COUNT(&set) } as usize)
}

#[cfg(not(target_os = "linux"))]
fn affinity_cpus() -> Option<usize> {
    None
}

fn hostname() -> Option<String> {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is writable for its length.
    let r = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    if r != 0 {
        return None;
    }
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..n]).into_owned())
}

fn machine() -> String {
    // The `uname -m` names of the two targets.
    std::env::consts::ARCH.to_string()
}

// ── the run's files ─────────────────────────────────────────────────

/// The phase marks of one run: phases.jsonl, stdout, and their times.
struct Marks {
    file: File,
    id: String,
    label: String,
    at: BTreeMap<&'static str, BTreeMap<&'static str, u64>>,
    order: Vec<&'static str>,
}

impl Marks {
    fn mark(&mut self, phase: &'static str, mark: &'static str) -> io::Result<u64> {
        let (m, e) = (mono_ns(), epoch_ns());
        let line = json!({"phase": phase, "mark": mark, "mono_ns": m, "epoch_ns": e,
                          "pid": std::process::id(), "cell": self.id, "pass": self.label});
        writeln!(self.file, "{line}")?;
        self.file.flush()?;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "PHASE {phase} {mark} mono_ns={m} epoch_ns={e} cell={} pass={}",
            self.id, self.label
        )?;
        out.flush()?;
        if !self.at.contains_key(phase) {
            self.order.push(phase);
        }
        self.at.entry(phase).or_default().insert(mark, m);
        Ok(m)
    }

    fn phases_json(&self) -> Value {
        let mut m = Map::new();
        for p in &self.order {
            let mut o = Map::new();
            for k in ["START", "END"] {
                if let Some(v) = self.at[p].get(k) {
                    o.insert(k.to_string(), json!(v));
                }
            }
            m.insert(p.to_string(), Value::Object(o));
        }
        Value::Object(m)
    }

    fn secs(&self, phase: &str) -> f64 {
        let p = &self.at[phase];
        secs(p["END"] - p["START"])
    }
}

/// Write `path` through a temporary file and a rename, so a reader never sees half of it.
fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(tmp, path)
}

fn write_json(path: &Path, v: &Value) -> io::Result<()> {
    let mut s = serde_json::to_string_pretty(v).unwrap();
    s.push('\n');
    write_atomic(path, s.as_bytes())
}

fn env_secs(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

/// This cell's fastokens environment, set before anything of fastokens runs (the
/// pool reads it when first used): the caller's `FASTOKENS_*` are removed and
/// returned. The pool is off in every cell.
fn set_environment(spec: &CellSpec) -> Map<String, Value> {
    let mut inherited = Map::new();
    for k in FASTOKENS_VARS {
        if let Ok(v) = std::env::var(k) {
            inherited.insert(k.to_string(), json!(v));
        }
        // SAFETY: called at startup, before this process starts any thread.
        unsafe { std::env::remove_var(k) };
    }
    if spec.pool == "off" {
        // SAFETY: as above.
        unsafe { std::env::set_var("FASTOKENS_BPE_THREADS", "1") };
    }
    inherited
}

// ── the requests ────────────────────────────────────────────────────

struct Record {
    key: String,
    text: String,
}

/// The requests of a rendered-prompts file in file order, stopping at the first
/// record of a client (>= 0) that has had `per_client` already, without the
/// warm-up request (client -1): `records(path, per_client)` of the kit's
/// tok_bench.py without the warm-up, as the Python driver reads them.
fn records(path: &Path, per_client: usize) -> io::Result<Vec<Record>> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut seen: HashMap<i64, usize> = HashMap::new();
    let mut out = Vec::new();
    let mut head = Vec::new();
    loop {
        head.clear();
        if f.read_until(b'\n', &mut head)? == 0 {
            return Ok(out);
        }
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "bad record header");
        let s = std::str::from_utf8(&head).map_err(|_| bad())?;
        let mut w = s.split_ascii_whitespace();
        let (Some(c), Some(key), Some(n), None) = (w.next(), w.next(), w.next(), w.next()) else {
            return Err(bad());
        };
        let client: i64 = c.parse().map_err(|_| bad())?;
        let n: usize = n.parse().map_err(|_| bad())?;
        let i = seen.entry(client).and_modify(|i| *i += 1).or_insert(0);
        if client >= 0 && *i >= per_client {
            return Ok(out);
        }
        let mut buf = vec![0u8; n];
        f.read_exact(&mut buf)?;
        let mut nl = [0u8; 1];
        f.read_exact(&mut nl)?;
        if client < 0 {
            continue;
        }
        let text = String::from_utf8(buf)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "prompt is not UTF-8"))?;
        out.push(Record {
            key: key.to_string(),
            text,
        });
    }
}

// ── setup: split, distinct segments, ids ────────────────────────────

#[derive(Clone, Copy)]
enum Occ {
    Token(u32),
    /// A non-empty text segment `start..end` of the request; `uniq` indexes `Setup::uniq`.
    Text {
        start: u32,
        end: u32,
        uniq: u32,
    },
}

struct Prompt {
    key: String,
    text: String,
    /// The pieces in order. For a request an encode does not look up in the cache
    /// (one text segment, no added token), a single `Text`.
    occs: Vec<Occ>,
    /// Whether an encode sends its text segments through the segment cache: added
    /// tokens split it into more than one segment.
    cached: bool,
    /// Every split piece `identity_segments` returns, empty text segments included.
    pieces: usize,
    tokens: usize,
}

struct Uniq {
    prompt: u32,
    start: u32,
    end: u32,
    ids_off: usize,
    ids_len: usize,
    /// Whether a request that goes through the cache sends it.
    cached: bool,
}

struct Setup {
    prompts: Vec<Prompt>,
    uniq: Vec<Uniq>,
    ids: Vec<u32>,
    facts: Value,
}

impl Setup {
    fn uniq_text(&self, u: &Uniq) -> &str {
        &self.prompts[u.prompt as usize].text[u.start as usize..u.end as usize]
    }

    fn uniq_ids(&self, i: u32) -> &[u32] {
        let u = &self.uniq[i as usize];
        &self.ids[u.ids_off..u.ids_off + u.ids_len]
    }

    /// The ids of one request rebuilt from its pieces.
    fn prompt_ids(&self, p: &Prompt, out: &mut Vec<u32>) {
        out.clear();
        for o in &p.occs {
            match *o {
                Occ::Token(id) => out.push(id),
                Occ::Text { uniq, .. } => out.extend_from_slice(self.uniq_ids(uniq)),
            }
        }
    }

    /// The distinct segments an encode sends through the cache, in first-sent order.
    fn cached_uniq(&self) -> impl Iterator<Item = (u32, &Uniq)> {
        self.uniq
            .iter()
            .enumerate()
            .filter(|(_, u)| u.cached)
            .map(|(i, u)| (i as u32, u))
    }
}

fn load_tokenizer(path: &Path) -> Result<Tokenizer, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    // As the Python Tokenizer.from_file does: the JSON alone, default options.
    let mut tok = Tokenizer::from_json_with_options(json, TokenizerOptions::default())
        .map_err(|e| e.to_string())?;
    // The cells build their own caches.
    tok.enable_segment_cache(0);
    Ok(tok)
}

fn setup(prompts_path: &Path, per_client: usize, tok: &Tokenizer) -> Result<Setup, String> {
    let t0 = mono_ns();
    let recs = records(prompts_path, per_client)
        .map_err(|e| format!("{}: {e}", prompts_path.display()))?;
    if recs.is_empty() {
        return Err("no requests read".into());
    }
    let t_read = mono_ns();
    let mut prompts = Vec::with_capacity(recs.len());
    let mut uniq: Vec<Uniq> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut index: HashMap<String, u32> = HashMap::new();
    for (pi, r) in recs.into_iter().enumerate() {
        let segs = match __bench_identity_segments(tok, &r.text) {
            None => {
                return Err(format!(
                    "{}: needs normalization, not the scanner path",
                    r.key
                ));
            }
            Some(s) => s,
        };
        let base = r.text.as_ptr() as usize;
        let mut occs = Vec::new();
        let (pieces, cached) = match &segs {
            None => (1, false),
            Some(v) => (v.len(), !matches!(v.as_slice(), [Segment::Text(_)])),
        };
        match &segs {
            None => occs.push(Occ::Text {
                start: 0,
                end: r.text.len() as u32,
                uniq: u32::MAX,
            }),
            Some(v) => {
                for s in v {
                    match *s {
                        Segment::Token(id) => occs.push(Occ::Token(id)),
                        Segment::Text("") => {}
                        Segment::Text(t) => {
                            let start = (t.as_ptr() as usize - base) as u32;
                            occs.push(Occ::Text {
                                start,
                                end: start + t.len() as u32,
                                uniq: u32::MAX,
                            });
                        }
                    }
                }
            }
        }
        drop(segs);
        // Distinct segments, in the order the requests first send them, each
        // encoded once on its own (the cache's premise: a segment's ids depend on
        // its text alone; checked below against whole encodes).
        for o in occs.iter_mut() {
            if let Occ::Text {
                start,
                end,
                uniq: u,
            } = o
            {
                let t = &r.text[*start as usize..*end as usize];
                let i = match index.get(t) {
                    Some(&i) => i,
                    None => {
                        let seg_ids: Vec<u32> = tok
                            .encode_unpadded(t, false, AddedTokenPolicy::All)
                            .map_err(|e| format!("{}: {e}", r.key))?;
                        let i = uniq.len() as u32;
                        uniq.push(Uniq {
                            prompt: pi as u32,
                            start: *start,
                            end: *end,
                            ids_off: ids.len(),
                            ids_len: seg_ids.len(),
                            cached: false,
                        });
                        ids.extend_from_slice(&seg_ids);
                        index.insert(t.to_string(), i);
                        i
                    }
                };
                uniq[i as usize].cached |= cached;
                *u = i;
            }
        }
        prompts.push(Prompt {
            key: r.key,
            text: r.text,
            occs,
            cached,
            pieces,
            tokens: 0,
        });
    }
    drop(index);
    let t_split = mono_ns();
    let mut s = Setup {
        prompts,
        uniq,
        ids,
        facts: Value::Null,
    };
    // Every request's ids, checked against a whole encode of it.
    let mut buf = Vec::new();
    let mut tokens = vec![0usize; s.prompts.len()];
    for (i, p) in s.prompts.iter().enumerate() {
        s.prompt_ids(p, &mut buf);
        let full: Vec<u32> = tok
            .encode_unpadded(&p.text, false, AddedTokenPolicy::All)
            .map_err(|e| format!("{}: {e}", p.key))?;
        if full != buf {
            return Err(format!(
                "{}: the ids rebuilt from its segments differ from a whole encode ({} vs {} ids)",
                p.key,
                buf.len(),
                full.len()
            ));
        }
        tokens[i] = buf.len();
    }
    for (p, n) in s.prompts.iter_mut().zip(tokens) {
        p.tokens = n;
    }
    let t_check = mono_ns();
    let p = &s.prompts;
    s.facts = json!({
        "requests": p.len(),
        "requests_through_cache": p.iter().filter(|p| p.cached).count(),
        "pieces": p.iter().map(|p| p.pieces).sum::<usize>(),
        "added_tokens": p.iter().map(|p| p.occs.iter().filter(|o| matches!(o, Occ::Token(_))).count()).sum::<usize>(),
        "text_segments": p.iter().filter(|p| p.cached).map(|p| p.occs.iter().filter(|o| matches!(o, Occ::Text { .. })).count()).sum::<usize>(),
        "distinct_segments": s.cached_uniq().count(),
        "ids_checked_against_whole_encode": true,
        "setup_s": {"read": secs(t_read - t0), "split_and_encode_segments": secs(t_split - t_read),
                    "check_whole_encode": secs(t_check - t_split)},
    });
    Ok(s)
}

fn secs(ns: u64) -> f64 {
    ns as f64 / 1e9
}

/// The cell's input as the contract digests it: units of strings (`input.sha256`)
/// and one result per unit (`first_pass.ids_digest`).
struct Input {
    name: &'static str,
    sha256: String,
    bytes: u64,
    units: u64,
    /// Ids digest and token count of the results setup computed.
    ids_digest: String,
    tokens: u64,
    info: Value,
}

fn input_of(spec: &CellSpec, s: &Setup, per_client: usize) -> Input {
    let mut sha = Sha256::new();
    let mut ids = Blake2b::new(16);
    let (mut bytes, mut units, mut tokens) = (0u64, 0u64, 0u64);
    let mut unit = |text: &str, res: &[u32]| {
        sha.update(&1u64.to_le_bytes());
        sha.update(&(text.len() as u64).to_le_bytes());
        sha.update(text.as_bytes());
        ids_update(&mut ids, res);
        bytes += text.len() as u64;
        units += 1;
        tokens += res.len() as u64;
    };
    let info = if spec.input == "prod" {
        let mut buf = Vec::new();
        for p in &s.prompts {
            s.prompt_ids(p, &mut buf);
            unit(&p.text, &buf);
        }
        json!({"file": PROMPTS, "per_client": per_client, "requests": s.prompts.len(),
               "unit": "one request (one encode call)"})
    } else {
        for (i, u) in s.cached_uniq() {
            unit(s.uniq_text(u), s.uniq_ids(i));
        }
        json!({"file": PROMPTS, "per_client": per_client, "derived_from": "prod",
               "unit": "one distinct text segment between added tokens, in the order the requests first send it"})
    };
    Input {
        name: spec.input,
        sha256: hex(&sha.finish()),
        bytes,
        units,
        ids_digest: hex(&ids.finish()),
        tokens,
        info,
    }
}

fn ids_update(h: &mut Blake2b, ids: &[u32]) {
    h.update(&(ids.len() as u64).to_le_bytes());
    let mut b = [0u8; 4096];
    for chunk in ids.chunks(1024) {
        for (j, id) in chunk.iter().enumerate() {
            b[4 * j..4 * j + 4].copy_from_slice(&id.to_le_bytes());
        }
        h.update(&b[..4 * chunk.len()]);
    }
}

// ── the four parts ──────────────────────────────────────────────────

/// What one pass did, compared across passes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PassResult {
    /// Segments handed to the cache (insert), looked up (replay, hits) or split
    /// pieces (split).
    ops: u64,
    /// Token ids the pass went over (see `PassSize`); for replay and hits, the
    /// ids it produced.
    tokens: u64,
    /// The cache's counters over the pass (replay, hits) and its size at the end.
    hits: u64,
    misses: u64,
    hit_bytes: u64,
    miss_bytes: u64,
    entries: u64,
    cache_bytes: u64,
    /// Requests whose result had a side array with a non-default value (result).
    nondefault: u64,
}

/// One piece of a request, ready for the measured loop: an added token's id, or
/// a text segment with its ids computed beforehand.
#[derive(Clone, Copy)]
enum Piece<'s> {
    Token(u32),
    Text(&'s str, &'s [u32]),
}

struct InsertWork<'s> {
    key: u64,
    text: &'s [u8],
    ids: &'s [u32],
}

/// Work prepared once, outside the measured passes, so that a pass only walks it.
enum Work<'s> {
    Insert {
        work: Vec<InsertWork<'s>>,
        /// The next pass's cache, built before the current one is freed (see
        /// `pass_insert`).
        next: std::cell::RefCell<Option<BenchSegmentCache>>,
    },
    /// The requests an encode sends through the cache, in order.
    Replay {
        reqs: Vec<Vec<Piece<'s>>>,
        next: std::cell::RefCell<Option<BenchSegmentCache>>,
    },
    /// Every request.
    Split(Vec<&'s str>),
    Hits {
        cache: BenchSegmentCache,
        /// Per cached request: its pieces.
        reqs: Vec<Vec<Piece<'s>>>,
    },
    /// Every request's ids, moved in and out of their slot by each pass.
    Result(std::cell::RefCell<Vec<Vec<u32>>>),
    /// Every request's pieces.
    Tokenize(Vec<Vec<Piece<'s>>>),
}

/// The fixed size of a pass: what every pass of the prepared work goes over.
#[derive(Clone, Copy, Default)]
struct PassSize {
    ops: u64,
    tokens: u64,
}

fn pieces<'s>(s: &'s Setup, p: &'s Prompt) -> Vec<Piece<'s>> {
    p.occs
        .iter()
        .map(|o| match *o {
            Occ::Token(id) => Piece::Token(id),
            Occ::Text { start, end, uniq } => {
                Piece::Text(&p.text[start as usize..end as usize], s.uniq_ids(uniq))
            }
        })
        .collect()
}

fn ops_of(reqs: &[Vec<Piece<'_>>]) -> u64 {
    reqs.iter()
        .flatten()
        .filter(|x| matches!(x, Piece::Text(..)))
        .count() as u64
}

fn prepare<'s>(
    spec: &CellSpec,
    budget: usize,
    s: &'s Setup,
    tok: &Tokenizer,
) -> Result<(Work<'s>, PassSize, Value), String> {
    let cached = || s.prompts.iter().filter(|p| p.cached);
    let all_tokens: u64 = s.prompts.iter().map(|p| p.tokens as u64).sum();
    match spec.op {
        Mode::Result => {
            let slots: Vec<Vec<u32>> = s
                .prompts
                .iter()
                .map(|p| {
                    let mut v = Vec::with_capacity(p.tokens);
                    s.prompt_ids(p, &mut v);
                    v
                })
                .collect();
            let z = PassSize {
                ops: slots.len() as u64,
                tokens: all_tokens,
            };
            let facts = json!({"requests_per_iteration": slots.len(),
                               "largest_request_tokens": slots.iter().map(Vec::len).max()});
            Ok((Work::Result(std::cell::RefCell::new(slots)), z, facts))
        }
        Mode::Tokenize => {
            let mut probe = Vec::new();
            match __bench_scan_text_segment(tok, "x", &mut probe) {
                Ok(true) => {}
                Ok(false) => return Err("tokenize: this tokenizer has no scanner path".into()),
                Err(e) => return Err(format!("tokenize: {e}")),
            }
            let reqs: Vec<Vec<Piece<'s>>> = s.prompts.iter().map(|p| pieces(s, p)).collect();
            let z = PassSize {
                ops: ops_of(&reqs),
                tokens: all_tokens,
            };
            let facts = json!({"requests_per_iteration": reqs.len(), "segments_per_iteration": z.ops,
                               "requests_not_split": s.prompts.iter().filter(|p| !p.cached).count()});
            Ok((Work::Tokenize(reqs), z, facts))
        }
        Mode::Insert => {
            let mut work = Vec::new();
            let mut z = PassSize::default();
            for (i, u) in s.cached_uniq() {
                let t = s.uniq_text(u).as_bytes();
                let ids = s.uniq_ids(i);
                z.ops += 1;
                z.tokens += ids.len() as u64;
                work.push(InsertWork {
                    key: __bench_segcache_fixed_key(t),
                    text: t,
                    ids,
                });
            }
            let facts = json!({"inserts_per_iteration": z.ops});
            let next = std::cell::RefCell::new(Some(__bench_segcache_new(budget)));
            Ok((Work::Insert { work, next }, z, facts))
        }
        Mode::Replay => {
            let reqs: Vec<Vec<Piece<'s>>> = cached().map(|p| pieces(s, p)).collect();
            let z = PassSize {
                ops: ops_of(&reqs),
                tokens: cached().map(|p| p.tokens as u64).sum(),
            };
            let facts =
                json!({"requests_per_iteration": reqs.len(), "lookups_per_iteration": z.ops});
            let next = std::cell::RefCell::new(Some(__bench_segcache_new(budget)));
            Ok((Work::Replay { reqs, next }, z, facts))
        }
        Mode::Split => {
            let texts: Vec<&str> = s.prompts.iter().map(|p| p.text.as_str()).collect();
            let z = PassSize {
                ops: s.prompts.iter().map(|p| p.pieces as u64).sum(),
                tokens: all_tokens,
            };
            Ok((
                Work::Split(texts),
                z,
                json!({"requests_per_iteration": s.prompts.len()}),
            ))
        }
        Mode::Hits => {
            // Fill a cache the way the traffic does: each segment inserted at its
            // first miss.
            let cache = __bench_segcache_new(budget);
            let mut out = Vec::new();
            let reqs: Vec<Vec<Piece<'s>>> = cached().map(|p| pieces(s, p)).collect();
            for x in reqs.iter().flatten() {
                if let Piece::Text(t, ids) = *x {
                    if !__bench_segcache_hit(&cache, t, &mut out) {
                        let k = __bench_segcache_key(&cache, t.as_bytes());
                        __bench_segcache_insert(&cache, k, t.as_bytes(), ids);
                    }
                    out.clear();
                }
            }
            // Every segment must now be a hit: one that is not (too large for the
            // budget, or evicted) would make the loop tokenize nothing for it.
            let mut missing = 0u64;
            for x in reqs.iter().flatten() {
                if let Piece::Text(t, _) = *x {
                    out.clear();
                    missing += u64::from(!__bench_segcache_hit(&cache, t, &mut out));
                }
            }
            if missing > 0 {
                return Err(format!(
                    "hits: {missing} segments are not held by a {budget}-byte cache"
                ));
            }
            let z = PassSize {
                ops: ops_of(&reqs),
                tokens: cached().map(|p| p.tokens as u64).sum(),
            };
            let st = __bench_segcache_stats(&cache);
            let facts = json!({"filled": stats_json(&st), "requests_per_iteration": reqs.len(),
                               "lookups_per_iteration": z.ops});
            Ok((Work::Hits { cache, reqs }, z, facts))
        }
    }
}

fn stats_json(s: &SegmentCacheStats) -> Value {
    json!({"hits": s.hits, "misses": s.misses, "hit_bytes": s.hit_bytes, "miss_bytes": s.miss_bytes,
           "entries": s.entries, "bytes": s.bytes, "max_bytes": s.max_bytes})
}

/// One pass of `insert`: every insert into a fresh cache, then the next pass's
/// cache is built and this one freed. Building the next one first means the
/// allocator's deferred work for the frees (sorting the freed chunks back into
/// its bins on a later allocation) falls on the next pass's inserts, as it falls
/// on later allocations in an encode, not on building a cache.
#[inline(never)]
fn pass_insert(
    w: &[InsertWork<'_>],
    next: &std::cell::RefCell<Option<BenchSegmentCache>>,
    budget: usize,
    z: PassSize,
) -> PassResult {
    let cache = next.borrow_mut().take().unwrap();
    for x in w {
        __bench_segcache_insert(&cache, x.key, x.text, x.ids);
    }
    let st = __bench_segcache_stats(&cache);
    *next.borrow_mut() = Some(__bench_segcache_new(budget));
    drop(cache);
    PassResult {
        ops: z.ops,
        tokens: z.tokens,
        entries: st.entries as u64,
        cache_bytes: st.bytes as u64,
        ..PassResult::default()
    }
}

#[inline(never)]
fn pass_replay(
    reqs: &[Vec<Piece<'_>>],
    next: &std::cell::RefCell<Option<BenchSegmentCache>>,
    budget: usize,
    z: PassSize,
    out: &mut Vec<u32>,
    mut first: Option<&mut Blake2b>,
) -> PassResult {
    let cache = next.borrow_mut().take().unwrap();
    let mut tokens = 0u64;
    for r in reqs {
        out.clear();
        for x in r {
            match *x {
                Piece::Token(id) => out.push(id),
                Piece::Text(t, ids) => {
                    // A lookup and, on a miss, the insert an encode makes; the
                    // tokenization the miss would need is a copy of its ids.
                    let k = __bench_segcache_fixed_key(t.as_bytes());
                    if !__bench_segcache_get(&cache, k, t.as_bytes(), out) {
                        out.extend_from_slice(ids);
                        __bench_segcache_insert(&cache, k, t.as_bytes(), ids);
                    }
                }
            }
        }
        tokens += out.len() as u64;
        if let Some(h) = first.as_deref_mut() {
            ids_update(h, out);
        }
    }
    let st = __bench_segcache_stats(&cache);
    *next.borrow_mut() = Some(__bench_segcache_new(budget));
    drop(cache);
    PassResult {
        ops: z.ops,
        tokens,
        hits: st.hits,
        misses: st.misses,
        hit_bytes: st.hit_bytes,
        miss_bytes: st.miss_bytes,
        entries: st.entries as u64,
        cache_bytes: st.bytes as u64,
        nondefault: 0,
    }
}

#[inline(never)]
fn pass_split(texts: &[&str], tok: &Tokenizer, z: PassSize) -> PassResult {
    let mut ops = 0u64;
    for t in texts {
        ops += match __bench_identity_segments(tok, t) {
            Some(Some(v)) => v.len() as u64,
            Some(None) => 1,
            None => 0,
        };
    }
    PassResult {
        ops,
        tokens: z.tokens,
        ..PassResult::default()
    }
}

#[inline(never)]
fn pass_hits(
    cache: &BenchSegmentCache,
    reqs: &[Vec<Piece<'_>>],
    z: PassSize,
    out: &mut Vec<u32>,
    mut first: Option<&mut Blake2b>,
) -> PassResult {
    let before = __bench_segcache_stats(cache);
    let mut tokens = 0u64;
    for r in reqs {
        out.clear();
        for x in r {
            match *x {
                Piece::Token(id) => out.push(id),
                Piece::Text(t, _) => {
                    __bench_segcache_hit(cache, t, out);
                }
            }
        }
        tokens += out.len() as u64;
        if let Some(h) = first.as_deref_mut() {
            ids_update(h, out);
        }
    }
    let after = __bench_segcache_stats(cache);
    PassResult {
        ops: z.ops,
        tokens,
        hits: after.hits - before.hits,
        misses: after.misses - before.misses,
        hit_bytes: after.hit_bytes - before.hit_bytes,
        miss_bytes: after.miss_bytes - before.miss_bytes,
        entries: after.entries as u64,
        cache_bytes: after.bytes as u64,
        nondefault: 0,
    }
}

/// One pass of `result`: for every request, the result arrays an encode builds
/// for its ids and the binding's check of them; the ids move in and out of
/// their slot, so only the two side arrays are allocated and freed.
#[inline(never)]
fn pass_result(
    slots: &std::cell::RefCell<Vec<Vec<u32>>>,
    z: PassSize,
    mut first: Option<&mut Blake2b>,
) -> PassResult {
    let mut slots = slots.borrow_mut();
    let mut nondefault = 0u64;
    for slot in slots.iter_mut() {
        let (ids, nd) = __bench_result_arrays(std::mem::take(slot));
        nondefault += u64::from(nd);
        if let Some(h) = first.as_deref_mut() {
            ids_update(h, &ids);
        }
        *slot = ids;
    }
    PassResult {
        ops: z.ops,
        tokens: z.tokens,
        nondefault,
        ..PassResult::default()
    }
}

/// One pass of `tokenize`: every request's text segments tokenized one by one
/// into one reused vector, the added tokens' ids between them.
#[inline(never)]
fn pass_tokenize(
    tok: &Tokenizer,
    reqs: &[Vec<Piece<'_>>],
    z: PassSize,
    out: &mut Vec<u32>,
    mut first: Option<&mut Blake2b>,
) -> PassResult {
    let mut tokens = 0u64;
    for r in reqs {
        out.clear();
        for x in r {
            match *x {
                Piece::Token(id) => out.push(id),
                Piece::Text(t, _) => {
                    __bench_scan_text_segment(tok, t, out).expect("scan_text_segment");
                }
            }
        }
        tokens += out.len() as u64;
        if let Some(h) = first.as_deref_mut() {
            ids_update(h, out);
        }
    }
    PassResult {
        ops: z.ops,
        tokens,
        ..PassResult::default()
    }
}

fn run_pass(
    tok: &Tokenizer,
    work: &Work<'_>,
    budget: usize,
    z: PassSize,
    out: &mut Vec<u32>,
    first: Option<&mut Blake2b>,
) -> PassResult {
    match work {
        Work::Insert { work, next } => pass_insert(work, next, budget, z),
        Work::Replay { reqs, next } => pass_replay(reqs, next, budget, z, out, first),
        Work::Split(texts) => pass_split(texts, tok, z),
        Work::Hits { cache, reqs } => pass_hits(cache, reqs, z, out, first),
        Work::Result(slots) => pass_result(slots, z, first),
        Work::Tokenize(reqs) => pass_tokenize(tok, reqs, z, out, first),
    }
}

// ── main ────────────────────────────────────────────────────────────

fn main() {
    let cli = Cli::parse();
    let r = match &cli.cmd {
        Cmd::List { all } => list(*all),
        Cmd::Run(a) => run_cell(&a.c, Some(a)),
        Cmd::Calibrate(c) => run_cell(c, None),
    };
    if let Err(e) = r {
        eprintln!("segcells: {e}");
        std::process::exit(1);
    }
}

fn list(all: bool) -> Result<(), String> {
    let mut out = io::stdout().lock();
    let w = |out: &mut io::StdoutLock, cols: &[&str]| writeln!(out, "{}", cols.join("\t"));
    w(&mut out, &LIST_COLUMNS).map_err(|e| e.to_string())?;
    for c in CELLS {
        for (k, default) in c.configs {
            if !(all || *default) {
                continue;
            }
            let id = format!("{}.{k}", c.name);
            w(
                &mut out,
                &[
                    &id,
                    "bin",
                    "-",
                    c.name,
                    k,
                    c.input,
                    c.pool,
                    "",
                    c.op.name(),
                    c.target,
                    c.role,
                ],
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// The budget of a config: `seg-on<MiB>`, or 0 for `seg-off`.
fn budget_of(config: &str) -> usize {
    config
        .strip_prefix("seg-on")
        .and_then(|m| m.parse::<usize>().ok())
        .map_or(0, |m| m << 20)
}

fn run_cell(c: &CommonArgs, run: Option<&RunArgs>) -> Result<(), String> {
    let io = |e: io::Error| e.to_string();
    // cell.pid first, before reading anything.
    let dir = &c.dir;
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if dir.join("cell.pid").exists() {
        return Err(format!(
            "{} was used before (cell.pid exists): every run needs a new directory",
            dir.display()
        ));
    }
    write_atomic(
        &dir.join("cell.pid"),
        format!("{}\n", std::process::id()).as_bytes(),
    )
    .map_err(io)?;
    let spec = CELLS
        .iter()
        .find(|s| s.name == c.cell)
        .ok_or_else(|| format!("unknown cell {} (see: segcells list)", c.cell))?;
    if !spec.configs.iter().any(|(k, _)| *k == c.config) {
        let names: Vec<&str> = spec.configs.iter().map(|(k, _)| *k).collect();
        return Err(format!(
            "cell {} runs in config {}, not {}",
            spec.name,
            names.join(", "),
            c.config
        ));
    }
    let id = format!("{}.{}", c.cell, c.config);
    let label = run.map_or("calibrate".to_string(), |r| r.pass_label.clone());
    let phases = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("phases.jsonl"))
        .map_err(io)?;
    let mut marks = Marks {
        file: phases,
        id: id.clone(),
        label: label.clone(),
        at: BTreeMap::new(),
        order: Vec::new(),
    };
    let go_wait_s = env_secs("CELL_GO_WAIT_S", 10.0);
    let drain_s = env_secs("CELL_DRAIN_S", 10.0);

    marks.mark("setup", "START").map_err(io)?;
    let inherited = set_environment(spec);
    let simd_req = std::env::var("FASTOKENS_SIMD").ok();
    let simd_active = __bench_simd();
    println!(
        "SIMD requested={} active={} cell={id} pass={label}",
        simd_req.as_deref().unwrap_or("auto"),
        simd_active.unwrap_or("none"),
    );
    io::stdout().flush().map_err(io)?;
    let budget = budget_of(&c.config);
    let tok_sha =
        file_sha256(&c.tokenizer).map_err(|e| format!("{}: {e}", c.tokenizer.display()))?;
    if tok_sha != TOKENIZER_SHA256 {
        return Err(format!(
            "{}: sha256 {tok_sha} is not GLM-5.2 tokenizer.json ({TOKENIZER_SHA256})",
            c.tokenizer.display()
        ));
    }
    let tok = load_tokenizer(&c.tokenizer)?;
    let prompts = c.kit_tok.join(PROMPTS);
    if !prompts.is_file() {
        return Err(format!(
            "missing {} (run kit-tok/gen_workload.sh)",
            prompts.display()
        ));
    }
    let s = setup(&prompts, c.per_client, &tok)?;
    let input = input_of(spec, &s, c.per_client);
    let (work, size, work_facts) = prepare(spec, budget, &s, &tok)?;
    let mut out: Vec<u32> =
        Vec::with_capacity(s.prompts.iter().map(|p| p.tokens).max().unwrap_or(0));
    let loaded = loaded_facts();
    marks.mark("setup", "END").map_err(io)?;

    // The warm-up: one pass, whose results must be setup's.
    marks.mark("warmup", "START").map_err(io)?;
    let mut h = Blake2b::new(16);
    let warm = run_pass(&tok, &work, budget, size, &mut out, Some(&mut h));
    let mut checks = Map::new();
    let ids_digest = match spec.op {
        Mode::Replay | Mode::Hits | Mode::Result | Mode::Tokenize => {
            let d = hex(&h.finish());
            if d != input.ids_digest || warm.tokens != input.tokens {
                return Err(format!(
                    "{id}: the warm-up's ids (digest {d}, {} tokens) are not setup's ({}, {})",
                    warm.tokens, input.ids_digest, input.tokens
                ));
            }
            checks.insert("ids_equal_whole_encode".into(), json!(true));
            if spec.op == Mode::Hits {
                if warm.misses != 0 {
                    return Err(format!("{id}: {} misses in the warm-up pass", warm.misses));
                }
                checks.insert("warmup_misses".into(), json!(0));
            }
            if spec.op == Mode::Result {
                // GLM's post-processor adds no token: both side arrays stay
                // default, so the binding keeps neither.
                checks.insert(
                    "requests_with_nondefault_side_arrays".into(),
                    json!(warm.nondefault),
                );
            }
            d
        }
        Mode::Split => {
            let want: u64 = s.prompts.iter().map(|p| p.pieces as u64).sum();
            if warm.ops != want {
                return Err(format!("{id}: {} split pieces, setup had {want}", warm.ops));
            }
            checks.insert("pieces_equal_setup".into(), json!(true));
            checks.insert("ids_equal_whole_encode".into(), json!(true));
            input.ids_digest.clone()
        }
        Mode::Insert => {
            checks.insert("ids_equal_whole_encode".into(), json!(true));
            input.ids_digest.clone()
        }
    };
    let expected = match &c.expected {
        Some(p) if p.is_file() => {
            let v: Value = serde_json::from_str(&fs::read_to_string(p).map_err(io)?)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            v.get("inputs").and_then(|i| i.get(input.name)).cloned()
        }
        _ => None,
    };
    match &expected {
        Some(e) => {
            let mine = [
                ("input_sha256", json!(input.sha256)),
                ("ids_digest", json!(ids_digest)),
                ("tokens_per_iteration", json!(size.tokens)),
            ];
            let bad: Vec<String> = mine
                .iter()
                .filter(|(k, v)| e.get(*k) != Some(v))
                .map(|(k, v)| format!("{k}={v} (expected {})", e.get(*k).unwrap_or(&Value::Null)))
                .collect();
            if !bad.is_empty() {
                return Err(format!(
                    "{id}: {} differ from the expected file: stopping before the measurement",
                    bad.join(", ")
                ));
            }
            checks.insert("matches_expected".into(), json!(true));
        }
        None => {
            checks.insert("matches_expected".into(), Value::Null);
        }
    }
    let threads = thread_names();
    marks.mark("warmup", "END").map_err(io)?;

    let Some(run) = run else {
        // Calibration: time passes for at least CALIBRATE_S seconds and one pass.
        let t0 = mono_ns();
        let mut n = 0u64;
        loop {
            run_pass(&tok, &work, budget, size, &mut out, None);
            n += 1;
            if secs(mono_ns() - t0) >= CALIBRATE_S {
                break;
            }
        }
        let per = secs(mono_ns() - t0) / n as f64;
        let res = json!({
            "format": "fastokens-cell-calibrate", "version": FORMAT_VERSION, "id": id,
            "cell": c.cell, "config": c.config, "per_iteration_s": per, "iterations_timed": n,
            "setup_s": marks.secs("setup"), "warmup_s": marks.secs("warmup"),
            "tokens_per_iteration": size.tokens, "input_sha256": input.sha256,
            "ids_digest": ids_digest, "loaded": loaded,
        });
        write_json(&dir.join("calibrate.json"), &res).map_err(io)?;
        println!("CALIBRATE {id} per_iteration_s={per:.6} iterations_timed={n}");
        return Ok(());
    };
    if run.iterations < 1 {
        return Err("--iterations must be >= 1".into());
    }

    let pid = std::process::id();
    write_atomic(
        &dir.join("ready"),
        format!("{pid} {}\n", mono_ns()).as_bytes(),
    )
    .map_err(io)?;
    println!("READY pid={pid} cell={id} pass={label}");
    let go = dir.join("go");
    let tw = mono_ns();
    let limit = (go_wait_s * 1e9) as u64;
    while !go.exists() && mono_ns() - tw < limit {
        std::thread::sleep(Duration::from_millis(10));
    }
    let via = if go.exists() { "file" } else { "timeout" };
    let waited_ms = (mono_ns() - tw) as f64 / 1e6;
    println!("GO via={via} waited_ms={waited_ms:.0} cell={id} pass={label}");
    io::stdout().flush().map_err(io)?;

    // The measured window: the passes and nothing else.
    let st0 = match &work {
        Work::Hits { cache, .. } => Some(__bench_segcache_stats(cache)),
        _ => None,
    };
    let mut results = Vec::with_capacity(run.iterations as usize);
    let ru0 = rusage();
    let cpu0 = clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID);
    let th0 = clock_ns(libc::CLOCK_THREAD_CPUTIME_ID);
    let m0 = marks.mark("measure", "START").map_err(io)?;
    for _ in 0..run.iterations {
        results.push(run_pass(&tok, &work, budget, size, &mut out, None));
    }
    let m1 = marks.mark("measure", "END").map_err(io)?;
    let th1 = clock_ns(libc::CLOCK_THREAD_CPUTIME_ID);
    let cpu1 = clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID);
    let ru1 = rusage();
    let st1 = match &work {
        Work::Hits { cache, .. } => Some(__bench_segcache_stats(cache)),
        _ => None,
    };

    let same = results.iter().all(|r| *r == results[0]);
    let wall = m1 - m0;
    let tokens = size.tokens * run.iterations;
    let segcache = segcache_json(spec, budget, &results, st0, st1);
    let measure = json!({
        "format": "fastokens-cell-measure", "version": FORMAT_VERSION, "id": id,
        "cell": c.cell, "config": c.config, "pass": label,
        "spec": {"input": spec.input, "pool": spec.pool, "spin_us": Value::Null, "op": spec.op.name(),
                 "target": spec.target, "role": spec.role},
        "type": "bin", "cache_mib": budget >> 20,
        "iterations": run.iterations, "units_per_iteration": input.units,
        "ops_per_iteration": size.ops,
        "tokens_per_iteration": size.tokens, "bytes_per_iteration": input.bytes,
        "tokens": tokens, "bytes": input.bytes * run.iterations,
        "window": {"start_mono_ns": m0, "end_mono_ns": m1, "wall_ns": wall,
                   "process_cpu_ns": cpu1 - cpu0, "main_thread_cpu_ns": th1 - th0,
                   "cpu_cores": if wall > 0 { json!((cpu1 - cpu0) as f64 / wall as f64) } else { Value::Null },
                   "minflt": ru1.minflt - ru0.minflt, "majflt": ru1.majflt - ru0.majflt,
                   "nvcsw": ru1.nvcsw - ru0.nvcsw, "nivcsw": ru1.nivcsw - ru0.nivcsw},
        "per_token_ns": {"wall": wall as f64 / tokens as f64,
                         "process_cpu": (cpu1 - cpu0) as f64 / tokens as f64,
                         "main_thread_cpu": (th1 - th0) as f64 / tokens as f64},
        "segcache": segcache,
        "iterations_identical": same,
        "first_pass": {"ids_digest": ids_digest, "tokens": size.tokens, "checks": Value::Object(checks)},
        "input": merge(json!({"generator": input.name, "sha256": input.sha256, "bytes": input.bytes,
                              "units": input.units, "setup": s.facts, "work": work_facts,
                              "tokenizer_sha256": tok_sha}), &input.info),
        "loaded": loaded,
        "env": env_json(),
        "env_replaced": Value::Object(inherited),
        "threads": {"total": threads.as_ref().map(Vec::len),
                    "pool_workers": threads.as_ref().map(|t| t.iter().filter(|n| n.starts_with("fastokens-")).count()),
                    "names": threads},
        "affinity_cpus": affinity_cpus(), "hostname": hostname(),
        "go": {"via": via, "waited_ms": waited_ms},
        "phases": marks.phases_json(),
    });
    write_json(&dir.join("measure.json"), &measure).map_err(io)?;
    if !same {
        eprintln!("segcells: {id}: the passes did not all do the same (see measure.json)");
    }

    // Keep the PID alive while the profiler wraps up; not part of the measurement.
    let d0 = marks.mark("drain", "START").map_err(io)?;
    let dl = (drain_s * 1e9) as u64;
    let mut spins = 0u64;
    while mono_ns() - d0 < dl {
        spins = std::hint::black_box(spins + 1);
    }
    let d1 = marks.mark("drain", "END").map_err(io)?;
    let exit = json!({"exit_code": 0, "id": id, "pass": label, "pid": pid,
                      "drain_s": secs(d1 - d0), "drain_target_s": drain_s,
                      "end_mono_ns": mono_ns(), "end_epoch_ns": epoch_ns()});
    write_json(&dir.join("exit.json"), &exit).map_err(io)?;
    Ok(())
}

fn merge(mut a: Value, b: &Value) -> Value {
    if let (Some(a), Some(b)) = (a.as_object_mut(), b.as_object()) {
        for (k, v) in b {
            a.insert(k.clone(), v.clone());
        }
    }
    a
}

/// The cache counters of the window: for `hits`, the one cache before and after;
/// for `insert` and `replay`, whose every pass has a fresh cache, the sum over the
/// passes (from zero), with the size of the last pass's cache.
fn segcache_json(
    spec: &CellSpec,
    budget: usize,
    results: &[PassResult],
    st0: Option<SegmentCacheStats>,
    st1: Option<SegmentCacheStats>,
) -> Value {
    if matches!(spec.op, Mode::Split | Mode::Result | Mode::Tokenize) {
        return Value::Null;
    }
    let (before, after) = match (st0, st1) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            let last = results.last().cloned().unwrap_or_default();
            let sum = |f: fn(&PassResult) -> u64| results.iter().map(f).sum::<u64>();
            (
                SegmentCacheStats {
                    max_bytes: budget,
                    ..SegmentCacheStats::default()
                },
                SegmentCacheStats {
                    hits: sum(|r| r.hits),
                    misses: sum(|r| r.misses),
                    hit_bytes: sum(|r| r.hit_bytes),
                    miss_bytes: sum(|r| r.miss_bytes),
                    entries: last.entries as usize,
                    bytes: last.cache_bytes as usize,
                    max_bytes: budget,
                },
            )
        }
    };
    let (h, m) = (after.hits - before.hits, after.misses - before.misses);
    let (hb, mb) = (
        after.hit_bytes - before.hit_bytes,
        after.miss_bytes - before.miss_bytes,
    );
    let rate = |a: u64, b: u64| {
        if a + b > 0 {
            json!(a as f64 / (a + b) as f64)
        } else {
            Value::Null
        }
    };
    json!({
        "before": stats_json(&before), "after": stats_json(&after),
        "delta": {"hits": h, "misses": m, "hit_bytes": hb, "miss_bytes": mb,
                  "hit_rate": rate(h, m), "byte_hit_rate": rate(hb, mb),
                  "entries": after.entries, "bytes": after.bytes, "max_bytes": after.max_bytes},
        "counted": if spec.op == Mode::Hits { "the cache before and after the window" }
                   else { "a fresh cache every iteration: the sum over the iterations" },
    })
}

fn env_json() -> Value {
    let mut m = Map::new();
    for k in FASTOKENS_VARS
        .iter()
        .copied()
        .chain(["FASTOKENS_SIMD", "LD_PRELOAD", "CELL_GO_WAIT_S", "CELL_DRAIN_S"])
    {
        m.insert(
            k.to_string(),
            std::env::var(k).map_or(Value::Null, |v| json!(v)),
        );
    }
    Value::Object(m)
}

fn loaded_facts() -> Value {
    let exe = std::env::current_exe().ok();
    json!({
        "machine": machine(),
        "build": format!("segcells {}", option_env!("SEGCELLS_BUILD_COMMIT").unwrap_or("(unknown commit)")),
        "binary": exe.as_ref().map(|p| p.display().to_string()),
        "binary_sha256": exe.as_ref().and_then(|p| file_sha256(p).ok()),
        "python": Value::Null,
        "fastokens_version": env!("CARGO_PKG_VERSION"),
        "simd": __bench_simd(),
    })
}

fn file_sha256(path: &Path) -> io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(hex(&h.finish()));
        }
        h.update(&buf[..n]);
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ── SHA-256 (FIPS 180-4) ────────────────────────────────────────────

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    n: usize,
    len: u64,
}

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            n: 0,
            len: 0,
        }
    }

    fn block(h: &mut [u32; 8], b: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut bb, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & bb) ^ (a & c) ^ (bb & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = bb;
            bb = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, bb, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.n > 0 {
            let take = (64 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take;
            data = &data[take..];
            if self.n == 64 {
                let b = self.buf;
                Self::block(&mut self.h, &b);
                self.n = 0;
            }
        }
        while data.len() >= 64 {
            Self::block(&mut self.h, &data[..64]);
            data = &data[64..];
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.n += data.len();
    }

    fn finish(mut self) -> [u8; 32] {
        let bits = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.n != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, x) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
        }
        out
    }
}

// ── BLAKE2b (RFC 7693), unkeyed, as hashlib.blake2b(digest_size=N) ───

const B2_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const B2_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

struct Blake2b {
    h: [u64; 8],
    t: u128,
    buf: [u8; 128],
    n: usize,
    out: usize,
}

impl Blake2b {
    fn new(out: usize) -> Self {
        assert!((1..=64).contains(&out));
        let mut h = B2_IV;
        h[0] ^= 0x0101_0000 ^ out as u64;
        Self {
            h,
            t: 0,
            buf: [0; 128],
            n: 0,
            out,
        }
    }

    fn compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
        let mut m = [0u64; 16];
        for (i, x) in m.iter_mut().enumerate() {
            *x = u64::from_le_bytes(block[8 * i..8 * i + 8].try_into().unwrap());
        }
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(h);
        v[8..].copy_from_slice(&B2_IV);
        v[12] ^= t as u64;
        v[13] ^= (t >> 64) as u64;
        if last {
            v[14] = !v[14];
        }
        fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
            v[d] = (v[d] ^ v[a]).rotate_right(32);
            v[c] = v[c].wrapping_add(v[d]);
            v[b] = (v[b] ^ v[c]).rotate_right(24);
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
            v[d] = (v[d] ^ v[a]).rotate_right(16);
            v[c] = v[c].wrapping_add(v[d]);
            v[b] = (v[b] ^ v[c]).rotate_right(63);
        }
        for s in &B2_SIGMA {
            g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for i in 0..8 {
            h[i] ^= v[i] ^ v[i + 8];
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            // A full buffer is compressed only once more data follows: the last
            // block must be compressed as the last.
            if self.n == 128 {
                self.t += 128;
                let b = self.buf;
                Self::compress(&mut self.h, &b, self.t, false);
                self.n = 0;
            }
            let take = (128 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take;
            data = &data[take..];
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.t += self.n as u128;
        self.buf[self.n..].fill(0);
        let b = self.buf;
        Self::compress(&mut self.h, &b, self.t, true);
        let mut out = Vec::with_capacity(64);
        for x in self.h {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.truncate(self.out);
        out
    }
}
