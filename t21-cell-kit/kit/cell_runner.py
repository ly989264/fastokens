#!/usr/bin/env python3
"""One segment cell of a fastokens encode, run as one fresh process.

A cell is a workload built so that, inside its measurement window, one segment of
an encode (README section 2: A entry and strings, B added-token split, C cache hit
path, D tokenization of misses, E cache insert, F result lists, G thread pool)
takes most of the process's cycles. Process-wide counters taken over that window
(perf stat, top-down) then describe that segment. Two segments cannot be made to
dominate (A, E); they come from differences of cells, see README section 2.

Subcommands:
  list                                   the cell list, one line per (cell, config)
  run       --cell --config --dir --iterations N [--pass-label L]
                                         one measured run, under the file contract below
  calibrate --cell --config --dir        time a few iterations after the warm-up
  plan      --calibrations DIR --out F   iterations per cell from the calibrations

File contract of `run`, all inside --dir (a new or empty directory):
  cell.pid      written first, before fastokens is imported
  phases.jsonl  one JSON line per mark: setup, warmup, measure, drain, each START and
                END, with CLOCK_MONOTONIC and epoch nanoseconds; the same marks go to
                stdout as "PHASE <phase> <START|END> mono_ns=... epoch_ns=..."
  ready         after warmup END; the process then sleeps until the file `go` exists,
                at most CELL_GO_WAIT_S seconds (default 10), and starts anyway after
  measure.json  written at measure END: iterations, tokens, window wall and CPU time,
                cache counter deltas, first-pass ids digest, input sha256, build
  exit.json     written last, after the drain (a busy-wait of CELL_DRAIN_S seconds,
                default 10, outside the measurement); missing after an abnormal exit
  agent/        never written by this script

The process sets its own fastokens environment (build, cache, pool, spin) before
importing fastokens, from the cell list: whatever the caller exported is replaced
and recorded. It never runs perf and reads nothing of the perf subsystem.
Standard library + fastokens; Python >= 3.9.
"""
import argparse
import gc
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import resource
import socket
import sys
import time
from array import array
from collections import OrderedDict

FORMAT_VERSION = 1
SEED = 0
TOKENIZER_SHA256 = '19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d'
PROMPTS = 'workload/seed0.glm-5.2.prompts'   # under kit-tok/, made and checked by gen_workload.sh
PROD_PER_CLIENT = 64                         # the real-traffic subset: each client's first 64 requests
GO_WAIT_S = float(os.environ.get('CELL_GO_WAIT_S', '10'))
DRAIN_S = float(os.environ.get('CELL_DRAIN_S', '10'))
CALIBRATE_S = 3.0
FASTOKENS_VARS = ('FASTOKENS_SEGMENT_CACHE', 'FASTOKENS_BPE_THREADS', 'FASTOKENS_SPIN_US', 'FASTOKENS_INPUT_CACHE')

# The cells. input: the generator below; pool: off = FASTOKENS_BPE_THREADS=1, on = the
# default participant count; spin_us: FASTOKENS_SPIN_US (None = the default 50 us);
# op: what the measurement loop calls; target: the segment(s) the cell is built for;
# role: dominant (its counters are the segment's when the composition check passes),
# mixed (reported together with its composition), part (a member of a difference).
# Every config of a cell runs the same iteration count (the plan below).
# The default list is single-threaded: every cell runs with the pool off. `configs` are the
# default configs, `optional_configs` and the cells marked default=False run only when asked
# for (list --all, or run --cell/--config); they stay here for later.
CELLS = OrderedDict([
    ('B-dense', dict(input='dense', pool='off', spin_us=None, op='encode', target='B', role='dominant',
                     configs=('seg-off',), optional_configs=('base',))),
    # The hit path as a whole in production shape: every hit comes with A (single_encoding
    # builds and scans two per-token arrays) and B (the scan); C alone stays near a third.
    ('C-prod', dict(input='prod', pool='off', spin_us=None, op='encode', target='ABC', role='mixed',
                    configs=('seg-on512',))),
    # The miss path as a whole in production shape (D with the B scan and A around it).
    ('D-prod', dict(input='prod', pool='off', spin_us=None, op='encode', target='ABD', role='mixed',
                    configs=('seg-off',), optional_configs=('base',))),
    # F: the warm-up keeps every Encoding of the subset; the window reads .ids of each, so
    # the window builds the ids lists and frees them (F), nothing else.
    ('F-main', dict(input='prod', pool='off', spin_us=None, op='ids', target='F', role='dominant',
                    configs=('seg-off',))),
    # Per-call fixed cost: encode("") in the same loop; also the baseline compare.py takes
    # off every cell's per-call cost.
    ('H-call', dict(input='empty', pool='off', spin_us=None, op='encode', target='AH', role='dominant',
                    configs=('seg-off',))),
    # A-1, UTF-8 conversion: on Python < 3.10 the abi3 binding copies every input through
    # PyUnicode_AsUTF8String (a bytes object), which is str.encode(); no wheel is loaded.
    # From 3.10 the binding reads the UTF-8 in place and this cell does not apply.
    ('A-utf8', dict(input='prod', pool='off', spin_us=None, op='utf8', target='A', role='dominant',
                    configs=('none',), max_python=(3, 10))),
    ('A-short', dict(input='short', pool='off', spin_us=None, op='encode', target='A', role='mixed',
                     configs=('base', 'seg-off'), default=False)),
    ('C-long', dict(input='long', pool='off', spin_us=None, op='encode', target='C', role='mixed',
                    configs=('seg-on512',), default=False)),
    ('D-pool', dict(input='prod', pool='on', spin_us=None, op='encode', target='D', role='part',
                    configs=('base', 'seg-off'), default=False)),
    # With a 1 MiB budget most short segments still hit, and a segment over 16 KiB is never
    # cached, so DE-miss - D-prod gives no production E; E comes from the bin cell E-insert.
    ('DE-miss', dict(input='prod', pool='off', spin_us=None, op='encode', target='DE', role='part',
                     configs=('seg-on1',), default=False)),
    ('F-ids', dict(input='lists', pool='off', spin_us=None, op='encode+ids', target='F', role='part',
                   configs=('seg-on512',), default=False)),
    ('F-noids', dict(input='lists', pool='off', spin_us=None, op='encode', target='C', role='part',
                     configs=('seg-on512',), default=False)),
    ('G-spin', dict(input='batch', pool='on', spin_us=None, op='encode_batch', target='G', role='dominant',
                    configs=('base', 'seg-off'), default=False)),
    ('G-park', dict(input='batch', pool='on', spin_us=0, op='encode_batch', target='G', role='dominant',
                    configs=('base', 'seg-off'), default=False)),
])
CONFIG_RX = re.compile(r'^(base|seg-off|seg-on[1-9][0-9]*|none)$')   # none: no wheel (A-utf8)
SPEC_KEYS = ('input', 'pool', 'spin_us', 'op', 'target', 'role')

WORDS = ('the of and to in is for on that with as it by be this from are or at an not have can will '
         'file line code test value list read write error return function class module call path data '
         'string number before after first last next open close start stop check build run time state '
         'cache table index query result input output config server client request reply token model '
         'user agent session tool step plan task note change update remove create find match parse').split()


# --------------------------------------------------------------------------- inputs
# Every generator draws only rng.random() (CPython's Mersenne Twister, the same
# sequence for a seed on every version and platform) and derives integers from it.

def pick(rng, seq):
    return seq[int(rng.random() * len(seq))]


def between(rng, lo, hi):
    return lo + int(rng.random() * (hi - lo + 1))


def records(path, per_client=None):
    """(client, key, prompt) in file order, as kit-tok/scripts/tok_bench.py reads them."""
    seen = {}
    with open(path, 'rb') as f:
        while True:
            head = f.readline()
            if not head:
                return
            c, key, n = head.split()
            c, n = int(c), int(n)
            i = seen[c] = seen.get(c, -1) + 1
            if per_client is not None and c >= 0 and i >= per_client:
                return
            prompt = f.read(n).decode('utf-8')
            f.seek(1, 1)
            yield c, key.decode(), prompt


def prod_prompts(kit_tok):
    path = os.path.join(kit_tok, PROMPTS)
    if not os.path.isfile(path):
        raise SystemExit('missing {} (run kit-tok/gen_workload.sh)'.format(path))
    return [p for c, _k, p in records(path, PROD_PER_CLIENT) if c >= 0]


def short_strings(rng, n, lo, hi):
    out = []
    for _ in range(n):
        size = between(rng, lo, hi)
        words = []
        length = -1
        while length < size:
            w = pick(rng, WORDS)
            words.append(w)
            length += len(w) + 1
        out.append(' '.join(words)[:size])
    return out


def make_input(name, rng, added, kit_tok):
    """(units, info). units: a list of str, or for encode_batch a list of lists of str."""
    info = OrderedDict(generator=name, seed=SEED)
    if name == 'short':
        units = short_strings(rng, 4096, 16, 64)
        info.update(strings=4096, bytes_each='16-64', ascii=True, added_tokens=0)
    elif name == 'batch':
        units = [short_strings(rng, 64, 8, 16) for _ in range(256)]
        info.update(batches=256, strings_per_batch=64, bytes_each='8-16', added_tokens=0)
    elif name == 'dense':
        units, counts = [], []
        for _ in range(8):
            parts, size = [], 0
            while size < 200 * 1024:
                t = pick(rng, added)
                parts.append(t)
                size += len(t)
            units.append(''.join(parts))
            counts.append(len(parts))
        info.update(strings=8, bytes_each='>=200 KiB, <256 KiB', added_tokens=sum(counts),
                    added_tokens_per_string=counts)
    elif name == 'empty':
        units = [''] * 4096
        info.update(strings=4096, bytes_each=0)
    elif name == 'prod':
        units = prod_prompts(kit_tok)
        info.update(file=PROMPTS, per_client=PROD_PER_CLIENT, requests=len(units))
    elif name == 'long':
        # The distinct text segments of the real-traffic subset, in order of first
        # appearance, joined by newlines and cut into 64 KiB - 1 MiB pieces; two
        # pieces per input, between added tokens.
        split = re.compile('|'.join(re.escape(t) for t in sorted(added, key=len, reverse=True)))
        seen, pieces = set(), []
        for p in prod_prompts(kit_tok):
            for s in split.split(p):
                if s and s not in seen:
                    seen.add(s)
                    pieces.append(s)
        text = '\n'.join(pieces)
        segs, at, total = [], 0, 0
        while total < 4 * 1024 * 1024:
            size = between(rng, 64 * 1024, 1024 * 1024)
            if at + size > len(text):
                break
            segs.append(text[at:at + size])
            at += size
            total += size
        if len(segs) < 2:
            raise SystemExit('not enough distinct text in the real-traffic subset for C-long')
        units = []
        for i in range(0, len(segs), 2):
            body = segs[i:i + 2]
            out = [pick(rng, added)]
            for s in body:
                out += [s, pick(rng, added)]
            units.append(''.join(out))
        info.update(segments=len(segs), segment_chars=[len(s) for s in segs], strings=len(units))
    elif name == 'lists':
        # Few bytes per token: " x" (one token, id > 256) or " 123" (" " and one id).
        units = []
        for _ in range(32):
            out = [pick(rng, added)]
            for _ in range(32):
                seg = []
                size = 0
                while size < 2048:
                    if rng.random() < 0.75:
                        item = ' ' + pick(rng, 'abcdefghijklmnopqrstuvwxyz')
                    else:
                        item = ' ' + ''.join(pick(rng, '0123456789') for _ in range(3))
                    seg.append(item)
                    size += len(item)
                out += [''.join(seg), pick(rng, added)]
            units.append(''.join(out))
        info.update(strings=32, segments_per_string=32, segment_bytes='~2 KiB')
    else:
        raise SystemExit('unknown input ' + name)
    return units, info


def input_sha256(units):
    h = hashlib.sha256()
    for u in units:
        group = u if isinstance(u, list) else [u]
        h.update(len(group).to_bytes(8, 'little'))
        for s in group:
            b = s.encode('utf-8')
            h.update(len(b).to_bytes(8, 'little'))
            h.update(b)
    return h.hexdigest()


def input_bytes(units):
    n = 0
    for u in units:
        for s in (u if isinstance(u, list) else [u]):
            n += len(s.encode('utf-8'))
    return n


# --------------------------------------------------------------------------- process

def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.time_ns()


def write_atomic(path, text):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, indent=1, sort_keys=False) + '\n')


class Marks:
    def __init__(self, d, ident, label):
        self.f = open(os.path.join(d, 'phases.jsonl'), 'a')
        self.ident, self.label = ident, label
        self.at = OrderedDict()

    def mark(self, phase, what):
        mono, epoch = now()
        rec = OrderedDict(phase=phase, mark=what, mono_ns=mono, epoch_ns=epoch, pid=os.getpid(),
                          cell=self.ident, **{'pass': self.label})
        self.f.write(json.dumps(rec) + '\n')
        self.f.flush()
        sys.stdout.write('PHASE {} {} mono_ns={} epoch_ns={} cell={} pass={}\n'.format(
            phase, what, mono, epoch, self.ident, self.label))
        sys.stdout.flush()
        self.at.setdefault(phase, OrderedDict())[what] = mono
        return mono


def config_of(config):
    if config == 'none':
        return None, 0
    if config == 'base':
        return 'base', 0
    if config == 'seg-off':
        return 'segcache', 0
    return 'segcache', int(config[len('seg-on'):])


def set_environment(spec, mib):
    """This cell's fastokens environment, set before fastokens is imported (the Rust
    side reads it when the tokenizer and the pool are first built)."""
    inherited = {k: os.environ[k] for k in FASTOKENS_VARS if k in os.environ}
    for k in FASTOKENS_VARS:
        os.environ.pop(k, None)
    if mib:
        os.environ['FASTOKENS_SEGMENT_CACHE'] = str(mib)
    if spec['pool'] == 'off':
        os.environ['FASTOKENS_BPE_THREADS'] = '1'
    if spec['spin_us'] is not None:
        os.environ['FASTOKENS_SPIN_US'] = str(spec['spin_us'])
    return inherited


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_fastokens(kit_tok, build):
    pkg = os.path.join(kit_tok, 'pkgs', build)
    if not os.path.isdir(os.path.join(pkg, 'fastokens')):
        raise SystemExit('missing {} (run kit-tok/setup.sh)'.format(pkg))
    sys.path.insert(0, pkg)
    import fastokens  # noqa: E402  (after cell.pid and the environment, on purpose)
    from importlib.metadata import version
    d = os.path.dirname(os.path.abspath(fastokens.__file__))
    if not d.startswith(os.path.abspath(pkg) + os.sep):
        raise SystemExit('fastokens loaded from {}, expected under {}'.format(d, pkg))
    so = glob.glob(os.path.join(d, '_native*.so'))[0]
    native = sha256_file(so)
    bid = os.path.join(kit_tok, '..', 'wheels', platform.machine(), build, 'BUILD_ID.txt')
    m = re.search(r'^_native \.so sha256:\s*(\w+)', open(bid).read(), re.M) if os.path.isfile(bid) else None
    if m is None:
        raise SystemExit('cannot read the expected _native sha256 from ' + bid)
    if m.group(1) != native:
        raise SystemExit('_native sha256 {} is not the {} build of {} ({})'.format(native, build, bid, m.group(1)))
    loaded = OrderedDict(python=sys.version.split()[0], implementation=sys.implementation.name,
                         machine=platform.machine(), fastokens_dir=d, fastokens_version=version('fastokens'),
                         build=build, native_sha256=native)
    return fastokens, loaded


def thread_names():
    try:
        names = []
        for t in sorted(os.listdir('/proc/self/task')):
            with open('/proc/self/task/{}/comm'.format(t)) as f:
                names.append(f.read().strip())
        return names
    except OSError:
        return None


def cache_stats(tok):
    f = getattr(tok, 'segment_cache_stats', None)
    return f() if f else None


def cache_delta(a, b):
    if not a or not b:
        return None
    d = OrderedDict((k, b[k] - a[k]) for k in ('hits', 'misses', 'hit_bytes', 'miss_bytes'))
    n, nb = d['hits'] + d['misses'], d['hit_bytes'] + d['miss_bytes']
    d['hit_rate'] = d['hits'] / n if n else None
    d['byte_hit_rate'] = d['hit_bytes'] / nb if nb else None
    d.update(entries=b['entries'], bytes=b['bytes'], max_bytes=b['max_bytes'])
    return d


def rusage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(minflt=r.ru_minflt, majflt=r.ru_majflt, nvcsw=r.ru_nvcsw, nivcsw=r.ru_nivcsw)


def first_pass(tok, units, op):
    """Encode every unit once, reading the ids: the warm-up. Returns the ids digest
    (blake2b-128 over every result's length and ids, in order), the token count, the
    tokens per unit and, for op 'ids', every Encoding (kept for the window)."""
    h = hashlib.blake2b(digest_size=16)
    tokens = 0
    per_unit = []
    kept = [] if op == 'ids' else None
    for u in units:
        encs = tok.encode_batch(u) if op == 'encode_batch' else [tok.encode(u)]
        n = 0
        for e in encs:
            ids = e.ids             # with the pool on this hands out the prebuilt list; it is gone after
            h.update(len(ids).to_bytes(8, 'little'))
            h.update(array('I', ids).tobytes())
            n += len(ids)
        if kept is not None:
            kept.extend(encs)
        tokens += n
        per_unit.append(n)
    return h.hexdigest(), tokens, per_unit, kept


def first_pass_utf8(units):
    """A-utf8's warm-up: every unit's UTF-8 once; the digest is over the bytes (length, bytes)."""
    h = hashlib.blake2b(digest_size=16)
    for s in units:
        b = s.encode()
        h.update(len(b).to_bytes(8, 'little'))
        h.update(b)
    return h.hexdigest()


def make_loop(tok, units, op, kept=None):
    if op == 'ids':
        def loop(n):
            for _ in range(n):
                for e in kept:
                    e.ids
    elif op == 'utf8':
        def loop(n):
            for _ in range(n):
                for s in units:
                    s.encode()
    elif op == 'encode':
        enc = tok.encode

        def loop(n):
            for _ in range(n):
                for s in units:
                    enc(s)
    elif op == 'encode+ids':
        enc = tok.encode

        def loop(n):
            for _ in range(n):
                for s in units:
                    enc(s).ids
    elif op == 'encode_batch':
        encb = tok.encode_batch

        def loop(n):
            for _ in range(n):
                for b in units:
                    encb(b)
    else:
        raise SystemExit('unknown op ' + op)
    return loop


def run_cell(a, mode):
    d = os.path.abspath(a.dir)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, 'cell.pid')):
        raise SystemExit(d + ' was used before (cell.pid exists): every run needs a new directory')
    write_atomic(os.path.join(d, 'cell.pid'), '{}\n'.format(os.getpid()))
    if a.cell not in CELLS:
        raise SystemExit('unknown cell {} (see: cell_runner.py list)'.format(a.cell))
    if not CONFIG_RX.match(a.config):
        raise SystemExit('unknown config {} (base, seg-off, seg-on<MiB>, none)'.format(a.config))
    spec = CELLS[a.cell]
    if 'max_python' in spec and sys.version_info[:2] >= spec['max_python']:
        raise SystemExit('{} applies to Python < {}.{} only (this is {}): from 3.10 the binding reads the '
                         'UTF-8 in place, there is no conversion to measure'.format(
                             a.cell, spec['max_python'][0], spec['max_python'][1], sys.version.split()[0]))
    if (a.config == 'none') != (spec['op'] == 'utf8'):
        raise SystemExit('config none goes with the cells that load no wheel (A-utf8) and only with them')
    ident = '{}.{}'.format(a.cell, a.config)
    label = a.pass_label if mode == 'run' else 'calibrate'
    marks = Marks(d, ident, label)

    marks.mark('setup', 'START')
    build, mib = config_of(a.config)
    inherited = set_environment(spec, mib)
    kit_tok = os.path.abspath(a.kit_tok)
    tok_sha = sha256_file(a.tokenizer)
    if tok_sha != TOKENIZER_SHA256:
        raise SystemExit('{}: sha256 {} is not GLM-5.2 tokenizer.json ({})'.format(a.tokenizer, tok_sha, TOKENIZER_SHA256))
    if build is None:
        tok = None
        loaded = OrderedDict(python=sys.version.split()[0], implementation=sys.implementation.name,
                             machine=platform.machine(), build=None, native_sha256=None,
                             note='no wheel loaded')
    else:
        fastokens, loaded = load_fastokens(kit_tok, build)
        tok = fastokens.Tokenizer.from_file(a.tokenizer)
    with open(a.tokenizer, encoding='utf-8') as f:
        added = [t['content'] for t in sorted(json.load(f)['added_tokens'], key=lambda t: t['id'])]
    rng = random.Random(SEED)
    units, info = make_input(spec['input'], rng, added, kit_tok)
    info['sha256'] = input_sha256(units)
    info['bytes'] = input_bytes(units)
    info['units'] = len(units)
    marks.mark('setup', 'END')

    marks.mark('warmup', 'START')
    expected_all = json.load(open(a.expected)).get('inputs', {}) if a.expected and os.path.isfile(a.expected) else {}
    kept = None
    checks = OrderedDict()
    if spec['op'] == 'utf8':
        # no tokenizer runs: the token count is that of the same text encoded (expected.json)
        digest = first_pass_utf8(units)
        if not expected_all.get('prod', {}).get('tokens_per_iteration'):
            raise SystemExit('A-utf8 needs the prod entry of expected.json for its token count')
        tokens_per_iter = expected_all['prod']['tokens_per_iteration']
        if info['sha256'] != expected_all['prod']['input_sha256']:
            raise SystemExit('{}: input sha256 differs from the prod entry of {}'.format(ident, a.expected))
        expected = expected_all.get('prod-utf8')
        check_tokens = False
    else:
        digest, tokens_per_iter, per_unit, kept = first_pass(tok, units, spec['op'])
        if spec['input'] == 'dense':
            checks['ids_equal_added_tokens'] = per_unit == info['added_tokens_per_string']
        expected = expected_all.get(spec['input'])
        check_tokens = True
    if expected:
        bad = [k for k, v in (('input_sha256', info['sha256']), ('ids_digest', digest),
                              ('tokens_per_iteration', tokens_per_iter)) if check_tokens or k != 'tokens_per_iteration'
               if expected.get(k) != v]
        checks['matches_expected'] = not bad
        if bad:
            raise SystemExit('{}: {} differ from {} ({}): stopping before the measurement'.format(
                ident, ', '.join(bad), a.expected, ', '.join('{}={}'.format(k, expected.get(k)) for k in bad)))
    else:
        checks['matches_expected'] = None
    gc.collect()
    threads = thread_names()
    marks.mark('warmup', 'END')

    loop = make_loop(tok, units, spec['op'], kept)
    if mode == 'calibrate':
        t0 = time.perf_counter()
        n = 0
        while True:
            loop(1)
            n += 1
            if time.perf_counter() - t0 >= CALIBRATE_S:
                break
        per_iter = (time.perf_counter() - t0) / n
        res = OrderedDict(format='fastokens-cell-calibrate', version=FORMAT_VERSION, id=ident, cell=a.cell,
                          config=a.config, per_iteration_s=per_iter, iterations_timed=n,
                          setup_s=(marks.at['setup']['END'] - marks.at['setup']['START']) / 1e9,
                          warmup_s=(marks.at['warmup']['END'] - marks.at['warmup']['START']) / 1e9,
                          tokens_per_iteration=tokens_per_iter, input_sha256=info['sha256'], ids_digest=digest,
                          loaded=loaded)
        write_json(os.path.join(d, 'calibrate.json'), res)
        print('CALIBRATE {} per_iteration_s={:.6f} iterations_timed={}'.format(ident, per_iter, n), flush=True)
        return 0

    if a.iterations < 1:
        raise SystemExit('--iterations must be >= 1')
    write_atomic(os.path.join(d, 'ready'), '{} {}\n'.format(os.getpid(), now()[0]))
    print('READY pid={} cell={} pass={}'.format(os.getpid(), ident, label), flush=True)
    go = os.path.join(d, 'go')
    t_wait = now()[0]
    deadline = t_wait + int(GO_WAIT_S * 1e9)
    while not os.path.exists(go) and now()[0] < deadline:
        time.sleep(0.01)
    via = 'file' if os.path.exists(go) else 'timeout'
    waited_ms = (now()[0] - t_wait) / 1e6
    print('GO via={} waited_ms={:.0f} cell={} pass={}'.format(via, waited_ms, ident, label), flush=True)

    st0 = cache_stats(tok)
    ru0 = rusage()
    cpu0 = time.clock_gettime_ns(time.CLOCK_PROCESS_CPUTIME_ID)
    th0 = time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
    m0 = marks.mark('measure', 'START')
    loop(a.iterations)
    m1 = marks.mark('measure', 'END')
    th1 = time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
    cpu1 = time.clock_gettime_ns(time.CLOCK_PROCESS_CPUTIME_ID)
    ru1 = rusage()
    st1 = cache_stats(tok)

    wall = m1 - m0
    tokens = tokens_per_iter * a.iterations
    window = OrderedDict(start_mono_ns=m0, end_mono_ns=m1, wall_ns=wall, process_cpu_ns=cpu1 - cpu0,
                         main_thread_cpu_ns=th1 - th0, cpu_cores=(cpu1 - cpu0) / wall if wall else None)
    window.update((k, ru1[k] - ru0[k]) for k in ru0)
    calls = a.iterations * (len(kept) if kept is not None else len(units))
    res = OrderedDict(
        format='fastokens-cell-measure', version=FORMAT_VERSION, id=ident, cell=a.cell, config=a.config,
        **{'pass': label},
        spec=OrderedDict((k, spec[k]) for k in SPEC_KEYS),
        build=build, cache_mib=mib, iterations=a.iterations, units_per_iteration=len(units),
        calls=calls, items=(a.iterations * sum(len(u) for u in units) if spec['op'] == 'encode_batch' else calls),
        calls_per_iteration=len(kept) if kept is not None else len(units),
        tokens_per_iteration=tokens_per_iter, bytes_per_iteration=info['bytes'],
        tokens=tokens, bytes=info['bytes'] * a.iterations,
        window=window,
        per_token_ns=OrderedDict(wall=wall / tokens, process_cpu=(cpu1 - cpu0) / tokens,
                                 main_thread_cpu=(th1 - th0) / tokens) if tokens else None,
        per_call_ns=OrderedDict(wall=wall / calls, process_cpu=(cpu1 - cpu0) / calls,
                                main_thread_cpu=(th1 - th0) / calls),
        segcache=OrderedDict(before=st0, after=st1, delta=cache_delta(st0, st1)) if st0 else None,
        first_pass=OrderedDict(ids_digest=digest, tokens=tokens_per_iter, checks=checks),
        input=info, loaded=loaded,
        env=OrderedDict((k, os.environ.get(k)) for k in FASTOKENS_VARS + ('LD_PRELOAD', 'PYTHONPATH',
                                                                         'PYTHONPERFSUPPORT', 'PYTHONHASHSEED')),
        env_replaced=inherited,
        threads=OrderedDict(total=len(threads) if threads else None,
                            pool_workers=sum(1 for t in threads if t.startswith('fastokens-')) if threads else None,
                            names=threads),
        affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        hostname=socket.gethostname(), go=OrderedDict(via=via, waited_ms=waited_ms),
        phases=marks.at,
    )
    write_json(os.path.join(d, 'measure.json'), res)

    marks.mark('drain', 'START')
    end = now()[0] + int(DRAIN_S * 1e9)
    while now()[0] < end:
        pass
    m2 = marks.mark('drain', 'END')
    mono, epoch = now()
    write_json(os.path.join(d, 'exit.json'), OrderedDict(
        exit_code=0, id=ident, **{'pass': label}, pid=os.getpid(), drain_s=(m2 - marks.at['drain']['START']) / 1e9,
        drain_target_s=DRAIN_S, end_mono_ns=mono, end_epoch_ns=epoch))
    return 0


LIST_COLUMNS = ('id', 'type', 'args', 'cell', 'config', 'input', 'pool', 'spin_us', 'op', 'target', 'role')


def applies(s):
    return 'max_python' not in s or sys.version_info[:2] < s['max_python']


def cell_ids(everything=False):
    """[(cell, config)] of the default list (or of every cell and config), for this Python."""
    out = []
    for n, s in CELLS.items():
        if not applies(s) or not (everything or s.get('default', True)):
            continue
        for c in s['configs'] + (s.get('optional_configs', ()) if everything else ()):
            out.append((n, c))
    return out


def cmd_list(a):
    """The py cells, in the list format of CONTRACT.zh-CN.md section 6."""
    print('\t'.join(LIST_COLUMNS))
    for name, c in cell_ids(a.all):
        s = CELLS[name]
        print('\t'.join(str(x) for x in ('{}.{}'.format(name, c), 'py', '-', name, c, s['input'], s['pool'],
                                         '' if s['spin_us'] is None else s['spin_us'], s['op'],
                                         s['target'], s['role'])))
    return 0


def read_list(path):
    with open(path) as f:
        rows = [line.rstrip('\n').split('\t') for line in f if line.strip()]
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:]]


def cmd_plan(a):
    cal = {}
    for p in sorted(glob.glob(os.path.join(a.calibrations, '*', 'calibrate.json'))):
        c = json.load(open(p))
        cal[c['id']] = c
    if a.list:
        want = [r['id'] for r in read_list(a.list)]
    else:
        want = ['{}.{}'.format(n, c) for n, c in cell_ids()]
    missing = [i for i in want if i not in cal]
    if missing and not a.allow_missing:
        raise SystemExit('no calibration for: ' + ', '.join(missing))
    # One iteration count per cell (its configs run the same work), set so that the mean of
    # its configs' windows is the target.
    groups = OrderedDict()
    for i in want:
        if i in cal:
            groups.setdefault(i.split('.', 1)[0], []).append(i)
    plan = OrderedDict(format='fastokens-cell-plan', version=FORMAT_VERSION, target_s=a.target_s, cells=OrderedDict())
    for g, ids in groups.items():
        per = sum(cal[i]['per_iteration_s'] for i in ids) / len(ids)
        n = max(1, int(math.ceil(a.target_s / per)))
        for i in ids:
            plan['cells'][i] = OrderedDict(iterations=n, per_iteration_s=cal[i]['per_iteration_s'],
                                           predicted_window_s=n * cal[i]['per_iteration_s'])
    write_json(a.out, plan)
    for i, p in plan['cells'].items():
        print('{}\t{}\t{:.1f}'.format(i, p['iterations'], p['predicted_window_s']))
    return 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list')
    p.add_argument('--all', action='store_true', help='also the optional cells and configs')
    for name in ('run', 'calibrate'):
        p = sub.add_parser(name)
        p.add_argument('--cell', required=True)
        p.add_argument('--config', required=True, help='base, seg-off or seg-on<MiB>')
        p.add_argument('--dir', required=True, help='a new directory for this one run')
        p.add_argument('--kit-tok', required=True, help='dist-034-cpu-kit/kit-tok, after setup.sh and gen_workload.sh')
        p.add_argument('--tokenizer', required=True, help="GLM-5.2's tokenizer.json")
        p.add_argument('--expected', default=os.path.join(here, 'expected.json'),
                       help='input sha256 and ids digests to check (default: the one next to this script)')
        if name == 'run':
            p.add_argument('--iterations', type=int, required=True, help='passes over the input (from the plan)')
            p.add_argument('--pass-label', default='pass1')
    p = sub.add_parser('plan')
    p.add_argument('--calibrations', required=True, help='a directory of <id>/calibrate.json')
    p.add_argument('--target-s', type=float, default=float(os.environ.get('CELL_TARGET_S', '25')))
    p.add_argument('--out', required=True)
    p.add_argument('--list', help='the cell list (default: the py cells of this script)')
    p.add_argument('--allow-missing', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'list':
        return cmd_list(a)
    if a.cmd == 'plan':
        return cmd_plan(a)
    return run_cell(a, a.cmd)


if __name__ == '__main__':
    sys.exit(main())
