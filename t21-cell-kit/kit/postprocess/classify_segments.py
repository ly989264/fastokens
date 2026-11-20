#!/usr/bin/env python3
"""Classify the CPU samples of kit-tok single runs into the segments of one encode.

Input: one or two result directories, one per machine. A directory is either
  - a raw flame directory of kit-tok (results/flame-*): single-base.folded,
    single-base.bench.json, single-seg-on512.folded, single-seg-on512.bench.json,
    with the thread name as the first frame of every stack; or
  - the output of capture_split.sh (results/split-*): capture-split.json and the
    run sets pool-on/, pool-off/, events-<n>/.
The exported directory of capture_single_*.sh (svg/single-*) does not work: its
.folded files replace the thread name with "single-process".

Segments (README section 3): A entry and strings, B added-token split, C cache hit
path, D tokenization of misses, E cache insert, F result lists, G thread pool,
H outside encode (main thread only), unknown. A stack goes to the segment of the
matching frame nearest to the leaf. Main-thread cycle shares times wall ns per token
give main-thread ns per token; worker-thread cycles are reported as CPU ns per token.

Standard library only. Writes segments.md, segments.json, segments.csv to --out and,
with --subgraphs, one filtered .folded (and .svg with --flamegraph) per segment.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter, OrderedDict

SEGMENTS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'unknown']
ENCODE_SEGMENTS = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
LABELS = {
    'A': 'A 入口与字符串', 'B': 'B 附加 token 切分', 'C': 'C 命中路径',
    'D': 'D 未命中的分词', 'E': 'E 未命中的写入', 'F': 'F 结果列表',
    'G': 'G 线程池', 'H': 'H 编码外', 'unknown': '未知',
}
C_BLOCKS = ['self', 'memcmp', 'memcpy', 'lock', 'unresolved', 'other']
C_LABELS = {'self': '指纹、查找（SegmentCache 自身）', 'memcmp': '原文比对（memcmp/bcmp）',
            'memcpy': '拷出 id（memcpy/memmove）', 'lock': '加锁与原子操作',
            'unresolved': 'C 调用的未解析库函数（多半是 memcmp/memcpy）', 'other': '其他'}
STATES = ['base', 'seg-on512']
SET_LABELS = {'pool-on': '池开', 'pool-off': '池关'}
SET_LABELS.update({'events-{}'.format(i): '多事件 {}'.format(i) for i in range(1, 10)})
# Encode time difference ARM - x86 (ns/token) of the earlier single-round capture
# (kit-tok single, GLM-5.2, DWARF sampling), for comparison only.
REFERENCE_GAP_NS = {'base': 5.1, 'seg-on512': 2.9}
UNKNOWN_LIMIT = 0.10
WORKER_PREFIX = 'fastokens-'

# (segment, kind, regex on the frame's base path). kind "enc": the function runs only
# inside encode in this workload, so it decides the segment even when the stack lost
# its root. kind "ambig": it also runs outside encode (the ids getter), so on the
# main thread it counts only when the stack shows the encode entry.
RULES = [
    ('E', 'enc', r'segment_cache::SegmentCache>?::insert$'),
    ('E', 'enc', r'segment_cache::Shard>?::(insert_young|remove_old)$'),
    ('C', 'enc', r'segment_cache::SegmentCache>?::(encode|get|key)$'),
    ('C', 'enc', r'segment_cache::(Shard>?::get|hash_bytes|PassThrough)'),
    ('C', 'enc', r'Tokenizer>?::tokenize_splits_cached::\{closure#0\}$'),
    ('D', 'enc', r'Tokenizer>?::tokenize_splits_cached::\{closure#0\}::\{closure'),
    ('D', 'enc', r'Tokenizer>?::encode_pipeline::\{closure'),
    ('D', 'enc', r'Tokenizer>?::(scan_text_segment|encode_scanned|tokenize_split|tokenize_pre_tokenized)(::|$)'),
    ('D', 'enc', r'fastokens::(models|pre_tokenizers)::'),
    ('D', 'enc', r'pre_tokenized::(tokenize_scanned|tokenize_scanned_with_bounds|concat_parts|scans_whole)'),
    ('D', 'enc', r'PretokenCache|scan_simd|classify_block|merge_all_raw_into|process_long_span|tokenize_scanned_segment'),
    ('B', 'enc', r'fastokens::added_tokens::|NormSplit|fastokens::normalizers::'),
    ('B', 'enc', r'Tokenizer>?::(build_pre_tokenized_with|build_pre_tokenized_ordinary|identity_segments)$'),
    ('F', 'enc', r'_native::(prebuild_lists|fill_lists_parallel)(::|$)'),
    ('F', 'ambig', r'_native::(u32_list|u32_list_parallel|repeat_list|ensure_id_objects|list_items_offset|ID_COUNTS|ID_OBJECTS)'),
    ('F', 'ambig', r'PyTokenizer>?::ensure_id_objects$'),
    ('G', 'enc', r'fastokens::fanout::'),
    ('A', 'enc', r'Tokenizer>?::(encode_unpadded|encode_inner|encode_pipeline|truncate_and_post_process|post_process|tokenize_splits_cached)$'),
    ('A', 'enc', r'pre_tokenized::PreTokenizedString>?::tokenize$'),
    ('A', 'enc', r'fastokens::post_processors::|TruncationConfig'),
    ('A', 'ambig', r'PyTokenizer>?::(__pymethod_encode__|encode|single_encoding|read)$'),
    ('A', 'ambig', r'_native::(utf8|added_token_policy|EncodingData)'),
]
RULES = [(s, k, re.compile(p)) for s, k, p in RULES]
# perf names an inlined frame by its DWARF short name, without the module path
# (`get`, `run_tasks`, `encode<...>`). Such a frame decides the segment only when the
# name is unique to one segment; any other short name is transparent and the
# enclosing (physical) function decides.
SHORT_RULES = [
    ('E', 'enc', r'^(insert_young|remove_old)$'),
    ('C', 'enc', r'^hash_bytes$'),
    ('D', 'enc', r'^(scan_text_segment|encode_scanned|tokenize_split|tokenize_pre_tokenized|tokenize_scanned|'
                 r'tokenize_scanned_with_bounds|tokenize_scanned_segment|tokenize_scanned_segment_rec|'
                 r'merge_all_raw_into|process_long_span|scan_simd\w*|classify_block\w*)$'),
    ('B', 'enc', r'^(split_with_opt|split_full_scan|segments_from_hits|teddy_candidates|resolve_match|quad_ok|'
                 r'build_pre_tokenized_with|identity_segments|split_raw|split_norm)$'),
    ('F', 'enc', r'^(prebuild_lists|fill_lists_parallel)$'),
    ('F', 'ambig', r'^(u32_list|u32_list_parallel|repeat_list)$'),
    ('G', 'enc', r'^(run_tasks|has_open_work)$'),
    ('A', 'enc', r'^(encode_pipeline|encode_unpadded|truncate_and_post_process)$'),
    ('A', 'ambig', r'^(__pymethod_encode__|single_encoding)$'),
]
SHORT_RULES = [(s, k, re.compile(p)) for s, k, p in SHORT_RULES]
# A generic function instantiated with a fastokens closure does that closure's work:
# the pool's task wrapper fanout::map::{closure#1}, LocalKey::with::<closure>, the
# iterator adapters. Their segment is the closure's owner, named in the generic
# arguments. fanout::map / for_each / run_tasks themselves (publish, wake, wait, claim)
# stay G.
OWNERS = [
    ('F', 'enc', r'_native::(fill_lists_parallel|prebuild_lists|u32_list_parallel)\b'),
    ('B', 'enc', r'added_tokens::AddedTokens>?::split_with_opt|NormSplit'),
    ('D', 'enc', r'Tokenizer>?::(scan_text_segment|encode_scanned|tokenize_split|tokenize_pre_tokenized)\b|'
                 r'pre_tokenized::(tokenize_scanned|PreTokenizedString>?::tokenize)|fastokens::models::'),
    ('A', 'enc', r'Tokenizer>?::encode_(batch|unpadded)'),
]
OWNERS = [(s, k, re.compile(p)) for s, k, p in OWNERS]
TASK_WRAPPER = re.compile(r'fanout::map::\{closure')
MANGLED = re.compile(r'(^|[^A-Za-z0-9])_R[A-Za-z0-9_]{8,}')
# Generic containers whose type parameters name the segment cache: dropping or
# growing its maps belongs to the insert path (E), anything else to the hit path (C).
CACHE_TYPED_E = re.compile(r'drop_glue|drop_in_place|::drop$|reserve_rehash|>::insert$|>::remove')
ENTRY = re.compile(r'PyTokenizer>?::(__pymethod_encode__|encode)$|^__pymethod_encode__$')
# Calls the replay makes on the result after encode returned (the ids getter).
OUTSIDE = re.compile(r'PyEncoding>?::__pymethod_get_|^__pymethod_get_py_ids__$')
ROOT = re.compile(r'_PyEval_EvalFrame|PyEval_EvalCode|Py_BytesMain|Py_RunMain|pymain_run|'
                  r'__libc_start_main|__libc_start_call_main|^_start$|^py::')
C_SUB = [('memcmp', re.compile(r'(^|_)(mem|b)cmp')),
         ('memcpy', re.compile(r'(^|_)mem(cpy|move)')),
         ('lock', re.compile(r'__aarch64_(cas|ldadd|swp|ldclr|ldeor|ldset)|lock_contended|futex|'
                             r'poison::mutex|sys::sync::mutex'))]
KEY_FUNCS = OrderedDict([
    ('SegmentCache::encode', re.compile(r'SegmentCache>?::encode$')),
    ('memcmp/bcmp', re.compile(r'(^|_)(mem|b)cmp')),
    ('memcpy/memmove', re.compile(r'(^|_)mem(cpy|move)')),
    ('prebuild_lists', re.compile(r'_native::prebuild_lists$')),
    ('fanout', re.compile(r'fastokens::fanout::')),
])
UNRESOLVED = re.compile(r'^\[[^\]]*\]$')

HASH16 = re.compile(r'\[[0-9a-f]{5,16}\]')
LEGACY = re.compile(r'::h[0-9a-f]{16}\b')
LLVM = re.compile(r'\s*\(?\.llvm\.\d+\)?')
ANNOT = re.compile(r'_\[[ikj]\]$')


def normalize(frame):
    frame = HASH16.sub('', frame)
    frame = LEGACY.sub('', frame)
    frame = LLVM.sub('', frame)
    return ANNOT.sub('', frame).strip()


def base_path(name):
    """The function's path without generic arguments: drop every <...> that follows
    an identifier or '::' (unbalanced, as stackcollapse cuts names at the first '('),
    keep the qualified-self <Type> and <Type as Trait> brackets."""
    out = []
    i, n = 0, len(name)
    while i < n:
        ch = name[i]
        if ch == '<' and i > 0 and (name[i - 1].isalnum() or name[i - 1] == '_' or name[i - 2:i] == '::'):
            depth, j = 0, i
            while j < n:
                if name[j] == '<':
                    depth += 1
                elif name[j] == '>' and name[j - 1] != '-':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            i = j + 1
            if out[-2:] == [':', ':']:
                del out[-2:]
            continue
        out.append(ch)
        i += 1
    return ''.join(out)


class Frame:
    __slots__ = ('base', 'seg', 'kind', 'entry', 'root', 'outside', 'csub', 'keys', 'mangled')

    def __init__(self, raw):
        full = normalize(raw)
        b = self.base = base_path(full)
        self.seg = self.kind = None
        qualified = '::' in b
        if qualified and TASK_WRAPPER.search(b):
            self.seg, self.kind = owner_of(full) or ('G', 'enc')
        else:
            for seg, kind, rx in (RULES if qualified else SHORT_RULES):
                if rx.search(b):
                    self.seg, self.kind = seg, kind
                    break
        if self.seg is None and qualified and 'fastokens::segment_cache::' in full:
            self.seg, self.kind = ('E' if CACHE_TYPED_E.search(b) else 'C'), 'enc'
        if self.seg is None and qualified and full != b:
            self.seg, self.kind = owner_of(full) or (None, None)
        self.mangled = bool(MANGLED.search(raw))
        self.entry = bool(ENTRY.search(b))
        self.root = bool(ROOT.search(b))
        self.outside = bool(OUTSIDE.search(b))
        self.csub = next((name for name, rx in C_SUB if rx.search(b)), None)
        self.keys = tuple(k for k, rx in KEY_FUNCS.items() if rx.search(b))


def owner_of(full):
    for seg, kind, rx in OWNERS:
        if rx.search(full):
            return seg, kind
    return None


_FRAMES = {}


def frame(raw):
    f = _FRAMES.get(raw)
    if f is None:
        f = _FRAMES[raw] = Frame(raw)
    return f


def parse_folded(path):
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            stack, _, n = line.rpartition(' ')
            try:
                w = int(n)
            except ValueError:
                raise SystemExit('{}: not a folded stack line: {!r}'.format(path, line[:120]))
            frames = stack.split(';')
            yield frames, w


def thread_class(comm, main_comm):
    if comm.startswith(WORKER_PREFIX):
        return 'worker'
    return 'main' if comm == main_comm else 'other'


def assign(frames, cls):
    """(segment, flag) of one stack; flag is 'trunc' when an encode-only frame decided
    a main-thread stack that shows neither the encode entry nor the interpreter."""
    fs = [frame(x) for x in frames[1:]]
    seg = kind = None
    for f in reversed(fs):
        if f.seg:
            seg, kind = f.seg, f.kind
            break
    if cls != 'main':
        return (seg or 'unknown'), None
    if any(f.entry for f in fs):
        return (seg or 'A'), None
    if any(f.outside for f in fs):
        return 'H', None
    if seg and kind == 'enc':
        return seg, (None if any(f.root for f in fs) else 'trunc')
    if any(f.root for f in fs):
        return 'H', None
    return 'unknown', None


def c_block(frames):
    for x in reversed(frames[1:]):
        f = frame(x)
        if f.csub:
            return f.csub
        # A library function perf could not name ([libc.so.6], [unknown]): with a
        # stripped glibc the IFUNC memcmp/memcpy look like this. Kept apart, not self.
        if UNRESOLVED.match(normalize(x)):
            return 'unresolved'
        if f.seg == 'C':
            return 'self'
        if 'hashbrown' in f.base or 'core::hash::sip' in f.base:
            return 'self'
    return 'other'


def main_comm_of(path):
    comms = Counter()
    for frames, w in parse_folded(path):
        if not frames[0].startswith(WORKER_PREFIX):
            comms[frames[0]] += w
    if not comms:
        raise SystemExit(path + ': no main-thread samples')
    if 'single-process' in comms and len(comms) == 1:
        raise SystemExit(path + ': the thread names were replaced by "single-process" (an exported '
                         'directory); use the raw results/flame-* directory')
    return comms.most_common(1)[0][0]


def classify(path):
    main_comm = main_comm_of(path)
    seg_w = {c: Counter() for c in ('main', 'worker', 'other')}
    tot = Counter()
    trunc = Counter()
    cblk = Counter()
    keys = Counter()
    unresolved_leaf = mangled = 0
    for frames, w in parse_folded(path):
        cls = thread_class(frames[0], main_comm)
        seg, flag = assign(frames, cls)
        seg_w[cls][seg] += w
        tot[cls] += w
        if flag:
            trunc[cls] += w
        if seg == 'C' and cls == 'main':
            cblk[c_block(frames)] += w
        seen = set()
        for x in frames[1:]:
            seen.update(frame(x).keys)
        for k in seen:
            keys[k] += w
        if UNRESOLVED.match(normalize(frames[-1])):
            unresolved_leaf += w
        if any(frame(x).mangled for x in frames[1:]):
            mangled += w
    return dict(main_comm=main_comm, seg=seg_w, total=tot, trunc=trunc, cblock=cblk, keys=keys,
                unresolved_leaf=unresolved_leaf, mangled=mangled)


def write_subgraphs(path, segs, stem, outdir, flamegraph, title):
    main_comm = main_comm_of(path)
    files = {s: open(os.path.join(outdir, '{}-{}.folded'.format(stem, s)), 'w', encoding='utf-8') for s in segs}
    try:
        for frames, w in parse_folded(path):
            seg, _ = assign(frames, thread_class(frames[0], main_comm))
            if seg in files:
                files[seg].write('{} {}\n'.format(';'.join(normalize(x) for x in frames), w))
    finally:
        for f in files.values():
            f.close()
    made = []
    for s in segs:
        fp = os.path.join(outdir, '{}-{}.folded'.format(stem, s))
        if os.path.getsize(fp) == 0:
            made.append((s, fp, None))
            continue
        svg = None
        if flamegraph:
            svg = fp[:-len('.folded')] + '.svg'
            with open(svg, 'w') as dest:
                subprocess.run(['perl', flamegraph, '--title', '{} / {}'.format(title, LABELS[s]),
                                '--width', '1600', fp], check=True, stdout=dest)
        made.append((s, fp, svg))
    return made


def load_bench(path):
    with open(path) as f:
        b = json.load(f)
    return dict(tokens=b['tokens'], requests=b['requests'], wall_s=b['wall_s'], encode_s=b['encode_s'],
                cpu_cores=b['cpu_cores'], machine=b['loaded']['machine'], python=b['loaded']['python'],
                W=b['wall_s'] / b['tokens'] * 1e9, E=b['encode_s'] / b['tokens'] * 1e9)


def discover(d):
    """[(set name, directory, kind, events-or-None)] of one machine's directory."""
    man = os.path.join(d, 'capture-split.json')
    if os.path.isfile(man):
        with open(man) as f:
            m = json.load(f)
        return [(s['name'], os.path.join(d, s['dir']), s['kind'], s.get('events')) for s in m['sets']], m
    if all(os.path.isfile(os.path.join(d, 'single-{}.{}'.format(c, x))) for c in STATES for x in ('folded', 'bench.json')):
        return [('pool-on', d, 'cycles', None)], None
    raise SystemExit(d + ': neither capture-split.json nor single-base/seg-on512 .folded + .bench.json')


def record_samples(path):
    """Sample count perf record reported in its log, or None."""
    try:
        with open(path, errors='replace') as f:
            m = re.findall(r'\((\d+) samples\)', f.read())
        return int(m[-1]) if m else None
    except OSError:
        return None


def analyse_cycles(setdir, name):
    res = OrderedDict()
    for c in STATES:
        b = load_bench(os.path.join(setdir, 'single-{}.bench.json'.format(c)))
        nrec = record_samples(os.path.join(setdir, 'single-{}.record.log'.format(c)))
        k = classify(os.path.join(setdir, 'single-{}.folded'.format(c)))
        all_w = sum(k['total'].values())
        mt = k['total']['main']
        r = dict(bench=b, samples_weight=all_w, main_comm=k['main_comm'])
        r['main_ns'] = {s: k['seg']['main'][s] / mt * b['W'] if mt else 0.0 for s in SEGMENTS}
        r['main_share'] = {s: k['seg']['main'][s] / mt if mt else 0.0 for s in SEGMENTS}
        # Samples per segment, from perf record's count and the weight share (equal
        # periods across threads at a constant frequency): the statistical error of a
        # segment is about 1/sqrt(samples).
        r['record_samples'] = nrec
        r['main_samples'] = {s: (round(nrec * k['seg']['main'][s] / all_w) if nrec else None) for s in SEGMENTS}
        cpu_ns = b['cpu_cores'] * b['W']
        r['worker_cpu_ns'] = {s: k['seg']['worker'][s] / all_w * cpu_ns for s in SEGMENTS}
        r['worker_share_of_all'] = k['total']['worker'] / all_w
        r['other_share_of_all'] = k['total']['other'] / all_w
        r['unknown_main'] = k['seg']['main']['unknown'] / mt if mt else 0.0
        wt = k['total']['worker']
        r['unknown_worker'] = k['seg']['worker']['unknown'] / wt if wt else 0.0
        r['trunc_main'] = k['trunc']['main'] / mt if mt else 0.0
        r['main_busy'] = mt / all_w * b['cpu_cores']
        r['events_per_cpu_s'] = all_w / (b['cpu_cores'] * b['wall_s'])
        ct = sum(k['cblock'].values())
        r['c_blocks_ns'] = {x: k['cblock'][x] / mt * b['W'] if mt else 0.0 for x in C_BLOCKS}
        r['c_blocks_share'] = {x: k['cblock'][x] / ct if ct else 0.0 for x in C_BLOCKS}
        r['key_share'] = {x: k['keys'][x] / all_w for x in KEY_FUNCS}
        r['leaf_unresolved'] = k['unresolved_leaf'] / all_w
        r['mangled'] = k['mangled'] / all_w
        r['sum_AG'] = sum(r['main_ns'][s] for s in ENCODE_SEGMENTS)
        # bench.json splits the wall time exactly: E inside encode, W - E outside. What
        # A-G leave of E is encode time the stacks did not attribute (the reliability
        # criterion); the rest of "unknown" lies outside encode.
        r['enc_unattributed'] = max(0.0, b['E'] - r['sum_AG'])
        r['enc_unattributed_share'] = r['enc_unattributed'] / b['E'] if b['E'] else 0.0
        r['ag_excess'] = max(0.0, r['sum_AG'] - b['E'])
        r['outside_encode'] = b['W'] - b['E']
        res[c] = r
    return res


STALL_EVENTS = re.compile(r'(^|/)(r23|r24|r0?23|r0?24|stall_frontend|stall_backend|stalled-cycles-(frontend|backend)|'
                          r'cycle_activity\.[a-z_]+|topdown-[a-z-]+)(/|:|$)', re.I)


def ev_is(e, name):
    return re.search(r'(^|/)' + name + r'(/|:|$)', e) is not None


def analyse_events(setdir, events):
    with open(os.path.join(setdir, 'events.json')) as f:
        evj = json.load(f)
    res = OrderedDict()
    for c in STATES:
        files = evj['files'][c]
        per = OrderedDict()
        for e in evj['events']:
            k = classify(os.path.join(setdir, files[e]))
            per[e] = k
        cyc = next((e for e in evj['events'] if ev_is(e, 'cycles') or ev_is(e, 'cpu-clock')), evj['events'][0])
        ins = next((e for e in evj['events'] if ev_is(e, 'instructions')), None)
        rows = OrderedDict()
        for cls in ('main', 'worker'):
            rows[cls] = OrderedDict()
            for s in SEGMENTS:
                cw = per[cyc]['seg'][cls][s]
                iw = per[ins]['seg'][cls][s] if ins else 0
                row = OrderedDict(cycles_share=cw / per[cyc]['total'][cls] if per[cyc]['total'][cls] else 0.0)
                row['ipc'] = iw / cw if ins and cw else None
                for e in evj['events']:
                    if e in (cyc, ins):
                        continue
                    ew = per[e]['seg'][cls][s]
                    if STALL_EVENTS.search(e):
                        row[e] = ('pct_cycles', ew / cw * 100 if cw else None)
                    else:
                        row[e] = ('per_kinst', ew / iw * 1000 if iw else None)
                rows[cls][s] = row
        unk = {e: (per[e]['seg']['main']['unknown'] / per[e]['total']['main'] if per[e]['total']['main'] else 0.0)
               for e in evj['events']}
        b = load_bench(os.path.join(setdir, 'single-{}.bench.json'.format(c)))
        share_ag = sum(rows['main'][s]['cycles_share'] for s in ENCODE_SEGMENTS)
        enc_un = max(0.0, 1 - share_ag * b['W'] / b['E']) if b['E'] else 0.0
        res[c] = dict(cycles_event=cyc, instructions_event=ins, rows=rows, unknown_main=unk,
                      enc_unattributed_share=enc_un,
                      samples={e: sum(per[e]['total'].values()) for e in evj['events']})
    return dict(events=evj['events'], requested=evj.get('requested'), states=res)


def f2(x, nd=2):
    return '—' if x is None else '{:.{}f}'.format(x, nd)


def pct(x, nd=1):
    return '—' if x is None else '{:.{}f}%'.format(x * 100, nd)


def ratio(a, b):
    return a / b if b else None


def md_cycles(lines, mach, setname, r, warnings):
    lab = SET_LABELS.get(setname, setname)
    lines.append('### {}，{}：主线程各段（ns/token）'.format(mach, lab))
    lines.append('')
    lines.append('| 段 | base | seg-on512 | seg − base | base 样本数（约） | seg 样本数（约） |')
    lines.append('|---|---:|---:|---:|---:|---:|')

    def nsamp(x, s):
        n = x['main_samples'].get(s) if s else None
        return '—' if n is None else str(n)

    def row(label, get, s=None):
        a, b = get(r['base']), get(r['seg-on512'])
        lines.append('| {} | {} | {} | {} | {} | {} |'.format(label, f2(a), f2(b), f2(b - a),
                                                          nsamp(r['base'], s), nsamp(r['seg-on512'], s)))
    for s in ENCODE_SEGMENTS:
        row(LABELS[s], lambda x, s=s: x['main_ns'][s], s)
    row('A–G 之和', lambda x: x['sum_AG'])
    row('编码时间（bench.json 的 encode_s）', lambda x: x['bench']['E'])
    row('编码内未归段（编码时间 − A–G 之和）', lambda x: x['enc_unattributed'])
    row('编码外（bench.json：W − 编码时间）', lambda x: x['outside_encode'])
    row('　其中采样认出的 H', lambda x: x['main_ns']['H'], 'H')
    row('采样未知（编码内外都有）', lambda x: x['main_ns']['unknown'], 'unknown')
    row('墙钟时间 W（bench.json 的 wall_s）', lambda x: x['bench']['W'])
    lines.append('')
    lines.append('样本数按 perf record 报告的样本总数和权重份额估算；一段的统计误差约为 1/√样本数，'
                 '100 个样本约 10%，1,000 个约 3%。')
    lines.append('')
    lines.append('| 核对项 | base | seg-on512 |')
    lines.append('|---|---:|---:|')
    for key, label, fmt in (('enc_unattributed_share', '编码内未归段占编码时间（超过一成即不可靠）', pct),
                            ('ag_excess', 'A–G 之和超出编码时间的部分（ns/token，应接近 0）', f2),
                            ('unknown_main', '主线程采样未知占比', pct), ('trunc_main', '主线程截断栈（按叶侧函数归段）占比', pct),
                            ('main_busy', '主线程忙碌比例（应接近 1）', f2), ('worker_share_of_all', '工作线程占全部样本', pct),
                            ('leaf_unresolved', '叶帧未解析（[unknown] 或 [模块名]）占全部样本', pct),
                            ('events_per_cpu_s', '每 CPU 秒的事件数，×10⁹（事件是 cycles 时即有效频率 GHz）', lambda v: '{:.3f}'.format(v / 1e9))):
        lines.append('| {} | {} | {} |'.format(label, fmt(r['base'][key]), fmt(r['seg-on512'][key])))
    lines.append('| 采样权重合计 | {} | {} |'.format(r['base']['samples_weight'], r['seg-on512']['samples_weight']))
    lines.append('')
    bad = ['{} {}'.format(c, pct(r[c]['mangled'])) for c in STATES if r[c]['mangled'] > 0.05]
    if bad:
        w = ('**警告：{}，{}，含未解码 Rust 名字（_R 开头）的样本占比 {}：采集时的 c++filt 不能解码 Rust v0 名字'
             '（需要 binutils 2.36 以上），这些帧归不了段。**').format(mach, lab, '、'.join(bad))
        warnings.append(w)
        lines.append(w)
        lines.append('')
    for key, who, tail in (('enc_unattributed_share', '编码内未归段占编码时间', '，这一组的按段结论不可靠'),
                           ('unknown_worker', '工作线程「未知」占工作线程样本', '')):
        bad = ['{} {}'.format(c, pct(r[c][key])) for c in STATES if r[c][key] > UNKNOWN_LIMIT]
        if bad:
            w = '**警告：{}，{}，{}超过一成（{}）{}。**'.format(mach, lab, who, '、'.join(bad), tail)
            warnings.append(w)
            lines.append(w)
            lines.append('')
    lines.append('C 段内部（主线程，ns/token）')
    lines.append('')
    lines.append('| 块 | base | seg-on512 | base 占 C 段 | seg 占 C 段 |')
    lines.append('|---|---:|---:|---:|---:|')
    for x in C_BLOCKS:
        lines.append('| {} | {} | {} | {} | {} |'.format(
            C_LABELS[x], f2(r['base']['c_blocks_ns'][x]), f2(r['seg-on512']['c_blocks_ns'][x]),
            pct(r['base']['c_blocks_share'][x]), pct(r['seg-on512']['c_blocks_share'][x])))
    lines.append('')
    lines.append('「未解析库函数」一块占比高时，C 段内部的比对和拷贝分不开，只能看 C 段整体（README 3.3）。')
    lines.append('')
    lines.append('工作线程（所有工作线程相加的 CPU 时间，ns/token；不在主线程的关键路径上）')
    lines.append('')
    lines.append('| 段 | base | seg-on512 |')
    lines.append('|---|---:|---:|')
    for s in SEGMENTS:
        a, b = r['base']['worker_cpu_ns'][s], r['seg-on512']['worker_cpu_ns'][s]
        if a or b:
            lines.append('| {} | {} | {} |'.format(LABELS[s], f2(a), f2(b)))
    lines.append('')
    lines.append('关键符号：调用栈里含该函数的样本占全部样本的比例')
    lines.append('')
    lines.append('| 函数 | base | seg-on512 |')
    lines.append('|---|---:|---:|')
    for x in KEY_FUNCS:
        lines.append('| `{}` | {} | {} |'.format(x, pct(r['base']['key_share'][x], 2), pct(r['seg-on512']['key_share'][x], 2)))
    lines.append('')


def md_pool(lines, mach, on, off):
    lines.append('### {}，线程池净效应：池开 − 池关（ns/token，负值表示池开更快）'.format(mach))
    lines.append('')
    lines.append('| 项 | base 池开 | base 池关 | 差 | seg 池开 | seg 池关 | 差 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    rows = [('墙钟时间 W', lambda r: r['bench']['W']), ('编码时间', lambda r: r['bench']['E'])]
    rows += [(LABELS[s], (lambda s: lambda r: r['main_ns'][s])(s)) for s in SEGMENTS]
    for label, get in rows:
        cells = []
        for c in STATES:
            a, b = get(on[c]), get(off[c])
            cells += [f2(a), f2(b), f2(a - b)]
        lines.append('| {} | {} |'.format(label, ' | '.join(cells)))
    cells = []
    for c in STATES:
        a, b = on[c]['events_per_cpu_s'], off[c]['events_per_cpu_s']
        cells += ['{:.3f}'.format(a / 1e9), '{:.3f}'.format(b / 1e9), pct(a / b - 1 if b else None)]
    lines.append('| 每 CPU 秒的事件数，×10⁹（cycles 时即有效频率 GHz；差一列为相对变化） | {} |'.format(' | '.join(cells)))
    lines.append('')
    lines.append('池关时结果列表不在编码内预建（`prebuild_lists` 要求线程数大于 1），改在编码外取 `ids` 时逐个建，'
                 '所以 F 从编码内移到 H；比较线程池的净效应要看墙钟时间 W，编码时间的差里含这部分转移。')
    lines.append('')


def md_events(lines, mach, name, ev, warnings):
    lines.append('### {}，{}：事件 {}'.format(mach, SET_LABELS.get(name, name), ', '.join('`{}`'.format(e) for e in ev['events'])))
    lines.append('')
    for c in STATES:
        st = ev['states'][c]
        others = [e for e in ev['events'] if e not in (st['cycles_event'], st['instructions_event'])]
        head = ['段', '{} 份额'.format(st['cycles_event']), 'IPC']
        for e in others:
            head.append('`{}` {}'.format(e, '占周期 %' if STALL_EVENTS.search(e) else '每千条指令'))
        lines.append('{}，主线程'.format(c))
        lines.append('')
        lines.append('| ' + ' | '.join(head) + ' |')
        lines.append('|' + '---|' + '---:|' * (len(head) - 1))
        for s in SEGMENTS:
            row = st['rows']['main'][s]
            cells = [LABELS[s], pct(row['cycles_share']), f2(row['ipc'])]
            for e in others:
                cells.append(f2(row[e][1]))
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
        lines.append('编码内未归段占编码时间（按 `{}` 样本）：{}'.format(st['cycles_event'], pct(st['enc_unattributed_share'])))
        lines.append('')
        if st['enc_unattributed_share'] > UNKNOWN_LIMIT:
            w = '**警告：{}，{}，{}，编码内未归段占编码时间超过一成（{}），这一组的按段计数不可靠。**'.format(
                mach, SET_LABELS.get(name, name), c, pct(st['enc_unattributed_share']))
            warnings.append(w)
            lines.append(w)
            lines.append('')
    lines.append('这些数是各事件样本按段的分布（采样近似），不是 top-down 四类；两台机器的事件不同，只在同一台机器上比段与段、base 与 seg。')
    lines.append('')


def md_compare(lines, a_name, a, b_name, b, setname):
    lab = SET_LABELS.get(setname, setname)
    lines.append('### {}：{} 与 {} 各段之比较（主线程，ns/token）'.format(lab, a_name, b_name))
    lines.append('')
    lines.append('| 段 | {a} base | {b} base | 差 | 比 | {a} seg | {b} seg | 差 | 比 |'.format(a=a_name, b=b_name))
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    out = OrderedDict()
    for s in SEGMENTS + ['sum_AG', 'encode_E', 'wall_W']:
        cells = []
        for c in STATES:
            if s in ('encode_E', 'wall_W'):
                x, y = a[c]['bench'][s[-1]], b[c]['bench'][s[-1]]
            elif s == 'sum_AG':
                x, y = a[c]['sum_AG'], b[c]['sum_AG']
            else:
                x, y = a[c]['main_ns'][s], b[c]['main_ns'][s]
            cells += [f2(x), f2(y), f2(x - y), f2(ratio(x, y))]
            out.setdefault(s, {})[c] = dict(a=x, b=y, diff=x - y, ratio=ratio(x, y))
        label = {'sum_AG': 'A–G 之和（各段之差的和）', 'encode_E': '编码时间（bench.json 的 encode_s）',
                 'wall_W': '墙钟时间 W（bench.json 的 wall_s）'}.get(s, LABELS.get(s))
        lines.append('| {} | {} |'.format(label, ' | '.join(cells)))
    lines.append('')
    lines.append('对照：此前单轮采集的编码时间之差（ARM − x86）base 为 {} ns/token，seg-on512 为 {} ns/token。'.format(
        REFERENCE_GAP_NS['base'], REFERENCE_GAP_NS['seg-on512']))
    lines.append('A–G 之差的和：base {}，seg-on512 {}；同一输入 bench.json 的编码时间之差：base {}，seg-on512 {}。'.format(
        f2(out['sum_AG']['base']['diff']), f2(out['sum_AG']['seg-on512']['diff']),
        f2(out['encode_E']['base']['diff']), f2(out['encode_E']['seg-on512']['diff'])))
    lines.append('')
    lines.append('能下结论的范围：某段的差别在 10% 以上、绝对差在 1 ns/token 以上，并且这一段在两边各有约 1,000 个以上样本'
                 '（见各机器主线程表的样本数列）；更小的差别在单轮采样的噪声以内。')
    lines.append('')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+', help='one or two machine directories')
    ap.add_argument('--out', required=True, help='output directory (created)')
    ap.add_argument('--subgraphs', default='', help='segments to write filtered flame graphs for, e.g. C,F,G')
    ap.add_argument('--flamegraph', help='path to FlameGraph flamegraph.pl (for .svg; without it only .folded)')
    a = ap.parse_args()
    if len(a.dirs) > 2:
        ap.error('at most two directories')
    subs = [s.strip() for s in a.subgraphs.split(',') if s.strip()]
    bad = [s for s in subs if s not in SEGMENTS]
    if bad:
        ap.error('unknown segment(s) for --subgraphs: ' + ','.join(bad))
    if a.flamegraph and not os.path.isfile(a.flamegraph):
        ap.error('flamegraph.pl not found: ' + a.flamegraph)
    os.makedirs(a.out, exist_ok=True)
    machines = OrderedDict()
    for d in a.dirs:
        sets, man = discover(d)
        b0 = load_bench(os.path.join(sets[0][1], 'single-base.bench.json'))
        name = b0['machine']
        if name in machines:
            name = '{}#{}'.format(name, len(machines) + 1)
        machines[name] = dict(dir=os.path.abspath(d), manifest=man, sets=OrderedDict(), python=b0['python'])
        for sname, sdir, kind, events in sets:
            if kind == 'cycles':
                machines[name]['sets'][sname] = dict(kind=kind, res=analyse_cycles(sdir, sname), dir=sdir)
            else:
                machines[name]['sets'][sname] = dict(kind=kind, res=analyse_events(sdir, events), dir=sdir)
    if len(machines) == 2 and set(n.split('#')[0] for n in machines) == {'aarch64', 'x86_64'}:
        machines = OrderedDict(sorted(machines.items(), key=lambda kv: 0 if kv[0].startswith('aarch64') else 1))
    lines, warnings = ['# 按段归类结果', ''], []
    lines.append('输入：')
    lines.append('')
    for m, v in machines.items():
        test = ' 测试事件（无硬件计数器，数值不用于分析）' if v['manifest'] and v['manifest'].get('test_events') else ''
        lines.append('- {}：`{}`，Python {}，采集组：{}{}'.format(m, v['dir'], v['python'],
                     '、'.join(SET_LABELS.get(s, s) for s in v['sets']), test))
    lines.append('')
    lines.append('口径：主线程上的段按周期份额乘以每 token 墙钟时间 W 换算，各段合计等于 W；工作线程按全部样本中的份额乘以'
                 '每 token 的 CPU 时间（bench.json 的 cpu_cores × W）换算，是 CPU 时间而不是墙钟时间。段的定义见 README 第 3 节。')
    lines.append('')
    sub_made = []
    for m, v in machines.items():
        lines.append('## {}'.format(m))
        lines.append('')
        for sname, sv in v['sets'].items():
            if sv['kind'] == 'cycles':
                md_cycles(lines, m, sname, sv['res'], warnings)
                if subs:
                    for c in STATES:
                        stem = '{}-{}-{}'.format(m, sname, c)
                        sub_made += write_subgraphs(os.path.join(sv['dir'], 'single-{}.folded'.format(c)), subs, stem,
                                                    a.out, a.flamegraph, '{} {} {}'.format(m, SET_LABELS.get(sname, sname), c))
            else:
                md_events(lines, m, sname, sv['res'], warnings)
        if 'pool-on' in v['sets'] and 'pool-off' in v['sets']:
            md_pool(lines, m, v['sets']['pool-on']['res'], v['sets']['pool-off']['res'])
    comparisons = OrderedDict()
    if len(machines) == 2:
        names = list(machines)
        if set(n.split('#')[0] for n in names) == {'aarch64', 'x86_64'}:
            names.sort(key=lambda n: 0 if n.startswith('aarch64') else 1)
        an, bn = names
        lines.append('## 两台机器的比较（{} − {}，{} ÷ {}）'.format(an, bn, an, bn))
        lines.append('')
        for sname in ('pool-on', 'pool-off'):
            if sname in machines[an]['sets'] and sname in machines[bn]['sets']:
                comparisons[sname] = md_compare(lines, an, machines[an]['sets'][sname]['res'],
                                                bn, machines[bn]['sets'][sname]['res'], sname)
    if subs:
        lines.append('## 子火焰图')
        lines.append('')
        for s, fp, svg in sub_made:
            if svg:
                tail = '，`{}`'.format(os.path.basename(svg))
            elif os.path.getsize(fp) == 0:
                tail = '（没有样本）'
            else:
                tail = ''
            lines.append('- {}：`{}`{}'.format(LABELS[s], os.path.basename(fp), tail))
        lines.append('')
    if warnings:
        lines[2:2] = ['## 警告', ''] + ['- ' + w.strip('*') for w in warnings] + ['']
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(a.out, 'segments.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    dump = OrderedDict(machines=OrderedDict((m, dict(dir=v['dir'], python=v['python'],
                                                     sets=OrderedDict((s, dict(kind=sv['kind'], result=sv['res']))
                                                                      for s, sv in v['sets'].items())))
                                            for m, v in machines.items()),
                       comparisons=comparisons, warnings=warnings, reference_gap_ns=REFERENCE_GAP_NS)
    with open(os.path.join(a.out, 'segments.json'), 'w', encoding='utf-8') as f:
        json.dump(dump, f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, 'segments.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['machine', 'set', 'state', 'thread', 'segment', 'share', 'ns_per_token'])
        for m, v in machines.items():
            for sname, sv in v['sets'].items():
                if sv['kind'] != 'cycles':
                    continue
                for c in STATES:
                    r = sv['res'][c]
                    for s in SEGMENTS:
                        w.writerow([m, sname, c, 'main', s, round(r['main_share'][s], 6), round(r['main_ns'][s], 4)])
                        w.writerow([m, sname, c, 'workers_cpu', s, '', round(r['worker_cpu_ns'][s], 4)])
    sys.stdout.write(text)
    if warnings:
        sys.stderr.write('\n'.join(w.strip('*') for w in warnings) + '\n')


if __name__ == '__main__':
    main()
