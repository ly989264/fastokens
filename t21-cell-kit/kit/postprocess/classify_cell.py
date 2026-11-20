#!/usr/bin/env python3
"""How much of one cell's measurement window its target segment takes, and what
the A, F and H segments are made of.

Input: a cell's flame directory, CELLDIR/flame/ (cell.folded from fold.sh and the
cell's measure.json), or with --root a results directory of capture_cells.sh, for
every <id>/flame/ under it. The stacks go to segments A-H by the rules of
classify_segments.py (the file of the earlier split kit, unchanged, next to this
one), with these additions for cells:

- encode_batch is an encode entry like encode;
- on the main thread everything under the ids getter is F;
- in F-main (op ids), freeing the ids lists (list_dealloc) is F too, not H;
- in A-utf8 (op utf8), str.encode() and freeing its bytes are A, not H;
- for bin cells (segcells), the program's own frames count as its entry, so its loop
  is H, not unknown.

Inside A, F and H the samples are split further (README section 3):

- A: utf8, calloc/memset, nondefault scan, release, encode_pipeline itself and its
  copies, object creation;
- F: building the list, freeing it;
- H: freeing objects, the rest.

Verdict, the first line of every cell's summary: the target segment's share of
the cycles of all the process's threads in the window. The thresholds:

- >= 80% dominant ("达标");
- 60-80% mixed ("混合": report the counters together with the composition);
- < 60% not usable ("不采信": use a difference of cells instead).

A cell whose target does not include H gets a warning when H takes more than 5%.

Writes composition.json and composition.md into each flame directory, and with
--root also <root>/composition.md and composition.json for all cells.
Standard library only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classify_segments as cs  # noqa: E402

cs.ENTRY = re.compile(r'PyTokenizer>?::(__pymethod_encode__|__pymethod_encode_batch__|encode|encode_batch)$|'
                      r'^__pymethod_encode(_batch)?__$')
cs.ROOT = re.compile(cs.ROOT.pattern + r'|^segcells::|std::rt::lang_start')
IDS_GETTER = re.compile(r'PyEncoding>?::__pymethod_get_py_ids__$|^__pymethod_get_py_ids__$')
LIST_FREE = re.compile(r'(^|[^A-Za-z])list_dealloc')
UTF8_ENC = re.compile(r'unicode_encode_utf8|PyUnicode_AsEncodedString|_?PyUnicode_AsUTF8String|unicode_encode(_impl)?$|'
                      r'ascii_encode|PyBytes_FromStringAndSize|_PyBytes_Resize|unicode_encode_call_errorhandler')
DEALLOC = re.compile(r'_Py_Dealloc|tp_dealloc|_dealloc$|(^|[^A-Za-z])(free|cfree|_int_free|__libc_free|munmap|'
                     r'__munmap|PyObject_Free|_PyObject_Free|__rust_dealloc)$|drop_in_place|drop_glue')
# The interpreter's own (static) functions often have no symbol: perf shows [python3.9].
PY_UNRESOLVED = re.compile(r'^\[(lib)?python[0-9.]*[^\]]*\]$')
SEGS = cs.SEGMENTS
DOMINANT, MIXED = 0.80, 0.60
H_LIMIT = 0.05
TARGET_LABEL = {'DE': 'D 与 E 合计', 'ABC': '命中路径整体（A+B+C）', 'ABD': '未命中路径整体（A+B+D）',
                'AH': '每次调用的固定开销（A+H）'}

# A's blocks, from the leaf up. "specific" rules decide at the first frame that matches;
# "generic" ones (memset, memcpy, calloc) decide only if no specific frame is above them.
A_BLOCKS = ['utf8', 'calloc/memset', 'nondefault', 'release', 'pipeline', 'object', 'other']
A_LABELS = OrderedDict([
    ('utf8', 'UTF-8 转换（utf8、PyUnicode_AsUTF8String）'),
    ('calloc/memset', '建结果数组（from_ids 的清零分配、calloc、memset）'),
    ('nondefault', '扫描结果数组（single_encoding 自身、from_processed、nondefault）'),
    ('release', '释放（free、drop、dealloc）'),
    ('pipeline', 'encode_pipeline 自身与拷贝（extend_from_slice、memcpy）'),
    ('object', '建对象（Py::new、tp_alloc）'),
    ('other', '其他'),
])
A_SPECIFIC = [
    ('object', re.compile(r'Py<.*>>?::new$|PyClassInitializer|tp_alloc|PyType_GenericAlloc|create_class_object|'
                          r'pyclass_init|into_new_object')),
    ('utf8', re.compile(r'_native::utf8$|^utf8$|PyUnicode_AsUTF8|_PyUnicode_AsUTF8String|unicode_encode_utf8|'
                        r'PyString>?::to_(cow|str)$|^to_cow$|^to_str$')),
    ('release', DEALLOC),
    ('nondefault', re.compile(r'EncodingData>?::from_processed|from_processed$|nondefault|single_encoding$|'
                              r'Iterator>?::any$|__bench_result_arrays|post_processors::bench::')),
    ('calloc/memset', re.compile(r'ProcessedEncoding.*from_ids$|from_ids$|alloc_zeroed|from_elem|__libc_calloc|^calloc$')),
    ('pipeline', re.compile(r'encode_pipeline$|extend_from_slice|truncate_and_post_process$|encode_unpadded$|'
                            r'post_process$|spec_extend|SpecExtend')),
]
A_GENERIC = [
    ('calloc/memset', re.compile(r'(^|_)memset|calloc')),
    ('pipeline', re.compile(r'(^|_)mem(cpy|move)')),
]
F_LABELS = OrderedDict([('build', '建列表（ids getter、u32_list）'), ('release', '释放列表（list_dealloc）'),
                        ('other', '其他')])
H_LABELS = OrderedDict([('release', '释放对象（dealloc、free）'), ('other', '解释器与驱动循环')])


def assign(frames, cls, op=None):
    seg, flag = cs.assign(frames, cls)
    if cls != 'main' or seg not in ('H', 'unknown'):
        return seg, flag
    fs = frames[1:]
    if any(IDS_GETTER.search(cs.frame(x).base) for x in fs):
        return 'F', None
    names = [cs.normalize(x) for x in fs]
    # F-main's window only reads .ids and drops the list: an F frame under any getter
    # trampoline is building it; outside the getter the work is freeing that list, whether
    # perf names list_dealloc or shows the interpreter unnamed.
    if op == 'ids' and (any(cs.frame(x).seg == 'F' for x in fs) or
                        any(LIST_FREE.search(n) or DEALLOC.search(n) for n in names) or
                        (names and PY_UNRESOLVED.match(names[-1]))):
        return 'F', None
    # A-utf8's window only runs str.encode(): the encoder (often unnamed), its bytes and their release.
    if op == 'utf8' and any(UTF8_ENC.search(n) or DEALLOC.search(n) or PY_UNRESOLVED.match(n) or
                            re.search(r'(^|_)(mem(cpy|move)|malloc|realloc|calloc)', n) for n in names):
        return 'A', None
    return seg, flag


def a_block(frames):
    generic = None
    for x in reversed(frames[1:]):
        b = cs.base_path(cs.normalize(x))
        for name, rx in A_SPECIFIC:
            if rx.search(b):
                return name
        if generic is None:
            generic = next((name for name, rx in A_GENERIC if rx.search(b)), None)
    return generic or 'other'


def f_block(frames):
    for x in reversed(frames[1:]):
        n = cs.normalize(x)
        if LIST_FREE.search(n):
            return 'release'
        if IDS_GETTER.search(cs.base_path(n)) or re.search(r'u32_list|prebuild_lists|fill_lists', n):
            return 'build'
    return 'other'


def h_block(frames):
    return 'release' if any(DEALLOC.search(cs.normalize(x)) for x in frames[1:]) else 'other'


def verdict(share):
    if share >= DOMINANT:
        return '达标'
    if share >= MIXED:
        return '混合'
    return '不采信'


def classify(folded, measure):
    spec = measure['spec']
    op = spec.get('op')
    targets = list(spec['target'])   # one or more segment letters, e.g. 'C' or 'ABC'
    main_comm = cs.main_comm_of(folded)
    seg = {c: Counter() for c in ('main', 'worker', 'other')}
    blocks = {'A': Counter(), 'F': Counter(), 'H': Counter()}
    trunc = Counter()
    unresolved_leaf = 0
    for frames, w in cs.parse_folded(folded):
        cls = cs.thread_class(frames[0], main_comm)
        s, flag = assign(frames, cls, op)
        seg[cls][s] += w
        if flag:
            trunc[cls] += w
        if s == 'A':
            if op == 'utf8':
                blocks['A']['release' if any(DEALLOC.search(cs.normalize(x)) for x in frames[1:]) else 'utf8'] += w
            else:
                blocks['A'][a_block(frames)] += w
        elif s == 'F':
            blocks['F'][f_block(frames)] += w
        elif s == 'H':
            blocks['H'][h_block(frames)] += w
        if cs.UNRESOLVED.match(cs.normalize(frames[-1])):
            unresolved_leaf += w
    allt = Counter()
    for c in seg.values():
        allt.update(c)
    total = sum(allt.values())
    if not total:
        raise SystemExit(folded + ': no samples')
    share = OrderedDict((s, allt[s] / total) for s in SEGS)
    tshare = sum(share[t] for t in targets)
    main_total = sum(seg['main'].values())
    worker_total = sum(seg['worker'].values())
    sub = OrderedDict()
    for k, labels in (('A', A_LABELS), ('F', F_LABELS), ('H', H_LABELS)):
        n = sum(blocks[k].values())
        sub[k] = OrderedDict((b, blocks[k][b] / total) for b in labels) if n else None
    return OrderedDict(
        id=measure['id'], cell=measure['cell'], config=measure['config'], role=spec['role'], op=op,
        target=spec['target'], targets=targets, target_share=tshare, verdict=verdict(tshare),
        samples=total, main_samples=main_total, worker_samples=worker_total, other_samples=sum(seg['other'].values()),
        main_comm=main_comm, share_all=share,
        share_main=OrderedDict((s, seg['main'][s] / main_total if main_total else 0.0) for s in SEGS),
        share_workers=OrderedDict((s, seg['worker'][s] / worker_total if worker_total else 0.0) for s in SEGS),
        blocks=sub, h_alarm=share['H'] > H_LIMIT and 'H' not in targets,
        unknown_share=share['unknown'], truncated_main_share=trunc['main'] / main_total if main_total else 0.0,
        unresolved_leaf_share=unresolved_leaf / total,
        pool_workers=measure.get('threads', {}).get('pool_workers'),
        window_s=measure['window']['wall_ns'] / 1e9, cpu_cores=measure['window']['cpu_cores'],
    )


def pct(x):
    return '{:.1f}%'.format(100 * x)


def target_name(r):
    if r['target'] in TARGET_LABEL:
        return TARGET_LABEL[r['target']]
    if len(r['target']) == 1:
        return cs.LABELS[r['target']]
    return ' 与 '.join(r['target']) + ' 合计'


ROLE = {'dominant': '支配', 'mixed': '混合', 'part': '差分成员'}


def headline(r):
    th = {'达标': '≥80%', '混合': '60–80%', '不采信': '<60%'}[r['verdict']]
    return '**{}**：目标段 {} 占全部线程周期 {}（{}）'.format(r['verdict'], target_name(r), pct(r['target_share']), th)


def block_lines(r):
    lines = []
    for k, labels, title in (('A', A_LABELS, 'A 段内部'), ('F', F_LABELS, 'F 段内部'), ('H', H_LABELS, 'H 段内部')):
        b = r['blocks'].get(k)
        if not b or r['share_all'][k] < 0.005:
            continue
        lines += ['', '{}（占全部线程周期）：'.format(title), '', '| 块 | 份额 |', '|---|---:|']
        lines += ['| {} | {} |'.format(labels[n], pct(v)) for n, v in b.items() if v >= 0.0005]
    return lines


def md_cell(r, window_note):
    lines = [headline(r), '', '## {}'.format(r['id']), '']
    w = r['samples'] or 1
    lines.append('角色：{}；窗口 {:.1f} 秒，平均 {:.2f} 个核在跑；perf record 样本 {}，主线程占 {}。{}'.format(
        ROLE.get(r['role'], r['role']), r['window_s'], r['cpu_cores'] or 0, r.get('recorded_samples') or '?',
        pct(r['main_samples'] / w), window_note))
    lines += ['', '| 段 | 全部线程 | 主线程 |', '|---|---:|---:|']
    for s in SEGS:
        if r['share_all'][s] or r['share_main'][s]:
            lines.append('| {} | {} | {} |'.format(cs.LABELS[s], pct(r['share_all'][s]), pct(r['share_main'][s])))
    lines += block_lines(r)
    lines.append('')
    if r['h_alarm']:
        lines.append('**警告**：编码外 H 占 {}，超过 5%（第 3.1 节）。'.format(pct(r['share_all']['H'])))
    if r['unknown_share'] > cs.UNKNOWN_LIMIT:
        lines.append('**警告**：未知占 {}，超过一成，份额不可靠（检查符号和栈展开）。'.format(pct(r['unknown_share'])))
    if r.get('mangled_share', 0) > 0.01:
        lines.append('**警告**：{} 的样本带未解码的 Rust 名字，归段不可信：在有 binutils ≥ 2.36 的 c++filt 的机器上'
                     '重跑 classify_cell.py（README 第 6.2 节）。'.format(pct(r['mangled_share'])))
    elif r.get('demangle_note'):
        lines.append('注意：' + r['demangle_note'] + '。')
    if r['truncated_main_share'] > 0.05:
        lines.append('注意：主线程 {} 的栈没有展开到入口，按编码内函数归段。'.format(pct(r['truncated_main_share'])))
    return lines


def demangler():
    for d in ('c++filt', 'llvm-cxxfilt', 'rustfilt'):
        if shutil.which(d):
            t = subprocess.run([d], input='_RNvCs1234_7mycrate3foo\n', capture_output=True, text=True)
            if re.match(r'^mycrate.*::foo$', t.stdout.strip()):     # GNU prints mycrate[…]::foo
                return d
    return None


def mangled_share(folded):
    tot = bad = 0
    for frames, w in cs.parse_folded(folded):
        tot += w
        if any(cs.MANGLED.search(x) for x in frames[1:]):
            bad += w
    return bad / tot if tot else 0.0


def readable(folded):
    """The folded stacks with Rust v0 names decoded. fold.sh decodes them with the
    recording machine's c++filt; an old one (binutils < 2.36) leaves them mangled, and
    the segment rules match nothing. Then they are decoded here, with this machine's
    demangler, into cell.demangled.folded. Returns (path, mangled share left, note)."""
    share = mangled_share(folded)
    if share == 0:
        return folded, 0.0, ''
    d = demangler()
    if not d:
        return folded, share, '名字没有解码（{:.0%} 的样本）：这台机器上没有能解码 Rust v0 名字的 c++filt'.format(share)
    out = folded[:-len('.folded')] + '.demangled.folded'
    with open(folded) as src, open(out, 'w') as dst:
        subprocess.run([d], stdin=src, stdout=dst, check=True)
    left = mangled_share(out)
    return out, left, '名字由本机的 {} 解码（原文件里 {:.0%} 的样本带未解码名字）'.format(d, share)


def one(flame_dir, write=True):
    folded = os.path.join(flame_dir, 'cell.folded')
    measure = os.path.join(flame_dir, 'measure.json')
    for p in (folded, measure):
        if not os.path.isfile(p):
            raise SystemExit('missing ' + p)
    m = json.load(open(measure))
    folded, mangled, dnote = readable(folded)
    r = classify(folded, m)
    r['mangled_share'] = mangled
    r['demangle_note'] = dnote
    r['recorded_samples'] = cs.record_samples(os.path.join(flame_dir, 'record.log'))
    wfile = os.path.join(flame_dir, 'cell.window')
    note = open(wfile).read().strip() if os.path.isfile(wfile) else ''
    r['window_note'] = note
    if write:
        with open(os.path.join(flame_dir, 'composition.json'), 'w') as f:
            json.dump(r, f, indent=1, ensure_ascii=False)
        with open(os.path.join(flame_dir, 'composition.md'), 'w') as f:
            f.write('\n'.join(md_cell(r, '采样范围：' + note if note else '')) + '\n')
    return r


# Differences of cells (compare.py's), with the segments the difference is meant to be.
# F: building the ids lists and freeing them (the interpreter's list_dealloc is H there).
PAIRS = [
    ('F 结果列表（可选 cell）', 'F-ids.seg-on512', 'F-noids.seg-on512', ['F', 'H']),
]


def cpu_ns_per_token(root, cid):
    """Process CPU ns/token of a cell: the counting passes' mean, else the flame pass's."""
    xs = []
    for d in sorted(os.listdir(os.path.join(root, cid))):
        m = os.path.join(root, cid, d, 'measure.json')
        if d.startswith('pass') and os.path.isfile(m) and os.path.isfile(os.path.join(root, cid, d, 'exit.json')):
            xs.append(json.load(open(m))['per_token_ns']['process_cpu'])
    if xs:
        return sum(xs) / len(xs), 'counting passes'
    m = json.load(open(os.path.join(root, cid, 'flame', 'measure.json')))
    return m['per_token_ns']['process_cpu'], 'flame pass'


def pair_lines(root, res):
    by = {r['id']: r for r in res}
    out = []
    for name, a, b, targets in PAIRS:
        if a not in by or b not in by:
            continue
        (ca, _sa), (cb, _sb) = cpu_ns_per_token(root, a), cpu_ns_per_token(root, b)
        diff = OrderedDict((s, by[a]['share_all'][s] * ca - by[b]['share_all'][s] * cb) for s in SEGS)
        mag = sum(abs(v) for v in diff.values())
        parts = '、'.join('{} {:+.2f}'.format(s, v) for s, v in sorted(diff.items(), key=lambda kv: -abs(kv[1]))
                         if abs(v) >= 0.02 * mag)
        share = sum(diff[t] for t in targets) / mag if mag else 0.0
        head = '**{}**：{} 占差的 {}'.format(verdict(share), '+'.join(targets), pct(share))
        out.append('| {} | {} − {} | {:+.2f} | {} | {} |'.format(name, a, b, ca - cb, head, parts))
    if not out:
        return []
    return ['', '## 差分的成分', '',
            '每段的 CPU ns/token = 该段份额 × 进程 CPU ns/token（计数各遍的平均；没有计数遍时用验证那一遍的）。'
            '判定看目标段占各段差的绝对值之和的比例，门限同上。', '',
            '| 差分 | 被减数 − 减数 | 进程 CPU ns/token 之差 | 判定 | 各段之差（ns/token） |', '|---|---|---:|---|---|'] + out


def a_table(res):
    rows = [r for r in res if r['blocks'].get('A') and r['share_all']['A'] >= 0.05]
    if not rows:
        return []
    lines = ['', '## A 段内部（占全部线程周期）', '',
             '| cell | A 合计 | ' + ' | '.join(A_LABELS[b] for b in A_BLOCKS) + ' |', '|---|---:|' + '---:|' * len(A_BLOCKS)]
    for r in rows:
        lines.append('| {} | {} | {} |'.format(r['id'], pct(r['share_all']['A']),
                                               ' | '.join(pct(r['blocks']['A'][b]) for b in A_BLOCKS)))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('flame_dirs', nargs='*', help='CELLDIR/flame directories')
    ap.add_argument('--root', help='a capture_cells.sh results directory: every <id>/flame/ under it')
    a = ap.parse_args()
    dirs = list(a.flame_dirs)
    if a.root:
        dirs += sorted(os.path.join(a.root, d, 'flame') for d in os.listdir(a.root)
                       if os.path.isfile(os.path.join(a.root, d, 'flame', 'cell.folded')))
    if not dirs:
        ap.error('no flame directory given')
    res = [one(d) for d in dirs]
    lines = ['# 各 cell 的成分（验证那一遍的采样）', '',
             '目标段占全部线程周期：≥80% 达标，60–80% 混合，<60% 不采信。差分成员只看它在差分里用到的段。'
             '目标段不含 H 的 cell，H 超过 5% 时报警。', '',
             '| cell | 角色 | 判定 | 目标段 | 目标段份额 | H 编码外 | 未知 | 其余最大的段 | 样本 |',
             '|---|---|---|---|---:|---:|---:|---|---:|']
    for r in res:
        rest = sorted(((r['share_all'][s], s) for s in cs.SEGMENTS if s not in r['targets'] and s not in ('H', 'unknown')),
                      reverse=True)
        top = '、'.join('{} {}'.format(s, pct(v)) for v, s in rest[:2] if v >= 0.005) or '—'
        lines.append('| {} | {} | **{}** | {} | {} | {}{} | {} | {} | {} |'.format(
            r['id'], ROLE.get(r['role'], r['role']), r['verdict'], target_name(r), pct(r['target_share']),
            pct(r['share_all']['H']), '（超过 5%）' if r['h_alarm'] else '', pct(r['unknown_share']), top,
            r.get('recorded_samples') or '?'))
    lines += a_table(res)
    if a.root:
        lines += pair_lines(a.root, res)
    warn = [r['id'] for r in res if r['unknown_share'] > cs.UNKNOWN_LIMIT]
    if warn:
        lines += ['', '**警告**：未知超过一成的 cell：' + '、'.join(warn) + '。']
    bad = [r['id'] for r in res if r.get('mangled_share', 0) > 0.01]
    if bad:
        lines += ['', '**警告**：带未解码 Rust 名字的 cell：' + '、'.join(bad) + '，它们的归段不可信（README 第 6.2 节）。']
    alarm = [r['id'] for r in res if r['h_alarm']]
    if alarm:
        lines += ['', '**警告**：编码外 H 超过 5% 的 cell：' + '、'.join(alarm) + '。']
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.root:
        with open(os.path.join(a.root, 'composition.md'), 'w') as f:
            f.write(text)
        with open(os.path.join(a.root, 'composition.json'), 'w') as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
