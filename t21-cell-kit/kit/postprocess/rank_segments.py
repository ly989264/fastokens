#!/usr/bin/env python3
"""Step 1 of the analysis (README section 8): which segment differs most between ARM
and x86, from the kit-tok flame graphs of both machines.

  rank_segments.py ARM_FLAME_DIR X86_FLAME_DIR --out OUTDIR [--flamegraph PATH]

Each FLAME_DIR is a raw kit-tok results/flame-* directory (single-base and
single-seg-on512 .folded + .bench.json, thread names as the first frame), for
example the one kit-tok's single-thread flame capture leaves under kit-tok/results/; the exported
svg/single-* directory does not work (its stacks lost the thread names).

It runs classify_segments.py (the earlier split kit's classifier, unchanged, next to
this file) on the two directories into OUTDIR, then ranks the segments A-G by
Delta_s = ARM - x86 in ns/token on the main thread, for base and for seg-on512. It
writes OUTDIR/ranking.md and ranking.json. A difference is marked as conclusive when it
is at least 1 ns/token and 10%, and the segment has about 1,000 samples or more on
both machines (classify_segments.py's criterion). Standard library only.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
SEGS = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
LABELS = {'A': 'A 入口与字符串', 'B': 'B 附加 token 切分', 'C': 'C 命中路径', 'D': 'D 未命中的分词',
          'E': 'E 未命中的写入', 'F': 'F 结果列表', 'G': 'G 线程池'}
# Where to look next (README section 8, step 2): the cells that explain each segment.
CELLS = {
    'A': 'H-call（每次调用的固定部分）、A-utf8（Python < 3.10 的 UTF-8 转换）、A-result（bin：建结果数组）；C-prod、D-prod 的 A 内部表',
    'B': 'B-dense（密集）、B-split（bin：生产密度）',
    'C': 'C-hits（bin：纯 C）、C-prod（生产形态的命中路径整体）',
    'D': 'D-tokenize（bin：纯 D）、D-prod（生产形态的未命中路径整体）',
    'E': 'E-insert（bin）',
    'F': 'F-main',
    'G': '这一版只测单线程，没有对应的 cell',
}
STATES = [('seg-on512', '开缓存（seg-on512）'), ('base', 'base')]


def f2(x):
    return '—' if x is None else '{:.2f}'.format(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arm')
    ap.add_argument('x86')
    ap.add_argument('--out', required=True)
    ap.add_argument('--flamegraph', help='flamegraph.pl, for the C, A and B sub-graphs')
    a = ap.parse_args()
    cmd = [sys.executable, os.path.join(HERE, 'classify_segments.py'), a.arm, a.x86, '--out', a.out]
    if a.flamegraph:
        cmd += ['--subgraphs', 'A,B,C', '--flamegraph', a.flamegraph]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-2000:] + p.stderr[-2000:])
        raise SystemExit('classify_segments.py failed')
    seg = json.load(open(os.path.join(a.out, 'segments.json'), encoding='utf-8'))
    names = list(seg['machines'])
    if len(names) != 2 or not names[0].startswith('aarch64') or not names[1].startswith('x86_64'):
        raise SystemExit('need one aarch64 and one x86_64 directory, got: ' + ', '.join(names))
    comp = seg['comparisons'].get('pool-on')
    if not comp:
        raise SystemExit('no comparison in segments.json (both directories must be raw kit-tok flame directories)')
    res = {m: seg['machines'][m]['sets']['pool-on']['result'] for m in names}
    lines = ['# 哪一段差得最多：ARM − x86（每 token，主线程）', '',
             '输入：ARM `{}`，x86 `{}`。由 `classify_segments.py` 归类（明细在同目录 `segments.md`），'
             '这里只按差排序。'.format(os.path.abspath(a.arm), os.path.abspath(a.x86)), '',
             '可下结论：差 ≥ 1 ns/token、≥ 10%，并且这一段在两台机器上各有约 1,000 个以上样本。', '']
    if seg['machines'][names[0]]['python'] != seg['machines'][names[1]]['python']:
        lines += ['**警告**：两台机器的 Python 版本不同（{} 与 {}），A 段不可直接比较。'.format(
            seg['machines'][names[0]]['python'], seg['machines'][names[1]]['python']), '']
    out = OrderedDict()
    for state, label in STATES:
        rows = []
        for s in SEGS:
            d = comp[s][state]
            sa = res[names[0]][state]['main_samples'].get(s)
            sb = res[names[1]][state]['main_samples'].get(s)
            rel = d['diff'] / d['b'] if d['b'] else None
            ok = (abs(d['diff']) >= 1.0 and rel is not None and abs(rel) >= 0.10
                  and sa is not None and sb is not None and min(sa, sb) >= 1000)
            rows.append(OrderedDict(segment=s, arm=d['a'], x86=d['b'], diff=d['diff'], ratio=d['ratio'],
                                    arm_samples=sa, x86_samples=sb, conclusive=ok))
        rows.sort(key=lambda r: -abs(r['diff']))
        total = comp['sum_AG'][state]['diff']
        enc = comp['encode_E'][state]['diff']
        lines += ['## {}'.format(label), '',
                  '| 名次 | 段 | ARM ns/token | x86 ns/token | 差 Δ_s | ARM ÷ x86 | 占 A–G 差之和 | 样本 ARM / x86 | 可下结论 | 下一步看哪些 cell |',
                  '|---:|---|---:|---:|---:|---:|---:|---|---|---|']
        for i, r in enumerate(rows, 1):
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} / {} | {} | {} |'.format(
                i, LABELS[r['segment']], f2(r['arm']), f2(r['x86']), f2(r['diff']), f2(r['ratio']),
                '{:.0%}'.format(r['diff'] / total) if total else '—',
                r['arm_samples'] if r['arm_samples'] is not None else '?',
                r['x86_samples'] if r['x86_samples'] is not None else '?',
                '是' if r['conclusive'] else '否', CELLS[r['segment']]))
        lines += ['', 'A–G 之差的和 {} ns/token；同一输入的编码时间之差 {} ns/token。'.format(f2(total), f2(enc)), '']
        out[state] = dict(rows=rows, sum_AG_diff=total, encode_diff=enc)
    lines += ['下一步：对排在前面、可下结论的段，看对应 cell 在两台机器上的三因子和 top-down（`summary-arm-x86.md`），'
              '再对这些 cell 的热点做 `annotate.sh` 和 `disasm.sh`（README 第 8 节）。', '']
    with open(os.path.join(a.out, 'ranking.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(a.out, 'ranking.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
