#!/usr/bin/env python3
"""Compare the consistency runs of two machines (or one) and check the cache counters.
  python3 summarize_consistency.py ARCH=DIR [ARCH=DIR] [--expected-out FILE]"""
import json, os, sys
from collections import OrderedDict
args = [x for x in sys.argv[1:] if not x.startswith('--')]
out = sys.argv[sys.argv.index('--expected-out') + 1] if '--expected-out' in sys.argv else None
if out in args:
    args.remove(out)
runs = OrderedDict()
for a in args:
    arch, d = a.split('=', 1)
    for cid in sorted(os.listdir(d)):
        m = os.path.join(d, cid, 'measure.json')
        if os.path.isfile(m):
            runs[(arch, cid)] = json.load(open(m))
fails = []
print('| 机器 | cell | 输入 | 输入 sha256 | ids 摘要 | token/遍 | 窗口内 hits | misses | 按字节命中 | 其他核对 |')
print('|---|---|---|---|---|---:|---:|---:|---:|---|')
by_input = OrderedDict()
for (arch, cid), m in runs.items():
    inp = m['spec']['input']
    by_input.setdefault(inp, []).append((arch, cid, m['input']['sha256'], m['first_pass']['ids_digest'], m['tokens_per_iteration']))
    sc = m['segcache']
    d = sc['delta'] if sc else None
    other = []
    if m['first_pass']['checks'].get('ids_equal_added_tokens') is not None:
        other.append('ids 数 = 附加 token 数：{}'.format(m['first_pass']['checks']['ids_equal_added_tokens']))
        if not m['first_pass']['checks']['ids_equal_added_tokens']:
            fails.append('{} {}: ids count differs from the added tokens placed'.format(arch, cid))
    if d:
        tgt = m['spec']['target']
        if m['cell'] in ('C-prod', 'C-long', 'F-ids', 'F-noids') and d['misses'] != 0:
            fails.append('{} {}: {} misses in the window (expected 0)'.format(arch, cid, d['misses']))
        if m['cell'] in ('B-dense', 'G-spin', 'G-park') and (d['hits'] or d['misses']):
            fails.append('{} {}: cache touched ({} hits, {} misses; expected none)'.format(arch, cid, d['hits'], d['misses']))
    print('| {} | {} | {} | {}… | {}… | {} | {} | {} | {} | {} |'.format(
        arch, cid, inp, m['input']['sha256'][:12], m['first_pass']['ids_digest'][:12], m['tokens_per_iteration'],
        d['hits'] if d else '缓存关', d['misses'] if d else '—',
        '{:.2%}'.format(d['byte_hit_rate']) if d and d['byte_hit_rate'] is not None else '—', '；'.join(other)))
print()
exp = OrderedDict()
for inp, rows in by_input.items():
    sig = set((r[2], r[3], r[4]) for r in rows)
    print('输入 {}：{} 次运行（{}），输入 sha256、ids 摘要和 token 数{}'.format(
        inp, len(rows), '、'.join(sorted(set('{}:{}'.format(r[0], r[1]) for r in rows))), '全部相同' if len(sig) == 1 else '不同！'))
    if len(sig) != 1:
        fails.append('input {}: {} different signatures'.format(inp, len(sig)))
    s = sorted(sig)[0]
    exp[inp] = OrderedDict(input_sha256=s[0], ids_digest=s[1], tokens_per_iteration=s[2])
print()
for f in fails:
    print('FAIL', f)
print('{} runs, {} failures'.format(len(runs), len(fails)))
if out and not fails:
    with open(out, 'w') as f:
        json.dump(OrderedDict(format='fastokens-cell-expected', version=1,
                              note='input sha256, first-pass ids digest and tokens per iteration of every cell input; '
                                   'the same for every build, cache setting and machine',
                              inputs=exp), f, indent=1)
        f.write('\n')
    print('wrote', out)
sys.exit(1 if fails else 0)
