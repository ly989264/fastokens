#!/usr/bin/env python3
"""Per-token raw counts of every cell, three factors, the H-call baseline, the
differences between cells, and the comparison of two machines.

  compare.py RESULTS_DIR [RESULTS_DIR_2] [--out summary.md]

RESULTS_DIR is one machine's results/cells-* directory of capture_cells.sh (or any
directory with <id>/pass<k>/measure.json in it). For every counting pass it reads:

- measure.json: tokens, calls, window wall and CPU time, cache counters;
- <id>/pass<k>/agent/counts.csv, written by the collecting agent with `perf stat -x,`
  (plain, without -I). Other files of the same format under agent/ are read too.

Each event's count is divided by that pass's tokens (and calls). Passes are averaged;
an event the passes split into groups is averaged over the passes that counted it.

Per cell (README section 8):
- three factors: instructions per token, cycles per instruction, and effective
  frequency (cycles / task-clock);
- with ref-cycles (x86), the turbo ratio cycles / ref-cycles;
- every other event per thousand instructions (branch misses, cache refills,
  top-down events).

H-call (encode("") in the same loop) gives the fixed cost of one call. Every other
cell is also shown with calls x that cost taken off. Differences between cells and
between machines are taken on raw counts only. Across machines only the three
factors and the per-thousand-instruction events with a common name are compared;
top-down events are compared within one machine. Writes --out (default
RESULTS_DIR/summary.md) and summary.json next to it. Standard library only.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import OrderedDict

DIFFS = [
    ('F 结果列表（可选 cell）', 'F-ids.seg-on512', 'F-noids.seg-on512'),
]
BASE_QTY = OrderedDict([('wall', '墙钟 ns'), ('process_cpu', '进程 CPU ns'), ('main_thread_cpu', '主线程 CPU ns')])
WINDOW_KEY = {'wall': 'wall_ns', 'process_cpu': 'process_cpu_ns', 'main_thread_cpu': 'main_thread_cpu_ns'}
# Event names of the two architectures mapped onto common ones, so the two machines line up.
CANON = [
    ('cycles', r'^(cycles|cpu-cycles|cpu_core/cycles/|r11|cpu_cycles|armv8_pmuv3(_\d+)?/cpu_cycles/)$'),
    ('instructions', r'^(instructions|cpu_core/instructions/|r08|inst_retired|armv8_pmuv3(_\d+)?/inst_retired/)$'),
    ('task-clock (ns)', r'^task-clock \(ns\)$'),
    ('ref-cycles', r'^(ref-cycles|cpu_core/ref-cycles/)$'),
    ('branch-misses', r'^(branch-misses|cpu_core/branch-misses/|r10|br_mis_pred|armv8_pmuv3(_\d+)?/br_mis_pred/)$'),
    ('L1D 回填', r'^(L1-dcache-load-misses|cpu_core/L1-dcache-load-misses/|r03|l1d_cache_refill|armv8_pmuv3(_\d+)?/l1d_cache_refill/)$'),
    ('L2 回填', r'^(r17|l2d_cache_refill|armv8_pmuv3(_\d+)?/l2d_cache_refill/|l2_rqsts\.miss)$'),
    ('末级缓存未命中', r'^(LLC-load-misses|cpu_core/LLC-load-misses/|r37|ll_cache_miss_rd|armv8_pmuv3(_\d+)?/ll_cache_miss_rd/)$'),
]
CANON = [(n, re.compile(p, re.I)) for n, p in CANON]
CANON_NAMES = {n for n, _rx in CANON}
FACTOR_EVENTS = ('cycles', 'instructions', 'task-clock (ns)', 'ref-cycles')
NA_UTF8 = 'A-utf8：无此项（Python ≥ 3.10 时绑定层直接读取字符串的 UTF-8，没有转换可测）。'


def canon(ev):
    for name, rx in CANON:
        if rx.match(ev):
            return name
    return ev


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


MULTIPLEXED = {}   # path -> [(event, percent of the window it was counted)]


def parse_perfstat(path):
    """{event: value} of one `perf stat -x,` output (None for <not counted>), and the
    count of lines that look like interval or per-thread output (not read). Events
    counted for less than the whole window (perf scaled them) go into MULTIPLEXED."""
    out, odd = OrderedDict(), 0
    with open(path, errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            p = line.split(',')
            if len(p) < 3:
                continue
            v = num(p[0])
            ev = p[2].strip()
            unit = p[1].strip()
            if v is None and p[0].strip().startswith('<'):
                out.setdefault(canon(ev), None)
                continue
            if v is None or not ev or num(ev) is not None:
                odd += 1
                continue
            pct_run = num(p[4]) if len(p) > 4 else None
            if pct_run is not None and pct_run < 99.5:
                MULTIPLEXED.setdefault(path, []).append((ev, pct_run))
            if unit == 'msec':
                v, ev = v * 1e6, ev + ' (ns)'     # task-clock, cpu-clock: perf stat prints msec
            ev = canon(ev)
            out[ev] = (out.get(ev) or 0) + v
    return out, odd


def load_machine(root):
    cells = OrderedDict()
    warnings = []
    for m in sorted(glob.glob(os.path.join(root, '*', 'pass*', 'measure.json'))):
        pdir = os.path.dirname(m)
        mj = json.load(open(m))
        if not os.path.isfile(os.path.join(pdir, 'exit.json')):
            warnings.append('{}: 没有 exit.json（异常退出），这一遍不计'.format(pdir))
            continue
        events = OrderedDict()
        for f in sorted(glob.glob(os.path.join(pdir, 'agent', '**', '*'), recursive=True)):
            if not os.path.isfile(f):
                continue
            ev, odd = parse_perfstat(f)
            if odd and not ev:
                warnings.append('{}: 不是不带 -I 的 perf stat -x, 输出，没有读'.format(f))
            events.update(ev)
        c = cells.setdefault(mj['id'], OrderedDict(id=mj['id'], cell=mj['cell'], config=mj['config'],
                                                    spec=mj['spec'], passes=[]))
        c['passes'].append(OrderedDict(label=mj['pass'], measure=mj, events=events))
    comp = {}
    cp = os.path.join(root, 'composition.json')
    if os.path.isfile(cp):
        for r in json.load(open(cp)):
            comp[r['id']] = r
    info = OrderedDict()
    # machine facts from a py cell when there is one (bin cells have no Python)
    ordered = sorted(cells.values(), key=lambda c: c['passes'][0]['measure']['loaded'].get('python') is None)
    any_m = next((c['passes'][0]['measure'] for c in ordered if c['passes']), None)
    if any_m:
        info.update(machine=any_m['loaded']['machine'], python=any_m['loaded'].get('python'),
                    hostname=any_m['hostname'], affinity_cpus=any_m['affinity_cpus'])
    return OrderedDict(root=root, cells=cells, composition=comp, warnings=warnings, info=info)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def spread(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return (max(xs) - min(xs)) / m if m else None


def event_names(cell):
    names = []
    for p in cell['passes']:
        for e in p['events']:
            if e not in names:
                names.append(e)
    return names


def per_unit(cell, unit):
    """{quantity: (mean per token or per call, relative spread, passes)}; events 'ev:<name>'.
    Per token is empty for a cell without tokens (H-call)."""
    q = OrderedDict()
    key = 'tokens' if unit == 'token' else 'calls'
    if not cell['passes'] or any(not p['measure'].get(key) for p in cell['passes']):
        return q
    for k in BASE_QTY:
        xs = [p['measure']['window'][WINDOW_KEY[k]] / p['measure'][key] for p in cell['passes']]
        q[k] = (mean(xs), spread(xs), len(xs))
    for e in event_names(cell):
        xs = [p['events'][e] / p['measure'][key] for p in cell['passes'] if p['events'].get(e) is not None]
        q['ev:' + e] = (mean(xs), spread(xs), len(xs))
    return q


def factors(cell):
    """Three factors and per-thousand-instruction events of a cell, from per-unit means
    (per token, or per call for a cell without tokens)."""
    q = per_unit(cell, 'token') or per_unit(cell, 'call')
    v = {k[3:]: x[0] for k, x in q.items() if k.startswith('ev:') and x[0] is not None}
    f = OrderedDict()
    if 'instructions' in v:
        f['每 token 指令数' if per_unit(cell, 'token') else '每次调用指令数'] = v['instructions']
    if 'cycles' in v and v.get('instructions'):
        f['每指令周期'] = v['cycles'] / v['instructions']
    if 'cycles' in v and v.get('task-clock (ns)'):
        f['有效频率 GHz'] = v['cycles'] / v['task-clock (ns)']
    if 'cycles' in v and v.get('ref-cycles'):
        f['睿频倍数'] = v['cycles'] / v['ref-cycles']
    kilo = OrderedDict()
    if v.get('instructions'):
        for e, x in v.items():
            if e in FACTOR_EVENTS or e.endswith('(ns)'):
                continue
            kilo[e] = x / v['instructions'] * 1000
    return f, kilo


def fmt(x, nd=3):
    if x is None:
        return '—'
    if x == 0:
        return '0'
    a = abs(x)
    if a >= 1000:
        return '{:,.0f}'.format(x)
    if a >= 1:
        return '{:.{}f}'.format(x, min(nd, 2))
    return '{:.{}g}'.format(x, nd)


def qname(k, unit='token'):
    return (BASE_QTY[k] + '/' + unit) if k in BASE_QTY else (k[3:] + ' /' + unit)


def checks_table(m):
    lines = ['| cell | 遍数 | 窗口（秒） | 核数 | 缓存窗口内 hits / misses | 输入与摘要 | 成分判定 | H 编码外 |',
             '|---|---:|---:|---:|---|---|---|---:|']
    issues = []
    digests = {}
    for cid, c in m['cells'].items():
        ps = c['passes']
        w = mean([p['measure']['window']['wall_ns'] / 1e9 for p in ps])
        cores = mean([p['measure']['window']['cpu_cores'] for p in ps])
        seg = [p['measure']['segcache'] for p in ps]
        if seg[0] and seg[0].get('delta'):
            hits = [s['delta']['hits'] for s in seg]
            misses = [s['delta']['misses'] for s in seg]
            cache = '{} / {}'.format(fmt(mean(hits)), fmt(mean(misses)))
            # every segment of these inputs is in the cache after the warm-up
            if c['cell'] in ('C-prod', 'C-long', 'F-ids', 'F-noids', 'C-hits') and any(x != 0 for x in misses):
                issues.append('{}：窗口内有 {} 次未命中（应为 0）'.format(cid, max(misses)))
        else:
            cache = '缓存关'
        sig = set((p['measure']['input']['sha256'], p['measure']['first_pass']['ids_digest']) for p in ps)
        if len(sig) != 1:
            issues.append('{}：各遍的输入或摘要不同'.format(cid))
        digests.setdefault((c['spec']['input'], c['spec']['op']), set()).update(sig)
        comp = m['composition'].get(cid)
        verdict = '{} {:.1%}'.format(comp['verdict'], comp['target_share']) if comp else '—'
        h = comp['share_all']['H'] if comp else None
        if comp and h is not None and h > 0.05 and 'H' not in comp['targets']:
            issues.append('{}：编码外 H 占 {:.1%}，超过 5%'.format(cid, h))
        lines.append('| {} | {} | {:.1f} | {:.2f} | {} | {} | {} | {} |'.format(
            cid, len(ps), w or 0, cores or 0, cache, '各遍相同' if len(sig) == 1 else '各遍不同', verdict,
            '{:.1%}'.format(h) if h is not None else '—'))
    by_input = {}
    for (inp, op), sig in digests.items():
        # the same input gives the same ids whatever the op reads, except A-utf8 (bytes)
        by_input.setdefault((inp, op == 'utf8'), set()).update(sig)
    for (inp, _u), sig in by_input.items():
        if len(sig) != 1:
            issues.append('输入 {}：不同 cell 或轮子之间的输入或摘要不同'.format(inp))
    py = m['info'].get('python')
    if py and tuple(int(x) for x in py.split('.')[:2]) >= (3, 10) and 'A-utf8.none' not in m['cells']:
        lines += ['', NA_UTF8]
    lines += hits_check(m, issues)
    return lines, issues


def hits_check(m, issues):
    """bin cell C-hits against the C segment of py cell C-prod.seg-on512: C-prod's C share
    (its flame pass) times its process CPU ns/token, against C-hits' process CPU ns/token
    times its own C share. More than 10% apart: the bin cells' numbers are mechanism only."""
    ref = m['cells'].get('C-prod.seg-on512')
    hits = [c for cid, c in m['cells'].items() if c['cell'] == 'C-hits']
    if not ref or not hits:
        return []
    out = ['', '对表（bin cell 与 py cell 的 C 段，每 token 进程 CPU 时间）：', '']
    rc = m['composition'].get('C-prod.seg-on512')
    if not rc:
        return out + ['- C-prod.seg-on512 没有成分结果，无法对表。']
    ref_c = rc['share_all']['C'] * per_unit(ref, 'token')['process_cpu'][0]
    for h in hits:
        hc = m['composition'].get(h['id'])
        share = hc['share_all']['C'] if hc else 1.0
        v = share * per_unit(h, 'token')['process_cpu'][0]
        rel = (v - ref_c) / ref_c if ref_c else None
        ok = rel is not None and abs(rel) <= 0.10
        out.append('- {}：{} ns/token（C 份额 {}）；C-prod.seg-on512 的 C 段：{} ns/token；相差 {}，{}'.format(
            h['id'], fmt(v), '{:.1%}'.format(share) if hc else '无成分结果，按 100%', fmt(ref_c),
            '{:+.1%}'.format(rel) if rel is not None else '—',
            '在 10% 以内，bin cell 的数字可以与 py cell 对表' if ok else '超过 10%，bin cell 的数字只当机制看'))
        if not ok:
            issues.append('{} 与 C-prod 的 C 段相差超过 10%：bin cell 的数字只当机制看'.format(h['id']))
    return out


def table_units(m, unit):
    qs, rows = [], []
    for cid, c in m['cells'].items():
        q = per_unit(c, unit)
        if not q:
            continue
        rows.append((cid, q))
        qs += [k for k in q if k not in qs]
    if not rows:
        return []
    lines = ['| cell | ' + ' | '.join(qname(k, unit) for k in qs) + ' |', '|---|' + '---:|' * len(qs)]
    for cid, q in rows:
        cells = []
        for k in qs:
            v = q.get(k)
            cells.append('—' if not v or v[0] is None else
                         fmt(v[0]) + ('（±{:.0%}）'.format(v[1] / 2) if v[1] and v[1] > 0.02 else ''))
        lines.append('| {} | {} |'.format(cid, ' | '.join(cells)))
    return lines


def table_factors(m):
    rows = [(cid,) + factors(c) for cid, c in m['cells'].items()]
    fk, kk = [], []
    for _cid, f, kilo in rows:
        fk += [k for k in f if k not in fk]
        kk += [k for k in kilo if k not in kk]
    if not fk and not kk:
        return ['计数各遍的 agent/ 下没有 perf stat 文件（top-down 挂接点还是空的），三因子无从计算。']
    lines = ['| cell | ' + ' | '.join(fk + ['{} /千指令'.format(k) for k in kk]) + ' |',
             '|---|' + '---:|' * (len(fk) + len(kk))]
    for cid, f, kilo in rows:
        lines.append('| {} | {} |'.format(cid, ' | '.join([fmt(f.get(k)) for k in fk] + [fmt(kilo.get(k)) for k in kk])))
    missing = [e for e in ('cycles', 'instructions', 'task-clock (ns)')
               if not any(e in event_names(c) for c in m['cells'].values())]
    if missing:
        lines += ['', '缺少 ' + '、'.join(missing) + '：对应的因子算不出（README 第 7.2 节列出必须采的计数）。']
    return lines


def table_baseline(m):
    base = next((c for c in m['cells'].values() if c['cell'] == 'H-call'), None)
    if not base:
        return []
    b = per_unit(base, 'call')
    lines = ['H-call 每次调用：' + '，'.join('{} {}'.format(qname(k, 'call'), fmt(v[0])) for k, v in b.items()
                                            if v[0] is not None) + '。', '',
             '| cell | 每 token 调用数 | 进程 CPU ns/token | 扣除后 | 基线占比 | 指令/token | 扣除后 | 周期/token | 扣除后 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cid, c in m['cells'].items():
        # the baseline is a Python call: bin cells (no Python, no calls) are left out
        if c is base or c['passes'][0]['measure']['loaded'].get('python') is None:
            continue
        q = per_unit(c, 'token')
        if not q or any(not p['measure'].get('calls') for p in c['passes']):
            continue
        cpt = mean([p['measure']['calls'] / p['measure']['tokens'] for p in c['passes']])

        def adj(k):
            if k not in q or q[k][0] is None or k not in b or b[k][0] is None:
                return None, None
            return q[k][0], q[k][0] - cpt * b[k][0]
        cpu, cpu_a = adj('process_cpu')
        ins, ins_a = adj('ev:instructions')
        cyc, cyc_a = adj('ev:cycles')
        share = (cpu - cpu_a) / cpu if cpu else None
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            cid, fmt(cpt), fmt(cpu), fmt(cpu_a), '{:.1%}'.format(share) if share is not None else '—',
            fmt(ins), fmt(ins_a), fmt(cyc), fmt(cyc_a)))
    return lines


def diff_rows(m):
    rows = []
    pairs = list(DIFFS)
    by = m['cells']
    for cid, c in by.items():
        if c['config'] == 'seg-off' and '{}.base'.format(c['cell']) in by:
            pairs.append(('seg-off − base，{}'.format(c['cell']), cid, '{}.base'.format(c['cell'])))
    for name, a, b in pairs:
        if a not in by or b not in by:
            continue
        qa, qb = per_unit(by[a], 'token'), per_unit(by[b], 'token')
        vals = OrderedDict()
        for k in qa:
            if k in qb and qa[k][0] is not None and qb[k][0] is not None:
                vals[k] = (qa[k][0] - qb[k][0], qb[k][0])
        rows.append((name, a, b, vals))
    return rows


def table_diffs(m):
    rows = diff_rows(m)
    if not rows:
        return []
    qs = []
    for _n, _a, _b, vals in rows:
        qs += [k for k in vals if k not in qs]
    lines = ['| 差分 | 被减数 − 减数 | ' + ' | '.join(qname(k) for k in qs) + ' |', '|---|---|' + '---:|' * len(qs)]
    for name, a, b, vals in rows:
        cells = []
        for k in qs:
            if k in vals:
                d, base = vals[k]
                cells.append(fmt(d) + ('（{:+.1%}）'.format(d / base) if base else ''))
            else:
                cells.append('—')
        lines.append('| {} | {} − {} | {} |'.format(name, a, b, ' | '.join(cells)))
    return lines


def table_machines(ma, mb):
    na, nb = ma['info'].get('machine', 'A'), mb['info'].get('machine', 'B')
    lines = ['| cell | 量 | {} | {} | {} − {} | {} ÷ {} |'.format(na, nb, na, nb, na, nb), '|---|---|---:|---:|---:|---:|']
    for cid, ca in ma['cells'].items():
        cb = mb['cells'].get(cid)
        if not cb:
            continue
        unit = 'token' if per_unit(ca, 'token') else 'call'
        qa, qb = per_unit(ca, unit), per_unit(cb, unit)
        rows = [(qname(k, unit), qa[k][0], qb[k][0]) for k in ('wall', 'process_cpu') if k in qa and k in qb]
        fa, ka = factors(ca)
        fb, kb = factors(cb)
        rows += [(k, fa[k], fb[k]) for k in fa if k in fb]
        rows += [(k + ' /千指令', ka[k], kb[k]) for k in ka if k in kb and k in CANON_NAMES]
        for name, a, b in rows:
            if a is None or b is None:
                continue
            lines.append('| {} | {} | {} | {} | {} | {} |'.format(cid, name, fmt(a), fmt(b), fmt(a - b),
                                                              '{:.2f}'.format(a / b) if b else '—'))
    return lines


def section(m):
    lines = ['## {}（{}，Python {}，{} 个可用 CPU）'.format(m['info'].get('hostname', m['root']), m['info'].get('machine'),
                                                    m['info'].get('python'), m['info'].get('affinity_cpus')), '']
    lines += ['### 核对', '']
    t, issues = checks_table(m)
    lines += t + ['']
    mux = [(f, e) for f, e in MULTIPLEXED.items() if f.startswith(os.path.join(m['root'], ''))]
    if mux:
        issues.append('有 {} 个计数文件里的事件只在部分窗口内计数（perf 复用后按比例放大），例如 `{}`：{}。'
                      '每组事件应不超过这颗 CPU 能同时计数的个数（README 第 7.2 节）'.format(
                          len(mux), os.path.relpath(mux[0][0], m['root']),
                          '、'.join('{} {:.0f}%'.format(e, pc) for e, pc in mux[0][1][:4])))
    for w in m['warnings'] + issues:
        lines.append('- **警告**：' + w)
    if m['warnings'] or issues:
        lines.append('')
    lines += ['### 每 token 原始计数（计数各遍的平均，括号是各遍的半幅差）', ''] + table_units(m, 'token') + ['']
    lines += ['### 三因子与每千指令事件', '',
              '每 token 指令数 × 每指令周期 ÷ 有效频率 = 每 token 时间（H-call 按每次调用）。'
              '跨机器只比这几项和能对应到共同名字的事件。', '']
    lines += table_factors(m) + ['']
    b = table_baseline(m)
    if b:
        lines += ['### 扣除每次调用的固定开销（H-call 基线）', ''] + b + ['']
    d = table_diffs(m)
    if d:
        lines += ['### 差分（每 token，括号是相对减数的变化）', ''] + d + ['']
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+', help='one or two machines\' results directories')
    ap.add_argument('--out', help='markdown output (default: <first root>/summary.md)')
    a = ap.parse_args()
    if len(a.roots) > 2:
        ap.error('one or two results directories')
    ms = [load_machine(r) for r in a.roots]
    for m in ms:
        if not m['cells']:
            raise SystemExit(m['root'] + ': no <id>/pass<k>/measure.json')
    lines = ['# fastokens 按段 cell：汇总', '',
             '数字是原始计数（时间为纳秒），按每 token（H-call 按每次调用）归一。差分和两机之差只对原始计数做；'
             'top-down 的百分比不能相减，要从相减后的原始事件重新算。', '']
    for m in ms:
        lines += section(m)
    if len(ms) == 2:
        lines += ['## 两机对照（{} 与 {}）'.format(ms[0]['info'].get('machine'), ms[1]['info'].get('machine')), '']
        if ms[0]['info'].get('python') != ms[1]['info'].get('python'):
            lines += ['**警告**：两台机器的 Python 版本不同（{} 与 {}），本包要求两台机器版本一致；'
                      'A 段（字符串转换）和 H 段不可直接比较。'.format(ms[0]['info'].get('python'), ms[1]['info'].get('python')), '']
        lines += table_machines(ms[0], ms[1]) + ['',
                  '只列两台机器都有的量：墙钟、进程 CPU、三因子，以及能对应到共同名字的事件（分支预测失败、各级缓存回填）。'
                  'top-down 各类别只在同一台机器内比。', '']
    text = '\n'.join(lines) + '\n'
    out = a.out or os.path.join(a.roots[0], 'summary.md')
    with open(out, 'w') as f:
        f.write(text)
    js = OrderedDict(machines=[OrderedDict(
        root=m['root'], info=m['info'], warnings=m['warnings'],
        cells=OrderedDict((cid, OrderedDict(
            per_token=OrderedDict((k, v[0]) for k, v in per_unit(c, 'token').items()),
            per_call=OrderedDict((k, v[0]) for k, v in per_unit(c, 'call').items()),
            factors=factors(c)[0], per_kilo_instruction=factors(c)[1])) for cid, c in m['cells'].items()),
        diffs=[OrderedDict(name=n, a=x, b=y, per_token=OrderedDict((k, v[0]) for k, v in vals.items()))
               for n, x, y, vals in diff_rows(m)]) for m in ms])
    with open(os.path.splitext(out)[0] + '.json', 'w') as f:
        json.dump(js, f, indent=1, ensure_ascii=False)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
