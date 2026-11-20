#!/usr/bin/env python3
"""compare.py on two made-up machines with agent/counts.csv files of known values (perf
stat -x, format, ARM raw event codes on one side, x86 names on the other): the three
factors, per-thousand-instruction events, event-name mapping across machines, the
H-call baseline and the C-hits check. No perf, no timing; every number is invented.
  python3 test_compare_counts.py <package>/postprocess <workdir>"""
import json, os, shutil, subprocess, sys
PP, WORK = sys.argv[1], sys.argv[2]
fails = []
def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        fails.append(msg)
def close(a, b, msg, tol=1e-9):
    check(a is not None and abs(a - b) <= tol * max(1, abs(b)), '{}: {} vs {}'.format(msg, a, b))

def measure(cid, machine, python, tokens, calls, wall_ns, cpu_ns, segcache=None):
    cell, config = cid.split('.', 1)
    return dict(format='fastokens-cell-measure', version=1, id=cid, cell=cell, config=config, **{'pass': 'pass1'},
                spec=dict(input='prod', pool='off', spin_us=None, op='encode', target='C', role='dominant'),
                iterations=1, tokens_per_iteration=tokens, tokens=tokens, calls=calls, bytes=1, bytes_per_iteration=1,
                window=dict(wall_ns=wall_ns, process_cpu_ns=cpu_ns, main_thread_cpu_ns=cpu_ns, cpu_cores=cpu_ns / wall_ns),
                per_token_ns=dict(wall=wall_ns / tokens, process_cpu=cpu_ns / tokens, main_thread_cpu=cpu_ns / tokens) if tokens else None,
                segcache=segcache, first_pass=dict(ids_digest='d', tokens=tokens, checks={}),
                input=dict(sha256='s', bytes=1, units=1, generator='prod'),
                loaded=dict(machine=machine, python=python, build='x'), hostname=machine, affinity_cpus=8,
                threads=dict(total=1, pool_workers=0))

def write(root, cid, k, m, counts):
    d = os.path.join(root, cid, 'pass{}'.format(k))
    os.makedirs(os.path.join(d, 'agent'))
    m = dict(m, **{'pass': 'pass{}'.format(k)})
    json.dump(m, open(os.path.join(d, 'measure.json'), 'w'))
    json.dump(dict(exit_code=0), open(os.path.join(d, 'exit.json'), 'w'))
    with open(os.path.join(d, 'agent', 'counts.csv'), 'w') as f:
        f.write('# started on Mon Nov 10 2026\n\n')
        for ev, (v, unit) in counts.items():
            f.write('{},{},{},1000000000,100.00,,\n'.format(v, unit, ev))

shutil.rmtree(WORK, ignore_errors=True)
T = 1e9    # tokens per pass
ARM = os.path.join(WORK, 'cells-aarch64'); X86 = os.path.join(WORK, 'cells-x86_64')
for k in (1, 2, 3):
    # ARM C-prod: 5 instructions/token, CPI 2, 2.5 GHz, 1.0 branch miss and 3.0 L1D refills per 1k instructions
    write(ARM, 'C-prod.seg-on512', k, measure('C-prod.seg-on512', 'aarch64', '3.9.9', T, 1e6, 4e9, 4e9, None),
          {'r08': (5e9, ''), 'r11': (10e9, ''), 'task-clock': (4000.0, 'msec'), 'r10': (5e6, ''), 'r03': (15e6, ''),
           'r23': (2e9, '')})
    # x86 C-prod: 4 instructions/token, CPI 1.5, 3 GHz, turbo 1.2, 0.5 branch misses per 1k
    write(X86, 'C-prod.seg-on512', k, measure('C-prod.seg-on512', 'x86_64', '3.9.9', T, 1e6, 2e9, 2e9, None),
          {'instructions': (4e9, ''), 'cycles': (6e9, ''), 'task-clock': (2000.0, 'msec'), 'ref-cycles': (5e9, ''),
           'branch-misses': (2e6, ''), 'L1-dcache-load-misses': (8e6, ''), 'topdown-be-bound': (1e9, '')})
    # H-call: 1000 instructions and 600 ns per call on ARM
    write(ARM, 'H-call.seg-off', k, measure('H-call.seg-off', 'aarch64', '3.9.9', 0, 1e6, 6e8, 6e8),
          {'r08': (1e9, ''), 'r11': (1.5e9, ''), 'task-clock': (600.0, 'msec')})
    # bin cell: no Python, no calls
    m = measure('C-hits.seg-on512', 'aarch64', None, T, None, 1e9, 1e9)
    del m['calls']
    write(ARM, 'C-hits.seg-on512', k, m, {'r08': (2e9, ''), 'r11': (2e9, ''), 'task-clock': (1000.0, 'msec')})
json.dump([dict(id='C-prod.seg-on512', share_all=dict(A=0.28, B=0.39, C=0.32, D=0, E=0, F=0, G=0, H=0.01, unknown=0),
                targets=['A', 'B', 'C'], verdict='达标', target_share=0.99),
           dict(id='C-hits.seg-on512', share_all=dict(A=0, B=0, C=0.95, D=0, E=0, F=0, G=0, H=0.05, unknown=0),
                targets=['C'], verdict='达标', target_share=0.95)],
          open(os.path.join(ARM, 'composition.json'), 'w'))
# a multiplexed event (counted for 60% of the window) must raise the warning
with open(os.path.join(ARM, 'C-prod.seg-on512', 'pass3', 'agent', 'counts-group2.csv'), 'w') as f:
    f.write('1000000,,r24,600000000,60.00,,\n')
out = os.path.join(WORK, 'summary-arm-x86.md')
p = subprocess.run([sys.executable, os.path.join(PP, 'compare.py'), ARM, X86, '--out', out], capture_output=True, text=True)
check(p.returncode == 0, 'compare.py exits 0' + ('' if p.returncode == 0 else ': ' + p.stderr[-800:]))
j = json.load(open(out[:-3] + '.json'))
a = j['machines'][0]['cells']['C-prod.seg-on512']; x = j['machines'][1]['cells']['C-prod.seg-on512']
close(a['factors']['每 token 指令数'], 5.0, 'ARM instructions/token (r08 mapped to instructions)')
close(a['factors']['每指令周期'], 2.0, 'ARM CPI (r11 mapped to cycles)')
close(a['factors']['有效频率 GHz'], 2.5, 'ARM effective frequency (task-clock msec -> ns)')
check('睿频倍数' not in a['factors'], 'no turbo ratio without ref-cycles')
close(a['per_kilo_instruction']['branch-misses'], 1.0, 'ARM branch misses per 1k instructions (r10)')
close(a['per_kilo_instruction']['L1D 回填'], 3.0, 'ARM L1D refills per 1k instructions (r03)')
close(a['per_kilo_instruction']['r23'], 400.0, 'ARM raw top-down event r23 per 1k instructions')
close(x['factors']['每 token 指令数'], 4.0, 'x86 instructions/token')
close(x['factors']['每指令周期'], 1.5, 'x86 CPI')
close(x['factors']['有效频率 GHz'], 3.0, 'x86 effective frequency')
close(x['factors']['睿频倍数'], 1.2, 'x86 turbo ratio cycles/ref-cycles')
close(x['per_kilo_instruction']['branch-misses'], 0.5, 'x86 branch misses per 1k instructions')
h = j['machines'][0]['cells']['H-call.seg-off']
check(not h['per_token'] and abs(h['per_call']['process_cpu'] - 600.0) < 1e-9, 'H-call per call only: 600 ns')
md = open(out, encoding='utf-8').read()
check('| C-prod.seg-on512 | 每 token 指令数 | 5.00 | 4.00 | 1.00 | 1.25 |' in md, 'ARM vs x86 row for instructions/token')
check('| C-prod.seg-on512 | branch-misses /千指令 | 1.00 | 0.5 | 0.5 | 2.00 |' in md, 'ARM vs x86 row for branch misses (names mapped)')
check('r23 /千指令' not in md.split('## 两机对照')[1] and 'topdown-be-bound' not in md.split('## 两机对照')[1],
      'top-down events not compared across machines')
# baseline: C-prod has 1e6 calls per 1e9 tokens = 0.001 calls/token; H-call costs 600 ns and 1000 instructions per call
check('| C-prod.seg-on512 | 0.001 | 4.00 | 3.40 | 15.0% | 5.00 | 4.00 |' in md, 'H-call baseline taken off C-prod (4.00 -> 3.40 ns/token, 5 -> 4 instr/token)')
check('C-hits.seg-on512 | 0.001' not in md, 'bin cell left out of the baseline table')
# C-hits check: C-prod C = 0.32 x 4.00 = 1.28 ns/token; C-hits = 0.95 x 1.00 = 0.95 -> -25.8%, mechanism only
check('C-hits.seg-on512：0.95 ns/token' in md and '超过 10%，bin cell 的数字只当机制看' in md, 'C-hits check against C-prod C segment')
check('只在部分窗口内计数' in md and 'r24 60%' in md, 'multiplexed event (60%) warned about')
print('{} failures'.format(len(fails)))
sys.exit(1 if fails else 0)
