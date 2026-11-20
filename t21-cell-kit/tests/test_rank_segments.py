#!/usr/bin/env python3
"""rank_segments.py on synthetic kit-tok flame directories of two machines, with known
per-segment weights, so the ranking is known in advance. No perf, no timing.
  python3 test_rank_segments.py <package>/postprocess <workdir>"""
import json, os, shutil, subprocess, sys
PP, WORK = sys.argv[1], sys.argv[2]
ROOT = 'python3;_start;__libc_start_main;Py_BytesMain;_PyEval_EvalFrameDefault'
ENTRY = ROOT + ';<_native::PyTokenizer>::__pymethod_encode__'
PIPE = ENTRY + ';<fastokens::Tokenizer>::encode_pipeline'
SC = PIPE + ';<fastokens::segment_cache::SegmentCache>::encode'
STACK = {
    'A': ENTRY + ';<_native::PyTokenizer>::single_encoding',
    'B': PIPE + ';<fastokens::added_tokens::AddedTokens>::split_with_opt',
    'C': SC + ';<fastokens::segment_cache::SegmentCache>::get;__memcmp_generic',
    'D': SC + ';<fastokens::Tokenizer>::scan_text_segment',
    'E': SC + ';<fastokens::segment_cache::SegmentCache>::insert',
    'F': ENTRY + ';<_native::PyTokenizer>::single_encoding;_native::prebuild_lists',
    'G': PIPE + ';fastokens::fanout::for_each',
    'H': ROOT + ';_blake2_blake2b_update',
}
# share of the main thread per segment; W (ns/token) fixed per machine
ARM = dict(A=0.20, B=0.30, C=0.15, D=0.15, E=0.02, F=0.05, G=0.03, H=0.10)
X86 = dict(A=0.20, B=0.15, C=0.20, D=0.21, E=0.02, F=0.04, G=0.025, H=0.155)
W = {'aarch64': 30.0, 'x86_64': 20.0}
SAMPLES = 50000
fails = []
def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        fails.append(msg)
shutil.rmtree(WORK, ignore_errors=True)
dirs = {}
for m, sh in (('aarch64', ARM), ('x86_64', X86)):
    d = os.path.join(WORK, 'flame-' + m); os.makedirs(d); dirs[m] = d
    for state in ('base', 'seg-on512'):
        with open(os.path.join(d, 'single-{}.folded'.format(state)), 'w') as f:
            for s, v in sh.items():
                f.write('{} {}\n'.format(STACK[s], int(v * 1000000)))
        tokens = 374519017
        wall = W[m] * tokens / 1e9
        json.dump(dict(tokens=tokens, requests=5502, wall_s=wall, encode_s=wall * 0.9, cpu_cores=1.0,
                       loaded=dict(machine=m, python='3.9.9')), open(os.path.join(d, 'single-{}.bench.json'.format(state)), 'w'))
        open(os.path.join(d, 'single-{}.record.log'.format(state)), 'w').write(
            '[ perf record: Captured and wrote 100 MB perf.data ({} samples) ]\n'.format(SAMPLES))
out = os.path.join(WORK, 'rank')
p = subprocess.run([sys.executable, os.path.join(PP, 'rank_segments.py'), dirs['aarch64'], dirs['x86_64'], '--out', out],
                   capture_output=True, text=True)
check(p.returncode == 0, 'rank_segments.py exits 0' + ('' if p.returncode == 0 else ': ' + p.stderr[-600:]))
r = json.load(open(os.path.join(out, 'ranking.json')))
rows = r['seg-on512']['rows']
want = {s: ARM[s] * W['aarch64'] - X86[s] * W['x86_64'] for s in 'ABCDEFG'}
order = sorted(want, key=lambda s: -abs(want[s]))
check([x['segment'] for x in rows] == order, 'order by |Delta_s|: {} (want {})'.format(
    [x['segment'] for x in rows], order))
check(all(abs(x['diff'] - want[x['segment']]) < 1e-6 for x in rows), 'Delta_s values equal share x W differences')
top = rows[0]
check(top['segment'] == 'B' and abs(top['diff'] - 6.0) < 1e-6 and top['conclusive'], 'B first, 6.00 ns/token, conclusive')
small = [x for x in rows if x['segment'] == 'E'][0]
check(not small['conclusive'], 'E (0.2 ns/token) not conclusive')
md = open(os.path.join(out, 'ranking.md'), encoding='utf-8').read()
check('B-split' in md and '下一步' in md, 'ranking.md names the cells to look at next')
# swapping the machines must be refused (aarch64 first)
p2 = subprocess.run([sys.executable, os.path.join(PP, 'rank_segments.py'), dirs['x86_64'], dirs['x86_64'], '--out', out + '2'],
                    capture_output=True, text=True)
check(p2.returncode != 0, 'two x86 directories refused')
print('{} failures'.format(len(fails)))
sys.exit(1 if fails else 0)
