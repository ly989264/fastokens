#!/usr/bin/env python3
"""Contract tests of cell_runner.py run (README section 5), on a real kit-tok setup.

  python3 test_contract.py --runner .../cell_runner.py --kit-tok .../kit-tok \
      --tokenizer .../tokenizer.json --py .../kit-tok/.venv-tok/bin/python --work DIR

Checks, each on a fresh process of A-short.base (fast to set up):
  1 cell.pid exists when fastokens is imported (an audit hook on the import)
  2 phases.jsonl and stdout carry the same marks, in the order setup, warmup,
    measure, drain (START, END each), with increasing CLOCK_MONOTONIC times
  3 `ready` appears after warmup END and before measure START
  4 `go` created on `ready`: the window starts at once (via=file)
  5 no `go`: the window starts after CELL_GO_WAIT_S (default 10 s, via=timeout)
  6 the drain lasts CELL_DRAIN_S (default 10 s); exit.json is written after it
  7 SIGTERM during the measurement: no measure.json, no exit.json, non-zero exit
  8 SIGKILL during the drain: measure.json present, exit.json absent
  9 a wrong expected digest stops the run before `ready`: no exit.json
 10 a used directory is refused
No perf, no timing comparison: only the order and presence of files and marks.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

PROBE = r'''
import os, runpy, sys
d, argv = sys.argv[1], sys.argv[2:]
done = []
def hook(ev, args):
    if ev == 'import' and args and args[0] == 'fastokens' and not done:
        done.append(1)
        with open(os.path.join(d, 'import_probe.txt'), 'w') as f:
            f.write('cell.pid exists when fastokens is imported: %s\n' % os.path.exists(os.path.join(d, 'cell.pid')))
sys.addaudithook(hook)
sys.argv = argv
runpy.run_path(argv[0], run_name='__main__')
'''
ORDER = [('setup', 'START'), ('setup', 'END'), ('warmup', 'START'), ('warmup', 'END'),
         ('measure', 'START'), ('measure', 'END'), ('drain', 'START'), ('drain', 'END')]
results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok), detail))
    print('{} {}{}'.format('PASS' if ok else 'FAIL', name, (': ' + detail) if detail else ''), flush=True)


def phases(d):
    p = os.path.join(d, 'phases.jsonl')
    return [json.loads(x) for x in open(p)] if os.path.isfile(p) else []


def stdout_marks(log):
    out = []
    for line in open(log):
        if line.startswith('PHASE '):
            f = line.split()
            out.append((f[1], f[2], int(f[3].split('=')[1])))
    return out


def start(a, d, iterations, env=None, probe=False, expected=None, logname='stdout.log'):
    cmd = [a.py]
    if probe:
        cmd += ['-c', PROBE, d]
    cmd += [a.runner, 'run', '--cell', 'A-short', '--config', 'base', '--dir', d, '--kit-tok', a.kit_tok,
            '--tokenizer', a.tokenizer, '--iterations', str(iterations), '--pass-label', 'test']
    if expected:
        cmd += ['--expected', expected]
    os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, logname), 'w')
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=e)


def wait_file(path, limit=300, proc=None):
    t = time.time()
    while not os.path.exists(path):
        if proc is not None and proc.poll() is not None:
            return False
        if time.time() - t > limit:
            return False
        time.sleep(0.01)
    return True


def wait_mark(d, phase, mark, limit=300):
    t = time.time()
    while time.time() - t < limit:
        if any(r['phase'] == phase and r['mark'] == mark for r in phases(d)):
            return True
        time.sleep(0.01)
    return False


def main():
    ap = argparse.ArgumentParser()
    for k in ('runner', 'kit_tok', 'tokenizer', 'py', 'work'):
        ap.add_argument('--' + k.replace('_', '-'), required=True)
    a = ap.parse_args()
    w = os.path.abspath(a.work)
    os.makedirs(w, exist_ok=False)

    # 1-4, 6: a normal run, go created on ready, under the import probe
    d = os.path.join(w, 'normal')
    p = start(a, d, 300, probe=True)
    ok = wait_file(os.path.join(d, 'ready'), proc=p)
    t_ready = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    open(os.path.join(d, 'go'), 'w').close()
    rc = p.wait(timeout=600)
    probe = open(os.path.join(d, 'import_probe.txt')).read().strip() if os.path.isfile(os.path.join(d, 'import_probe.txt')) else ''
    check('1 cell.pid before importing fastokens', ok and probe.endswith('True'), probe)
    ph = phases(d)
    seq = [(r['phase'], r['mark']) for r in ph]
    mono = [r['mono_ns'] for r in ph]
    so = stdout_marks(os.path.join(d, 'stdout.log'))
    check('2 phases.jsonl order', seq == ORDER and mono == sorted(mono), str(seq))
    check('2 stdout marks equal phases.jsonl', [(x[0], x[1], x[2]) for x in so] == [(r['phase'], r['mark'], r['mono_ns']) for r in ph],
          '{} stdout marks'.format(len(so)))
    at = {(r['phase'], r['mark']): r['mono_ns'] for r in ph}
    ready_ns = int(open(os.path.join(d, 'ready')).read().split()[1])
    check('3 ready between warmup END and measure START',
          at[('warmup', 'END')] <= ready_ns <= at[('measure', 'START')],
          'warmup END {} <= ready {} <= measure START {}'.format(at[('warmup', 'END')], ready_ns, at[('measure', 'START')]))
    m = json.load(open(os.path.join(d, 'measure.json')))
    check('4 go file starts the window', m['go']['via'] == 'file' and m['go']['waited_ms'] < 1000,
          'via={} waited_ms={:.0f}'.format(m['go']['via'], m['go']['waited_ms']))
    ex = json.load(open(os.path.join(d, 'exit.json'))) if os.path.isfile(os.path.join(d, 'exit.json')) else None
    drain = (at[('drain', 'END')] - at[('drain', 'START')]) / 1e9
    check('6 drain lasts CELL_DRAIN_S (default 10 s)', 9.9 <= drain <= 10.5, '{:.3f} s'.format(drain))
    check('6 normal exit: exit.json after the drain, exit code 0',
          rc == 0 and ex is not None and ex['exit_code'] == 0 and ex['end_mono_ns'] >= at[('drain', 'END')],
          'rc={} exit.json={}'.format(rc, bool(ex)))
    ep = {(r['phase'], r['mark']): r['epoch_ns'] for r in phases(d)}
    mt = os.stat(os.path.join(d, 'measure.json')).st_mtime_ns
    check('6 measure.json written between measure END and drain START',
          ep[('measure', 'END')] - 5e6 <= mt <= ep[('drain', 'START')] + 5e6,
          'measure END {} <= mtime {} <= drain START {} (epoch ns)'.format(ep[('measure', 'END')], mt, ep[('drain', 'START')]))
    del t_ready

    # 5: no go file
    d = os.path.join(w, 'no-go')
    p = start(a, d, 50, env={'CELL_DRAIN_S': '0'})
    rc = p.wait(timeout=600)
    ph = {(r['phase'], r['mark']): r['mono_ns'] for r in phases(d)}
    m = json.load(open(os.path.join(d, 'measure.json')))
    gap = (ph[('measure', 'START')] - ph[('warmup', 'END')]) / 1e9
    check('5 no go: starts after CELL_GO_WAIT_S (default 10 s)',
          rc == 0 and m['go']['via'] == 'timeout' and 9.9 <= m['go']['waited_ms'] / 1e3 <= 10.5 and 9.9 <= gap <= 10.6,
          'via={} waited={:.3f} s, warmup END -> measure START {:.3f} s'.format(m['go']['via'], m['go']['waited_ms'] / 1e3, gap))

    # 7: SIGTERM during the measurement
    d = os.path.join(w, 'term-in-measure')
    p = start(a, d, 10 ** 6)
    wait_file(os.path.join(d, 'ready'), proc=p)
    open(os.path.join(d, 'go'), 'w').close()
    wait_mark(d, 'measure', 'START')
    time.sleep(1)
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=60)
    check('7 SIGTERM in measure: no measure.json, no exit.json',
          rc != 0 and not os.path.exists(os.path.join(d, 'measure.json')) and not os.path.exists(os.path.join(d, 'exit.json')),
          'rc={}'.format(rc))

    # 8: SIGKILL during the drain
    d = os.path.join(w, 'kill-in-drain')
    p = start(a, d, 50)
    wait_file(os.path.join(d, 'ready'), proc=p)
    open(os.path.join(d, 'go'), 'w').close()
    wait_mark(d, 'drain', 'START')
    time.sleep(1)
    p.send_signal(signal.SIGKILL)
    rc = p.wait(timeout=60)
    check('8 SIGKILL in drain: measure.json present, exit.json absent',
          rc != 0 and os.path.exists(os.path.join(d, 'measure.json')) and not os.path.exists(os.path.join(d, 'exit.json')),
          'rc={}'.format(rc))

    # 9: a wrong expected digest
    d = os.path.join(w, 'bad-expected')
    bad = os.path.join(w, 'bad-expected.json')
    with open(bad, 'w') as f:
        json.dump({'inputs': {'short': {'input_sha256': '0' * 64, 'ids_digest': '0' * 32, 'tokens_per_iteration': 1}}}, f)
    p = start(a, d, 50, expected=bad)
    rc = p.wait(timeout=600)
    log = open(os.path.join(d, 'stdout.log')).read()
    check('9 wrong expected digest: stops before ready, no exit.json',
          rc != 0 and not os.path.exists(os.path.join(d, 'ready')) and not os.path.exists(os.path.join(d, 'exit.json'))
          and 'differ from' in log, 'rc={}; {}'.format(rc, log.strip().splitlines()[-1][:160]))

    # 10: a used directory
    d = os.path.join(w, 'normal')
    p = start(a, d, 50, logname='stdout-reuse.log')
    rc = p.wait(timeout=60)
    log = open(os.path.join(d, 'stdout-reuse.log')).read()
    check('10 a used directory is refused', rc != 0 and 'was used before' in log, 'rc={}'.format(rc))

    bad_n = sum(1 for _n, ok, _d in results if not ok)
    print('{} checks, {} failed'.format(len(results), bad_n))
    with open(os.path.join(w, 'contract-results.json'), 'w') as f:
        json.dump([dict(check=n, ok=ok, detail=dt) for n, ok, dt in results], f, indent=1)
    return 1 if bad_n else 0


if __name__ == '__main__':
    sys.exit(main())
