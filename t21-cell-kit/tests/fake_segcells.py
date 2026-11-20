#!/usr/bin/env python3
"""A stand-in for segcells/<arch>/segcells, only for testing capture_cells.sh's bin-cell
path before the real binaries arrive. It follows CONTRACT.zh-CN.md with a busy loop as
its "measurement" (no fastokens, no tokenizer work) and reports made-up token counts.
Not shipped; its numbers mean nothing."""
import argparse
import hashlib
import json
import os
import resource
import socket
import sys
import time


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.time_ns()


def put(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(path + '.tmp', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sub', choices=['run', 'calibrate'])
    for k in ('cell', 'config', 'dir', 'kit-tok', 'tokenizer', 'expected'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--mode', required=True)
    ap.add_argument('--iterations', type=int, default=1)
    ap.add_argument('--pass-label', default='pass1')
    a = ap.parse_args()
    d = a.dir
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, 'cell.pid')):
        sys.exit('used directory')
    with open(os.path.join(d, 'cell.pid'), 'w') as f:
        f.write('%d\n' % os.getpid())
    ident = a.cell + '.' + a.config
    label = 'calibrate' if a.sub == 'calibrate' else a.pass_label
    at = {}
    ph = open(os.path.join(d, 'phases.jsonl'), 'a')

    def mark(p, m):
        mono, ep = now()
        ph.write(json.dumps({'mark': m, 'phase': p, 'mono_ns': mono, 'epoch_ns': ep, 'pid': os.getpid(),
                             'cell': ident, 'pass': label}, separators=(',', ':')) + '\n')
        ph.flush()
        print('PHASE %s %s mono_ns=%d epoch_ns=%d cell=%s pass=%s' % (p, m, mono, ep, ident, label), flush=True)
        at.setdefault(p, {})[m] = mono
        return mono

    def work(n):
        x = 0
        for _ in range(n):
            for i in range(20000):
                x += i * i
        return x

    mark('setup', 'START'); mark('setup', 'END')
    mark('warmup', 'START'); work(1); mark('warmup', 'END')
    tok_iter, digest, sha = 1000, hashlib.blake2b(b'fake', digest_size=16).hexdigest(), hashlib.sha256(b'fake').hexdigest()
    if a.sub == 'calibrate':
        t0 = time.perf_counter(); n = 0
        while time.perf_counter() - t0 < 3:
            work(1); n += 1
        put(os.path.join(d, 'calibrate.json'), dict(format='fastokens-cell-calibrate', version=1, id=ident, cell=a.cell,
            config=a.config, per_iteration_s=(time.perf_counter() - t0) / n, iterations_timed=n, setup_s=0, warmup_s=0,
            tokens_per_iteration=tok_iter, input_sha256=sha, ids_digest=digest, loaded={'machine': os.uname().machine}))
        return 0
    with open(os.path.join(d, 'ready'), 'w') as f:
        f.write('%d %d\n' % (os.getpid(), now()[0]))
    print('READY pid=%d cell=%s pass=%s' % (os.getpid(), ident, label), flush=True)
    t = now()[0]; lim = t + int(float(os.environ.get('CELL_GO_WAIT_S', '10')) * 1e9)
    while not os.path.exists(os.path.join(d, 'go')) and now()[0] < lim:
        time.sleep(0.01)
    via = 'file' if os.path.exists(os.path.join(d, 'go')) else 'timeout'
    waited = (now()[0] - t) / 1e6
    print('GO via=%s waited_ms=%.0f cell=%s pass=%s' % (via, waited, ident, label), flush=True)
    c0 = time.clock_gettime_ns(time.CLOCK_PROCESS_CPUTIME_ID); r0 = resource.getrusage(resource.RUSAGE_SELF)
    m0 = mark('measure', 'START'); work(a.iterations); m1 = mark('measure', 'END')
    c1 = time.clock_gettime_ns(time.CLOCK_PROCESS_CPUTIME_ID); r1 = resource.getrusage(resource.RUSAGE_SELF)
    tokens = tok_iter * a.iterations
    w = m1 - m0
    put(os.path.join(d, 'measure.json'), dict(
        format='fastokens-cell-measure', version=1, id=ident, cell=a.cell, config=a.config, **{'pass': label},
        spec=dict(input='fake', pool='off', spin_us=None, op=a.mode, target='E', role='dominant'),
        iterations=a.iterations, tokens_per_iteration=tok_iter, tokens=tokens, bytes_per_iteration=4000,
        bytes=4000 * a.iterations,
        window=dict(start_mono_ns=m0, end_mono_ns=m1, wall_ns=w, process_cpu_ns=c1 - c0, main_thread_cpu_ns=c1 - c0,
                    cpu_cores=(c1 - c0) / w, minflt=r1.ru_minflt - r0.ru_minflt, majflt=0,
                    nvcsw=r1.ru_nvcsw - r0.ru_nvcsw, nivcsw=r1.ru_nivcsw - r0.ru_nivcsw),
        per_token_ns=dict(wall=w / tokens, process_cpu=(c1 - c0) / tokens, main_thread_cpu=(c1 - c0) / tokens),
        segcache=None, first_pass=dict(ids_digest=digest, tokens=tok_iter, checks={'matches_expected': None}),
        input=dict(sha256=sha, bytes=4000, units=1, generator='fake'),
        loaded=dict(machine=os.uname().machine, build='fake', python=None, binary_sha256='fake'),
        threads=dict(total=1, pool_workers=0, names=['segcells']), affinity_cpus=len(os.sched_getaffinity(0)),
        hostname=socket.gethostname(), go=dict(via=via, waited_ms=waited), phases=at))
    mark('drain', 'START')
    end = now()[0] + int(float(os.environ.get('CELL_DRAIN_S', '10')) * 1e9)
    while now()[0] < end:
        pass
    m2 = mark('drain', 'END')
    put(os.path.join(d, 'exit.json'), dict(exit_code=0, id=ident, **{'pass': label}, pid=os.getpid(),
        drain_s=(m2 - at['drain']['START']) / 1e9, end_mono_ns=now()[0], end_epoch_ns=time.time_ns()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
