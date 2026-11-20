"""d-prod: a whole Python encode of fastokens 0.3.4 + segment cache (22979b9), cache off,
pool off, one process: D-prod of the T21 cell kit as a standalone program (target A+B+D,
the miss path as a whole in production shape).

  d_prod.py list
  d_prod.py run       --cell D-prod --config seg-off-t46 --dir D --kit-tok DIR --tokenizer F
                      [--expected F] --iterations N [--pass-label L]
  d_prod.py calibrate --cell D-prod --config seg-off-t46 --dir D --kit-tok DIR --tokenizer F
  d_prod.py bench     [--data DIR] [--prompts F] [--tokenizer F] [--expected F] [--passes N] [--out F]

The measured loop: `for s in units: enc(s)` (enc = Tokenizer.encode of this program's
own extension module _native, the result dropped). The warm-up encodes every unit once
and reads its .ids (the ids digest).

list/run/calibrate follow the cell kit's CONTRACT.zh-CN.md (the file contract); capture_cells.sh
runs this program as a bin cell through segcells/<arch>/segcells, which execs python3.11 (or
$T46_PYTHON). bench runs straight through and prints a result table. The extension module is a
copy of the code GLM-5.2 runs (COPY_LEDGER); this driver is the cell kit's cell_runner.py cut
to this one cell. Standard library + the extension module; CPython >= 3.9 (measured on 3.11).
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
import sysconfig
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
    # The miss path as a whole in production shape (D with the B scan and A around it).
    ('D-prod', dict(input='prod', pool='off', spin_us=None, op='encode', target='ABD', role='mixed',
                    configs=('seg-off-t46',))),
])
CONFIG_RX = re.compile(r'^seg-off-t46$')   # t46: no segment cache, no other build; -t46 keeps the id apart from the kit's py cell
SPEC_KEYS = ('input', 'pool', 'spin_us', 'op', 'target', 'role')


# --------------------------------------------------------------------------- inputs
# Every generator draws only rng.random() (CPython's Mersenne Twister, the same
# sequence for a seed on every version and platform) and derives integers from it.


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


def make_input(name, rng, added, kit_tok):
    """(units, info). units: a list of str, or for encode_batch a list of lists of str."""
    info = OrderedDict(generator=name, seed=SEED)
    if name == 'prod':
        units = prod_prompts(kit_tok)
        info.update(file=PROMPTS, per_client=PROD_PER_CLIENT, requests=len(units))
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
    if config == 'seg-off-t46':
        return 'segcache', 0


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
    """t46: this program's own extension module (lib/<arch>/_native.abi3.so, a copy of the
    code GLM-5.2 runs), checked against its sha256 file, instead of the full kit's wheel."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg = os.path.join(here, 'lib', platform.machine())
    so = os.path.join(pkg, '_native.abi3.so')
    if not os.path.isfile(so):
        raise SystemExit('missing {} (this program has no build for {})'.format(so, platform.machine()))
    want = open(so + '.sha256').read().split()[0]
    native = sha256_file(so)
    if native != want:
        raise SystemExit('_native sha256 {} is not the one in {}.sha256 ({})'.format(native, so, want))
    sys.path.insert(0, pkg)
    import _native  # noqa: E402  (after cell.pid and the environment, on purpose)
    d = os.path.dirname(os.path.abspath(_native.__file__))
    if d != os.path.abspath(pkg):
        raise SystemExit('_native loaded from {}, expected {}'.format(d, pkg))
    bid = os.path.join(pkg, 'BUILD_ID.txt')
    loaded = OrderedDict(python=sys.version.split()[0], implementation=sys.implementation.name,
                         machine=platform.machine(), fastokens_dir=d, fastokens_version='0.3.4',
                         build=build, native_sha256=native,
                         native_build=open(bid).readline().strip() if os.path.isfile(bid) else None,
                         python_executable=sys.executable, python_version_full=sys.version,
                         python_cc=sysconfig.get_config_var('CC'),
                         python_config_args=sysconfig.get_config_var('CONFIG_ARGS'),
                         driver_sha256=sha256_file(os.path.abspath(__file__)))
    return _native, loaded


def thread_names():
    try:
        names = []
        for t in sorted(os.listdir('/proc/self/task')):
            with open('/proc/self/task/{}/comm'.format(t)) as f:
                names.append(f.read().strip())
        return names
    except OSError:
        return None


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
        encs = [tok.encode(u)]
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


def make_loop(tok, units, op, kept=None):
    if op == 'encode':
        enc = tok.encode

        def loop(n):
            for _ in range(n):
                for s in units:
                    enc(s)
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
        raise SystemExit('unknown cell {} (see: d_prod.py list)'.format(a.cell))
    if not CONFIG_RX.match(a.config):
        raise SystemExit('unknown config {} (this program runs seg-off-t46 only)'.format(a.config))
    spec = CELLS[a.cell]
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
    digest, tokens_per_iter, per_unit, kept = first_pass(tok, units, spec['op'])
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

    ru0 = rusage()
    cpu0 = time.clock_gettime_ns(time.CLOCK_PROCESS_CPUTIME_ID)
    th0 = time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
    m0 = marks.mark('measure', 'START')
    loop(a.iterations)
    m1 = marks.mark('measure', 'END')
    th1 = time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
    cpu1 = time.clock_gettime_ns(time.CLOCK_PROCESS_CPUTIME_ID)
    ru1 = rusage()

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
        calls=calls, items=calls,
        calls_per_iteration=len(kept) if kept is not None else len(units),
        tokens_per_iteration=tokens_per_iter, bytes_per_iteration=info['bytes'],
        tokens=tokens, bytes=info['bytes'] * a.iterations,
        window=window,
        per_token_ns=OrderedDict(wall=wall / tokens, process_cpu=(cpu1 - cpu0) / tokens,
                                 main_thread_cpu=(th1 - th0) / tokens) if tokens else None,
        per_call_ns=OrderedDict(wall=wall / calls, process_cpu=(cpu1 - cpu0) / calls,
                                main_thread_cpu=(th1 - th0) / calls),
        segcache=None,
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


def cmd_list(a):
    """This program's one cell, in the list format of CONTRACT.zh-CN.md section 6, as a bin
    cell: capture_cells.sh starts it through segcells/<arch>/segcells."""
    print('\t'.join(LIST_COLUMNS))
    for name, s in CELLS.items():
        c = s['configs'][0]
        print('\t'.join(str(x) for x in ('{}.{}'.format(name, c), 'bin', '-', name, c, s['input'], s['pool'],
                                         '' if s['spin_us'] is None else s['spin_us'], s['op'],
                                         s['target'], s['role'])))
    return 0


# --------------------------------------------------------------------------- t46: direct run (new code)

def grouped(n):
    return '{:,}'.format(n)


def bench(a):
    """bench: setup, warm-up, timed passes, a result table and a JSON file; no ready/go, no
    drain (not the file contract). The environment, module, tokenizer, input and warm-up are
    the same as in run_cell."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = a.data or os.path.join(os.path.dirname(here), 't46-data')
    prompts = a.prompts or os.path.join(data, PROMPTS_FILE)
    tok_path = a.tokenizer or os.path.join(data, 'tokenizer.json')
    for p in (prompts, tok_path):
        if not os.path.isfile(p):
            raise SystemExit('missing {} (run gen-data/gen_data.sh, or give --data/--prompts/--tokenizer)'.format(p))
    name = next(iter(CELLS))
    spec = CELLS[name]
    ident = '{}.{}'.format(name, spec['configs'][0])
    t_setup = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    build, mib = config_of(spec['configs'][0])
    inherited = set_environment(spec, mib)
    tok_sha = sha256_file(tok_path)
    fastokens, loaded = load_fastokens(None, build)
    tok = fastokens.Tokenizer.from_file(tok_path)
    units = [p for c, _k, p in records(prompts, a.per_client) if c >= 0]
    sha, nbytes = input_sha256(units), input_bytes(units)
    setup_s = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - t_setup) / 1e9

    t_warm = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    digest, tokens_per_iter, per_unit, kept = first_pass(tok, units, spec['op'])
    gc.collect()
    warm_s = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - t_warm) / 1e9

    ref = None
    if a.expected and os.path.isfile(a.expected):
        ref = json.load(open(a.expected)).get('inputs', {}).get(spec['input'])
    # the reference holds for the same input and GLM-5.2's own tokenizer.json only
    same_input = bool(ref) and ref.get('input_sha256') == sha and tok_sha == TOKENIZER_SHA256

    def check(k, v):
        return (ref.get(k) == v) if same_input else None
    checks = OrderedDict(input_sha256=check('input_sha256', sha), ids_digest=check('ids_digest', digest),
                         tokens_per_iteration=check('tokens_per_iteration', tokens_per_iter))

    loop = make_loop(tok, units, spec['op'], kept)
    calls = len(kept) if kept is not None else len(units)
    times = []
    t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    while True:
        p0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        loop(1)
        times.append(time.clock_gettime_ns(time.CLOCK_MONOTONIC) - p0)
        if a.passes:
            if len(times) >= a.passes:
                break
        elif len(times) >= 5 and time.clock_gettime_ns(time.CLOCK_MONOTONIC) - t0 >= 10e9:
            break
    s = sorted(times)
    n = len(s)
    median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    per = (lambda x: median / x if x else None)
    threads = thread_names()
    res = OrderedDict(
        format='t46-bench', version=1, program='d-prod', id=ident, measures='经 Python 的整条编码（段缓存关，目标 A+B+D）',
        input=OrderedDict(name=spec['input'], sha256=sha, prompts=prompts, tokenizer=tok_path,
                          tokenizer_sha256=tok_sha, units=len(units), bytes=nbytes, calls_per_pass=calls,
                          tokens_per_pass=tokens_per_iter),
        first_pass=OrderedDict(ids_digest=digest, tokens=tokens_per_iter),
        matches_original=checks, reference=a.expected,
        passes=n, pass_ns=times, pass_ns_median=median, pass_ns_min=s[0], pass_ns_max=s[-1],
        throughput=OrderedDict(mb_per_s=nbytes / median * 1e3, mtokens_per_s=tokens_per_iter / median * 1e3),
        per_unit_ns=OrderedDict(token=per(tokens_per_iter), byte=per(nbytes), call=per(calls)),
        setup_s=setup_s, warmup_s=warm_s, loaded=loaded,
        env=OrderedDict((k, os.environ.get(k)) for k in FASTOKENS_VARS + ('LD_PRELOAD', 'PYTHONPATH',
                                                                         'PYTHONHASHSEED', 'T46_PYTHON')),
        env_replaced=inherited, threads=threads,
        affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        hostname=socket.gethostname())
    write_json(a.out, res)

    def yes(v):
        return '一致' if v is True else '不一致' if v is False else '无参考值'

    def ms(x):
        return '{:.3f} ms'.format(x / 1e6)
    print('d-prod 直接运行结果（D-prod：经 Python 的整条编码（段缓存关，目标 A+B+D）；fastokens 0.3.4+segcache 22979b9 的拷贝）')
    print('  程序      lib/{}/_native.abi3.so，sha256 {}…；Python {}（{}）'.format(
        platform.machine(), loaded['native_sha256'][:12], loaded['python'], sys.executable))
    print('  输入      {}，sha256 {}…（{}）'.format(spec['input'], sha[:12], prompts))
    print('  分词器    sha256 {}…（{}）'.format(tok_sha[:12], tok_path))
    print('  规模      {} 条请求，{} 字节，每遍 {} 次调用，{} 个 token'.format(
        grouped(len(units)), grouped(nbytes), grouped(calls), grouped(tokens_per_iter)))
    print('  每遍时间  中位数 {}，最小 {}，最大 {}（{} 遍，另有预热 1 遍）'.format(ms(median), ms(s[0]), ms(s[-1]), n))
    print('  吞吐      {:.1f} MB/s，{:.2f} 百万 token/s'.format(nbytes / median * 1e3, tokens_per_iter / median * 1e3))
    print('  每单位    {:.3f} ns/token，{:.4f} ns/字节，{:.1f} µs/调用'.format(
        median / max(tokens_per_iter, 1), median / max(nbytes, 1), median / max(calls, 1) / 1e3))
    print('  结果核对  ids_digest {}…：{}；token 数：{}；input.sha256：{}（与原程序比，参照 {}）'.format(
        digest[:12], yes(checks['ids_digest']), yes(checks['tokens_per_iteration']),
        yes(checks['input_sha256']), a.expected or '无'))
    print('  JSON      {}'.format(a.out))
    if sys.version_info[:2] != (3, 11):
        print('  注意      5% 保真门限只在 Python 3.11 上验证过；本次是 {}，测到的工作内容不同'
              '（3.9 有 UTF-8 复制，3.12 起小整数不写引用计数）'.format(sys.version.split()[0]))
    return 0


PROMPTS_FILE = os.path.basename(PROMPTS)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list')
    p.add_argument('--all', action='store_true', help='the same one cell (kept for the contract)')
    for name in ('run', 'calibrate'):
        p = sub.add_parser(name)
        p.add_argument('--cell', required=True)
        p.add_argument('--config', required=True, help='seg-off-t46')
        p.add_argument('--dir', required=True, help='a new directory for this one run')
        p.add_argument('--kit-tok', required=True, help='dist-034-cpu-kit/kit-tok, after setup.sh and gen_workload.sh')
        p.add_argument('--tokenizer', required=True, help="GLM-5.2's tokenizer.json")
        p.add_argument('--expected', default=os.path.join(here, 'expected.json'),
                       help='input sha256 and ids digests to check (default: the one of this program)')
        if name == 'run':
            p.add_argument('--iterations', type=int, required=True, help='passes over the input (from the plan)')
            p.add_argument('--pass-label', default='pass1')
    p = sub.add_parser('bench', help='run straight through: setup, warm-up, timed passes, a result table and JSON')
    p.add_argument('--data', help="gen-data's output directory (default: t46-data next to this program's directory)")
    p.add_argument('--prompts', help="a rendered-prompts file instead of DATA's")
    p.add_argument('--tokenizer', help="a tokenizer.json with GLM-5.2's configuration instead of DATA's")
    p.add_argument('--expected', default=os.path.join(here, 'expected.json'),
                   help="the original program's results to compare with (default: this program's)")
    p.add_argument('--passes', type=int, help='timed passes (default: at least 5 and at least 10 seconds)')
    p.add_argument('--out', default='d-prod.bench.json', help='where to write the JSON result')
    p.add_argument('--per-client', type=int, default=PROD_PER_CLIENT, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.cmd == 'list':
        return cmd_list(a)
    if a.cmd == 'bench':
        return bench(a)
    return run_cell(a, a.cmd)


if __name__ == '__main__':
    sys.exit(main())
