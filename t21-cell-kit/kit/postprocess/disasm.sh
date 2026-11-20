#!/usr/bin/env bash
# The same functions disassembled from both architectures' wheels, side by side:
# instruction count, vector width, atomic instructions, calls (README section 8, step 3).
#
#   bash postprocess/disasm.sh --kit /data/perf/dist-034-cpu-kit --function 'SegmentCache>::get$' \
#        [--function REGEX ...] [--build segcache|base] [--out DIR]
#
# --function is a Python regex on the demangled name, e.g. 'SegmentCache>::get$',
# 'split_with_opt$', 'PyTokenizer>::single_encoding$', 'from_ids$', 'Bpe>::probe_emit'.
# Inlined code is part of the function it was inlined into, so name the physical function
# the flame graph shows. --build defaults to segcache (the wheel the gap is about).
#
# It needs, for each architecture, an objdump that reads that architecture: llvm-objdump
# or a multi-target GNU objdump reads both; a native GNU objdump reads its own (then run
# it on each machine). Set OBJDUMP to choose one. Also nm and a demangler that knows Rust
# v0 names (c++filt from binutils >= 2.36, llvm-cxxfilt, or rustfilt). Writes DIR (default
# ./disasm-<time>/): <arch>/<n>.s and disasm.md. Reads only the wheels; changes nothing.
set -euo pipefail
export LC_ALL=C
KIT=''; BUILD=segcache; OUT=''; FUNCS=()
while [ $# -gt 0 ]; do
  case $1 in
    --kit) KIT=$2; shift 2;;
    --function) FUNCS+=("$2"); shift 2;;
    --build) BUILD=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$KIT" ] && [ "${#FUNCS[@]}" -ge 1 ] || { sed -n '2,17p' "$0" >&2; exit 2; }
[ -n "$OUT" ] || OUT="$PWD/disasm-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python3 - "$KIT" "$BUILD" "$OUT" "${FUNCS[@]}" <<'PY'
import glob, os, re, shutil, subprocess, sys, zipfile
kit, build, out, funcs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]

def tool(*names):
    for n in names:
        if n and shutil.which(n):
            return n
    return None

def demangler():
    for d in ('c++filt', 'llvm-cxxfilt', 'rustfilt'):
        if shutil.which(d):
            r = subprocess.run([d], input='_RNvCs1234_7mycrate3foo\n', capture_output=True, text=True)
            if re.match(r'^mycrate.*::foo$', r.stdout.strip()):     # GNU prints mycrate[…]::foo
                return d
    return None

dem = demangler()
nm = tool('llvm-nm', 'nm')
if not dem or not nm:
    sys.exit('need nm and a demangler for Rust v0 names (c++filt >= 2.36, llvm-cxxfilt or rustfilt)')
objdumps = [x for x in (os.environ.get('OBJDUMP'), 'llvm-objdump', 'objdump', 'aarch64-linux-gnu-objdump',
                        'x86_64-linux-gnu-objdump') if x and shutil.which(x)]
INSN = re.compile(r'^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2,8}\s+)*(\S.*)$')
ATOM_ARM = re.compile(r'^(ldx|stx|ldax|stlx|cas|ldadd|ldclr|ldeor|ldset|ldsmax|ldsmin|ldumax|ldumin|swp|ldar|stlr|ldapr)', re.I)

def disassemble(so, lo, hi):
    for t in objdumps:
        r = subprocess.run([t, '-d', '--no-show-raw-insn', '--start-address=0x%x' % lo, '--stop-address=0x%x' % hi, so],
                           capture_output=True, text=True)
        ins = [m.group(1).split('//')[0].split('#')[0].strip() for m in map(INSN.match, r.stdout.splitlines()) if m]
        ins = [i for i in ins if i and not i.startswith('<')]
        if r.returncode == 0 and ins and not any('(bad)' in i or 'unknown' == i for i in ins[:20]):
            return t, r.stdout, ins
    return None, '', []

def metrics(arch, ins):
    m = dict(n=len(ins), v128=0, v256=0, v512=0, sve=0, atomic=0, call=0)
    for i in ins:
        mn = i.split()[0].lower() if i.split() else ''
        if arch == 'aarch64':
            if re.search(r'\bz\d+\.', i) or re.search(r'\bp\d+/[zm]', i):
                m['sve'] += 1
            elif re.search(r'\bv\d+\.\d*[bhsd]\b|\bq\d+\b', i):
                m['v128'] += 1
            if ATOM_ARM.match(mn):
                m['atomic'] += 1
            if mn in ('bl', 'blr'):
                m['call'] += 1
        else:
            if 'zmm' in i:
                m['v512'] += 1
            elif 'ymm' in i:
                m['v256'] += 1
            elif 'xmm' in i:
                m['v128'] += 1
            if mn == 'lock' or mn.startswith('lock') or mn in ('xchg', 'cmpxchg', 'cmpxchg8b', 'cmpxchg16b'):
                m['atomic'] += 1
            if mn.startswith('call'):
                m['call'] += 1
    return m

rows, notes = [], []
for arch in ('aarch64', 'x86_64'):
    whl = glob.glob(os.path.join(kit, 'wheels', arch, build, '*.whl'))
    if not whl:
        notes.append('{}：没有找到 wheels/{}/{}/*.whl'.format(arch, arch, build)); continue
    d = os.path.join(out, arch); os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(whl[0]) as z:
        name = next(n for n in z.namelist() if re.search(r'_native.*\.so$', n))
        so = os.path.join(d, os.path.basename(name))
        with open(so, 'wb') as f:
            f.write(z.read(name))
    syms = subprocess.run([nm, '-S', '--defined-only', so], capture_output=True, text=True).stdout.splitlines()
    parsed = []
    for line in syms:
        p = line.split()
        if len(p) >= 4 and p[2] in 'tTwW':
            parsed.append((int(p[0], 16), int(p[1], 16), p[3]))
    names = subprocess.run([dem], input='\n'.join(s for _a, _s, s in parsed) + '\n', capture_output=True, text=True).stdout.splitlines()
    k = 0
    for fx in funcs:
        rx = re.compile(fx)
        hits = [(a, s, mang, dm) for (a, s, mang), dm in zip(parsed, names) if rx.search(re.sub(r'::h[0-9a-f]{16}$', '', dm))]
        if not hits:
            notes.append('{}：没有符合 `{}` 的函数'.format(arch, fx)); continue
        for a, s, mang, dm in hits[:20]:
            k += 1
            t, text, ins = disassemble(so, a, a + s)
            if not t:
                notes.append('{}：`{}` 反汇编失败（没有能读这种架构的 objdump，设 OBJDUMP 或在该架构的机器上运行）'.format(arch, dm[:80]))
                continue
            fn = os.path.join(d, '{:02d}.s'.format(k))
            with open(fn, 'w') as f:
                f.write('# {}\n# {} bytes at 0x{:x}, {}\n'.format(dm, s, a, t) + text)
            rows.append((fx, arch, dm, s, metrics(arch, ins), os.path.relpath(fn, out)))
lines = ['# 两种架构的同一函数（{} 轮子）'.format(build), '',
         '指令数是函数体（含内联进来的代码）的静态指令数，不是执行次数；向量列是用到对应宽度寄存器的指令条数。'
         'aarch64 的 128 位是 NEON，SVE 列是 z/p 寄存器；x86 的 128/256/512 位是 xmm/ymm/zmm。', '',
         '| 函数（正则） | 架构 | 名字 | 字节 | 指令数 | 128 位向量 | 256 位 | 512 位 | SVE | 原子 | 调用 | 文件 |',
         '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for fx, arch, dm, s, m, fn in rows:
    lines.append('| `{}` | {} | `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
        fx, arch, dm[:90].replace('|', '\\|'), s, m['n'], m['v128'], m['v256'], m['v512'], m['sve'], m['atomic'], m['call'], fn))
if notes:
    lines += [''] + ['- ' + n for n in notes]
open(os.path.join(out, 'disasm.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('\nresults: ' + out)
PY
