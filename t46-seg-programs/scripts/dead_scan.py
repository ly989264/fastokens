#!/usr/bin/env python3
"""Find the items of core-master that nothing reachable from the public API uses.

  python3 scripts/dead_scan.py > dead.txt        (then: python3 scripts/dead_apply.py dead.txt)

Makes an analysis copy of core-master in .build/analysis/ where every `pub` item becomes
`pub(crate)` except the API the drivers and the Python binding call (API below), builds it in
the build image with JSON diagnostics, and prints the dead_code / unused findings as
`file:line<TAB>code<TAB>message`. core-master itself keeps its visibility; deletions are made
there by hand or by dead_apply.py. Crates come from the fetch_crates.sh volume (offline).
Environment: ARCH (default aarch64), IMAGE_AARCH64 / IMAGE_X86_64, CARGO_REGISTRY_VOLUME,
TARGET_VOLUME_PREFIX (as for build_prog.sh).
"""
import json
import os
import re
import shutil
import subprocess
import sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.environ.get('ARCH', 'aarch64')
SRC = os.path.join(R, 'core-master')
DST = os.path.join(R, '.build/analysis/core')
# lines (regex on the stripped line) whose `pub` stays: the API
API = [
    r'^pub struct Tokenizer \{', r'^pub struct TokenizerOptions', r'^pub enum AddedTokenPolicy',
    r'^pub enum Error', r'^pub fn __bench_(identity_segments|scan_text_segment)', r'^pub fn from_json_with_options', r'^pub fn encode_unpadded',
    r'^pub fn vocab_size\(&self\)', r'^pub mod (added_tokens|post_processors|pre_tokenizers)\b',
    r'^pub enum Segment', r'^pub trait Encoding', r'^pub struct ProcessedEncoding', r'^pub (ids|type_ids|special_tokens_mask):',
    r'^pub struct Pcre2Limits', r'^pub (match_limit|depth_limit|heap_limit|max_jit_stack_size):',
    r'^pub use self::split::Pcre2Limits', r'^pub use self::\{',
]
API = [re.compile(p) for p in API]

if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('target', '*.md'))
for root, _, files in os.walk(os.path.join(DST, 'src')):
    for fn in files:
        if not fn.endswith('.rs'):
            continue
        p = os.path.join(root, fn)
        out = []
        for line in open(p).read().split('\n'):
            s = line.lstrip()
            if s.startswith('pub ') and not any(a.search(s) for a in API):
                line = line.replace('pub ', 'pub(crate) ', 1)
            out.append(line)
        open(p, 'w').write('\n'.join(out))
# keep the lib's public re-exports from making things live: narrow the `pub use self::{` block
lib = os.path.join(DST, 'src/lib.rs')
t = open(lib).read().replace('pub use self::{', 'pub(crate) use self::{', 1)
open(lib, 'w').write(t)

plat = ['--platform', 'linux/amd64' if ARCH == 'x86_64' else 'linux/arm64']
image = os.environ.get('IMAGE_X86_64', 't46-build:x86_64') if ARCH == 'x86_64' else os.environ.get('IMAGE_AARCH64', 't46-build:aarch64')
reg = os.environ.get('CARGO_REGISTRY_VOLUME', 't46-cargo-registry')
tgt = os.environ.get('TARGET_VOLUME_PREFIX', 't46-target')
cmd = ['docker', 'run', '--rm', *plat, '--network', 'none', '-v', f'{R}:/r', '-v', f'{reg}:/opt/cargo/registry',
       '-v', f'{tgt}-analysis-{ARCH}:/target', '-e', 'CARGO_TARGET_DIR=/target', '-e', 'RUSTUP_TOOLCHAIN=1.98.1',
       image, 'bash', '-c',
       'cd /r/.build/analysis/core && cp /r/d-tokenize/src/Cargo.lock . && '
       'touch src/lib.rs; cargo build --release --offline --message-format=json 2>/dev/null']
p = subprocess.run(cmd, capture_output=True, text=True)
found = []
errors = []
for line in p.stdout.split('\n'):
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get('reason') != 'compiler-message':
        continue
    msg = m['message']
    code = (msg.get('code') or {}).get('code')
    if msg['level'] == 'error':
        errors.append(msg['rendered'])
        continue
    if code not in ('dead_code', 'unused_imports', 'unused_variables', 'unused_mut', 'unused_assignments'):
        continue
    for sp in msg['spans']:
        if sp['is_primary']:
            f = sp['file_name'].replace('/r/.build/analysis/core/', '')
            found.append((f, sp['line_start'], code, msg['message']))
for e in errors[:5]:
    print('ERROR', e[:600])
for f, l, c, m in sorted(set(found)):
    print(f'{f}:{l}\t{c}\t{m}')
print(f'# {len(set(found))} findings', file=sys.stderr)
