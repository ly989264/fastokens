#!/usr/bin/env python3
"""Regenerate <prog>/src/core of the six programs from core-master.

  python3 scripts/sync_core.py [--check] [PROG ...]      (default: all six)

core-master is the library every program copies. Each program's src/core is core-master with
the benchmark hooks in src/lib.rs that the program's driver does not call removed:

  b-split     keeps __bench_identity_segments
  d-tokenize  keeps __bench_identity_segments and __bench_scan_text_segment
  d-prod      keeps neither (the Python binding calls the public API)
  f-main      keeps neither
  a-result    keeps __bench_identity_segments; adds core-extra/a-result/post_processors.bench.rs
              (the A-result hook, appended to src/post_processors.rs) and its re-export in src/lib.rs
  c-hits      keeps __bench_identity_segments; adds core-extra/c-hits/segment_cache.rs (the segment
              cache, cut to the hit path) and its module and re-exports in src/lib.rs

Edit the shared library in core-master/ and the code only a-result or c-hits has in core-extra/.

--check only compares and exits 1 when a program's src/core differs from what core-master gives.
"""
import argparse
import filecmp
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rs_items import attached_start, item_end  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = ('__bench_scan_text_segment', '__bench_identity_segments')
KEEP = {
    'b-split': {'__bench_identity_segments'},
    'd-tokenize': {'__bench_identity_segments', '__bench_scan_text_segment'},
    'd-prod': set(),
    'f-main': set(),
    'a-result': {'__bench_identity_segments'},
    'c-hits': {'__bench_identity_segments'},
}
# lib.rs lines the extra code needs: (text in core-master, replacement)
LIB_EXTRA = {
    'a-result': ('pub mod tiktoken;\n', '''pub mod tiktoken;

#[doc(hidden)]
pub use self::post_processors::bench::__bench_result_arrays;
'''),
    'c-hits': ('pub mod pre_tokenizers;\npub mod tiktoken;\n', '''pub mod pre_tokenizers;
mod segment_cache;
pub mod tiktoken;

pub use self::segment_cache::SegmentCacheStats;
#[doc(hidden)]
pub use self::segment_cache::bench::{
    __bench_segcache_hit, __bench_segcache_insert, __bench_segcache_key, __bench_segcache_new,
    __bench_segcache_stats, BenchSegmentCache,
};
'''),
}


def strip_hooks(text, keep):
    lines = text.split('\n')
    for name in HOOKS:
        if name in keep:
            continue
        hdr = [i for i, l in enumerate(lines) if re.match(rf'^pub fn {name}\b', l)]
        if len(hdr) != 1:
            raise SystemExit(f'core-master/src/lib.rs: expected one `pub fn {name}`, found {len(hdr)}')
        a, b = attached_start(lines, hdr[0]), item_end(lines, hdr[0])
        # drop the blank line that separated the hook from the item before it
        if a > 0 and lines[a - 1].strip() == '':
            a -= 1
        del lines[a:b + 1]
    return '\n'.join(lines)


def build(prog, out):
    src = os.path.join(ROOT, 'core-master')
    # core-master/.cargo is for building core-master on its own; a program's .cargo is at src/
    shutil.copytree(src, out, ignore=shutil.ignore_patterns('target', '.DS_Store', '.cargo'))
    lib = os.path.join(out, 'src', 'lib.rs')
    with open(lib) as f:
        text = f.read()
    text = strip_hooks(text, KEEP[prog])
    if prog in LIB_EXTRA:
        old, new = LIB_EXTRA[prog]
        if text.count(old) != 1:
            raise SystemExit(f'core-master/src/lib.rs: expected one {old!r}')
        text = text.replace(old, new)
    with open(lib, 'w') as f:
        f.write(text)
    extra = os.path.join(ROOT, 'core-extra', prog)
    if prog == 'a-result':
        pp = os.path.join(out, 'src', 'post_processors.rs')
        with open(pp) as f:
            base = f.read()
        with open(os.path.join(extra, 'post_processors.bench.rs')) as f:
            block = f.read()
        with open(pp, 'w') as f:
            f.write(base.rstrip('\n') + '\n\n' + block)
    elif prog == 'c-hits':
        shutil.copyfile(os.path.join(extra, 'segment_cache.rs'), os.path.join(out, 'src', 'segment_cache.rs'))


def same_tree(a, b):
    cmp = filecmp.dircmp(a, b, ignore=['.DS_Store', 'target', '.cargo'])
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    if filecmp.cmpfiles(a, b, cmp.common_files, shallow=False)[1:] != ([], []):
        return False
    return all(same_tree(os.path.join(a, d), os.path.join(b, d)) for d in cmp.common_dirs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true', help='compare only, do not write')
    ap.add_argument('progs', nargs='*', default=list(KEEP))
    args = ap.parse_args()
    bad = 0
    for prog in args.progs:
        if prog not in KEEP:
            raise SystemExit(f'unknown program {prog!r}; one of {", ".join(KEEP)}')
        dst = os.path.join(ROOT, prog, 'src', 'core')
        with tempfile.TemporaryDirectory() as tmp:
            new = os.path.join(tmp, 'core')
            build(prog, new)
            same = os.path.isdir(dst) and same_tree(new, dst)
            if args.check:
                print(f'{prog}: src/core {"matches" if same else "DIFFERS from"} core-master')
                bad += not same
            elif same:
                print(f'{prog}: src/core already up to date')
            else:
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(new, dst)
                print(f'{prog}: src/core regenerated from core-master')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
