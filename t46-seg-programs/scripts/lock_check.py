#!/usr/bin/env python3
"""After `build_prog.sh <prog> <arch> prune-lock`: every package left in the pruned Cargo.lock must
have a version the reference lock has (pruning may only drop entries, never change versions).

  python3 scripts/lock_check.py REFERENCE_LOCK PRUNED_LOCK
  e.g. git show HEAD:./d-prod/src/Cargo.lock > /tmp/ref.lock
       python3 scripts/lock_check.py /tmp/ref.lock d-prod/src/Cargo.lock
"""
import re
import sys

LOCAL = ('t46-core', 'b-split', 'd-tokenize', 't46-native')   # the workspace's own packages


def packages(path):
    out = {}
    for m in re.finditer(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', open(path).read()):
        out.setdefault(m.group(1), set()).add(m.group(2))
    return out


ref, new = packages(sys.argv[1]), packages(sys.argv[2])
bad = [(k, v, ref.get(k)) for k, v in new.items() if k not in LOCAL and not v <= ref.get(k, set())]
print(f'{len(new)} packages in the pruned lock; {len(bad)} with a version not in the reference lock')
for b in bad:
    print('  MISMATCH', b)
sys.exit(1 if bad else 0)
