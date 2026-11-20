#!/usr/bin/env python3
"""Delete from core-master the items a dead_scan.py report lists as unused (functions,
methods, constants, statics, structs, enums, traits, type aliases); fields and variants are
left to be removed by hand, guided by the compiler. Appends what it deleted (with the text) to
.build/dead-applied.jsonl.

  python3 scripts/dead_apply.py REPORT
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rs_items import item_end, attached_start  # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rep = sys.argv[1]
todo = {}
for line in open(rep):
    if line.startswith('#') or '\t' not in line:
        continue
    loc, code, msg = line.rstrip('\n').split('\t')
    if code != 'dead_code' or re.search(r'\b(field|fields|variant|variants)\b', msg):
        continue
    f, ln = loc.rsplit(':', 1)
    todo.setdefault(f, set()).add(int(ln))
os.makedirs(os.path.join(R, '.build'), exist_ok=True)
log = open(os.path.join(R, '.build/dead-applied.jsonl'), 'a')
for f, lines_ in todo.items():
    p = os.path.join(R, 'core-master', f)
    L = open(p).read().split('\n')
    ranges = []
    for ln in sorted(lines_):
        i = ln - 1
        # the header line is the span line; for a constant or function, that line itself
        a = attached_start(L, i)
        b = item_end(L, i)
        ranges.append((a, b, L[i].strip()[:100]))
    # merge overlaps, delete from the bottom
    ranges.sort()
    merged = []
    for a, b, h in ranges:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]), merged[-1][2] + ' + ' + h)
        else:
            merged.append((a, b, h))
    for a, b, h in reversed(merged):
        log.write(json.dumps(dict(file=f, header=h, lines=b - a + 1, text='\n'.join(L[a:b + 1])), ensure_ascii=False) + '\n')
        # also drop one blank line left behind
        if b + 1 < len(L) and L[b + 1].strip() == '' and (a == 0 or L[a - 1].strip() == ''):
            b += 1
        del L[a:b + 1]
    t = '\n'.join(L)
    t = re.sub(r'\nimpl(<[^>{}]*>)? [A-Za-z_<>, \']+ \{\s*\n\}\n', '\n', t)
    open(p, 'w').write(t)
    print(f, len(merged), 'items deleted')
