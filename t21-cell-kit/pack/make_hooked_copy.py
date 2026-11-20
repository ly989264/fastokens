#!/usr/bin/env python3
"""A test copy of capture_cells.sh whose two top-down hooks run perf stat with software
events (a container has no hardware PMU): it tests the hook plumbing and compare.py's
reading of agent/ files, as a collecting agent would fill them in. Not shipped.
  python3 make_hooked_copy.py capture_cells.sh capture_cells.hooked.sh"""
import sys
src = open(sys.argv[1]).read()
old_a = "topdown_attach() {\n  :\n}"
new_a = '''topdown_attach() {
  perf stat -x, -e task-clock,cpu-clock,context-switches,page-faults -p "$1" -o "$2/agent/counts.csv" &
  echo $! > "$2/agent/.stat.pid"
  sleep 0.3
}'''
old_d = "topdown_detach() {\n  :\n}"
new_d = '''topdown_detach() {
  kill -INT "$(cat "$2/agent/.stat.pid")" 2>/dev/null || true
  wait "$(cat "$2/agent/.stat.pid")" 2>/dev/null || true
}'''
assert src.count(old_a) == 1 and src.count(old_d) == 1
open(sys.argv[2], 'w').write(src.replace(old_a, new_a).replace(old_d, new_d))
