#!/usr/bin/env bash
# Fold one cell's perf.data into stacks and a flame graph, the way kit-tok/flamegraph.sh
# does it: perf script | stackcollapse-perf.pl | c++filt, then flamegraph.pl.
#
#   bash postprocess/fold.sh --perf-data CELLDIR/flame/perf.data --out-stem CELLDIR/flame/cell \
#        --fg DIST/kit/third_party/FlameGraph [--phases CELLDIR/flame/phases.jsonl] [--title TEXT]
#
# With --phases, only the samples between `measure START` and `measure END` are kept. That
# needs a recording made with `perf record -k CLOCK_MONOTONIC` (the clock cell_runner.py
# writes into phases.jsonl); without it every sample is kept and <out-stem>.window says so.
# Run it on the machine that recorded: perf script reads that machine's binaries and symbols.
# Writes <out-stem>.folded, <out-stem>.svg and <out-stem>.window.
set -euo pipefail
export LC_ALL=C
DATA=''; STEM=''; FG=''; PHASES=''; TITLE=''
while [ $# -gt 0 ]; do
  case $1 in
    --perf-data) DATA=$2; shift 2;;
    --out-stem) STEM=$2; shift 2;;
    --fg) FG=$2; shift 2;;
    --phases) PHASES=$2; shift 2;;
    --title) TITLE=$2; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$DATA" ] && [ -n "$STEM" ] && [ -n "$FG" ] || { sed -n '2,12p' "$0" >&2; exit 2; }
[ -s "$DATA" ] || { echo "no perf data: $DATA" >&2; exit 1; }
for f in stackcollapse-perf.pl flamegraph.pl; do
  [ -f "$FG/$f" ] || { echo "missing $FG/$f" >&2; exit 1; }
done
DEMANGLE=cat
if command -v c++filt >/dev/null && [ "$(echo _RNvCs1234_7mycrate3foo | c++filt)" != _RNvCs1234_7mycrate3foo ]; then
  DEMANGLE=c++filt
fi
TIME=()
if [ -n "$PHASES" ]; then
  # measure START/END from the cell's own marks, as perf --time seconds.nanoseconds
  WIN=$(python3 - "$PHASES" <<'PY'
import json, sys
at = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get('phase') == 'measure':
        at[r['mark']] = r['mono_ns']
if 'START' not in at or 'END' not in at:
    sys.exit('no measure START/END in ' + sys.argv[1])
f = lambda ns: '{}.{:09d}'.format(ns // 10**9, ns % 10**9)
print('{},{}'.format(f(at['START']), f(at['END'])))
PY
)
  if perf evlist -v -i "$DATA" 2>/dev/null | grep -Eq 'use_clockid: 1' && \
     perf evlist -v -i "$DATA" 2>/dev/null | grep -Eq 'clockid: 1([^0-9]|$)'; then
    TIME=(--time "$WIN")
    echo "measure window $WIN (CLOCK_MONOTONIC); samples outside it dropped" > "$STEM.window"
  else
    echo "recorded without -k CLOCK_MONOTONIC: every sample kept (go wait and drain included)" > "$STEM.window"
  fi
else
  echo "no --phases: every sample kept" > "$STEM.window"
fi
perf script -i "$DATA" ${TIME[@]+"${TIME[@]}"} 2> "$STEM.script.log" | perl "$FG/stackcollapse-perf.pl" | $DEMANGLE > "$STEM.folded"
[ -s "$STEM.folded" ] || { echo "no stacks folded from $DATA (see $STEM.script.log)" >&2; exit 1; }
perl "$FG/flamegraph.pl" --title "${TITLE:-fastokens cell}" --width 1600 "$STEM.folded" > "$STEM.svg"
echo "$STEM.folded ($(wc -l < "$STEM.folded") stacks), $STEM.svg; $(cat "$STEM.window")"
