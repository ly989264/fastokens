#!/usr/bin/env bash
# perf annotate on a cell's hottest symbols, from its flame pass (README section 8, step 3).
#
#   bash postprocess/annotate.sh RESULTS/<id>/flame [--top 5] [--symbol NAME ...]
#
# Without --symbol it takes the --top symbols with the most self samples in fastokens
# (_native*.so), the segcells program or libc. With --symbol, the names exactly as
# `perf report` prints them. Run it on the machine that recorded: perf reads the
# binaries and their debug info from there. Writes <flame dir>/annotate/: one
# <n>.txt per symbol (perf annotate --stdio) and index.md with each symbol's share and its
# hottest instructions.
set -euo pipefail
export LC_ALL=C
DIR=${1:-}; shift || true
TOP=5; SYMS=()
while [ $# -gt 0 ]; do
  case $1 in
    --top) TOP=$2; shift 2;;
    --symbol) SYMS+=("$2"); shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$DIR" ] && [ -s "$DIR/perf.data" ] || { sed -n '2,11p' "$0" >&2; echo "no perf.data in ${DIR:-?}" >&2; exit 2; }
command -v perf >/dev/null || { echo "perf not found" >&2; exit 2; }
OUT="$DIR/annotate"
mkdir -p "$OUT"
DEMANGLE=cat
if command -v c++filt >/dev/null && [ "$(echo _RNvCs1234_7mycrate3foo | c++filt)" != _RNvCs1234_7mycrate3foo ]; then DEMANGLE=c++filt; fi
perf report -i "$DIR/perf.data" --no-children --sort dso,symbol --call-graph none --stdio 2> "$OUT/report.log" > "$OUT/report.txt" || true
if [ "${#SYMS[@]}" = 0 ]; then
  mapfile -t SYMS < <(awk '/^ +[0-9.]+%/ && ($2 ~ /_native|segcells|libc/) {sub(/^ +[0-9.]+% +[^ ]+ +\[[.k]\] /, ""); sub(/  .*$/, ""); sub(/[ \t]+$/, ""); print}' \
    "$OUT/report.txt" | head -n "$TOP")
fi
[ "${#SYMS[@]}" -ge 1 ] || { echo "no fastokens, segcells or libc symbol in $OUT/report.txt" >&2; exit 1; }
{
  echo "# perf annotate：$(basename "$(dirname "$DIR")")"
  echo
  echo "每个符号的自身样本份额取自 \`perf report --no-children\`；最热的指令取自 \`perf annotate\` 的百分比列。"
  echo
} > "$OUT/index.md"
n=0
for s in "${SYMS[@]}"; do
  n=$((n + 1))
  f=$(printf '%s/%02d.txt' "$OUT" "$n")
  perf annotate -i "$DIR/perf.data" --stdio --symbol="$s" 2> "$f.log" > "$f" || true
  share=$(grep -F -- "$s" "$OUT/report.txt" | head -1 | awk '{print $1}')
  {
    echo "## $(printf '%02d' "$n") $(echo "$s" | $DEMANGLE)"
    echo
    echo "自身样本 ${share:-?}；全文 \`$(basename "$f")\`。最热的 10 条指令："
    echo
    echo '```'
    grep -E '^ +[0-9]+\.[0-9]+ +:' "$f" | sort -t: -k1,1 -rn | head -10 || echo '(perf annotate 没有给出指令级百分比，见日志)'
    echo '```'
    echo
  } >> "$OUT/index.md"
done
echo "$OUT/index.md"
