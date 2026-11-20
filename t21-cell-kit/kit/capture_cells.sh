#!/usr/bin/env bash
# Run this FILE with bash. Do not paste its contents into a terminal line by line.
# One script for both architectures: on ARM run it as  TOK_EXPECT_ARCH=aarch64 bash capture_cells.sh
#
# The whole flow in one command (README section 6):
#   1-5  the checks of the full package's single-thread capture: directories, tokenizer, traffic, perf, a quick kit-tok run
#   6    every cell timed once, iteration counts fixed (plan.json)
#   7    every cell of the list as a new process, pass by pass: counting passes 1-3 (the
#        top-down hooks), then the flame pass (the flame-graph hooks)
#   8    folding, composition check, summary tables
# The list is cell_runner.py's py cells plus the bin cells of segcells/cells.tsv; both
# follow CONTRACT.zh-CN.md and are run the same way. The cells never run perf: everything
# that touches perf is in the two hook pairs below and in step 4.
set -euo pipefail
export LC_ALL=C

# ===========================================================================
# Hooks. Each pair is called around one cell run (CONTRACT.zh-CN.md section 5):
# *_attach PID CELL_DIR after the cell wrote CELL_DIR/ready and before CELL_DIR/go is
# created; it starts the tool in the background and returns once the tool is live.
# *_detach PID CELL_DIR as soon as phases.jsonl shows `measure END`; it stops the tool.
# The cell busy-waits CELL_DRAIN_S (10 s) after END: nothing may be counted then.
# CELL_ID (the cell's id) and CELL_POOL (on/off) are set when the hooks are called.
#
# --- top-down: counting passes pass1..pass<CELL_COUNT_PASSES>. EMPTY: ADD TOP-DOWN HERE.
# Write `perf stat -x,` output (plain, no -I) to CELL_DIR/agent/counts.csv; compare.py
# reads it. Count task-clock, cycles, instructions (x86 also ref-cycles) in every pass,
# plus the top-down event groups (README section 7.2). Example:
#   perf stat -x, -e task-clock,cycles,instructions,... -p "$1" -o "$2/agent/counts.csv" &
#   echo $! > "$2/agent/.stat.pid"; sleep 0.3          # in topdown_attach
#   kill -INT "$(cat "$2/agent/.stat.pid")"; wait "$(cat "$2/agent/.stat.pid")"   # in topdown_detach
topdown_attach() {
  :
}
topdown_detach() {
  :
}
#
# --- flame graph: the flame pass. A WORKING DEFAULT: perf record on the window, the
# stacks the composition check needs (without them no cell can be checked). Set
# CELL_FLAME=0 to skip the flame pass, or replace both functions; a replacement must
# leave CELL_DIR/perf.data (folded by fold.sh) or CELL_DIR/cell.folded (used as it is).
flamegraph_attach() {
  local freq=$FLAME_FREQ
  [ "$CELL_POOL" = on ] && freq=$POOL_FREQ
  perf record -e "$EVENT" -F "$freq" --call-graph dwarf,16384 ${CLOCKID[@]+"${CLOCKID[@]}"} \
    -p "$1" -o "$2/perf.data" 2> "$2/record.log" &
  FLAME_PERF_PID=$!
  printf 'event=%s\nfreq=%s\nclockid=%s\n' "$EVENT" "$freq" "${CLOCKID[*]:-none}" > "$2/record.settings"
  wait_for 30 test -s "$2/perf.data" || true
  sleep 0.5
}
flamegraph_detach() {
  kill -INT "$FLAME_PERF_PID" 2>/dev/null || true
  wait "$FLAME_PERF_PID" || true
}
# ===========================================================================

CELL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The full package sits next to this kit (README section 6.1) unless TOK_KIT_ROOT says otherwise.
KIT_ROOT=${TOK_KIT_ROOT:-$(dirname "$CELL_ROOT")/dist-034-cpu-kit}
EXPECTED_ARCH=${TOK_EXPECT_ARCH:-x86_64}
MODEL_DIR="$KIT_ROOT/models/GLM-5.2-tok"
PYTHON_BIN=python3
COUNT_PASSES=${CELL_COUNT_PASSES:-3}
TARGET_S=${CELL_TARGET_S:-25}
FLAME_FREQ=${CELL_FLAME_FREQ:-499}
READY_LIMIT_S=${CELL_READY_LIMIT_S:-600}
ONLY=${CELL_ONLY:-}
OPTIONAL=${CELL_OPTIONAL:-0}
FLAME=${CELL_FLAME:-1}
# Only for machines without hardware counters (a test container): the event of the
# verification pass instead of cycles. Its numbers are not for analysis.
TEST_EVENT=${CELL_TEST_EVENT:-}

if [ "$#" != 0 ]; then
  echo "Usage: [TOK_EXPECT_ARCH=aarch64] bash $0   (settings: README section 4)" >&2
  exit 2
fi
for v in COUNT_PASSES TARGET_S FLAME_FREQ READY_LIMIT_S OPTIONAL FLAME; do
  [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "$v must be a whole number" >&2; exit 2; }
done
die() { printf '\n[失败] %s\n' "$*" >&2; exit 1; }
stage() { printf '\n========== [%s/8] %s ==========\n' "$1" "$2"; }
run_logged() {
  local logfile=$1
  shift
  printf '日志：%s\n' "$logfile"
  if "$@" > "$logfile" 2>&1; then
    printf '完成。\n'
  else
    local rc=$?
    tail -n 60 "$logfile" >&2
    die "命令失败，退出码 $rc。完整错误见上面的日志；修正后重新运行本脚本。"
  fi
}
idle_check() {
  local ncpu load
  ncpu=$(nproc); load=$(cut -d' ' -f1 /proc/loadavg)
  echo "load (1 min) $load on $ncpu CPUs"
  if awk -v l="$load" -v n="$ncpu" 'BEGIN{exit !(l > 0.1*n)}'; then
    echo "WARNING: machine not idle (1-min load above 10% of the CPUs)"
  fi
  ps -eo pcpu,pid,comm --sort=-pcpu | sed -n '1,6p'
  ps -eo pcpu,comm --sort=-pcpu | awk 'NR>1 && $1>50 {print "WARNING: busy process: " $0}'
}
env_snapshot() {  # env_snapshot FILE
  {
    echo "date: $(date '+%F %T %z')"; echo "host: $(hostname)"; uname -a
    command -v lscpu >/dev/null && lscpu
    command -v free >/dev/null && free -m
    echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)"
    echo "LD_PRELOAD=${LD_PRELOAD:-}"; echo "python: $PY"; echo "model: $MODEL"
    env | grep -E '^(FASTOKENS_|CELL_|TOK_)' || true
    idle_check
  } > "$1" 2>&1
}

stage 1 '检查目录、Python 和系统工具'
[ "$(uname -m)" = "$EXPECTED_ARCH" ] || die "目标架构应为 $EXPECTED_ARCH，当前是 $(uname -m)。ARM 上请用 TOK_EXPECT_ARCH=aarch64 bash $0"
[ -d "$KIT_ROOT/kit-tok" ] || die "完整测试包不存在：$KIT_ROOT/kit-tok（用 TOK_KIT_ROOT 指定）"
for f in cell_runner.py expected.json postprocess/fold.sh postprocess/classify_cell.py \
  postprocess/classify_segments.py postprocess/compare.py; do
  [ -f "$CELL_ROOT/$f" ] || die "附加包缺少：$CELL_ROOT/$f"
done
BIN="$CELL_ROOT/segcells/$EXPECTED_ARCH/segcells"
if [ -f "$CELL_ROOT/segcells/cells.tsv" ]; then
  [ -x "$BIN" ] && [ -f "$BIN.sha256" ] || die "segcells/cells.tsv 在，但缺少 $BIN 或 $BIN.sha256"
  (cd "$(dirname "$BIN")" && sha256sum -c "$(basename "$BIN").sha256") || die "二进制 sha256 不符：$BIN"
else
  BIN=''
  printf '没有 segcells/cells.tsv：只跑 py cell。\n'
fi
for tool in bash python3 git perl perf c++filt sha256sum timeout ps awk sed; do
  command -v "$tool" >/dev/null || die "缺少工具：$tool。安装后重跑脚本。"
done
"$PYTHON_BIN" - <<'PY_PREFLIGHT'
import os, sys, sysconfig
assert sys.implementation.name == 'cpython', 'Use CPython'
assert sys.version_info >= (3, 9), 'Python >= 3.9 required'
assert not sysconfig.get_config_var('Py_GIL_DISABLED'), 'Use a regular CPython build'
libc = os.confstr('CS_GNU_LIBC_VERSION')
assert libc and libc.startswith('glibc '), 'glibc is required'
assert tuple(map(int, libc.split()[1].split('.')[:2])) >= (2, 28), libc
print('Python:', sys.version.split()[0], 'libc:', libc)
PY_PREFLIGHT
cd "$KIT_ROOT/kit-tok"
KIT_TOK=$PWD
FGDIR="$KIT_ROOT/kit/third_party/FlameGraph"
for f in setup.sh gen_workload.sh bench.sh lib.sh \
  ../kit/third_party/FlameGraph/flamegraph.pl \
  ../kit/third_party/FlameGraph/stackcollapse-perf.pl \
  "../wheels/$EXPECTED_ARCH/base/BUILD_ID.txt" "../wheels/$EXPECTED_ARCH/segcache/BUILD_ID.txt"; do
  [ -f "$f" ] || die "完整包缺少：$PWD/$f"
done
TAG="$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$$"
OUT="$CELL_ROOT/results/cells-$EXPECTED_ARCH-$TAG"
LOGS="$OUT/logs"
mkdir -p "$LOGS" "$MODEL_DIR"
printf '结果目录：%s\n' "$OUT"

stage 2 '准备 tokenizer，初始化独立 Python 环境'
if [ ! -f "$MODEL_DIR/tokenizer.json" ]; then
  command -v curl >/dev/null || die "缺少 tokenizer.json 和 curl。请把模型文件放到 $MODEL_DIR/tokenizer.json 后重跑。"
  run_logged "$LOGS/download.log" curl -fL --connect-timeout 15 --max-time 300 --retry 2 \
    'https://huggingface.co/zai-org/GLM-5.2/resolve/main/tokenizer.json' \
    -o "$MODEL_DIR/tokenizer.json.part"
  (cd "$MODEL_DIR" && printf '%s  %s\n' \
    '19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d' tokenizer.json.part | sha256sum -c -)
  mv "$MODEL_DIR/tokenizer.json.part" "$MODEL_DIR/tokenizer.json"
fi
(cd "$MODEL_DIR" && printf '%s  %s\n' \
  '19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d' tokenizer.json | sha256sum -c -)
run_logged "$LOGS/setup.log" bash setup.sh new-env --python "$PYTHON_BIN" --model "$MODEL_DIR"
. ./.tok_env
[ "$ARCH" = "$EXPECTED_ARCH" ] || die "setup did not select $EXPECTED_ARCH"

stage 3 '生成并校验相同流量；这一阶段可能需要数分钟'
run_logged "$LOGS/workload.log" bash gen_workload.sh

stage 4 '检查 perf，确定验证那一遍的事件和频率'
TOK_CPUSET=''
AFFINITY=()
if [ -n "$TEST_EVENT" ]; then
  EVENT=$TEST_EVENT
  printf '测试事件：%s（只用于没有硬件计数器的测试环境，结果不用于分析）\n' "$TEST_EVENT"
else
  EVENT=cycles
fi
if [ -d /sys/bus/event_source/devices/cpu_core ] && \
   [ -d /sys/bus/event_source/devices/cpu_atom ]; then
  command -v taskset >/dev/null || die '混合核机器需要 taskset。'
  [ -n "$TEST_EVENT" ] || EVENT='cpu_core/cycles/'
  TOK_CPUSET=$("$PY" - <<'PY_CPUSET'
import os
from pathlib import Path
cpus = set()
for part in Path('/sys/bus/event_source/devices/cpu_core/cpus').read_text().strip().split(','):
    lo, sep, hi = part.partition('-')
    cpus.update(range(int(lo), int(hi) + 1) if sep else [int(lo)])
cpus &= os.sched_getaffinity(0)
assert cpus, 'No allowed cpu_core CPUs'
print(','.join(map(str, sorted(cpus))))
PY_CPUSET
  )
  AFFINITY=(taskset -c "$TOK_CPUSET")
fi
export TOK_CPUSET
printf '验证事件：%s；CPU 范围：%s\n' "$EVENT" "${TOK_CPUSET:-当前允许的全部 CPU}"
# -k CLOCK_MONOTONIC lets fold.sh keep exactly the samples of the measurement window.
CLOCKID=(-k CLOCK_MONOTONIC)
smoke() {
  perf record -q -e "$EVENT" "$@" -F 99 --call-graph dwarf,16384 \
    -o "$LOGS/smoke.perf.data" -- "${AFFINITY[@]}" "$PY" -c 'sum(i*i for i in range(3000000))' > "$LOGS/smoke.log" 2>&1
}
if ! smoke "${CLOCKID[@]}"; then
  CLOCKID=()
  smoke || { cat "$LOGS/smoke.log" >&2; die "perf 不可用。若是权限错误，请以 root 权限重新运行同一脚本；日志：$LOGS/smoke.log"; }
  printf '注意：perf record 不支持 -k CLOCK_MONOTONIC，火焰图会包含窗口前后的少量样本。\n'
fi
perf script -i "$LOGS/smoke.perf.data" > "$LOGS/smoke.stacks.txt" 2> "$LOGS/smoke.decode.log"
# fastokens' frames are Rust v0 names; fold.sh decodes them with c++filt (binutils >= 2.36)
if ! echo _RNvCs1234_7mycrate3foo | c++filt | grep -q '^mycrate.*::foo$'; then
  printf '[注意] 本机的 c++filt（%s）不能解码 Rust v0 名字，火焰图里 fastokens 的帧会是 _R… 的形式。\n' "$(c++filt --version 2>&1 | head -1)"
  printf '       归段要用解码后的名字：把结果目录拷到有 binutils ≥ 2.36 的机器上重跑 classify_cell.py（README 第 6.2 节），\n'
  printf '       或者先把新版 c++filt 放在 PATH 前面再运行本脚本。计数遍不受影响。\n'
fi
[ -s "$LOGS/smoke.stacks.txt" ] || die "没有采到测试样本。查看 $LOGS/smoke.decode.log"
rm -f "$LOGS/smoke.perf.data"
# The pool's participants when on (the driver unsets FASTOKENS_BPE_THREADS for those
# cells): min(available CPUs, 32). With every participant sampled at 499 Hz a busy
# pool would write ~16 KiB stacks at up to 32 x 499 per second and lose samples, so
# pool-on cells are sampled at 499 x 2 / participants Hz per thread (at least 49).
FANOUT_THREADS=$("${AFFINITY[@]}" "$PY" -c 'import os; print(min(len(os.sched_getaffinity(0)), 32))')
POOL_FREQ=$(( FLAME_FREQ * 2 / FANOUT_THREADS ))
[ "$POOL_FREQ" -ge 49 ] || POOL_FREQ=49
[ "$POOL_FREQ" -le "$FLAME_FREQ" ] || POOL_FREQ=$FLAME_FREQ
printf '线程池参与线程数（池开）：%s；验证那一遍的采样频率：池关 %s Hz，池开每线程 %s Hz\n' \
  "$FANOUT_THREADS" "$FLAME_FREQ" "$POOL_FREQ"

stage 5 'single 模式快速自检'
run_logged "$LOGS/quick.log" bash bench.sh --quick --modes single --configs 'base seg-on512'

COMMON=(--kit-tok "$KIT_TOK" --tokenizer "$MODEL_DIR/tokenizer.json" --expected "$CELL_ROOT/expected.json")
# The list (CONTRACT.zh-CN.md section 6): py cells, then the bin cells if any.
LIST_ARGS=(); [ "$OPTIONAL" = 1 ] && LIST_ARGS=(--all)
"$PY" "$CELL_ROOT/cell_runner.py" list ${LIST_ARGS[@]+"${LIST_ARGS[@]}"} > "$OUT/cells.tsv"
if [ -n "$BIN" ]; then
  BIN_LISTS=("$CELL_ROOT/segcells/cells.tsv")
  [ "$OPTIONAL" = 1 ] && [ -f "$CELL_ROOT/segcells/cells.optional.tsv" ] && BIN_LISTS+=("$CELL_ROOT/segcells/cells.optional.tsv")
  for l in "${BIN_LISTS[@]}"; do
    [ "$(head -n 1 "$l")" = "$(head -n 1 "$OUT/cells.tsv")" ] || die "$l 的表头与 cell_runner.py list 不同"
    tail -n +2 "$l" | grep -v '^[[:space:]]*$' >> "$OUT/cells.tsv" || true
  done
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] < (3, 10) else 1)' || \
  printf 'Python %s ≥ 3.10：A-utf8 不适用，清单里没有它（汇总里写「无此项」）。\n' "$("$PY" -c 'import sys; print(sys.version.split()[0])')"
"$PY" - "$OUT/cells.tsv" <<'PY_LIST'
import sys
rows = [l.rstrip('\n').split('\t') for l in open(sys.argv[1]) if l.strip()]
head, body = rows[0], rows[1:]
ids = [r[0] for r in body]
assert all(len(r) == len(head) for r in body), 'a row of the cell list has the wrong number of columns'
assert len(set(ids)) == len(ids), 'duplicate ids in the cell list'
for r in body:
    d = dict(zip(head, r))
    assert d['type'] in ('py', 'bin'), d['id'] + ': type must be py or bin'
    assert d['id'] == d['cell'] + '.' + d['config'] and '.' not in d['cell'] + d['config'], d['id'] + ': id must be <cell>.<config>'
print('cell 清单：{} 个（py {}，bin {}）'.format(len(body), sum(r[1] == 'py' for r in body), sum(r[1] == 'bin' for r in body)))
PY_LIST
mapfile -t IDS < <(awk -F'\t' 'NR>1 {print $1}' "$OUT/cells.tsv")
if [ -n "$ONLY" ]; then
  keep=()
  for id in "${IDS[@]}"; do case " $ONLY " in *" $id "*) keep+=("$id");; esac; done
  IDS=("${keep[@]}")
  [ "${#IDS[@]}" -ge 1 ] || die "CELL_ONLY 里没有清单中的 cell：$ONLY"
fi
col_of() { awk -F'\t' -v id="$1" -v c="$2" 'NR==1 {for (i = 1; i <= NF; i++) k[$i] = i; next} $1==id {print $k[c]}' "$OUT/cells.tsv"; }
# cell_cmd ID SUBCOMMAND: the command of one cell (CONTRACT.zh-CN.md section 1), into CMD
cell_cmd() {
  local id=$1 sub=$2 args
  if [ "$(col_of "$id" type)" = bin ]; then CMD=("${AFFINITY[@]}" "$BIN" "$sub")
  else CMD=("${AFFINITY[@]}" "$PY" "$CELL_ROOT/cell_runner.py" "$sub"); fi
  CMD+=(--cell "$(col_of "$id" cell)" --config "$(col_of "$id" config)")
  args=$(col_of "$id" args)
  if [ "$args" != - ] && [ -n "$args" ]; then read -r -a extra <<< "$args"; CMD+=("${extra[@]}"); fi
}

stage 6 "校准：每个 cell 计时一次，定迭代数（窗口目标 $TARGET_S 秒）"
mkdir -p "$OUT/calibrate"
for id in "${IDS[@]}"; do
  cell_cmd "$id" calibrate
  run_logged "$OUT/calibrate/$id.log" "${CMD[@]}" --dir "$OUT/calibrate/$id" "${COMMON[@]}"
done
PLAN_ARGS=(--calibrations "$OUT/calibrate" --target-s "$TARGET_S" --out "$OUT/plan.json" --list "$OUT/cells.tsv")
[ -n "$ONLY" ] && PLAN_ARGS+=(--allow-missing)
"$PY" "$CELL_ROOT/cell_runner.py" plan "${PLAN_ARGS[@]}" | tee "$LOGS/plan.tsv"
iters_of() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cells"][sys.argv[2]]["iterations"])' "$OUT/plan.json" "$1"; }

# run_cell ID PASS: one new process, under the file contract (README section 5).
# PASS is pass<k> (counting: the top-down hooks) or flame (perf record).
wait_for() {  # wait_for SECONDS COMMAND...: poll every 0.05 s
  local limit=$1 i=0; shift
  while ! "$@"; do
    i=$((i + 1)); [ "$i" -le $((limit * 20)) ] || return 1; sleep 0.05
  done
}
# a phases.jsonl line with phase measure and mark END, whatever the field order and spacing
measure_ended() {
  grep -E '"phase"[[:space:]]*:[[:space:]]*"measure"' "$1/phases.jsonl" 2>/dev/null | \
    grep -Eq '"mark"[[:space:]]*:[[:space:]]*"END"'
}
alive() { kill -0 "$1" 2>/dev/null; }
run_cell() {
  local id=$1 pass=$2 dir rpid cpid rc=0 t0
  dir=$OUT/$id/$pass
  mkdir -p "$dir/agent"
  t0=$(date +%s)
  cell_cmd "$id" run
  "${CMD[@]}" --dir "$dir" "${COMMON[@]}" --iterations "$(iters_of "$id")" --pass-label "$pass" > "$dir/runner.log" 2>&1 &
  rpid=$!
  wait_for "$READY_LIMIT_S" test -e "$dir/ready" -o ! -d "/proc/$rpid" || true
  if [ ! -e "$dir/ready" ]; then
    kill "$rpid" 2>/dev/null || true; wait "$rpid" 2>/dev/null || true
    tail -n 20 "$dir/runner.log" >&2; die "$id $pass 没有就绪；日志：$dir/runner.log"
  fi
  cpid=$(cat "$dir/cell.pid")
  CELL_ID=$id; CELL_POOL=$(col_of "$id" pool)
  if [ "$pass" = flame ]; then flamegraph_attach "$cpid" "$dir"; else topdown_attach "$cpid" "$dir"; fi
  : > "$dir/go"
  # the end of the window, or the cell dying before it
  while ! measure_ended "$dir" && alive "$cpid"; do sleep 0.05; done
  if [ "$pass" = flame ]; then flamegraph_detach "$cpid" "$dir"; else topdown_detach "$cpid" "$dir"; fi
  wait "$rpid" || rc=$?
  [ "$rc" = 0 ] && [ -f "$dir/exit.json" ] && [ -f "$dir/measure.json" ] || {
    tail -n 20 "$dir/runner.log" >&2; die "$id $pass 没有正常结束（退出码 $rc）；日志：$dir/runner.log"; }
  printf '%-20s %-6s %4s 秒  %s\n' "$id" "$pass" "$(( $(date +%s) - t0 ))" \
    "$("$PY" -c 'import json,sys; m=json.load(open(sys.argv[1])); print("窗口 {:.1f} 秒，{:.2f} 核".format(m["window"]["wall_ns"]/1e9, m["window"]["cpu_cores"]))' "$dir/measure.json")"
}

PASSES=()
for k in $(seq 1 "$COUNT_PASSES"); do PASSES+=("pass$k"); done
[ "$FLAME" = 1 ] && PASSES+=(flame)
[ "${#PASSES[@]}" -ge 1 ] || die '没有要跑的遍：CELL_COUNT_PASSES=0 且 CELL_FLAME=0'
stage 7 "运行 ${#IDS[@]} 个 cell × ${#PASSES[@]} 遍（${PASSES[*]}），每次一个新进程"
env_snapshot "$LOGS/env_before.txt"; tail -8 "$LOGS/env_before.txt"
for pass in "${PASSES[@]}"; do
  printf '\n-- %s\n' "$pass"
  for id in "${IDS[@]}"; do run_cell "$id" "$pass"; done
done
env_snapshot "$LOGS/env_after.txt"

stage 8 '折叠调用栈，核对成分，生成汇总'
if [ "$FLAME" = 1 ]; then
  for id in "${IDS[@]}"; do
    dir=$OUT/$id/flame
    if [ -s "$dir/cell.folded" ]; then
      printf '%s：已有 cell.folded，不再折叠。\n' "$id"
    elif [ -s "$dir/perf.data" ]; then
      run_logged "$dir/fold.log" bash "$CELL_ROOT/postprocess/fold.sh" --perf-data "$dir/perf.data" \
        --out-stem "$dir/cell" --fg "$FGDIR" --phases "$dir/phases.jsonl" --title "fastokens cell $id ($ARCH)"
    else
      printf '[注意] %s：验证遍既没有 perf.data 也没有 cell.folded，这个 cell 核不了成分。\n' "$id"
    fi
  done
  run_logged "$LOGS/classify.log" "$PY" "$CELL_ROOT/postprocess/classify_cell.py" --root "$OUT"
else
  printf '[注意] CELL_FLAME=0：没有验证遍，各 cell 的成分（支配度）没有核对。\n'
fi
if [ "$COUNT_PASSES" -ge 1 ]; then
  run_logged "$LOGS/compare.log" "$PY" "$CELL_ROOT/postprocess/compare.py" "$OUT" --out "$OUT/summary.md"
fi
printf '\n[成功] 全部 cell 跑完并通过核对。\n'
printf '成分：  %s/composition.md\n' "$OUT"
printf '汇总：  %s/summary.md\n' "$OUT"
printf '结果目录（整个拷回）：%s\n' "$OUT"
[ -f "$OUT/composition.md" ] && sed -n '1,40p' "$OUT/composition.md" || true
