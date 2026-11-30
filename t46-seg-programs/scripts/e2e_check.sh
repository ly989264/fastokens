#!/bin/bash
# End-to-end check from the packages alone, on Linux of the target architecture (run it in the
# build image of that architecture): unpack the seven tarballs side by side, run each program's
# bench for one pass, and check its result line: input.sha256, ids_digest and token count must
# equal expected.json (the original programs' results).
#   e2e_check.sh [DIST] [DATA]     (defaults: /r and /data)
# DATA is gen-data's output directory; without one (no DATA/tokenizer.json), gen-data generates
# it first (about 2.7 GB). PYTHON: a CPython 3.11 (default /opt/python/cp311-cp311/bin/python).
set -uo pipefail
D=${1:-/r}; DATA=${2:-/data}
PY=${PYTHON:-/opt/python/cp311-cp311/bin/python}
W=$(mktemp -d); cd "$W"
for it in b-split d-tokenize a-result c-hits d-prod f-main gen-data; do tar -xzf "$D/$it.tar.gz"; done
if [ ! -e "$DATA/tokenizer.json" ]; then
  DATA=$W/t46-data
  PYTHON=$PY bash gen-data/gen_data.sh "$DATA" > gen.log 2>&1; echo "gen-data rc=$?"; tail -4 gen.log
fi
A=$(uname -m)
bad=0
run() {  # name, command...
  local name=$1; shift
  "$@" --data "$DATA" --passes 1 --out "$W/$name.json" > "$W/$name.txt" 2>&1
  local rc=$? line
  line=$(grep 结果核对 "$W/$name.txt")
  echo "$name rc=$rc ${line# }"
  [ $rc -eq 0 ] && [ "$(grep -o '：一致' <<< "$line" | wc -l)" -eq 3 ] || bad=1
}
run b-split ./b-split/bin/$A/b-split bench
run d-tokenize ./d-tokenize/bin/$A/d-tokenize bench
run a-result ./a-result/bin/$A/a-result bench
run c-hits ./c-hits/bin/$A/c-hits bench
run d-prod "$PY" d-prod/driver/d_prod.py bench
T46_PYTHON=$PY run f-main ./f-main/segcells/$A/segcells bench   # through the capture launcher
echo "architecture $A: $([ $bad = 0 ] && echo 'all six results match expected.json' || echo 'MISMATCH')"
rm -rf "$W"
exit $bad
