#!/usr/bin/env bash
# One run of every cell of the list, plus B-dense and G-* with the cache on (seg-on512),
# one iteration each, no go wait, no drain: what the consistency and cache checks read.
#   TOK_KIT_ROOT=<full package> CELL_KIT=<assembled cell kit> bash test_consistency.sh OUTDIR
# (inside a test container, after the full package's kit-tok setup; TOK_TOKENIZER defaults to
# the full package's models/GLM-5.2-tok/tokenizer.json)
set -u
O=$1; mkdir -p "$O"
KIT_ROOT=${TOK_KIT_ROOT:?set TOK_KIT_ROOT to the full package directory}
CELL_KIT=${CELL_KIT:?set CELL_KIT to the assembled cell kit directory}
K=$KIT_ROOT/kit-tok; PY=$K/.venv-tok/bin/python
R=$CELL_KIT/cell_runner.py; TOKJ=${TOK_TOKENIZER:-$KIT_ROOT/models/GLM-5.2-tok/tokenizer.json}
export CELL_DRAIN_S=0 CELL_GO_WAIT_S=0
fail=0
for id in $("$PY" "$R" list | tail -n +2 | cut -f1) B-dense.seg-on512 G-spin.seg-on512 G-park.seg-on512; do
  if "$PY" "$R" run --cell "${id%%.*}" --config "${id#*.}" --dir "$O/$id" --kit-tok "$K" --tokenizer "$TOKJ" \
      --iterations 1 --pass-label consistency --expected /dev/null > "$O/$id.log" 2>&1; then
    echo "ok   $id"
  else
    echo "FAIL $id"; tail -3 "$O/$id.log"; fail=1
  fi
done
exit $fail
