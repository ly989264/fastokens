#!/bin/bash
# gen-data: the test data of the four T46 programs, generated on the machine that runs them.
#   bash gen_data.sh [OUT]        OUT defaults to ../t46-data (next to the program directories)
# Writes into OUT: seed0.jsonl (the traffic), seed0.glm-5.2.prompts (it rendered with GLM-5.2's
# chat template), tokenizer.json (GLM-5.2), corpus.git (the corpus, read by the generator).
# Every file is checked against data/EXPECTED_SHA256.txt; a file already there with the right
# sha256 is not made again. The generator and renderer are the CPU kit's (dist-034-cpu-kit
# kit/scripts, kit-tok/scripts), copied as they are (COPY_LEDGER.zh-CN.md), with the kit's
# arguments (kit-tok/gen_workload.sh): seed 0, 16 clients, 4 sessions each, compact_at 500000,
# staggered starts. Needs python3 >= 3.9 (standard library only) and git; no network.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:-$HERE/../t46-data}
PY=${PYTHON:-python3}
command -v git >/dev/null || { echo "git is needed (the generator reads the corpus with git)" >&2; exit 2; }
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || { echo "python3 >= 3.9 is needed" >&2; exit 2; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
expect() { awk -v k="$1" '$2==k {print $1}' "$HERE/data/EXPECTED_SHA256.txt"; }
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
have() { [ -f "$OUT/$1" ] && [ "$(sha "$OUT/$1")" = "$(expect "$1")" ]; }
check() {  # check NAME: compare the file's sha256 with the reference, stop on a mismatch
  local h; h=$(sha "$OUT/$1")
  if [ "$h" = "$(expect "$1")" ]; then echo "$1: sha256 $h MATCH"
  else echo "$1: sha256 $h MISMATCH (expected $(expect "$1"))" >&2; exit 1; fi
}
echo "== output directory: $OUT"
echo "== python: $("$PY" -c 'import sys; print(sys.version.split()[0])'), git: $(git --version)"
[ "$(sha "$HERE/data/corpus-66e634f3.bundle")" = "$(expect corpus-66e634f3.bundle)" ] || { echo "corpus bundle damaged" >&2; exit 1; }
[ -d "$OUT/corpus.git" ] || git -c init.defaultBranch=master clone -q --bare "$HERE/data/corpus-66e634f3.bundle" "$OUT/corpus.git"
git -C "$OUT/corpus.git" cat-file -e 66e634f31c526c11f59cf4b67b52fa6aa743b19a^{commit}
t0=$(date +%s)
if have seed0.jsonl; then echo "seed0.jsonl: already there, MATCH"
else "$PY" "$HERE/scripts/gen_workload.py" --corpus-repo "$OUT/corpus.git" --seed 0 --out "$OUT/seed0.jsonl"; check seed0.jsonl; fi
t1=$(date +%s)
if have seed0.glm-5.2.prompts; then echo "seed0.glm-5.2.prompts: already there, MATCH"
else "$PY" "$HERE/scripts/render_prompts.py" --workload "$OUT/seed0.jsonl" --out "$OUT/seed0.glm-5.2.prompts"; check seed0.glm-5.2.prompts; fi
t2=$(date +%s)
if have tokenizer.json; then echo "tokenizer.json: already there, MATCH"
else "$PY" -c 'import gzip, shutil, sys
with gzip.open(sys.argv[1], "rb") as s, open(sys.argv[2] + ".tmp", "wb") as d:
    shutil.copyfileobj(s, d)' "$HERE/data/tokenizer.json.gz" "$OUT/tokenizer.json"
  mv "$OUT/tokenizer.json.tmp" "$OUT/tokenizer.json"; check tokenizer.json; fi
echo "== done: traffic $((t1 - t0)) s, rendering $((t2 - t1)) s; every file MATCHES the reference sha256"
du -sh "$OUT"
