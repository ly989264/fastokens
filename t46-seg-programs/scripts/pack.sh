#!/bin/bash
# Package the six programs and gen-data: writes <item>/MANIFEST.sha256 (every regular file of the item),
# then OUT/<item>.tar.gz and OUT/<item>.tar.gz.sha256. Files are owned by root in the archive;
# on macOS no extended attributes or AppleDouble entries are stored.
#   scripts/pack.sh [OUT]          (default OUT: dist/)
# Build both architectures of the six programs first (scripts/build_prog.sh): a package holds
# bin/ or lib/ and segcells/ for aarch64 and x86_64.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${1:-$ROOT/dist}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
cd "$ROOT"
if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
if tar --version 2>/dev/null | grep -q bsdtar; then
  TARX=(--no-xattrs --no-mac-metadata --uid 0 --gid 0 --uname root --gname root); export COPYFILE_DISABLE=1
else
  TARX=(--owner=0 --group=0 --numeric-owner --sort=name)
fi
for prog in b-split d-tokenize a-result c-hits d-prod f-main; do
  for arch in aarch64 x86_64; do
    [ -e "$prog/segcells/$arch/segcells" ] || { echo "$prog: no $arch build; run scripts/build_prog.sh $prog $arch" >&2; exit 1; }
  done
done
for it in b-split d-tokenize a-result c-hits d-prod f-main gen-data; do
  find "$it" -name .DS_Store -delete
  (cd "$it" && find . -type f ! -name MANIFEST.sha256 | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do "${SHA[@]}" "$f"; done > MANIFEST.sha256)
  tar "${TARX[@]}" -czf "$OUT/$it.tar.gz" "$it"
  (cd "$OUT" && "${SHA[@]}" "$it.tar.gz" > "$it.tar.gz.sha256")
  printf '%s %s bytes, %s files, sha256 %s\n' "$it.tar.gz" "$(wc -c < "$OUT/$it.tar.gz" | tr -d ' ')" \
    "$(wc -l < "$it/MANIFEST.sha256" | tr -d ' ')" "$(cut -c1-16 "$OUT/$it.tar.gz.sha256")"
done
