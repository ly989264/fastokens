#!/usr/bin/env bash
# Assemble the cell kit from kit/ and the built segcells, then pack it:
#   OUTDIR/fastokens-034-cell-kit/            the assembled package (for the tests)
#   OUTDIR/fastokens-034-cell-kit.tar.gz      with MANIFEST.sha256 inside
#   OUTDIR/fastokens-034-cell-kit.tar.gz.sha256
#
#   bash pack/pack.sh [OUTDIR]                (OUTDIR defaults to t21-cell-kit/out)
#
# SEGCELLS_DIR is the directory segcells/build_segcells.sh writes (default
# t21-cell-kit/segcells/dist): README_segcells.zh-CN.md and, for aarch64 and x86_64,
# <arch>/segcells, <arch>/segcells.sha256, <arch>/BUILD_ID.txt.
# MANIFEST.sha256 lists every shipped file except itself. results/, __pycache__/ and
# test copies are left out. Owner root, gzip without a name or time stamp.
set -euo pipefail
export LC_ALL=C COPYFILE_DISABLE=1
HERE=$(cd "$(dirname "$0")/.." && pwd)
SEGCELLS_DIR=${SEGCELLS_DIR:-$HERE/segcells/dist}
OUT=${1:-$HERE/out}
K=fastokens-034-cell-kit

if command -v sha256sum >/dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
[ ! -e "$OUT/$K" ] || { echo "$OUT/$K exists; remove it or choose another OUTDIR" >&2; exit 1; }

mkdir -p "$OUT/$K"
cp -R "$HERE/kit/." "$OUT/$K/"
for f in README_segcells.zh-CN.md \
         aarch64/segcells aarch64/segcells.sha256 aarch64/BUILD_ID.txt \
         x86_64/segcells x86_64/segcells.sha256 x86_64/BUILD_ID.txt; do
  [ -f "$SEGCELLS_DIR/$f" ] || { echo "missing $SEGCELLS_DIR/$f (build segcells first, see segcells/README)" >&2; exit 1; }
  mkdir -p "$OUT/$K/segcells/$(dirname "$f")"
  cp "$SEGCELLS_DIR/$f" "$OUT/$K/segcells/$f"
done
for a in aarch64 x86_64; do
  chmod 755 "$OUT/$K/segcells/$a/segcells"
  (cd "$OUT/$K/segcells/$a" && "${SHA[@]}" -c segcells.sha256 >/dev/null) \
    || { echo "segcells/$a/segcells does not match its segcells.sha256" >&2; exit 1; }
done
find "$OUT/$K" -name __pycache__ -prune -exec rm -r {} +
find "$OUT/$K" -type f -exec chmod 644 {} +
for f in capture_cells.sh cell_runner.py postprocess/*.sh postprocess/*.py segcells/*/segcells; do
  chmod 755 "$OUT/$K"/$f
done

FILES=$(cd "$OUT/$K" && find . -type f ! -name MANIFEST.sha256 ! -name '*.hooked.sh' ! -name '.DS_Store' \
          ! -path './results/*' ! -path '*/__pycache__/*' | sort)
(cd "$OUT/$K" && for f in $FILES; do "${SHA[@]}" "$f"; done) > "$OUT/$K/MANIFEST.sha256"
echo "MANIFEST: $(wc -l < "$OUT/$K/MANIFEST.sha256") files"
LIST=$(for f in $FILES MANIFEST.sha256; do echo "$K/${f#./}"; done | sort)
cd "$OUT"
if tar --version 2>/dev/null | grep -q bsdtar; then
  # shellcheck disable=SC2086
  tar --no-xattrs --no-mac-metadata --no-acls --uid 0 --gid 0 --uname root --gname root -cf - $LIST | gzip -n -9 > $K.tar.gz
else
  # shellcheck disable=SC2086
  tar --no-xattrs --no-acls --owner=0 --group=0 --numeric-owner -cf - $LIST | gzip -n -9 > $K.tar.gz
fi
"${SHA[@]}" $K.tar.gz > $K.tar.gz.sha256
cat $K.tar.gz.sha256
tar -tzvf $K.tar.gz
