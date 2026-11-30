#!/bin/bash
# Build one program for one architecture in the build image (scripts/Dockerfile): Rust 1.98.1,
# release profile with line tables, not stripped, offline (crates from fetch_crates.sh).
#   scripts/build_prog.sh <b-split|d-tokenize|a-result|c-hits|d-prod|f-main> <aarch64|x86_64> [prune-lock]
# Outputs:
#   b-split, d-tokenize, a-result, c-hits: <prog>/bin/<arch>/<prog> (+ .sha256, BUILD_ID.txt)
#   d-prod, f-main:      <prog>/lib/<arch>/_native.abi3.so (+ .sha256, BUILD_ID.txt), taken from the
#                        abi3-py39 wheel maturin builds
#   all:                 <prog>/segcells/<arch>/segcells (+ .sha256), the entry capture_cells.sh runs:
#                        a link to the binary, or for the Python programs an sh launcher that execs
#                        ${T46_PYTHON:-python3.11} on the driver
#   build log:           .build/logs/build-<prog>-<arch>.log
# prune-lock: build once without --locked so that cargo drops entries of src/Cargo.lock that the
# code no longer uses, and write the pruned lock back (check it with scripts/lock_check.py).
# Environment: IMAGE_AARCH64 (default t46-build:aarch64), IMAGE_X86_64 (default t46-build:x86_64),
#   CARGO_REGISTRY_VOLUME (default t46-cargo-registry), TARGET_VOLUME_PREFIX (default t46-target;
#   one cargo target volume per program and architecture).
set -euo pipefail
PROG=${1:?program} ARCH=${2:?arch} MODE=${3:-locked}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$ROOT/$PROG/src
case $ARCH in
  aarch64) PLAT=linux/arm64; IMAGE=${IMAGE_AARCH64:-t46-build:aarch64}
           BASE=quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9;;
  x86_64)  PLAT=linux/amd64; IMAGE=${IMAGE_X86_64:-t46-build:x86_64}
           BASE=quay.io/pypa/manylinux_2_28_x86_64@sha256:7e41b1c7fd64dfc69703a1124b43c404382973ee06ec5d764b85c34d2221fded;;
  *) echo "arch must be aarch64 or x86_64" >&2; exit 2;;
esac
case $PROG in b-split|d-tokenize|a-result|c-hits) KIND=bin;; d-prod|f-main) KIND=py;; *) echo "program must be b-split, d-tokenize, a-result, c-hits, d-prod or f-main" >&2; exit 2;; esac
REG=${CARGO_REGISTRY_VOLUME:-t46-cargo-registry}
TGT=${TARGET_VOLUME_PREFIX:-t46-target}-$PROG-$ARCH
LOCK=--locked; [ "$MODE" = prune-lock ] && LOCK=
# source identity: sha256 over the sorted list of (sha256, path) of every source file
SRCID=$(cd "$SRC" && find . -type f ! -name '.DS_Store' | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256 | cut -d' ' -f1)
mkdir -p "$ROOT/.build/logs" "$ROOT/.build/out/$PROG-$ARCH"
LOG=$ROOT/.build/logs/build-$PROG-$ARCH.log
OUT=$ROOT/.build/out/$PROG-$ARCH
OUTDIR=$([ $KIND = bin ] && echo "$ROOT/$PROG/bin/$ARCH" || echo "$ROOT/$PROG/lib/$ARCH")
mkdir -p "$OUTDIR"
START=$(date '+%F %T %z'); T0=$(date +%s)
docker run --rm --platform "$PLAT" --network none \
  -v "$SRC:/src:ro" -v "$OUT:/out" \
  -v "$REG:/opt/cargo/registry" -v "$TGT:/target" \
  -e CARGO_TARGET_DIR=/target -e RUSTUP_TOOLCHAIN=1.98.1 \
  -e CARGO_PROFILE_RELEASE_DEBUG=line-tables-only -e CARGO_PROFILE_RELEASE_STRIP=none \
  -e KIND=$KIND -e PROG=$PROG -e LOCK="$LOCK" \
  "$IMAGE" bash -c '
    set -eo pipefail
    mkdir /build && cp -a /src/. /build/ && cd /build
    echo "RUSTFLAGS=[${RUSTFLAGS:-}] CARGO_ENCODED_RUSTFLAGS=[${CARGO_ENCODED_RUSTFLAGS:-}]"
    env | grep -E "^CARGO_PROFILE_|^RUSTUP_TOOLCHAIN" | sort
    cat .cargo/config.toml
    if [ "$KIND" = bin ]; then
      cargo build --release $LOCK --offline -p "$PROG" 2>&1 | grep -vE "^\s+Compiling" | tail -20
      cp /target/release/$PROG /out/$PROG
      F=/out/$PROG
    else
      cd native
      maturin build --release $LOCK --offline --manylinux 2_28 -i /opt/python/cp312-cp312/bin/python 2>&1 | grep -vE "^\s+Compiling" | tail -20
      W=$(ls -t /target/wheels/*.whl | head -1); echo "wheel: $W"
      python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); n=[x for x in z.namelist() if x.endswith(\".so\")]; print(n); open(\"/out/_native.abi3.so\",\"wb\").write(z.read(n[0]))" "$W"
      cd /build
      F=/out/_native.abi3.so
    fi
    [ -z "$LOCK" ] && cp /build/Cargo.lock /out/Cargo.lock.pruned
    echo "== toolchain"; rustc -vV; cargo -V; maturin --version; ldd --version | sed -n 1p
    echo "== debug sections"; readelf -S --wide $F | grep -oE "\.(debug_[a-z_]+|symtab|strtab|eh_frame)" | sort -u | tr "\n" " "; echo
    echo "symtab entries: $(readelf -s --wide $F | wc -l)"
    echo "== glibc versions needed"; objdump -T $F | grep -oE "GLIBC_[0-9.]+" | sort -uV | tail -3 | tr "\n" " "; echo
    sha256sum $F
  ' > "$LOG" 2>&1 || { echo "build failed, see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
END=$(date '+%F %T %z'); T1=$(date +%s)
if [ $KIND = bin ]; then NAME=$PROG; else NAME=_native.abi3.so; fi
cp "$OUT/$NAME" "$OUTDIR/$NAME"
[ $KIND = bin ] && chmod +x "$OUTDIR/$NAME"
[ "$MODE" = prune-lock ] && cp "$OUT/Cargo.lock.pruned" "$SRC/Cargo.lock"
SHA=$(shasum -a 256 "$OUTDIR/$NAME" | awk '{print $1}')
echo "$SHA  $NAME" > "$OUTDIR/$NAME.sha256"
{
  echo "$PROG ($ARCH): $NAME, sha256 $SHA"
  echo "source: $PROG/src (a copy of fastokens 0.3.4 + segment cache, build/034-segcache 22979b9, cut to the code GLM-5.2 runs; COPY_LEDGER.zh-CN.md), source id $SRCID"
  echo "rustc: $(grep -m1 '^rustc ' "$LOG")"
  echo "rustc host: $(grep -m1 '^host: ' "$LOG" | cut -d' ' -f2)"
  echo "cargo: $(grep -m1 '^cargo ' "$LOG")"
  [ $KIND = py ] && echo "maturin: $(grep -m1 '^maturin ' "$LOG")"
  echo "container glibc: $(grep -m1 '^ldd ' "$LOG")"
  echo "glibc symbol versions needed (highest): $(grep -A1 '^== glibc' "$LOG" | tail -1)"
  echo "container image: $IMAGE id $(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "  built FROM $BASE (scripts/Dockerfile)"
  if [ $KIND = bin ]; then echo "build command: cargo build --release ${LOCK:-(no --locked: lock pruning)} --offline -p $PROG"
  else echo "build command: (native/) maturin build --release ${LOCK:-(no --locked: lock pruning)} --offline --manylinux 2_28 -i /opt/python/cp312-cp312/bin/python; _native.abi3.so taken from the wheel"; fi
  echo "build options: CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_PROFILE_RELEASE_STRIP=none RUSTUP_TOOLCHAIN=1.98.1; no RUSTFLAGS, no target-cpu, no [profile] section (cargo's release defaults); .cargo/config.toml sets only PCRE2_SYS_STATIC=1"
  echo "debug info: $(grep -A1 '^== debug sections' "$LOG" | tail -1)"
  echo "$(grep -m1 '^symtab entries' "$LOG")"
  echo "build started: $START"
  echo "build finished: $END ($((T1-T0)) s)"
  echo "built on: $(uname -sm) host, Docker $(docker version -f '{{.Server.Version}}') ($PLAT container)"
} > "$OUTDIR/BUILD_ID.txt"

# the entry capture_cells.sh runs: <prog>/segcells/<arch>/segcells
SEG=$ROOT/$PROG/segcells/$ARCH
mkdir -p "$SEG"
rm -f "$SEG/segcells"
if [ $KIND = bin ]; then
  ln -s "../../bin/$ARCH/$PROG" "$SEG/segcells"
else
  DRIVER=$([ $PROG = d-prod ] && echo d_prod.py || echo f_main.py)
  cat > "$SEG/segcells" <<EOF
#!/bin/sh
# $PROG for capture_cells.sh (a bin cell): runs this program's driver with python3.11, or with
# the CPython named by T46_PYTHON (3.9 or later), as this same process (exec), so the PID
# capture_cells.sh reads from cell.pid is the measured process. Arguments are passed as given.
here=\$(cd "\$(dirname "\$0")" && pwd -P)
exec "\${T46_PYTHON:-python3.11}" "\$here/../../driver/$DRIVER" "\$@"
EOF
  chmod +x "$SEG/segcells"
fi
(cd "$SEG" && shasum -a 256 -b segcells | sed 's/ \*/  /' > segcells.sha256)
cat "$OUTDIR/BUILD_ID.txt"
