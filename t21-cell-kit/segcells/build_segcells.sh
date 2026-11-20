#!/usr/bin/env bash
# Build examples/segcells (feature bench-cells) of crate/ for one architecture, in a
# manylinux_2_28 container with Rust 1.98.1, release profile with line tables and no
# stripping. Writes segcells, segcells.sha256 (sha256sum -c format) and BUILD_ID.txt.
#
#   ./build_segcells.sh <aarch64|x86_64> [out dir]
#
# The out dir defaults to dist/<arch> next to this script; the build then also copies
# README_segcells.zh-CN.md into dist/, the directory the cell kit's pack step reads.
#
# Environment (all optional):
#   IMAGE            build image; default segcells-build:<arch>-rust1.98.1, built from
#                    docker/Dockerfile.<arch> (README section 4.1)
#   REGISTRY_VOLUME  Docker volume holding the cargo registry; default segcells-cargo-registry
#   TARGET_VOLUME    Docker volume holding the cargo target directory; default segcells-target-<arch>
#   FETCH            1 (default): first download the crates of Cargo.lock into the registry
#                    volume (needs network); 0: skip, the volume already holds them
#   SOURCE_COMMIT    commit id embedded in the binary; default: the content of SOURCE_COMMIT
#
# The build step itself runs with --network none and cargo --locked --offline.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ARCH=${1:-}
case $ARCH in
  aarch64) PLAT=linux/arm64;;
  x86_64)  PLAT=linux/amd64;;
  *) sed -n '2,20p' "$0" >&2; exit 2;;
esac
DEFAULT_OUT=$HERE/dist/$ARCH
OUT=${2:-$DEFAULT_OUT}
IMAGE=${IMAGE:-segcells-build:$ARCH-rust1.98.1}
REG=${REGISTRY_VOLUME:-segcells-cargo-registry}
TGT=${TARGET_VOLUME:-segcells-target-$ARCH}
FETCH=${FETCH:-1}
COMMIT=${SOURCE_COMMIT:-$(cat "$HERE/SOURCE_COMMIT")}
SRC=$HERE/crate

docker image inspect "$IMAGE" > /dev/null 2>&1 || {
  echo "build image $IMAGE not found; build it with:" >&2
  echo "  docker build --platform $PLAT -f $HERE/docker/Dockerfile.$ARCH -t $IMAGE $HERE/docker" >&2
  exit 1
}
sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

if [ "$FETCH" = 1 ]; then
  echo "fetching the crates of Cargo.lock into volume $REG"
  docker run --rm --platform "$PLAT" -v "$SRC:/src:ro" -v "$REG:/opt/cargo/registry" "$IMAGE" \
    bash -c 'set -e; mkdir /build && cp -a /src/. /build/ && cd /build && cargo fetch --locked'
fi

START=$(date '+%F %T %z'); T0=$(date +%s)
echo "building segcells for $ARCH in $IMAGE (log: $OUT/build.log)"
docker run --rm --platform "$PLAT" --network none \
  -v "$SRC:/src:ro" -v "$OUT:/out" \
  -v "$REG:/opt/cargo/registry" -v "$TGT:/target" \
  -e CARGO_TARGET_DIR=/target -e RUSTUP_TOOLCHAIN=1.98.1 \
  -e CARGO_PROFILE_RELEASE_DEBUG=line-tables-only -e CARGO_PROFILE_RELEASE_STRIP=none \
  -e SEGCELLS_BUILD_COMMIT="$COMMIT" \
  "$IMAGE" bash -c '
    set -eo pipefail
    rm -rf /build && mkdir /build && cp -a /src/. /build/ && cd /build
    echo "RUSTFLAGS=[${RUSTFLAGS:-}] CARGO_ENCODED_RUSTFLAGS=[${CARGO_ENCODED_RUSTFLAGS:-}]"
    env | grep -E "^CARGO_PROFILE_|^RUSTUP_TOOLCHAIN|^SEGCELLS_" | sort
    cargo build --release --locked --offline --example segcells --features bench-cells 2>&1 | tail -5
    cp /target/release/examples/segcells /out/segcells
    echo "== toolchain"; rustc -vV; cargo -V; ldd --version | sed -n 1p
    echo "== glibc symbol versions"; objdump -T /out/segcells | grep -oE "GLIBC_[0-9.]+" | sort -uV | tail -3 | tr "\n" " "; echo
  ' > "$OUT/build.log" 2>&1
END=$(date '+%F %T %z'); T1=$(date +%s)

SHA=$(sha256 "$OUT/segcells")
echo "$SHA  segcells" > "$OUT/segcells.sha256"
{
  echo "program: segcells ($ARCH), examples/segcells.rs, feature bench-cells"
  echo "sha256: $SHA"
  echo "source: crate/ = fastokens v0.3.4 + upstream #81, #83, #87 + patches/ 0001-0006; source commit $COMMIT"
  echo "rustc: $(grep -m1 '^rustc ' "$OUT/build.log")"
  echo "cargo: $(grep -m1 '^cargo ' "$OUT/build.log")"
  echo "container glibc: $(grep -m1 '^ldd ' "$OUT/build.log")"
  echo "glibc symbol versions needed (highest): $(grep -A1 '^== glibc' "$OUT/build.log" | tail -1)"
  echo "image: $IMAGE id $(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "build command: cargo build --release --locked --offline --example segcells --features bench-cells"
  echo "build options: CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_PROFILE_RELEASE_STRIP=none RUSTUP_TOOLCHAIN=1.98.1 SEGCELLS_BUILD_COMMIT=$COMMIT; no RUSTFLAGS, no target-cpu, default features + bench-cells; crate/.cargo/config.toml sets only PCRE2_SYS_STATIC=1"
  echo "build started: $START"
  echo "build finished: $END ($((T1 - T0)) s)"
  echo "built on: $(uname -sm) host, $PLAT container"
} > "$OUT/BUILD_ID.txt"
if [ "$OUT" = "$DEFAULT_OUT" ]; then
  cp "$HERE/README_segcells.zh-CN.md" "$HERE/dist/README_segcells.zh-CN.md"
fi
cat "$OUT/BUILD_ID.txt"
