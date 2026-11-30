#!/bin/bash
# Download the crates every program's Cargo.lock needs into a Docker volume, so that the builds
# (build_prog.sh) run offline with --network none. Needs network; run once (rerun after a network
# error: crates already downloaded are kept).
#   scripts/fetch_crates.sh
# Environment: IMAGE_AARCH64 (default t46-build:aarch64), CARGO_REGISTRY_VOLUME (default
#   t46-cargo-registry). The aarch64 image is used; the crates are the same for both architectures.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${IMAGE_AARCH64:-t46-build:aarch64}
VOL=${CARGO_REGISTRY_VOLUME:-t46-cargo-registry}
for prog in b-split d-tokenize a-result c-hits d-prod f-main; do
  echo "== $prog"
  docker run --rm --platform linux/arm64 -e CARGO_NET_RETRY="${CARGO_NET_RETRY:-10}" \
    -v "$ROOT/$prog/src:/src:ro" -v "$VOL:/opt/cargo/registry" \
    "$IMAGE" bash -c 'cd /src && cargo fetch --locked'
done
echo "crates are in Docker volume $VOL"
