#!/bin/bash
# Check the seven packages on Linux (run it in a container): each tarball's sha256, then unpack it
# into a fresh directory and check MANIFEST.sha256, AppleDouble entries and broken symlinks.
#   pack_check.sh [DIST]        (default DIST: /r)
set -uo pipefail
D=${1:-/r}
W=$(mktemp -d)
bad=0
for it in b-split d-tokenize a-result c-hits d-prod f-main gen-data; do
  T=$W/$it; mkdir -p "$T"; tar -xzf "$D/$it.tar.gz" -C "$T"
  (cd "$D" && sha256sum -c --quiet "$it.tar.gz.sha256") && s=ok || s=BAD
  n=$(tar -tzf "$D/$it.tar.gz" | grep -c '/\._' || true)
  (cd "$T/$it" && sha256sum -c --quiet MANIFEST.sha256) && m=ok || m=BAD
  l=$(cd "$T/$it" && find . -type l -exec test ! -e {} \; -print | wc -l)
  echo "$it: tar sha $s, manifest $m, AppleDouble entries $n, broken symlinks $l"
  [ "$s$m$n$l" = okok00 ] || bad=1
done
rm -rf "$W"
exit $bad
