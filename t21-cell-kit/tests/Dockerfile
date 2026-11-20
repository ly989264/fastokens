# Test image for the cell kit's own tests: manylinux_2_28 (glibc 2.28, CPython builds under
# /opt/python) plus the tools capture_cells.sh and the tests call. BASE pins the image the
# package was checked with; perf is installed on aarch64 only (an x86_64 image under
# emulation has no perf events, the tests use tests/fakeperf there).
#   docker build --platform linux/arm64 --build-arg ARCH=aarch64 -t cell-kit-test:aarch64 tests
#   docker build --platform linux/amd64 --build-arg ARCH=x86_64 \
#     --build-arg BASE=quay.io/pypa/manylinux_2_28_x86_64@sha256:7e41b1c7fd64dfc69703a1124b43c404382973ee06ec5d764b85c34d2221fded \
#     -t cell-kit-test:x86_64 tests
ARG BASE=quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9
FROM ${BASE}
ARG ARCH=aarch64
RUN dnf -y -q install procps-ng hostname util-linux perl-open \
    && if [ "$ARCH" = aarch64 ]; then dnf -y -q install perf; fi \
    && dnf clean all
ENV PATH=/opt/python/cp39-cp39/bin:${PATH}
