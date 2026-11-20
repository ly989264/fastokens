# Build image of the four programs: manylinux_2_28 + Rust 1.98.1 + maturin 1.15.0.
# The same base images (pinned by digest) and tool versions the delivered binaries were built with.
#
#   docker build --platform linux/arm64 --build-arg BASE=quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9 -t t46-build:aarch64 scripts
#   docker build --platform linux/amd64 --build-arg BASE=quay.io/pypa/manylinux_2_28_x86_64@sha256:7e41b1c7fd64dfc69703a1124b43c404382973ee06ec5d764b85c34d2221fded -t t46-build:x86_64 scripts
ARG BASE=quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9
FROM ${BASE}
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo RUSTUP_MAX_RETRIES=10
ENV PATH=/opt/cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf --retry 10 https://sh.rustup.rs -o /tmp/rustup-init.sh \
 && sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain 1.98.1 && rm /tmp/rustup-init.sh \
 && /opt/python/cp312-cp312/bin/python -m pip install --no-cache-dir --retries 20 'maturin==1.15.0' \
 && ln -s /opt/python/cp312-cp312/bin/maturin /usr/local/bin/maturin \
 && rustc -vV && maturin --version
