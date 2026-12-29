# syntax=docker/dockerfile:1

# Two stages: compile a statically linked musl binary, then copy it and the CA
# bundle into an empty scratch image. The runtime has no shell, no package
# manager, and no other OS userland. Character cards are personal and
# git-ignored, so they are never baked in; mount a directory at
# /home/app/characters or set DP_CHARACTERS_DIR instead.
FROM rust:1-bookworm AS builder

ARG TARGETARCH

# The default FROM platform is TARGETPLATFORM. Build each target on its
# matching runner (native in CI, QEMU for local cross-builds), so apt and
# musl-gcc match TARGETARCH.
# aws-lc-sys (via rustls) builds C with cmake; musl-gcc links the static target.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates cmake musl-tools \
    && rm -rf /var/lib/apt/lists/* \
    && case "$TARGETARCH" in \
         amd64) rustup target add x86_64-unknown-linux-musl ;; \
         arm64) rustup target add aarch64-unknown-linux-musl ;; \
         *) echo "Unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
       esac

WORKDIR /build

# Build dependencies once against a stub main so the expensive dependency
# layer stays cached when src/ changes. rust-toolchain.toml is deliberately
# not copied in: the official image already has a stable toolchain, and its
# `channel = "stable"` would make rustup download another one during the build.
COPY Cargo.toml Cargo.lock ./
RUN mkdir src \
    && printf 'fn main() {}\n' > src/main.rs \
    && case "$TARGETARCH" in \
         amd64) rust_target=x86_64-unknown-linux-musl; cc_env=CC_x86_64_unknown_linux_musl ;; \
         arm64) rust_target=aarch64-unknown-linux-musl; cc_env=CC_aarch64_unknown_linux_musl ;; \
         *) echo "Unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
       esac \
    && env "$cc_env=musl-gcc" cargo build --release --target "$rust_target" --locked

# COPY preserves the source mtimes from the checkout, which can be older than
# the stub build above; touch the sources so Cargo always recompiles the crate
# (the compiled dependency graph stays cached).
COPY src ./src
RUN touch src/*.rs \
    && case "$TARGETARCH" in \
         amd64) rust_target=x86_64-unknown-linux-musl; cc_env=CC_x86_64_unknown_linux_musl ;; \
         arm64) rust_target=aarch64-unknown-linux-musl; cc_env=CC_aarch64_unknown_linux_musl ;; \
         *) echo "Unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
       esac \
    && env "$cc_env=musl-gcc" cargo build --release --target "$rust_target" --locked \
    && mkdir -p /home/app /out \
    && cp "/build/target/$rust_target/release/d-persona" /out/d-persona \
    && chown 10001:10001 /home/app

FROM scratch AS runtime

# Only the CA bundle is needed at runtime: the crate uses rustls with platform
# verification, which reads native certs (SSL_CERT_FILE, or the usual path).
COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=builder --chown=10001:10001 /home/app /home/app
COPY --from=builder /out/d-persona /usr/local/bin/d-persona

USER 10001:10001
WORKDIR /home/app
ENV LANG=C.UTF-8
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

# Runs interactively: stdin must be a TTY (`docker run -it`), because the app
# reads keys with crossterm and exits when stdin is not a terminal.
ENTRYPOINT ["/usr/local/bin/d-persona"]
