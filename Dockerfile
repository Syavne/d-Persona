# syntax=docker/dockerfile:1

# Two stages: compile the release binary, then carry only the binary, CA roots
# for HTTPS endpoints (the crate uses rustls + platform/native certs), and a
# non-root user. Character cards are personal and git-ignored, so they are
# never baked in; mount a directory at /home/app/characters or set
# DP_CHARACTERS_DIR instead.
FROM rust:1-bookworm AS builder

WORKDIR /build

# Build dependencies once against a stub main so the expensive dependency
# layer stays cached when src/ changes. rust-toolchain.toml is deliberately
# not copied in: the official image already has a stable toolchain, and its
# `channel = "stable"` would make rustup download another one during the build.
COPY Cargo.toml Cargo.lock ./
RUN mkdir src \
    && printf '#![allow(unused_crate_dependencies)]\nfn main() {}\n' > src/main.rs \
    && cargo build --release --locked

# COPY preserves the source mtimes from the checkout, which can be older than
# the stub build above; touch the sources so Cargo always recompiles the crate
# (the compiled dependency graph stays cached).
COPY src ./src
RUN touch src/*.rs \
    && cargo build --release --locked

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --user-group app

COPY --from=builder /build/target/release/d-persona /usr/local/bin/d-persona

USER app
WORKDIR /home/app
ENV LANG=C.UTF-8

# Runs interactively: stdin must be a TTY (`docker run -it`), because the app
# reads keys with crossterm and exits when stdin is not a terminal.
ENTRYPOINT ["d-persona"]
